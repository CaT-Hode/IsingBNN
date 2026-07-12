import torch
import numpy as np
import math


_ABS_HIST_BOUNDS = [0.0] + [float(2**power) for power in range(0, 32)]
_SIGNED_HIST_BOUNDS = (
    [-float(2**power) for power in range(31, -1, -1)]
    + [0.0]
    + [float(2**power) for power in range(0, 32)]
)
_PERCENTILES = [50.0, 90.0, 95.0, 99.0, 99.9]


def _beta_schedule(beta_init, beta_final, num_sweeps, device, schedule):
    if num_sweeps <= 0:
        raise ValueError("num_sweeps must be positive")
    if schedule == "linear":
        return torch.linspace(beta_init, beta_final, num_sweeps, device=device)
    if schedule == "cosine":
        progress = torch.linspace(0.0, 1.0, num_sweeps, device=device)
        cosine_progress = torch.sin(0.5 * torch.pi * progress)
        return beta_init + (beta_final - beta_init) * cosine_progress
    raise ValueError(f"Unsupported beta schedule: {schedule}")


class PBitCUDAIsingMachine:
    """
    Massively Parallel Probabilistic Annealing (p-bit) Ising Solver using PyTorch/CUDA.
    
    Supports both single-problem and BATCHED multi-problem solving.
    All computation stays on GPU. Uses partial-synchronous (masked) updates
    to prevent dense-graph oscillations on fully-connected topologies.
    """
    def __init__(
        self,
        num_sweeps=100,
        beta_init=0.1,
        beta_final=5.0,
        beta_schedule="cosine",
        update_prob=0.3,
        update_mode="probabilistic",
        device=None,
        seed=None,
    ):
        self.num_sweeps = num_sweeps
        self.beta_init = beta_init
        self.beta_final = beta_final
        self.beta_schedule = beta_schedule
        self.update_prob = update_prob
        self.update_mode = update_mode
        self._validate_update_mode()
        self._validate_sweeps()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        if seed is not None:
            torch.manual_seed(seed)

        self.last_diagnostics = None
        self.last_int_mac_diagnostics = None
        self.last_fixed_spin_values = None
            
        # Pre-compute the beta schedule once per epoch-level schedule update.
        self._refresh_betas()

    def _refresh_betas(self):
        self._betas = _beta_schedule(
            self.beta_init,
            self.beta_final,
            self.num_sweeps,
            self.device,
            self.beta_schedule,
        )

    def _validate_update_mode(self):
        supported = {"probabilistic", "even_odd", "checkerboard"}
        if self.update_mode not in supported:
            raise ValueError(f"Unsupported p-bit update mode: {self.update_mode}")
        if self.update_mode == "probabilistic" and not (0.0 < self.update_prob <= 1.0):
            raise ValueError("update_prob must be in (0, 1] for probabilistic p-bit updates")

    def _minimum_sweeps(self):
        if self.update_mode == "probabilistic":
            return int(math.ceil(1.0 / self.update_prob))
        return 2

    def _validate_sweeps(self):
        min_sweeps = self._minimum_sweeps()
        if self.num_sweeps < min_sweeps:
            raise ValueError(
                f"num_sweeps={self.num_sweeps} is too low for update_mode={self.update_mode}; "
                f"minimum is {min_sweeps}"
            )

    def set_beta_schedule(self, *, beta_init=None, beta_final=None, beta_schedule=None):
        if beta_init is not None:
            self.beta_init = beta_init
        if beta_final is not None:
            self.beta_final = beta_final
        if beta_schedule is not None:
            self.beta_schedule = beta_schedule
        self._validate_sweeps()
        self._refresh_betas()

    def _update_mask(self, K, N, sweep_index, *, fixed_last=False):
        if self.update_mode == "probabilistic":
            mask = (torch.rand(K, N, device=self.device) < self.update_prob).float()
            if fixed_last:
                mask[:, -1] = 0.0
            return mask

        cols = torch.arange(N, device=self.device).view(1, N)
        if self.update_mode == "even_odd":
            mask = ((cols + sweep_index) % 2 == 0).expand(K, N).float()
            if fixed_last:
                mask[:, -1] = 0.0
            return mask

        rows = torch.arange(K, device=self.device).view(K, 1)
        mask = ((rows + cols + sweep_index) % 2 == 0).float()
        if fixed_last:
            mask[:, -1] = 0.0
        return mask
            
    def _to_tensor(self, x):
        """Convert input to a float32 tensor on self.device, zero-copy if already there."""
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(self.device)
        elif isinstance(x, torch.Tensor):
            if x.device == self.device and x.dtype == torch.float32:
                return x
            return x.to(dtype=torch.float32, device=self.device)
        else:
            return torch.tensor(x, dtype=torch.float32, device=self.device)

    def solve(self, J, h, init_state=None, force_scale=1.0):
        """
        Solve a single Ising problem: E(s) = s^T J s + h^T s
        
        Returns: numpy array [N] with values in {-1, +1}.
        """
        h_t = self._to_tensor(h).view(1, -1)
        init_states = None if init_state is None else self._to_tensor(init_state).view(1, -1)
        return self.solve_batch(J, h_t, init_states=init_states, force_scale=force_scale)[0]

    def solve_batch(
        self,
        J,
        H,
        init_states=None,
        force_scale=1.0,
        diagnostics=False,
        int_mac_diagnostics=False,
        int_mac_meta=None,
    ):
        """
        Solve K independent Ising problems IN PARALLEL on GPU.
        All K problems SHARE the same coupling matrix J but have DIFFERENT bias vectors h_k.
        
        This is the critical acceleration: instead of K sequential solve() calls,
        we run all K spin systems as a single [K, N] tensor operation.
        
        Args:
            J: Shared coupling matrix [N, N]. GPU tensor or numpy.
            H: Bias matrix [K, N] — one row per problem. GPU tensor or numpy.
            init_states: Optional [K, N] initial spin configs. GPU tensor or numpy.
            
        Returns:
            numpy array [K, N] with values in {-1, +1}.
        """
        self.last_diagnostics = None
        self.last_int_mac_diagnostics = None
        self.last_fixed_spin_values = None
        J_t = self._to_tensor(J)
        H_t = self._to_tensor(H)   # [K, N]
        force_scale_t = self._to_tensor(force_scale)
        
        N = J_t.shape[0]
        K = H_t.shape[0]
        J_aug = self._augment_couplings(J_t, H_t)
        int_mac_payload = self._prepare_int_mac_payload(int_mac_meta, device=J_aug.device) if int_mac_diagnostics else None
        
        # Initialize K spin systems in parallel
        if init_states is not None:
            S = self._to_tensor(init_states)  # [K, N]
        else:
            S = torch.sign(torch.randn(K, N, device=self.device))
            S[S == 0] = 1.0
        fixed_spin = torch.ones(K, 1, dtype=S.dtype, device=self.device)
        S = torch.cat([S, fixed_spin], dim=1)
        
        # Track best solutions per problem
        # Energy for each: E_k = S_ext,k @ J_aug,k @ S_ext,k
        best_S = S.clone()
        energies = self._energy(J_aug, S)
        initial_energies = energies.detach().clone() if diagnostics else None
        best_E = energies.clone()
        
        S, best_S, best_E, diagnostic_payload = self._solve_batch_pbit(
            J_aug,
            S,
            best_S,
            best_E,
            force_scale_t,
            trainable_N=N,
            diagnostics=diagnostics,
            int_mac_payload=int_mac_payload,
            initial_energies=initial_energies,
        )
        self.last_diagnostics = diagnostic_payload
        self.last_int_mac_diagnostics = self._finalize_int_mac_diagnostics(int_mac_payload)
        self.last_fixed_spin_values = best_S[:, -1].detach().cpu()
        
        return best_S[:, :N].cpu().numpy()

    @staticmethod
    def _augment_couplings(J_t, H_t):
        N = J_t.shape[0]
        K = H_t.shape[0]
        if J_t.shape != (N, N):
            raise ValueError("J must be a square matrix")
        if H_t.shape[1] != N:
            raise ValueError("H must have shape [K, N] matching J")
        J_base = J_t.clone()
        J_base.fill_diagonal_(0.0)
        J_aug = J_base.new_zeros((K, N + 1, N + 1))
        J_aug[:, :N, :N] = J_base
        half_h = 0.5 * H_t
        J_aug[:, :N, N] = half_h
        J_aug[:, N, :N] = half_h
        return J_aug

    def _prepare_int_mac_payload(self, int_mac_meta, *, device):
        if not int_mac_meta:
            return None
        payload = dict(int_mac_meta)
        for key in ["J_aug_code", "J_code", "H_code", "scale", "zero_point"]:
            value = payload.get(key)
            if isinstance(value, torch.Tensor):
                payload[key] = value.to(device=device, dtype=torch.float32)
        payload["accumulators"] = {
            "mac_int_pre_scale": self._new_int_accumulator(),
            "force_int_pre_scale": self._new_int_accumulator(),
            "initial_force_int_pre_scale": self._new_int_accumulator(),
        }
        return payload

    @staticmethod
    def _new_int_accumulator():
        return {
            "count": 0,
            "sum": 0.0,
            "sq_sum": 0.0,
            "min": None,
            "max": None,
            "abs_max": 0.0,
            "overflow_int16_count": 0,
            "overflow_int24_count": 0,
            "overflow_int32_count": 0,
            "abs_hist_counts": [0 for _ in range(len(_ABS_HIST_BOUNDS) + 1)],
            "signed_hist_counts": [0 for _ in range(len(_SIGNED_HIST_BOUNDS) + 1)],
        }

    @staticmethod
    def _hist_counts(values: torch.Tensor, bounds: list[float]) -> list[int]:
        if values.numel() == 0:
            return [0 for _ in range(len(bounds) + 1)]
        boundaries = torch.tensor(bounds, dtype=values.dtype, device=values.device)
        bucket = torch.bucketize(values.reshape(-1), boundaries, right=False)
        counts = torch.bincount(bucket, minlength=len(bounds) + 1)
        return [int(item) for item in counts.detach().cpu().tolist()]

    @classmethod
    def _record_int_values(cls, accumulator, values: torch.Tensor) -> None:
        detached = values.detach().to(dtype=torch.float32)
        if detached.numel() == 0:
            return
        flat = detached.reshape(-1)
        abs_flat = flat.abs()
        count = int(flat.numel())
        accumulator["count"] += count
        accumulator["sum"] += float(flat.sum().item())
        accumulator["sq_sum"] += float((flat * flat).sum().item())
        min_value = float(flat.min().item())
        max_value = float(flat.max().item())
        accumulator["min"] = min_value if accumulator["min"] is None else min(accumulator["min"], min_value)
        accumulator["max"] = max_value if accumulator["max"] is None else max(accumulator["max"], max_value)
        accumulator["abs_max"] = max(accumulator["abs_max"], float(abs_flat.max().item()))
        accumulator["overflow_int16_count"] += int((abs_flat > (2**15 - 1)).sum().item())
        accumulator["overflow_int24_count"] += int((abs_flat > (2**23 - 1)).sum().item())
        accumulator["overflow_int32_count"] += int((abs_flat > (2**31 - 1)).sum().item())
        abs_counts = cls._hist_counts(abs_flat, _ABS_HIST_BOUNDS)
        signed_counts = cls._hist_counts(flat, _SIGNED_HIST_BOUNDS)
        accumulator["abs_hist_counts"] = [
            current + incoming
            for current, incoming in zip(accumulator["abs_hist_counts"], abs_counts, strict=True)
        ]
        accumulator["signed_hist_counts"] = [
            current + incoming
            for current, incoming in zip(accumulator["signed_hist_counts"], signed_counts, strict=True)
        ]

    @staticmethod
    def _hist_labels(bounds: list[float], *, prefix: str) -> list[str]:
        labels = [f"{prefix}(-inf,{bounds[0]:g})"]
        for left, right in zip(bounds[:-1], bounds[1:], strict=True):
            labels.append(f"{prefix}[{left:g},{right:g})")
        labels.append(f"{prefix}[{bounds[-1]:g},inf)")
        return labels

    @staticmethod
    def _percentile_from_abs_hist(counts: list[int], percentile: float) -> float:
        total = sum(counts)
        if total <= 0:
            return 0.0
        threshold = total * percentile / 100.0
        cumulative = 0
        for index, count in enumerate(counts):
            cumulative += count
            if cumulative >= threshold:
                if index == 0:
                    return 0.0
                if index - 1 < len(_ABS_HIST_BOUNDS):
                    return float(_ABS_HIST_BOUNDS[index - 1])
                return float("inf")
        return float("inf")

    @classmethod
    def _finalize_int_distribution(cls, accumulator) -> dict:
        count = int(accumulator.get("count", 0))
        if count <= 0:
            return {"count": 0}
        mean = accumulator["sum"] / count
        variance = max(accumulator["sq_sum"] / count - mean * mean, 0.0)
        abs_max = float(accumulator["abs_max"])
        required_bits = 1 if abs_max <= 0 else int(math.ceil(math.log2(abs_max + 1.0)) + 1)
        payload = {
            "count": count,
            "mean": float(mean),
            "std": float(variance ** 0.5),
            "min": float(accumulator["min"]),
            "max": float(accumulator["max"]),
            "abs_max": abs_max,
            "required_signed_accumulator_bits": required_bits,
            "overflow_int16_count": int(accumulator["overflow_int16_count"]),
            "overflow_int24_count": int(accumulator["overflow_int24_count"]),
            "overflow_int32_count": int(accumulator["overflow_int32_count"]),
            "overflow_int16_rate": float(accumulator["overflow_int16_count"] / count),
            "overflow_int24_rate": float(accumulator["overflow_int24_count"] / count),
            "overflow_int32_rate": float(accumulator["overflow_int32_count"] / count),
            "abs_hist_bounds": _ABS_HIST_BOUNDS,
            "abs_hist_counts": accumulator["abs_hist_counts"],
            "abs_hist_labels": cls._hist_labels(_ABS_HIST_BOUNDS, prefix="abs"),
            "signed_hist_bounds": _SIGNED_HIST_BOUNDS,
            "signed_hist_counts": accumulator["signed_hist_counts"],
            "signed_hist_labels": cls._hist_labels(_SIGNED_HIST_BOUNDS, prefix="signed"),
        }
        for percentile in _PERCENTILES:
            payload[f"abs_p{str(percentile).replace('.', '_')}"] = cls._percentile_from_abs_hist(
                accumulator["abs_hist_counts"],
                percentile,
            )
        return payload

    @classmethod
    def _finalize_int_mac_diagnostics(cls, payload):
        if not payload:
            return None
        scale = payload.get("scale")
        zero_point = payload.get("zero_point")
        result = {
            "method": payload.get("method"),
            "bits": payload.get("bits"),
            "source": payload.get("source"),
            "encoding": payload.get("encoding"),
            "qmin": payload.get("qmin"),
            "qmax": payload.get("qmax"),
            "force_multiplier": payload.get("force_multiplier", -2.0),
            "beta_effective_multiplier": payload.get("beta_effective_multiplier", 1.0),
            "scale": float(scale.detach().float().mean().item()) if isinstance(scale, torch.Tensor) else scale,
            "scale_min": float(scale.detach().float().min().item()) if isinstance(scale, torch.Tensor) else scale,
            "scale_max": float(scale.detach().float().max().item()) if isinstance(scale, torch.Tensor) else scale,
            "zero_point": (
                float(zero_point.detach().float().mean().item())
                if isinstance(zero_point, torch.Tensor)
                else zero_point
            ),
        }
        for key, accumulator in payload.get("accumulators", {}).items():
            result[key] = cls._finalize_int_distribution(accumulator)
        return result

    @classmethod
    def _int_mac_values(cls, S: torch.Tensor, payload: dict, *, trainable_N: int):
        force_multiplier = float(payload.get("force_multiplier", -2.0))
        if "J_aug_code" in payload:
            J_aug_code = payload["J_aug_code"].to(dtype=torch.float32, device=S.device)
            mac = torch.bmm(S.unsqueeze(1), J_aug_code.transpose(1, 2)).squeeze(1)
            force = force_multiplier * mac[:, :trainable_N]
            return mac[:, :trainable_N], force
        if force_multiplier != -2.0:
            raise ValueError("Non -2 integer force multiplier is only supported for augmented J/H diagnostics")
        J_code = payload["J_code"].to(dtype=torch.float32, device=S.device)
        H_code = payload["H_code"].to(dtype=torch.float32, device=S.device)
        mac = S[:, :trainable_N] @ J_code.transpose(0, 1)
        force = -2.0 * mac - H_code
        return mac, force

    @staticmethod
    def _energy_from_j_h(J_t, H_t, S):
        J_base = J_t.clone()
        J_base.fill_diagonal_(0.0)
        JS = S @ J_base
        return (S * JS).sum(dim=1) + (H_t * S).sum(dim=1)

    def _solve_batch_pbit(
        self,
        J_aug,
        S,
        best_S,
        best_E,
        force_scale,
        *,
        trainable_N,
        diagnostics=False,
        int_mac_payload=None,
        initial_energies=None,
    ):
        K, N_ext = S.shape
        diagnostic_stats = None
        if diagnostics:
            diagnostic_stats = {
                "beta_force_sum": 0.0,
                "beta_force_sq_sum": 0.0,
                "beta_force_abs_max": 0.0,
                "tanh_saturation_count": 0.0,
                "force_count": 0.0,
                "spin_flip_count": 0.0,
                "spin_flip_total": 0.0,
            }
        if int_mac_payload is not None:
            initial_mac, initial_force = self._int_mac_values(S, int_mac_payload, trainable_N=trainable_N)
            self._record_int_values(
                int_mac_payload["accumulators"]["initial_force_int_pre_scale"],
                initial_force,
            )
        for sweep_index, beta in enumerate(self._betas):
            # Force for all K systems simultaneously: [K, N]
            # force_k = -2 * J_aug,k @ s_ext,k; the final fixed spin injects h.
            JS = torch.bmm(S.unsqueeze(1), J_aug.transpose(1, 2)).squeeze(1)
            force = -2.0 * JS
            beta_force = beta * force * force_scale
            if int_mac_payload is not None:
                mac_int, force_int = self._int_mac_values(S, int_mac_payload, trainable_N=trainable_N)
                self._record_int_values(int_mac_payload["accumulators"]["mac_int_pre_scale"], mac_int)
                self._record_int_values(int_mac_payload["accumulators"]["force_int_pre_scale"], force_int)

            if diagnostics:
                detached_beta_force = beta_force[:, :trainable_N].detach()
                diagnostic_stats["beta_force_sum"] += float(detached_beta_force.sum().item())
                diagnostic_stats["beta_force_sq_sum"] += float((detached_beta_force * detached_beta_force).sum().item())
                diagnostic_stats["beta_force_abs_max"] = max(
                    diagnostic_stats["beta_force_abs_max"],
                    float(detached_beta_force.abs().max().item()),
                )
                tanh_values = torch.tanh(detached_beta_force)
                diagnostic_stats["tanh_saturation_count"] += float((tanh_values.abs() > 0.99).sum().item())
                diagnostic_stats["force_count"] += float(detached_beta_force.numel())

            # P-bit stochastic activation for all K*N spins at once
            R = torch.rand(K, N_ext, device=self.device) * 2.0 - 1.0
            S_prop = torch.sign(R + torch.tanh(beta_force))
            S_prop[S_prop == 0] = 1.0

            # Partial-synchronous masked update.
            S_before = S if not diagnostics else S.clone()
            mask = self._update_mask(K, N_ext, sweep_index, fixed_last=True)
            S = mask * S_prop + (1.0 - mask) * S
            S[:, -1] = 1.0
            if diagnostics:
                changed = (S != S_before).float() * mask
                diagnostic_stats["spin_flip_count"] += float(changed.sum().item())
                diagnostic_stats["spin_flip_total"] += float(mask.sum().item())
            best_S, best_E = self._update_best(J_aug, S, best_S, best_E)
        diagnostics_payload = None
        if diagnostics:
            final_energies = self._energy(J_aug, S).detach()
            force_count = max(diagnostic_stats["force_count"], 1.0)
            beta_force_mean = diagnostic_stats["beta_force_sum"] / force_count
            beta_force_var = diagnostic_stats["beta_force_sq_sum"] / force_count - beta_force_mean * beta_force_mean
            beta_force_std = max(beta_force_var, 0.0) ** 0.5
            initial = initial_energies if initial_energies is not None else final_energies
            diagnostics_payload = {
                "initial_energy_mean": float(initial.mean().item()),
                "final_energy_mean": float(final_energies.mean().item()),
                "best_energy_mean": float(best_E.detach().mean().item()),
                "energy_drop_mean": float((initial - best_E.detach()).mean().item()),
                "best_energy_gap_mean": float((final_energies - best_E.detach()).mean().item()),
                "beta_force_mean": float(beta_force_mean),
                "beta_force_std": float(beta_force_std),
                "beta_force_abs_max": float(diagnostic_stats["beta_force_abs_max"]),
                "tanh_saturation_rate": float(diagnostic_stats["tanh_saturation_count"] / force_count),
                "spin_flip_rate": float(
                    diagnostic_stats["spin_flip_count"] / max(diagnostic_stats["spin_flip_total"], 1.0)
                ),
            }
        return S, best_S, best_E, diagnostics_payload

    def _update_best(self, J_aug, S, best_S, best_E):
        energies = self._energy(J_aug, S)
        improved = energies < best_E
        best_E[improved] = energies[improved]
        best_S[improved] = S[improved]
        return best_S, best_E

    @staticmethod
    def _energy(J_aug, S):
        JS = torch.bmm(S.unsqueeze(1), J_aug).squeeze(1)
        return (S * JS).sum(dim=1)
