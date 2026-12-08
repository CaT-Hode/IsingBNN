import math
import numpy as np
import torch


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

    Supports both dense complete-J_aug batched solving (`solve_batch`) and
    zero-replication shared-J0 exact factored GEMM solving (`solve_batch_factored`).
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
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    def _update_mask(self, K, N, sweep_index, *, fixed_tail=0):
        if self.update_mode == "probabilistic":
            mask = (torch.rand(K, N, device=self.device) < self.update_prob).float()
            if fixed_tail > 0:
                mask[:, -fixed_tail:] = 0.0
            return mask

        cols = torch.arange(N, device=self.device).view(1, N)
        if self.update_mode == "even_odd":
            mask = ((cols + sweep_index) % 2 == 0).expand(K, N).float()
            if fixed_tail > 0:
                mask[:, -fixed_tail:] = 0.0
            return mask

        rows = torch.arange(K, device=self.device).view(K, 1)
        mask = ((rows + cols + sweep_index) % 2 == 0).float()
        if fixed_tail > 0:
            mask[:, -fixed_tail:] = 0.0
        return mask

    def _to_tensor(self, x):
        """Convert input to a float32 tensor on self.device, zero-copy if already there."""
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).float().to(self.device)
        if isinstance(x, torch.Tensor):
            if x.device == self.device and x.dtype == torch.float32:
                return x
            return x.to(dtype=torch.float32, device=self.device)
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    @staticmethod
    def _init_diagnostic_accumulators(device):
        zero = torch.tensor(0.0, dtype=torch.float64, device=device)
        return {
            "beta_force_sum": zero.clone(),
            "beta_force_sq_sum": zero.clone(),
            "beta_force_abs_max": torch.tensor(0.0, dtype=torch.float32, device=device),
            "tanh_saturation_count": zero.clone(),
            "force_count": 0.0,
            "spin_flip_count": zero.clone(),
            "spin_flip_total": zero.clone(),
        }

    @staticmethod
    def _finalize_pbit_diagnostics(
        diagnostic_stats,
        *,
        initial_energies: torch.Tensor,
        final_energies: torch.Tensor,
        best_energies: torch.Tensor,
    ) -> dict:
        force_count = max(diagnostic_stats["force_count"], 1.0)
        beta_force_mean = float(diagnostic_stats["beta_force_sum"].item()) / force_count
        beta_force_var = (
            float(diagnostic_stats["beta_force_sq_sum"].item()) / force_count
            - beta_force_mean * beta_force_mean
        )
        beta_force_std = max(beta_force_var, 0.0) ** 0.5
        spin_flip_total = max(float(diagnostic_stats["spin_flip_total"].item()), 1.0)
        return {
            "initial_energy_mean": float(initial_energies.mean().item()),
            "final_energy_mean": float(final_energies.mean().item()),
            "best_energy_mean": float(best_energies.detach().mean().item()),
            "energy_drop_mean": float((initial_energies - best_energies.detach()).mean().item()),
            "best_energy_gap_mean": float((final_energies - best_energies.detach()).mean().item()),
            "beta_force_mean": float(beta_force_mean),
            "beta_force_std": float(beta_force_std),
            "beta_force_abs_max": float(diagnostic_stats["beta_force_abs_max"].item()),
            "tanh_saturation_rate": float(diagnostic_stats["tanh_saturation_count"].item()) / force_count,
            "spin_flip_rate": float(diagnostic_stats["spin_flip_count"].item()) / spin_flip_total,
        }

    def solve_batch_factored(
        self,
        J0,
        half_h,
        init_states=None,
        force_scale=1.0,
        diagnostics=False,
        fixed_spin_pins=1,
    ):
        """Solve a batch of shared-J0 fixed-spin augmented Ising systems via cuBLAS GEMM.

        Mathematically equivalent to solve_batch on complete J_aug with shared J0
        and m=fixed_spin_pins fixed +1 spins carrying half_h = H / (2*m), while
        avoiding K-way J0 replication and caching JS across sweeps (1 + S GEMMs).
        """
        self.last_diagnostics = None
        self.last_int_mac_diagnostics = None
        self.last_fixed_spin_values = None

        J0 = self._to_tensor(J0)
        half_h = self._to_tensor(half_h)
        force_scale_t = self._to_tensor(force_scale)
        if J0.ndim != 2 or J0.shape[0] != J0.shape[1]:
            raise ValueError("J0 must have shape [N, N]")
        if half_h.ndim != 2 or half_h.shape[1] != J0.shape[0]:
            raise ValueError("half_h must have shape [K, N] matching J0")
        if type(fixed_spin_pins) is not int or fixed_spin_pins <= 0:
            raise ValueError("fixed_spin_pins must be a positive integer")

        K, N = half_h.shape
        J0_t = J0.t()
        h_half_total = half_h if fixed_spin_pins == 1 else half_h * float(fixed_spin_pins)

        if init_states is not None:
            S = self._to_tensor(init_states)
        else:
            S = torch.where(torch.randn(K, N, device=self.device) >= 0.0, 1.0, -1.0)

        JS = S @ J0_t
        energies = (S * JS).sum(dim=1) + 2.0 * (S * h_half_total).sum(dim=1)
        initial_energies = energies.detach().clone() if diagnostics else None
        best_S = S.clone()
        best_E = energies.clone()
        diagnostic_stats = self._init_diagnostic_accumulators(self.device) if diagnostics else None

        for sweep_index, beta in enumerate(self._betas):
            force = -2.0 * (JS + h_half_total)
            beta_force = beta * force * force_scale_t
            tanh_bf = torch.tanh(beta_force)

            if diagnostics:
                detached_bf = beta_force.detach()
                diagnostic_stats["beta_force_sum"] += detached_bf.double().sum()
                diagnostic_stats["beta_force_sq_sum"] += (detached_bf.double() * detached_bf.double()).sum()
                diagnostic_stats["beta_force_abs_max"] = torch.maximum(
                    diagnostic_stats["beta_force_abs_max"],
                    detached_bf.abs().max(),
                )
                diagnostic_stats["tanh_saturation_count"] += (tanh_bf.detach().abs() > 0.99).double().sum()
                diagnostic_stats["force_count"] += float(detached_bf.numel())

            R = torch.rand(K, N, device=self.device) * 2.0 - 1.0
            S_prop = torch.where(R + tanh_bf >= 0.0, 1.0, -1.0)
            mask = self._update_mask(K, N, sweep_index, fixed_tail=0)
            S_before = S if not diagnostics else S.clone()
            S = mask * S_prop + (1.0 - mask) * S

            if diagnostics:
                changed = (S != S_before).double() * mask.double()
                diagnostic_stats["spin_flip_count"] += changed.sum()
                diagnostic_stats["spin_flip_total"] += mask.double().sum()

            JS = S @ J0_t
            energies = (S * JS).sum(dim=1) + 2.0 * (S * h_half_total).sum(dim=1)
            improved = energies < best_E
            best_E = torch.where(improved, energies, best_E)
            best_S = torch.where(improved.unsqueeze(1), S, best_S)

        if diagnostics:
            self.last_diagnostics = self._finalize_pbit_diagnostics(
                diagnostic_stats,
                initial_energies=initial_energies,
                final_energies=energies.detach(),
                best_energies=best_E,
            )

        # Fixed spins are analytically clamped to +1; avoid any GPU->CPU sync.
        self.last_fixed_spin_values = (
            torch.ones(K, dtype=S.dtype)
            if fixed_spin_pins == 1
            else torch.ones(K, fixed_spin_pins, dtype=S.dtype)
        )
        return best_S

    def solve_batch(
        self,
        J_aug,
        init_states=None,
        force_scale=1.0,
        diagnostics=False,
        int_mac_diagnostics=False,
        int_mac_meta=None,
        fixed_spin_pins=1,
    ):
        """Solve a batch of complete fixed-spin augmented Ising systems."""
        self.last_diagnostics = None
        self.last_int_mac_diagnostics = None
        self.last_fixed_spin_values = None
        J_aug = self._to_tensor(J_aug)
        force_scale_t = self._to_tensor(force_scale)
        if J_aug.ndim != 3 or J_aug.shape[-1] != J_aug.shape[-2]:
            raise ValueError("J_aug must have shape [K, N+m, N+m]")
        if type(fixed_spin_pins) is not int or fixed_spin_pins <= 0 or fixed_spin_pins >= J_aug.shape[-1]:
            raise ValueError("fixed_spin_pins must be in [1, J_aug.shape[-1] - 1]")

        K = J_aug.shape[0]
        N = J_aug.shape[-1] - fixed_spin_pins
        int_mac_payload = (
            self._prepare_int_mac_payload(int_mac_meta, device=J_aug.device)
            if int_mac_diagnostics
            else None
        )

        # Initialize K spin systems in parallel
        if init_states is not None:
            S = self._to_tensor(init_states)  # [K, N]
        else:
            S = torch.where(torch.randn(K, N, device=self.device) >= 0.0, 1.0, -1.0)
        fixed_spin = torch.ones(K, fixed_spin_pins, dtype=S.dtype, device=self.device)
        S = torch.cat([S, fixed_spin], dim=1)

        # Compute initial JS once and reuse across sweeps (1 + S matmuls total)
        J_aug_t = J_aug.transpose(1, 2)
        JS = torch.bmm(S.unsqueeze(1), J_aug_t).squeeze(1)
        energies = (S * JS).sum(dim=1)
        initial_energies = energies.detach().clone() if diagnostics else None
        best_S = S.clone()
        best_E = energies.clone()

        S, best_S, best_E, diagnostic_payload = self._solve_batch_pbit(
            J_aug_t,
            S,
            JS,
            energies,
            best_S,
            best_E,
            force_scale_t,
            trainable_N=N,
            fixed_spin_pins=fixed_spin_pins,
            diagnostics=diagnostics,
            int_mac_payload=int_mac_payload,
            initial_energies=initial_energies,
        )
        self.last_diagnostics = diagnostic_payload
        self.last_int_mac_diagnostics = self._finalize_int_mac_diagnostics(int_mac_payload)
        self.last_fixed_spin_values = (
            best_S[:, -1].detach()
            if fixed_spin_pins == 1
            else best_S[:, -fixed_spin_pins:].detach()
        )
        return best_S[:, :N]

    def _prepare_int_mac_payload(self, int_mac_meta, *, device):
        if not int_mac_meta:
            return None
        payload = dict(int_mac_meta)
        for key in ["J_aug_code", "scale", "zero_point"]:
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
        if "J_aug_code" not in payload:
            raise ValueError("Integer MAC diagnostics require complete augmented J_aug_code")
        J_aug_code = payload["J_aug_code"].to(dtype=torch.float32, device=S.device)
        mac = torch.bmm(S.unsqueeze(1), J_aug_code.transpose(1, 2)).squeeze(1)
        force = force_multiplier * mac[:, :trainable_N]
        return mac[:, :trainable_N], force

    def _solve_batch_pbit(
        self,
        J_aug_t,
        S,
        JS,
        energies,
        best_S,
        best_E,
        force_scale,
        *,
        trainable_N,
        fixed_spin_pins=1,
        diagnostics=False,
        int_mac_payload=None,
        initial_energies=None,
    ):
        K, N_ext = S.shape
        diagnostic_stats = self._init_diagnostic_accumulators(self.device) if diagnostics else None
        if int_mac_payload is not None:
            initial_mac, initial_force = self._int_mac_values(S, int_mac_payload, trainable_N=trainable_N)
            self._record_int_values(
                int_mac_payload["accumulators"]["initial_force_int_pre_scale"],
                initial_force,
            )
        for sweep_index, beta in enumerate(self._betas):
            # Force reuses cached JS from initial state or previous sweep.
            force = -2.0 * JS
            beta_force = beta * force * force_scale
            if int_mac_payload is not None:
                mac_int, force_int = self._int_mac_values(S, int_mac_payload, trainable_N=trainable_N)
                self._record_int_values(int_mac_payload["accumulators"]["mac_int_pre_scale"], mac_int)
                self._record_int_values(int_mac_payload["accumulators"]["force_int_pre_scale"], force_int)

            tanh_bf = torch.tanh(beta_force)
            if diagnostics:
                detached_bf = beta_force[:, :trainable_N].detach()
                diagnostic_stats["beta_force_sum"] += detached_bf.double().sum()
                diagnostic_stats["beta_force_sq_sum"] += (detached_bf.double() * detached_bf.double()).sum()
                diagnostic_stats["beta_force_abs_max"] = torch.maximum(
                    diagnostic_stats["beta_force_abs_max"],
                    detached_bf.abs().max(),
                )
                diagnostic_stats["tanh_saturation_count"] += (
                    tanh_bf[:, :trainable_N].detach().abs() > 0.99
                ).double().sum()
                diagnostic_stats["force_count"] += float(detached_bf.numel())

            R = torch.rand(K, N_ext, device=self.device) * 2.0 - 1.0
            S_prop = torch.where(R + tanh_bf >= 0.0, 1.0, -1.0)

            S_before = S if not diagnostics else S.clone()
            mask = self._update_mask(K, N_ext, sweep_index, fixed_tail=fixed_spin_pins)
            S = mask * S_prop + (1.0 - mask) * S
            S[:, -fixed_spin_pins:] = 1.0
            if diagnostics:
                changed = (S != S_before).double() * mask.double()
                diagnostic_stats["spin_flip_count"] += changed.sum()
                diagnostic_stats["spin_flip_total"] += mask.double().sum()

            JS = torch.bmm(S.unsqueeze(1), J_aug_t).squeeze(1)
            energies = (S * JS).sum(dim=1)
            improved = energies < best_E
            best_E = torch.where(improved, energies, best_E)
            best_S = torch.where(improved.unsqueeze(1), S, best_S)

        diagnostics_payload = None
        if diagnostics:
            initial = initial_energies if initial_energies is not None else energies.detach()
            diagnostics_payload = self._finalize_pbit_diagnostics(
                diagnostic_stats,
                initial_energies=initial,
                final_energies=energies.detach(),
                best_energies=best_E,
            )
        return S, best_S, best_E, diagnostics_payload

    @staticmethod
    def _energy(J_aug, S):
        JS = torch.bmm(S.unsqueeze(1), J_aug).squeeze(1)
        return (S * JS).sum(dim=1)
