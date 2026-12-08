"""Fast diagnostic ablation runner for Phase B Ising training improvements.

Compares matched controls (frozen-binary lower bound, Phase 3 legacy recipe,
Classic STE) against Phase B algorithmic upgrades (curvature-aligned residual +
4-bit BOP momentum, ema_force_rms/sqrt_fan_in annealing calibration, m-pin
whole-J_aug INT8 quantization, and BNext Info-RCP architecture).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from training import TrainConfig, run_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "ising_phase_b_ablation"


@dataclass(frozen=True)
class AblationCase:
    name: str
    mode: str
    model_variant: str
    quant_method: str
    sweeps: int
    beta_init: float
    beta_final: float
    update_prob: float
    force_scale_mode: str
    accumulator_bits: int
    accumulator_mu: float
    residual_scale_mode: str = "none"
    residual_alpha: float = 1.0
    accumulator_scale_mode: str = "residual_rms"
    fixed_spin_pins: int = 1
    h_clip_ratio: float | None = None
    freeze_binary_control: bool = False


def default_cases() -> list[AblationCase]:
    return [
        # 1. Exact lower-bound control: frozen random binary weights on ShallowWideBNN
        AblationCase(
            name="ctrl0_frozen_sw",
            mode="ising",
            model_variant="cifar_shallow_wide",
            quant_method="none",
            sweeps=4,
            beta_init=1.0,
            beta_final=10.0,
            update_prob=0.75,
            force_scale_mode="theoretical_bound",
            accumulator_bits=0,
            accumulator_mu=0.0,
            freeze_binary_control=True,
        ),
        # 2. Legacy Phase 3 algorithm on Phase A fast path
        AblationCase(
            name="ctrl1_phase3_int8_sw",
            mode="ising",
            model_variant="cifar_shallow_wide",
            quant_method="int_sym_augmented",
            sweeps=4,
            beta_init=1.0,
            beta_final=10.0,
            update_prob=0.75,
            force_scale_mode="theoretical_bound",
            accumulator_bits=4,
            accumulator_mu=0.25,
        ),
        # 3. Phase B unquantized reference (curvature-aligned + 4-bit BOP + ema_force_rms)
        AblationCase(
            name="exp1_curv_unquant_sw",
            mode="ising",
            model_variant="cifar_shallow_wide",
            quant_method="none",
            sweeps=8,
            beta_init=1.5,
            beta_final=6.0,
            update_prob=0.15,
            force_scale_mode="ema_force_rms",
            accumulator_bits=4,
            accumulator_mu=2.0,
            residual_scale_mode="curvature_aligned",
            residual_alpha=0.8,
            accumulator_scale_mode="curvature_aligned",
            fixed_spin_pins=1,
            h_clip_ratio=3.0,
        ),
        # 4. Phase B whole-J_aug INT8 with m=1 pin (isolates m=1 dynamic range bottleneck)
        AblationCase(
            name="exp2a_curv_int8_p1_sw",
            mode="ising",
            model_variant="cifar_shallow_wide",
            quant_method="int_sym_augmented",
            sweeps=8,
            beta_init=1.5,
            beta_final=6.0,
            update_prob=0.15,
            force_scale_mode="ema_force_rms",
            accumulator_bits=4,
            accumulator_mu=2.0,
            residual_scale_mode="curvature_aligned",
            residual_alpha=0.8,
            accumulator_scale_mode="curvature_aligned",
            fixed_spin_pins=1,
            h_clip_ratio=3.0,
        ),
        # 5. Phase B whole-J_aug INT8 with m=16 fixed-spin pins
        AblationCase(
            name="exp2b_curv_int8_p16_sw",
            mode="ising",
            model_variant="cifar_shallow_wide",
            quant_method="int_sym_augmented",
            sweeps=8,
            beta_init=1.5,
            beta_final=6.0,
            update_prob=0.15,
            force_scale_mode="ema_force_rms",
            accumulator_bits=4,
            accumulator_mu=2.0,
            residual_scale_mode="curvature_aligned",
            residual_alpha=0.8,
            accumulator_scale_mode="curvature_aligned",
            fixed_spin_pins=16,
            h_clip_ratio=3.0,
        ),
        # 5b. Phase B stronger curvature drive + tighter parallel radius (p=0.10, sweeps=10)
        AblationCase(
            name="exp2c_curv_strong_int8_p16_sw",
            mode="ising",
            model_variant="cifar_shallow_wide",
            quant_method="int_sym_augmented",
            sweeps=10,
            beta_init=1.5,
            beta_final=6.0,
            update_prob=0.10,
            force_scale_mode="ema_force_rms",
            accumulator_bits=4,
            accumulator_mu=2.6,
            residual_scale_mode="curvature_aligned",
            residual_alpha=1.4,
            accumulator_scale_mode="curvature_aligned",
            fixed_spin_pins=16,
            h_clip_ratio=3.0,
        ),
        # 6. Matched frozen-binary control on true BNext (CIFARShallowWideBNext)
        AblationCase(
            name="exp3a_frozen_bnext",
            mode="ising",
            model_variant="cifar_shallow_wide_bnext",
            quant_method="none",
            sweeps=4,
            beta_init=1.0,
            beta_final=10.0,
            update_prob=0.75,
            force_scale_mode="theoretical_bound",
            accumulator_bits=0,
            accumulator_mu=0.0,
            freeze_binary_control=True,
        ),
        # 7. True BNext + Phase B whole-J_aug INT8 (m=16 pins)
        AblationCase(
            name="exp3b_curv_int8_p16_bnext",
            mode="ising",
            model_variant="cifar_shallow_wide_bnext",
            quant_method="int_sym_augmented",
            sweeps=8,
            beta_init=1.5,
            beta_final=6.0,
            update_prob=0.15,
            force_scale_mode="ema_force_rms",
            accumulator_bits=4,
            accumulator_mu=2.0,
            residual_scale_mode="curvature_aligned",
            residual_alpha=0.8,
            accumulator_scale_mode="curvature_aligned",
            fixed_spin_pins=16,
            h_clip_ratio=3.0,
        ),
        # 7b. True BNext + Phase B strong curvature drive + tighter parallel radius (p=0.10, sweeps=10)
        AblationCase(
            name="exp3d_curv_strong_int8_p16_bnext",
            mode="ising",
            model_variant="cifar_shallow_wide_bnext",
            quant_method="int_sym_augmented",
            sweeps=10,
            beta_init=1.5,
            beta_final=6.0,
            update_prob=0.10,
            force_scale_mode="ema_force_rms",
            accumulator_bits=4,
            accumulator_mu=2.6,
            residual_scale_mode="curvature_aligned",
            residual_alpha=1.4,
            accumulator_scale_mode="curvature_aligned",
            fixed_spin_pins=16,
            h_clip_ratio=3.0,
        ),
        # 8. Classic STE upper bound on true BNext
        AblationCase(
            name="exp3c_classic_bnext",
            mode="classic",
            model_variant="cifar_shallow_wide_bnext",
            quant_method="none",
            sweeps=4,
            beta_init=1.0,
            beta_final=10.0,
            update_prob=0.75,
            force_scale_mode="theoretical_bound",
            accumulator_bits=0,
            accumulator_mu=0.0,
        ),
    ]


def build_config(
    case: AblationCase,
    *,
    epochs: int,
    seed: int,
    output_dir: Path,
    num_workers: int = 2,
    loss_diag_interval: int = 50,
) -> TrainConfig:
    run_dir = output_dir / "runs" / f"{case.name}_e{epochs}_s{seed}"
    is_active_ising = case.mode == "ising" and not case.freeze_binary_control
    return TrainConfig(
        experiment_name=f"{case.name}_e{epochs}_s{seed}",
        mode=case.mode,
        dataset="cifar10",
        model_variant=case.model_variant,
        epochs=epochs,
        batch_size=256,
        lr=0.01,
        num_workers=num_workers,
        drop_last_train=True,
        seed=seed,
        history_path=str(run_dir / "history.json"),
        checkpoint_path=str(run_dir / "model.pt"),
        status_path=str(run_dir / "status.json"),
        weight_decay=1e-4,
        ising_sweeps=case.sweeps,
        ising_beta_init=case.beta_init,
        ising_beta_final=case.beta_final,
        ising_beta_sweep_schedule="cosine",
        ising_beta_init_schedule="constant",
        ising_update_prob=case.update_prob,
        ising_update_mode="probabilistic",
        ising_eta=0.1,
        ising_eta_schedule="lr_ratio",
        ising_gamma=0.1,
        ising_target_ema_decay=0.99,
        ising_target_rms_floor=1e-8,
        ising_target_step_rms_max=0.25,
        ising_stage_wise=True,
        ising_force_scale_mode=case.force_scale_mode,
        ising_diagnostics=is_active_ising,
        ising_diagnostics_interval=10,
        ising_coupling_quant_method=case.quant_method,
        ising_coupling_quant_bits=8,
        ising_accumulator_bits=case.accumulator_bits,
        ising_accumulator_mu=case.accumulator_mu,
        ising_accumulator_deadzone=0.25,
        ising_residual_scale_mode=case.residual_scale_mode,
        ising_residual_alpha=case.residual_alpha,
        ising_accumulator_scale_mode=case.accumulator_scale_mode,
        ising_fixed_spin_pins=case.fixed_spin_pins,
        ising_h_clip_ratio=case.h_clip_ratio,
        ising_freeze_binary_control=case.freeze_binary_control,
        ising_loss_diagnostics=is_active_ising,
        ising_loss_diagnostics_interval=loss_diag_interval,
    )


def summarize_history(case: AblationCase, history: list[dict], *, seed: int) -> dict:
    accs = [float(row["test_acc"]) for row in history]
    second_half = accs[len(accs) // 2 :]
    late_drop = (
        max(max(0.0, a - b) for a, b in zip(second_half[:-1], second_half[1:]))
        if len(second_half) >= 2
        else 0.0
    )
    acc_hams: list[float] = []
    stage_hams: dict[str, list[float]] = {}
    max_zero_rate = 0.0
    cur_deltas: list[float] = []
    nxt_deltas: list[float] = []

    for row in history:
        for ln, d in (row.get("ising_diagnostics") or {}).items():
            ah = float(d.get("accepted_hamming_distance") or 0.0)
            acc_hams.append(ah)
            stage_hams.setdefault(ln.split(".", 1)[0], []).append(ah)
        for q in (row.get("ising_quantization_stats") or {}).values():
            if "zero_rate" in q and q["zero_rate"] is not None:
                max_zero_rate = max(max_zero_rate, float(q["zero_rate"]))
        ul = row.get("ising_update_loss") or {}
        if ul.get("current_batch_loss_delta") is not None:
            cur_deltas.append(float(ul["current_batch_loss_delta"]))
        if ul.get("next_batch_loss_delta") is not None:
            nxt_deltas.append(float(ul["next_batch_loss_delta"]))

    stage_summary = {
        st: round(statistics.fmean(vals), 5) for st, vals in sorted(stage_hams.items())
    }
    return {
        "name": case.name,
        "seed": seed,
        "mode": case.mode,
        "model_variant": case.model_variant,
        "quant_method": case.quant_method,
        "fixed_spin_pins": case.fixed_spin_pins,
        "final_test_acc": round(accs[-1], 3),
        "best_test_acc": round(max(accs), 3),
        "accuracy_auc": round(sum(accs), 2),
        "late_drop_pp": round(late_drop, 3),
        "mean_acc_ham": round(statistics.fmean(acc_hams), 5) if acc_hams else 0.0,
        "stage_acc_ham": json.dumps(stage_summary),
        "max_zero_rate": round(max_zero_rate, 4),
        "mean_cur_loss_delta": round(statistics.fmean(cur_deltas), 5) if cur_deltas else None,
        "mean_nxt_loss_delta": round(statistics.fmean(nxt_deltas), 5) if nxt_deltas else None,
        "mean_epoch_sec": round(
            statistics.fmean(float(r["epoch_duration_sec"]) for r in history), 2
        ),
        "mean_ising_sec": round(
            statistics.fmean(float(r["ising_step_total_sec"]) for r in history), 2
        ),
        "peak_alloc_mb": round(max(float(r["peak_memory_allocated_mb"]) for r in history), 1),
        "peak_res_mb": round(max(float(r["peak_memory_reserved_mb"]) for r in history), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase B Ising diagnostic ablation.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cases = default_cases()
    if args.cases:
        allowed = set(args.cases)
        cases = [c for c in cases if c.name in allowed]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for case in cases:
        cfg = build_config(
            case,
            epochs=args.epochs,
            seed=args.seed,
            output_dir=args.output_dir,
            num_workers=args.num_workers,
        )
        history_path = Path(cfg.history_path)
        history = None
        if not args.force and history_path.exists():
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if len(loaded) >= args.epochs:
                history = loaded
        if history is None:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"\n=== Running {case.name} ({args.epochs} epochs, seed={args.seed}) ===", flush=True)
            result = run_training(cfg)
            history = result["history"]
            del result
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"\n=== Reusing cached {case.name} ===", flush=True)
        row = summarize_history(case, history, seed=args.seed)
        rows.append(row)
        print(
            f"RESULT {row['name']:26s} | final={row['final_test_acc']:5.2f}% best={row['best_test_acc']:5.2f}% "
            f"auc={row['accuracy_auc']:6.1f} drop={row['late_drop_pp']:4.2f}pp | "
            f"acc_ham={row['mean_acc_ham']:.5f} qz_max={row['max_zero_rate']:.3f} "
            f"dL_cur={row['mean_cur_loss_delta']} dL_nxt={row['mean_nxt_loss_delta']} | "
            f"ep={row['mean_epoch_sec']:.1f}s ising={row['mean_ising_sec']:.1f}s alloc={row['peak_alloc_mb']:.0f}MB",
            flush=True,
        )

        with (args.output_dir / "ablation_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.output_dir / "ablation_results.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
