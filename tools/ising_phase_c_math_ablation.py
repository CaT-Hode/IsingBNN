"""Mathematical & hyperparameter ablation runner for whole-J_aug INT8 Ising BNext training.

Isolates four mathematically grounded improvements under strict single-scale whole-J_aug INT8:
1. QCF + Balanced Split-Pin INT8 (eliminates O(sqrt(N)*s) J0 cancellation noise and m*s pin rounding)
2. Decoupled Accumulator Eta Floor + Late-Epoch Beta Annealing (eliminates late cosine hard-freeze)
3. Per-Coordinate Diagonal Curvature Alignment (aligns padding/corner/center taps to exact 2*J_ii)
4. All-Stage Updates (stage_wise=False) and m=32 Pin Dynamic Range Expansion
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch

from training import TrainConfig, run_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "ising_phase_c_math_ablation"


@dataclass(frozen=True)
class MathAblationCase:
    name: str
    mode: str = "ising"
    model_variant: str = "cifar_shallow_wide_bnext"
    quant_method: str = "int_sym_augmented"
    stage_wise: bool = True
    sweeps: int = 10
    beta_init: float = 1.5
    beta_init_schedule: str = "constant"
    beta_init_end: float | None = None
    beta_final: float = 6.0
    update_prob: float = 0.10
    force_scale_mode: str = "ema_force_rms"
    residual_scale_mode: str = "curvature_aligned"
    residual_alpha: float = 1.4
    accumulator_bits: int = 4
    accumulator_mu: float = 2.6
    accumulator_deadzone: float = 0.25
    accumulator_scale_mode: str = "curvature_aligned"
    accumulator_eta_floor: float = 0.0
    fixed_spin_pins: int = 16
    h_clip_ratio: float | None = 3.0
    quant_field_correction: bool = False
    gamma: float = 0.1
    lr: float = 0.01
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0


def default_cases() -> list[MathAblationCase]:
    return [
        # Control: current Phase B v2 flagship recipe
        MathAblationCase(
            name="c0_base_v2_p16",
        ),
        # Math 1: QCF + Balanced Split-Pin INT8, no harmful H clipping (same m=16 pins)
        MathAblationCase(
            name="c1_qcf_noclip_p16",
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Math 1+2+3: QCF + Split-Pin + Per-coord Diag Curvature + Acc Eta Floor (0.82) + Late Beta Annealing
        MathAblationCase(
            name="c2_qcf_diag_floor_p16",
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.5,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            accumulator_eta_floor=0.82,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Math 1+2+3+4: All-stage updates every batch (3x binary throughput, smoother alpha=1.0, mu=2.4)
        MathAblationCase(
            name="c3_allstage_qcf_diag_floor_p16",
            stage_wise=False,
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.5,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            residual_alpha=1.0,
            accumulator_mu=2.4,
            accumulator_eta_floor=0.84,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Math 1+2+3 with m=32 pins (higher J0 INT8 dynamic range)
        MathAblationCase(
            name="c4_qcf_diag_floor_p32",
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.5,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            accumulator_eta_floor=0.82,
            fixed_spin_pins=32,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Math 1+2+3+4 with m=32 pins (full combined candidate)
        MathAblationCase(
            name="c5_allstage_qcf_diag_floor_p32",
            stage_wise=False,
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.5,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            residual_alpha=1.0,
            accumulator_mu=2.4,
            accumulator_eta_floor=0.84,
            fixed_spin_pins=32,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Settled all-stage: stage_wise=False + QCF + diag + stronger mu=3.2 + natural settling (acc_floor=0.0)
        MathAblationCase(
            name="c6_allstage_qcf_diag_settle_p16",
            stage_wise=False,
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.0,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            residual_alpha=1.2,
            accumulator_mu=3.2,
            accumulator_eta_floor=0.0,
            fixed_spin_pins=16,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Fast stage-wise + QCF + diag + stronger mu=3.2 + natural settling (acc_floor=0.0, m=16)
        MathAblationCase(
            name="c7_stagewise_qcf_diag_settle_p16",
            stage_wise=True,
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.0,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            residual_alpha=1.4,
            accumulator_mu=3.2,
            accumulator_eta_floor=0.0,
            fixed_spin_pins=16,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Settled all-stage with m=32 pins (highest INT8 fidelity + natural late settling)
        MathAblationCase(
            name="c8_allstage_qcf_diag_settle_p32",
            stage_wise=False,
            beta_init=1.5,
            beta_init_schedule="cosine_epoch",
            beta_init_end=3.0,
            beta_final=8.0,
            residual_scale_mode="curvature_aligned_diag",
            residual_alpha=1.2,
            accumulator_mu=3.2,
            accumulator_eta_floor=0.0,
            fixed_spin_pins=32,
            h_clip_ratio=None,
            quant_field_correction=True,
        ),
        # Classic STE matched upper-bound reference
        MathAblationCase(
            name="ref_classic_bnext",
            mode="classic",
            quant_method="none",
            accumulator_bits=0,
            accumulator_mu=0.0,
            residual_scale_mode="none",
            accumulator_scale_mode="residual_rms",
            fixed_spin_pins=1,
            h_clip_ratio=None,
            quant_field_correction=False,
        ),
    ]


def build_config(
    case: MathAblationCase,
    *,
    epochs: int,
    seed: int,
    output_dir: Path,
    num_workers: int = 2,
    diag_interval: int = 25,
    loss_diag_interval: int = 100,
) -> TrainConfig:
    run_dir = output_dir / "runs" / f"{case.name}_e{epochs}_s{seed}"
    is_ising = case.mode == "ising"
    return TrainConfig(
        experiment_name=f"{case.name}_e{epochs}_s{seed}",
        mode=case.mode,
        dataset="cifar10",
        model_variant=case.model_variant,
        epochs=epochs,
        batch_size=256,
        lr=case.lr,
        num_workers=num_workers,
        drop_last_train=True,
        seed=seed,
        history_path=str(run_dir / "history.json"),
        checkpoint_path=str(run_dir / "model.pt"),
        status_path=str(run_dir / "status.json"),
        weight_decay=case.weight_decay,
        label_smoothing=case.label_smoothing,
        ising_sweeps=case.sweeps,
        ising_beta_init=case.beta_init,
        ising_beta_init_schedule=case.beta_init_schedule,
        ising_beta_init_end=case.beta_init_end,
        ising_beta_final=case.beta_final,
        ising_beta_sweep_schedule="cosine",
        ising_update_prob=case.update_prob,
        ising_update_mode="probabilistic",
        ising_eta=0.1,
        ising_eta_schedule="lr_ratio",
        ising_gamma=case.gamma,
        ising_target_ema_decay=0.99,
        ising_target_rms_floor=1e-8,
        ising_target_step_rms_max=0.25,
        ising_stage_wise=case.stage_wise,
        ising_force_scale_mode=case.force_scale_mode,
        ising_diagnostics=is_ising,
        ising_diagnostics_interval=diag_interval,
        ising_coupling_quant_method=case.quant_method,
        ising_coupling_quant_bits=8,
        ising_accumulator_bits=case.accumulator_bits,
        ising_accumulator_mu=case.accumulator_mu,
        ising_accumulator_deadzone=case.accumulator_deadzone,
        ising_residual_scale_mode=case.residual_scale_mode,
        ising_residual_alpha=case.residual_alpha,
        ising_accumulator_scale_mode=case.accumulator_scale_mode,
        ising_accumulator_eta_floor=case.accumulator_eta_floor,
        ising_fixed_spin_pins=case.fixed_spin_pins,
        ising_h_clip_ratio=case.h_clip_ratio,
        ising_quant_field_correction=case.quant_field_correction,
        ising_loss_diagnostics=is_ising,
        ising_loss_diagnostics_interval=loss_diag_interval,
    )


def summarize_history(case: MathAblationCase, history: list[dict], *, seed: int) -> dict:
    accs = [float(row["test_acc"]) for row in history]
    second_half = accs[len(accs) // 2 :]
    late_drop = (
        max(max(0.0, a - b) for a, b in zip(second_half[:-1], second_half[1:]))
        if len(second_half) >= 2
        else 0.0
    )
    acc_hams: list[float] = []
    late_hams: list[float] = []
    max_zero_rate = 0.0
    cur_deltas: list[float] = []
    nxt_deltas: list[float] = []
    late_start = max(1, int(len(history) * 0.75))

    for idx, row in enumerate(history):
        ep_hams = []
        for d in (row.get("ising_diagnostics") or {}).values():
            ah = float(d.get("accepted_hamming_distance") or 0.0)
            acc_hams.append(ah)
            ep_hams.append(ah)
        if idx >= late_start and ep_hams:
            late_hams.append(statistics.fmean(ep_hams))
        for q in (row.get("ising_quantization_stats") or {}).values():
            if "zero_rate" in q and q["zero_rate"] is not None:
                max_zero_rate = max(max_zero_rate, float(q["zero_rate"]))
        ul = row.get("ising_update_loss") or {}
        if ul.get("current_batch_loss_delta") is not None:
            cur_deltas.append(float(ul["current_batch_loss_delta"]))
        if ul.get("next_batch_loss_delta") is not None:
            nxt_deltas.append(float(ul["next_batch_loss_delta"]))

    return {
        "name": case.name,
        "seed": seed,
        "epochs": len(history),
        "mode": case.mode,
        "stage_wise": case.stage_wise,
        "fixed_spin_pins": case.fixed_spin_pins,
        "qcf": case.quant_field_correction,
        "acc_eta_floor": case.accumulator_eta_floor,
        "final_test_acc": round(accs[-1], 3),
        "best_test_acc": round(max(accs), 3),
        "final_train_loss": round(float(history[-1]["train_loss"]), 4),
        "accuracy_auc": round(sum(accs), 2),
        "late_drop_pp": round(late_drop, 3),
        "mean_acc_ham": round(statistics.fmean(acc_hams), 5) if acc_hams else 0.0,
        "late_acc_ham": round(statistics.fmean(late_hams), 5) if late_hams else 0.0,
        "max_zero_rate": round(max_zero_rate, 4),
        "mean_cur_loss_delta": round(statistics.fmean(cur_deltas), 5) if cur_deltas else None,
        "mean_nxt_loss_delta": round(statistics.fmean(nxt_deltas), 5) if nxt_deltas else None,
        "mean_epoch_sec": round(
            statistics.fmean(float(r["epoch_duration_sec"]) for r in history), 2
        ),
        "peak_alloc_mb": round(max(float(r["peak_memory_allocated_mb"]) for r in history), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase C INT8 math & hyperparameter ablation.")
    parser.add_argument("--epochs", type=int, default=25)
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
            f"RESULT {row['name']:30s} | final={row['final_test_acc']:5.2f}% best={row['best_test_acc']:5.2f}% "
            f"loss={row['final_train_loss']:.4f} auc={row['accuracy_auc']:6.1f} drop={row['late_drop_pp']:4.2f}pp | "
            f"ham={row['mean_acc_ham']:.5f} late_ham={row['late_acc_ham']:.5f} qz={row['max_zero_rate']:.4f} "
            f"dL_cur={row['mean_cur_loss_delta']} dL_nxt={row['mean_nxt_loss_delta']} | "
            f"ep={row['mean_epoch_sec']:.1f}s alloc={row['peak_alloc_mb']:.0f}MB",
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
