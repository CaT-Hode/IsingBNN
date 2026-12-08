from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("outputs/torchinductor_cache").resolve()))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path("outputs/triton_cache").resolve()))

import matplotlib.pyplot as plt
import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/mnist_int8_sym_high_beta_sweep")
REPORT_DIR = Path("outputs/consolidated/mnist_int8_sym_high_beta_sweep")
DOC_PATH = Path("docs/MNIST_对称INT8高Beta扫描报告.md")
SEED = 2026
EPOCHS = 20
BETA_INIT = 0.1
BETA_INIT_ENDS = [0.1, 0.3, 1.0, 3.0, 5.0, 10.0]
BETA_FINALS = [10.0, 20.0, 50.0, 100.0]
REFERENCE_SEARCH_ROOTS = [
    Path("outputs/experiments/mnist_jh_int8_mac_distribution20/histories"),
    Path("outputs/experiments/mnist_jh_precision_quant_sweep/histories"),
    Path("outputs/experiments/mnist_jh_precision_quant_sweep"),
]


def _safe(value) -> str:
    return str(value).replace(".", "p").replace("-", "m").replace(" ", "")


def _history_path(name: str) -> Path:
    return OUTPUT_DIR / "histories" / f"{name}.json"


def _checkpoint_path(name: str) -> Path:
    return OUTPUT_DIR / "checkpoints" / f"{name}.pt"


def _status_path(name: str) -> Path:
    return OUTPUT_DIR / "status" / f"{name}.json"


def _base_candidate(
    *,
    name: str,
    beta_final: float,
    beta_init_schedule: str,
    beta_init_end: float | None,
    is_reference: bool = False,
) -> dict:
    return {
        "name": name,
        "profile": "reference" if is_reference else "high_beta_grid",
        "is_reference": is_reference,
        "dataset": "mnist",
        "model_variant": "mnist_tiny_cnn",
        "mode": "ising",
        "epochs": EPOCHS,
        "batch_size": 128,
        "lr": 0.006,
        "num_workers": 0,
        "drop_last_train": True,
        "seed": SEED,
        "ema_decay": None,
        "compile_model": True,
        "ising_sweeps": 4,
        "ising_beta_init": BETA_INIT,
        "ising_beta_final": beta_final,
        "ising_beta_sweep_schedule": "cosine",
        "ising_beta_init_schedule": beta_init_schedule,
        "ising_beta_init_end": beta_init_end,
        "ising_update_prob": 0.3,
        "ising_update_mode": "probabilistic",
        "ising_eta": 0.4,
        "ising_eta_schedule": "lr_ratio",
        "ising_target_domain": "binary_unscaled",
        "ising_force_scale_mode": "theoretical_bound",
        "ising_coupling_quant_method": "int_sym_augmented",
        "ising_coupling_quant_bits": 8,
        "ising_coupling_quant_target": "both",
        "ising_diagnostics": False,
        "ising_int_mac_diagnostics": False,
    }


def build_high_beta_candidates() -> list[dict]:
    candidates = []
    for beta_init_end in BETA_INIT_ENDS:
        for beta_final in BETA_FINALS:
            name = (
                "mnist_int8sym_highbeta_"
                f"bi{_safe(BETA_INIT)}to{_safe(beta_init_end)}_"
                f"bf{_safe(beta_final)}_cosine_epoch_s4_seed{SEED}"
            )
            candidates.append(
                _base_candidate(
                    name=name,
                    beta_final=beta_final,
                    beta_init_schedule="cosine_epoch",
                    beta_init_end=beta_init_end,
                )
            )
    return candidates


def build_reference_candidate() -> dict:
    return _base_candidate(
        name=f"mnist_int8sym_reference_bi{_safe(BETA_INIT)}_bf5_constant_s4_seed{SEED}",
        beta_final=5.0,
        beta_init_schedule="constant",
        beta_init_end=None,
        is_reference=True,
    )


def _read_history(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, list) else None


def _history_valid(history: list[dict] | None, epochs: int = EPOCHS) -> bool:
    return (
        isinstance(history, list)
        and len(history) == epochs
        and all(entry.get("compile_active") is True for entry in history)
    )


def _history_matches_reference(history: list[dict] | None) -> bool:
    if not _history_valid(history):
        return False
    last = history[-1]
    return (
        last.get("mode") == "ising"
        and last.get("dataset") == "mnist"
        and last.get("ising_coupling_quant_method") == "int_sym_augmented"
        and int(last.get("ising_coupling_quant_bits") or 0) == 8
        and last.get("ising_coupling_quant_target") == "both"
        and math.isclose(float(last.get("ising_beta_init") or -1.0), 0.1, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(float(last.get("ising_beta_final") or -1.0), 5.0, rel_tol=0.0, abs_tol=1e-9)
        and (last.get("ising_beta_init_schedule") or "constant") == "constant"
    )


def find_existing_reference_history() -> tuple[Path, list[dict]] | None:
    for root in REFERENCE_SEARCH_ROOTS:
        if not root.exists():
            continue
        paths = root.rglob("*.json") if root.is_dir() else []
        for path in paths:
            history = _read_history(path)
            if _history_matches_reference(history):
                return path, history
    return None


def _cleanup_checkpoints(name: str) -> None:
    checkpoint_dir = OUTPUT_DIR / "checkpoints"
    if not checkpoint_dir.exists():
        return
    for path in checkpoint_dir.glob(f"{name}*.pt"):
        path.unlink(missing_ok=True)


def run_candidates(candidates: list[dict], *, reuse: bool, dry_run: bool, include_reference: bool) -> tuple[list[dict], dict[str, list[dict]], dict | None]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    histories = {}
    reference_row = None
    reference = find_existing_reference_history()
    if reference is not None:
        ref_path, ref_history = reference
        reference_candidate = build_reference_candidate()
        reference_candidate["history_path"] = str(ref_path)
        reference_row = summarize(reference_candidate, ref_history)
        histories[reference_candidate["name"]] = ref_history
        print(f"reference found: {ref_path}")
    elif include_reference:
        candidates = [build_reference_candidate(), *candidates]
        print("reference not found; queued reference run")
    else:
        print("reference not found; high-beta grid only")

    if dry_run:
        formal_count = sum(1 for candidate in candidates if not candidate.get("is_reference"))
        for index, candidate in enumerate(candidates, start=1):
            tag = "reference" if candidate.get("is_reference") else "formal"
            print(
                f"{index:03d} {tag} {candidate['name']} "
                f"binit_end={candidate.get('ising_beta_init_end')} "
                f"bfinal={candidate['ising_beta_final']} "
                f"quant={candidate['ising_coupling_quant_method']}/"
                f"{candidate['ising_coupling_quant_bits']}bit/{candidate['ising_coupling_quant_target']}"
            )
        print(f"Formal high-beta candidates: {formal_count}")
        return [], histories, reference_row

    train_fields = set(TrainConfig.__dataclass_fields__)
    rows = []
    for index, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        history_path = _history_path(name)
        checkpoint_path = _checkpoint_path(name)
        status_path = _status_path(name)
        history = _read_history(history_path)
        if reuse and _history_valid(history):
            print(f"[{index}/{len(candidates)}] reuse: {name}", flush=True)
        else:
            print(f"[{index}/{len(candidates)}] run: {name}", flush=True)
            payload = {key: value for key, value in candidate.items() if key in train_fields}
            payload["history_path"] = str(history_path)
            payload["checkpoint_path"] = str(checkpoint_path)
            payload["status_path"] = str(status_path)
            run_training(TrainConfig(**payload))
            history = _read_history(history_path)
            _cleanup_checkpoints(name)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not _history_valid(history):
            raise RuntimeError(f"Invalid or incomplete history for {name}")
        rows.append(summarize(candidate, history))
        histories[name] = history
    if reference_row is not None:
        rows.append(reference_row)
    return rows, histories, reference_row


def _numbers(values) -> list[float]:
    output = []
    for value in values:
        if value is not None:
            output.append(float(value))
    return output


def _auc(values: list[float]) -> float:
    return float(sum(values))


def _epoch_to(values: list[float], threshold: float) -> int | None:
    for index, value in enumerate(values, start=1):
        if value >= threshold:
            return index
    return None


def _tail_std(values: list[float], n: int = 5) -> float:
    import statistics

    tail = values[-n:]
    return float(statistics.pstdev(tail)) if len(tail) > 1 else 0.0


def _max_second_half_drop(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    half = len(values) // 2
    return max(max(values[index] - values[index + 1], 0.0) for index in range(half, len(values) - 1))


def summarize(candidate: dict, history: list[dict]) -> dict:
    accs = _numbers(entry.get("test_acc") for entry in history)
    losses = _numbers(entry.get("train_loss") for entry in history)
    last = history[-1]
    beta_current = _numbers(entry.get("ising_beta_init_current") for entry in history)
    return {
        "profile": candidate.get("profile"),
        "name": candidate["name"],
        "is_reference": bool(candidate.get("is_reference")),
        "dataset": "mnist",
        "mode": "ising",
        "model_variant": "mnist_tiny_cnn",
        "epochs": EPOCHS,
        "seed": SEED,
        "batch_size": 128,
        "lr": 0.006,
        "compile_active": all(entry.get("compile_active") is True for entry in history),
        "drop_last_train": last.get("drop_last_train"),
        "train_batches_per_epoch": last.get("train_batches_per_epoch"),
        "final_test_acc": accs[-1] if accs else None,
        "best_test_acc": max(accs) if accs else None,
        "accuracy_auc": _auc(accs),
        "final_train_loss": losses[-1] if losses else None,
        "min_train_loss": min(losses) if losses else None,
        "epoch_to_98": _epoch_to(accs, 98.0),
        "epoch_to_98_5": _epoch_to(accs, 98.5),
        "epoch_to_99": _epoch_to(accs, 99.0),
        "tail5_test_acc_std_pp": _tail_std(accs),
        "max_second_half_drop_pp": _max_second_half_drop(accs),
        "history_path": candidate.get("history_path") or str(_history_path(candidate["name"])),
        "ising_sweeps": candidate.get("ising_sweeps", last.get("ising_sweeps")),
        "ising_beta_init": candidate.get("ising_beta_init", last.get("ising_beta_init")),
        "ising_beta_init_end": candidate.get("ising_beta_init_end", last.get("ising_beta_init_end")),
        "ising_beta_init_schedule": candidate.get("ising_beta_init_schedule", last.get("ising_beta_init_schedule")),
        "ising_beta_init_current_final": beta_current[-1] if beta_current else None,
        "ising_beta_final": candidate.get("ising_beta_final", last.get("ising_beta_final")),
        "ising_beta_sweep_schedule": candidate.get("ising_beta_sweep_schedule", last.get("ising_beta_sweep_schedule")),
        "ising_update_mode": candidate.get("ising_update_mode", last.get("ising_update_mode")),
        "ising_update_prob": candidate.get("ising_update_prob", last.get("ising_update_prob")),
        "ising_eta": candidate.get("ising_eta", last.get("ising_eta")),
        "ising_eta_schedule": candidate.get("ising_eta_schedule", last.get("ising_eta_schedule")),
        "ising_coupling_quant_method": candidate.get("ising_coupling_quant_method", last.get("ising_coupling_quant_method")),
        "ising_coupling_quant_bits": candidate.get("ising_coupling_quant_bits", last.get("ising_coupling_quant_bits")),
        "ising_coupling_quant_target": candidate.get("ising_coupling_quant_target", last.get("ising_coupling_quant_target")),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _formal_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if not row.get("is_reference")]


def _rank_rows(rows: list[dict]) -> list[dict]:
    return sorted(
        _formal_rows(rows),
        key=lambda row: (
            float(row.get("final_test_acc") or 0.0),
            float(row.get("best_test_acc") or 0.0),
            float(row.get("accuracy_auc") or 0.0),
            -float(row.get("final_train_loss") or 999.0),
            -float(row.get("tail5_test_acc_std_pp") or 999.0),
            -float(row.get("max_second_half_drop_pp") or 999.0),
        ),
        reverse=True,
    )


def write_outputs(rows: list[dict], histories: dict[str, list[dict]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ranked = _rank_rows(rows)
    write_csv(OUTPUT_DIR / "all_results.csv", rows)
    write_json(OUTPUT_DIR / "all_results.json", rows)
    write_csv(OUTPUT_DIR / "priority_results.csv", ranked)
    write_json(OUTPUT_DIR / "priority_results.json", ranked)
    write_json(OUTPUT_DIR / "candidate_grid.json", build_high_beta_candidates())
    write_csv(REPORT_DIR / "all_results.csv", rows)
    write_json(REPORT_DIR / "all_results.json", rows)
    write_csv(REPORT_DIR / "priority_results.csv", ranked)
    write_json(REPORT_DIR / "priority_results.json", ranked)
    plot_outputs(rows, histories)
    write_report(rows)


def _matrix(rows: list[dict], key: str) -> tuple[list[float], list[float], list[list[float | None]]]:
    formal = _formal_rows(rows)
    init_ends = sorted({float(row["ising_beta_init_end"]) for row in formal})
    finals = sorted({float(row["ising_beta_final"]) for row in formal})
    values = []
    for init_end in init_ends:
        value_row = []
        for beta_final in finals:
            match = next(
                (
                    row for row in formal
                    if math.isclose(float(row["ising_beta_init_end"]), init_end)
                    and math.isclose(float(row["ising_beta_final"]), beta_final)
                ),
                None,
            )
            value_row.append(None if match is None else float(match.get(key) or 0.0))
        values.append(value_row)
    return init_ends, finals, values


def _plot_heatmap(rows: list[dict], *, key: str, title: str, output: Path, cmap: str = "viridis") -> None:
    init_ends, finals, values = _matrix(rows, key)
    if not init_ends or not finals:
        return
    matrix = [[float("nan") if value is None else value for value in row] for row in values]
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("beta_final")
    ax.set_ylabel("beta_init_end")
    ax.set_xticks(range(len(finals)))
    ax.set_xticklabels([f"{value:g}" for value in finals])
    ax.set_yticks(range(len(init_ends)))
    ax.set_yticklabels([f"{value:g}" for value in init_ends])
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            if not math.isnan(value):
                ax.text(col_index, row_index, f"{value:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _label(row: dict) -> str:
    if row.get("is_reference"):
        return "reference 0.1->5 constant"
    return f"init_end={float(row['ising_beta_init_end']):g}, final={float(row['ising_beta_final']):g}"


def _plot_top_curves(rows: list[dict], histories: dict[str, list[dict]], *, key: str, title: str, output: Path) -> None:
    selected = _rank_rows(rows)[:6]
    references = [row for row in rows if row.get("is_reference")]
    selected = [*references, *selected]
    if not selected:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in selected:
        history = histories.get(row["name"])
        if not history:
            path = Path(str(row.get("history_path") or ""))
            history = _read_history(path)
        if not history:
            continue
        ax.plot([entry["epoch"] for entry in history], [entry[key] for entry in history], marker="o", label=_label(row))
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(key)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_beta_schedules(rows: list[dict], histories: dict[str, list[dict]], output: Path) -> None:
    selected = _rank_rows(rows)[:6]
    if not selected:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in selected:
        history = histories.get(row["name"]) or _read_history(Path(str(row.get("history_path") or "")))
        if not history:
            continue
        ax.plot(
            [entry["epoch"] for entry in history],
            [entry.get("ising_beta_init_current") for entry in history],
            marker="o",
            label=_label(row),
        )
    ax.set_title("Top beta_init_current schedules")
    ax.set_xlabel("epoch")
    ax.set_ylabel("ising_beta_init_current")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_outputs(rows: list[dict], histories: dict[str, list[dict]]) -> None:
    plot_dir = OUTPUT_DIR / "plots"
    if plot_dir.exists():
        shutil.rmtree(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    _plot_heatmap(rows, key="final_test_acc", title="Final test accuracy", output=plot_dir / "final_acc_heatmap.png")
    _plot_heatmap(rows, key="best_test_acc", title="Best test accuracy", output=plot_dir / "best_acc_heatmap.png")
    _plot_heatmap(rows, key="accuracy_auc", title="Accuracy AUC", output=plot_dir / "auc_heatmap.png")
    _plot_heatmap(rows, key="final_train_loss", title="Final train loss", output=plot_dir / "final_train_loss_heatmap.png", cmap="magma_r")
    _plot_top_curves(rows, histories, key="test_acc", title="Top 6 high beta test accuracy curves", output=plot_dir / "top6_test_acc_curves.png")
    _plot_top_curves(rows, histories, key="train_loss", title="Top 6 high beta train loss curves", output=plot_dir / "top6_train_loss_curves.png")
    _plot_beta_schedules(rows, histories, plot_dir / "top6_beta_init_schedules.png")
    report_plot_dir = REPORT_DIR / "plots"
    if report_plot_dir.exists():
        shutil.rmtree(report_plot_dir)
    report_plot_dir.mkdir(parents=True, exist_ok=True)
    for path in plot_dir.glob("*.png"):
        shutil.copy2(path, report_plot_dir / path.name)


def write_report(rows: list[dict]) -> None:
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    ranked = _rank_rows(rows)
    top = ranked[0] if ranked else None
    references = [row for row in rows if row.get("is_reference")]
    high_final = [row for row in _formal_rows(rows) if float(row.get("ising_beta_final") or 0.0) >= 50.0]
    low_final = [row for row in _formal_rows(rows) if float(row.get("ising_beta_final") or 0.0) <= 20.0]
    high_init = [row for row in _formal_rows(rows) if float(row.get("ising_beta_init_end") or 0.0) >= 5.0]
    low_init = [row for row in _formal_rows(rows) if float(row.get("ising_beta_init_end") or 0.0) <= 1.0]

    def avg(group: list[dict], key: str) -> float | None:
        values = [float(row[key]) for row in group if row.get(key) not in {None, ""}]
        return sum(values) / len(values) if values else None

    lines = [
        "# MNIST 对称 INT8 高 Beta 扫描报告",
        "",
        "## 实验口径",
        "",
        "- 数据集与模型：MNIST / `mnist_tiny_cnn`。",
        "- 训练：`batch_size=128`, `lr=0.006`, `epochs=20`, `seed=2026`, `compile_model=True`, `drop_last_train=True`。",
        "- Ising 固定参数：`sweeps=4`, `update_mode=probabilistic`, `update_prob=0.3`, `eta=0.4`, `eta_schedule=lr_ratio`。",
        "- 量化固定为融合 `J/h` 的全局对称 INT8：`int_sym_augmented/8bit/both`。",
        "- 高 beta 正式网格：`beta_init=0.1`, `beta_init_schedule=cosine_epoch`, `beta_init_end in [0.1,0.3,1,3,5,10]`, `beta_final in [10,20,50,100]`。",
        "",
        "## 结果摘要",
        "",
        f"- 正式高 beta run 数：{len(_formal_rows(rows))}。",
        f"- reference run 数：{len(references)}，reference `0.1->5.0 constant` 只用于曲线参照，不参与主排名。",
    ]
    if top is not None:
        lines.extend(
            [
                f"- Top final acc：`beta_init_end={top['ising_beta_init_end']}`, `beta_final={top['ising_beta_final']}`, final `{float(top['final_test_acc']):.2f}%`, best `{float(top['best_test_acc']):.2f}%`, loss `{float(top['final_train_loss']):.4f}`。",
                f"- 高 beta_final(50/100) 平均 final acc：{avg(high_final, 'final_test_acc'):.3f}；低 beta_final(10/20) 平均 final acc：{avg(low_final, 'final_test_acc'):.3f}。",
                f"- 高 beta_init_end(5/10) 平均 final acc：{avg(high_init, 'final_test_acc'):.3f}；低 beta_init_end(0.1/0.3/1) 平均 final acc：{avg(low_init, 'final_test_acc'):.3f}。",
            ]
        )
    lines.extend(
        [
            "",
            "## Top 排名",
            "",
            "| rank | beta_init_end | beta_final | final acc | best acc | AUC | final loss | tail5 std | max drop | epoch_to_98.5 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for index, row in enumerate(ranked[:12], start=1):
        lines.append(
            f"| {index} | {float(row['ising_beta_init_end']):g} | {float(row['ising_beta_final']):g} | "
            f"{float(row['final_test_acc']):.2f} | {float(row['best_test_acc']):.2f} | "
            f"{float(row['accuracy_auc']):.2f} | {float(row['final_train_loss']):.4f} | "
            f"{float(row['tail5_test_acc_std_pp']):.3f} | {float(row['max_second_half_drop_pp']):.3f} | "
            f"{row.get('epoch_to_98_5') or ''} |"
        )
    lines.extend(
        [
            "",
            "## 初步分析",
            "",
            "- 若 `beta_final=50/100` 的平均 acc 或 tail 稳定性弱于 `10/20`，说明过高 sweep 内 beta 已经开始让 p-bit 更新过硬，探索不足。",
            "- 若 `beta_init_end=5/10` 的 AUC 或早期阈值 epoch 变差，说明 epoch-level `cosine_epoch` 升温过强，早期 basin 锁定风险上升。",
            "- 若高 beta 只提高 best acc 但 final acc / loss / tail stability 不同步改善，应优先视为偶发峰值而非有效主线。",
            "",
            "## 输出文件",
            "",
            f"- `{OUTPUT_DIR / 'all_results.csv'}`",
            f"- `{OUTPUT_DIR / 'priority_results.csv'}`",
            f"- `{REPORT_DIR / 'plots'}`",
        ]
    )
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="MNIST symmetric INT8 high-beta sweep.")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-reference-run", action="store_true", help="Do not queue a reference run if no existing one is found.")
    args = parser.parse_args()

    candidates = build_high_beta_candidates()
    rows, histories, _reference = run_candidates(
        candidates,
        reuse=args.reuse,
        dry_run=args.dry_run,
        include_reference=not args.no_reference_run,
    )
    if not args.dry_run:
        write_outputs(rows, histories)
        checkpoint_dir = OUTPUT_DIR / "checkpoints"
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
