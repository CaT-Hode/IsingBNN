from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/mnist_jh_precision_quant_sweep")
REPORT_DIR = Path("outputs/consolidated/mnist_jh_precision_quant_sweep")
DOC_PATH = Path("docs/MNIST_Ising_JH精度量化与计算量分析报告.md")
SEEDS = [2026, 2027, 2028]
INT_METHODS = ["int_sym_tensor", "int_sym_row_h", "int_sym_stochastic_row_h", "int_affine_tensor", "log2_sym_tensor"]
BITS = [8, 6, 4]
FP8_METHODS = ["fp8_e4m3", "fp8_e5m2"]
INT8_SUPPLEMENT_METHODS = [
    "int_sym_tensor",
    "int_sym_row_h",
    "int_sym_stochastic_row_h",
    "int_affine_tensor",
    "log2_sym_tensor",
    "int_sym_shared_jh",
    "int_sym_stochastic_shared_jh",
    "int_affine_shared_jh",
    "log2_sym_shared_jh",
    "int_sym_augmented",
    "int_sym_stochastic_augmented",
    "int_affine_augmented",
    "log2_sym_augmented",
]
GLOBAL_UNIFIED_LONG100_METHODS = [
    ("current", "fp8_e5m2", 8),
    ("legacy_migrated_s4", "log2_sym_shared_jh", 8),
    ("legacy_migrated_s4", "log2_sym_shared_jh", 6),
    ("legacy_migrated_s4", "log2_sym_shared_jh", 4),
    ("legacy_migrated_s4", "int_affine_augmented", 8),
    ("legacy_migrated_s4", "int_affine_augmented", 6),
    ("legacy_migrated_s4", "int_affine_augmented", 4),
    ("legacy_migrated_s4", "log2_sym_augmented", 8),
    ("legacy_migrated_s4", "log2_sym_augmented", 6),
    ("legacy_migrated_s4", "log2_sym_augmented", 4),
]


STAGE_DESCRIPTIONS = [
    (
        "Smoke / Stage0",
        "1 epoch",
        "classic、current Ising、legacy_migrated_s4 Ising；量化只抽样 none、int_sym_row_h 8bit、fp8_e4m3；同时包含 actual 与 frozen_scale_control。",
        "验证 strict compile、history 字段、J/H 量化插入点、compute profile、frozen-scale 对照都能跑通。该阶段不是精度结论，只是协议和管线校验。",
    ),
    (
        "Stage1",
        "5 epochs",
        "classic 5epoch；两套 Ising baseline 各测试 none、5 类 int/log 量化方法的 8/6/4bit、fp8_e4m3、fp8_e5m2。",
        "低预算筛选 J/H 精度敏感性，明确 int8 是否基本无损、int6 是否可用、int4 是否仍稳定，并比较 int8 与 fp8 的差别。",
    ),
    (
        "Stage2",
        "20 epochs",
        "从 Stage1 每套 baseline 选择 top 6，并强制包含 none、最佳 int8、fp8_e4m3、fp8_e5m2、最佳 6bit、最佳 4bit；另对少量 frozen-scale 项做短程对照。",
        "把 Stage1 的短程趋势提升到正式 20epoch 口径，避免只用 5epoch 早期曲线判断最终精度和 loss。",
    ),
    (
        "Stage3",
        "20 epochs",
        "对每套 baseline 的最佳 6bit 与最佳 4bit，分别测试 quant target = both、J_only、H_only。",
        "分离 J 与 H 的量化敏感性：判断性能下降主要来自耦合矩阵 J 的谱结构失真，还是来自偏置场 H 的目标驱动误差。",
    ),
    (
        "Stage4",
        "100 epochs",
        "选择最佳量化 Ising、非量化 Ising、classic 连续训练 100epoch；frozen-scale 只有在 20epoch 不崩坏时才进入。",
        "验证最佳量化配置的长期稳定性、收敛速度、tail 波动和最终泛化，不把短程最佳误判为长期最优。",
    ),
    (
        "Stage5",
        "100 epochs / multi-seed",
        "对 Stage4 进入项补 seeds 2027、2028，seed 2026 复用完整 run。",
        "把单次 run 结论提升为 mean/std 统计口径，避免 seed 偶然性主导 J/H 精度结论。",
    ),
]


OPTIMIZED_STAGE_DESCRIPTIONS = [
    (
        "opt_stage1_baseline",
        "5 epochs",
        "classic + 两套 Ising baseline 的 `none`。",
        "先确认量化前的更优 Ising 基线，避免对明显较弱 baseline 做完整 8/6/4bit 网格。",
    ),
    (
        "opt_stage2_broad",
        "5 epochs",
        "对 opt_stage1 选出的最佳 baseline 跑完整 J/H 网格：none、5 类 int/log 方法 x 8/6/4bit、fp8_e4m3、fp8_e5m2。",
        "这是 int6/int4 的主筛选阶段；在单一强 baseline 上完整比较 bit 宽度和量化方法。",
    ),
    (
        "opt_stage3_cross",
        "5 epochs",
        "把 opt_stage2 的 none、最佳 int8、最佳 int6、最佳 int4、fp8_e4m3、fp8_e5m2 迁移到另一个 baseline。",
        "检查量化结论是否依赖 baseline 参数，避免把 baseline 偶然性误判为量化方法优劣。",
    ),
    (
        "opt_stage4_formal20",
        "20 epochs",
        "从 opt_stage2/3 选择 top 与强制类别：none、best int8、best int6、best int4、fp8_e4m3、fp8_e5m2，加 classic。",
        "正式复核短程筛选结果，按 final/best/AUC/loss/stability 与 compute proxy 联合排序。",
    ),
    (
        "opt_stage5_target",
        "20 epochs",
        "对 opt_stage4 中最佳 int6 与 int4 测 `both/J_only/H_only`。",
        "拆分 J 与 H 哪个对低比特更敏感，形成可解释结论。",
    ),
    (
        "opt_stage6_frozen",
        "5 epochs",
        "仅对 opt_stage4 最佳 none 与最佳量化项跑 frozen_scale_control。",
        "估计去掉 effective weight-gradient 后的计算上限，不进入主线 accuracy 排名。",
    ),
    (
        "opt_stage7_long100",
        "100 epochs",
        "classic、最佳非量化 Ising、最佳量化 Ising 连续 100epoch。",
        "验证长期稳定性和最佳量化配置是否仍优于/接近非量化。",
    ),
    (
        "opt_stage8_multiseed",
        "100 epochs / seeds 2026-2028",
        "对 opt_stage7 进入项补多 seed。",
        "输出 mean/std，避免单 seed 偶然性。",
    ),
    (
        "opt_stage9_int8_shared_aug",
        "5 epochs",
        "在更优 Ising baseline 上补测 int8 的旧分离量化、J/H 共享 scale 量化、固定辅助 spin 的 augmented J 量化。",
        "修正 J/H 独立 scale 的物理口径问题，比较同一套量化系数与 H 融入 J 后的 int8 表现。",
    ),
    (
        "opt_stage10_int8_shared_aug_formal20",
        "20 epochs",
        "从 opt_stage9 中强制选 none、最佳旧分离、最佳 shared_jh、最佳 augmented 和总体 top 结果做正式复核。",
        "验证 int8 新口径是否只在 5epoch 有短期优势，还是能在 20epoch 保持。",
    ),
    (
        "opt_stage12_int8_target_formal20",
        "20 epochs",
        "对主文 Fig.2(c) 使用的最佳 INT8 affine J/H 配置补 `both/J_only/H_only` target 消融。",
        "补齐 8bit target ablation，使 8/6/4bit 均可比较 J 与 H 的单独量化敏感性。",
    ),
]


QUANT_METHOD_DESCRIPTIONS = [
    ("none", "不量化 J/H", "提供非量化上界参考，所有量化结果都应与它比较 acc、loss、AUC、quant error 与耗时。"),
    ("int_sym_tensor", "全 tensor 对称整数量化", "J/H 各自使用整体 absmax scale，方法简单，适合评估统一 scale 下的低比特鲁棒性。"),
    ("int_sym_row_h", "J 使用 tensor 对称量化，H 使用逐行对称量化", "H 按输出通道/卷积核行自适应 scale，通常更贴近每个输出通道不同目标强度。"),
    ("int_sym_stochastic_row_h", "逐行 H 的随机舍入对称量化", "测试随机舍入是否能降低低比特确定性舍入偏差，重点观察 6bit/4bit。"),
    ("int_affine_tensor", "全 tensor 非对称 affine 量化", "允许零点偏移，测试 J/H 分布非对称时是否优于对称量化。"),
    ("log2_sym_tensor", "log2 对称量化", "保留数量级而非线性间隔，测试 J/H 大动态范围下的硬件友好近似。"),
    ("int_sym_shared_jh", "J/H 拼接后使用同一个对称 int scale", "避免 J 与 H 各自独立 scale，测试同一量化系数下的 Hamiltonian 输入稳定性。"),
    ("int_sym_stochastic_shared_jh", "J/H 共享对称 int scale 并随机舍入", "测试共享 scale 下随机舍入是否能缓解 int8 阶跃误差。"),
    ("int_affine_shared_jh", "J/H 拼接后使用同一个 affine scale 和 zero-point", "测试非对称分布下，同一套 affine 量化参数是否优于对称共享 scale。"),
    ("log2_sym_shared_jh", "J/H 拼接后使用同一个 log2 网格", "测试共享 log2 量化网格对大动态范围 J/H 的影响。"),
    ("int_sym_augmented", "先构造固定 +1 辅助 spin 的 J_aug，再整体对称 int8 量化", "把 H 融入扩展耦合矩阵后量化，保证 H 与 J 位于同一 Hamiltonian 矩阵域。"),
    ("int_sym_stochastic_augmented", "J_aug 整体对称 int8 随机舍入", "测试 augmented Hamiltonian 域内随机舍入对 p-bit 更新的影响。"),
    ("int_affine_augmented", "J_aug 整体 affine int8 量化", "测试 H 融入 J 后的非对称 affine 表示。"),
    ("log2_sym_augmented", "J_aug 整体 log2 int8 量化", "测试 fixed-spin augmented 矩阵中数量级量化的可用性。"),
    ("fp8_e4m3", "FP8 E4M3 fake quant", "8bit 浮点对照，尾数更多，通常更关注中等范围精度。"),
    ("fp8_e5m2", "FP8 E5M2 fake quant", "8bit 浮点对照，指数范围更大，测试 J/H 动态范围较宽时是否比 E4M3 更稳。"),
]


BASELINES = {
    "current": {
        "sweeps": 4,
        "beta_init": 1.0,
        "beta_final": 10.0,
        "update_prob": 0.75,
        "eta": 0.25,
        "eta_schedule": "lr_ratio",
    },
    "legacy_migrated_s4": {
        "sweeps": 4,
        "beta_init": 0.1,
        "beta_final": 5.0,
        "update_prob": 0.3,
        "eta": 0.4,
        "eta_schedule": "lr_ratio",
    },
}


def _safe(value) -> str:
    return str(value).replace("-", "m").replace(".", "p").replace(" ", "")


def _base_train(
    name: str,
    *,
    mode: str,
    epochs: int,
    seed: int,
    compute_scale_mode: str = "actual",
    batch_size: int = 128,
) -> dict:
    return {
        "name": name,
        "experiment_name": name,
        "dataset": "mnist",
        "model_variant": "mnist_tiny_cnn",
        "mode": mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": 0.006,
        "num_workers": 0,
        "drop_last_train": True,
        "seed": seed,
        "ema_decay": None,
        "compile_model": True,
        "compute_profile": True,
        "compute_profile_interval": 1,
        "compute_profile_scale_mode": compute_scale_mode,
    }


def _classic(epochs: int, seed: int, *, batch_size: int = 128) -> dict:
    name = f"mnist_classic_e{epochs}_seed{seed}" if batch_size == 128 else f"mnist_classic_e{epochs}_bs{batch_size}_seed{seed}"
    return _base_train(name, mode="classic", epochs=epochs, seed=seed, batch_size=batch_size)


def _ising(
    baseline: str,
    *,
    epochs: int,
    seed: int,
    method: str,
    bits: int,
    target: str = "both",
    compute_scale_mode: str = "actual",
    batch_size: int = 128,
) -> dict:
    base = BASELINES[baseline]
    batch_suffix = "" if batch_size == 128 else f"_bs{batch_size}"
    name = (
        f"mnist_ising_{baseline}_e{epochs}{batch_suffix}_{method}_b{bits}_{target}_"
        f"{compute_scale_mode}_seed{seed}"
    )
    payload = _base_train(
        name,
        mode="ising",
        epochs=epochs,
        seed=seed,
        compute_scale_mode=compute_scale_mode,
        batch_size=batch_size,
    )
    payload.update(
        {
            "ising_sweeps": base["sweeps"],
            "ising_beta_init": base["beta_init"],
            "ising_beta_final": base["beta_final"],
            "ising_beta_sweep_schedule": "cosine",
            "ising_beta_init_schedule": "constant",
            "ising_update_prob": base["update_prob"],
            "ising_update_mode": "probabilistic",
            "ising_eta": base["eta"],
            "ising_eta_schedule": base["eta_schedule"],
            "ising_target_domain": "binary_unscaled",
            "ising_force_scale_mode": "theoretical_bound",
            "ising_coupling_quant_method": method,
            "ising_coupling_quant_bits": bits,
            "ising_coupling_quant_target": target,
            "ising_diagnostics": True,
            "ising_diagnostics_interval": 1,
        }
    )
    return payload


def _quant_grid(baseline: str, *, epochs: int, seed: int, compute_scale_mode: str = "actual") -> list[dict]:
    candidates = [_ising(baseline, epochs=epochs, seed=seed, method="none", bits=8, compute_scale_mode=compute_scale_mode)]
    for method in INT_METHODS:
        for bits in BITS:
            candidates.append(_ising(baseline, epochs=epochs, seed=seed, method=method, bits=bits, compute_scale_mode=compute_scale_mode))
    for method in FP8_METHODS:
        candidates.append(_ising(baseline, epochs=epochs, seed=seed, method=method, bits=8, compute_scale_mode=compute_scale_mode))
    return candidates


def _top_quant_rows(path: Path, baseline: str, *, limit: int) -> list[dict]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    rows = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("baseline") == baseline
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    return sorted(
        rows,
        key=lambda row: (
            float(row.get("final_test_acc") or 0.0),
            float(row.get("best_test_acc") or 0.0),
            float(row.get("accuracy_auc") or 0.0),
            -float(row.get("final_train_loss") or 999.0),
        ),
        reverse=True,
    )[:limit]


def _forced_top_set(rows: list[dict], baseline: str) -> list[dict]:
    selected = []
    selected.extend(_top_quant_rows(OUTPUT_DIR / "stage1_results.csv", baseline, limit=6))
    subset = [row for row in rows if row.get("baseline") == baseline and row.get("compute_profile_scale_mode") == "actual"]

    def best_where(predicate):
        candidates = [row for row in subset if predicate(row)]
        return max(candidates, key=lambda row: float(row.get("final_test_acc") or 0.0)) if candidates else None

    forced = [
        best_where(lambda row: row.get("ising_coupling_quant_method") == "none"),
        best_where(lambda row: row.get("ising_coupling_quant_bits") == "8" and row.get("ising_coupling_quant_method", "").startswith("int")),
        best_where(lambda row: row.get("ising_coupling_quant_method") == "fp8_e4m3"),
        best_where(lambda row: row.get("ising_coupling_quant_method") == "fp8_e5m2"),
        best_where(lambda row: row.get("ising_coupling_quant_bits") == "6"),
        best_where(lambda row: row.get("ising_coupling_quant_bits") == "4"),
    ]
    for row in forced:
        if row:
            selected.append(row)
    return _dedupe_rows(selected)


def _read_rows_if_exists(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    return list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))


def _score_row(row: dict) -> tuple[float, float, float, float, float, float]:
    return (
        float(row.get("final_test_acc") or 0.0),
        float(row.get("best_test_acc") or 0.0),
        float(row.get("accuracy_auc") or 0.0),
        -float(row.get("final_train_loss") or 999.0),
        -float(row.get("tail5_test_acc_std_pp") or 999.0),
        -float(row.get("max_second_half_drop_pp") or 999.0),
    )


def _best_row(rows: list[dict], predicate) -> dict | None:
    candidates = [row for row in rows if predicate(row)]
    return max(candidates, key=_score_row) if candidates else None


def _candidate_from_row(row: dict, *, epochs: int, seed: int = 2026, target: str | None = None, compute_scale_mode: str | None = None) -> dict:
    return _ising(
        row["baseline"],
        epochs=epochs,
        seed=seed,
        method=row["ising_coupling_quant_method"],
        bits=int(float(row["ising_coupling_quant_bits"])),
        target=target or row["ising_coupling_quant_target"],
        compute_scale_mode=compute_scale_mode or row.get("compute_profile_scale_mode") or "actual",
    )


def _optimized_best_baseline() -> str:
    rows = _read_rows_if_exists(OUTPUT_DIR / "opt_stage1_baseline_results.csv")
    candidate = _best_row(
        rows,
        lambda row: row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
        and row.get("ising_coupling_quant_method") == "none",
    )
    return candidate["baseline"] if candidate else "current"


def _optimized_quant_rows() -> list[dict]:
    rows = []
    for name in ["opt_stage2_broad_results.csv", "opt_stage3_cross_results.csv", "stage1_results.csv", "stage2_results.csv"]:
        rows.extend(_read_rows_if_exists(OUTPUT_DIR / name))
    return [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
    ]


def _optimized_forced_set(rows: list[dict]) -> list[dict]:
    selected = sorted(rows, key=_score_row, reverse=True)[:4]
    forced = [
        _best_row(rows, lambda row: row.get("ising_coupling_quant_method") == "none"),
        _best_row(rows, lambda row: row.get("ising_coupling_quant_method", "").startswith("int") and row.get("ising_coupling_quant_bits") == "8"),
        _best_row(rows, lambda row: row.get("ising_coupling_quant_method", "").startswith("int") and row.get("ising_coupling_quant_bits") == "6"),
        _best_row(rows, lambda row: row.get("ising_coupling_quant_method", "").startswith("int") and row.get("ising_coupling_quant_bits") == "4"),
        _best_row(rows, lambda row: row.get("ising_coupling_quant_method") == "fp8_e4m3"),
        _best_row(rows, lambda row: row.get("ising_coupling_quant_method") == "fp8_e5m2"),
    ]
    selected.extend(row for row in forced if row)
    return _dedupe_rows(selected)


def _opt_stage1_baseline() -> list[dict]:
    candidates = [_classic(5, 2026)]
    for baseline in BASELINES:
        candidates.append(_ising(baseline, epochs=5, seed=2026, method="none", bits=8))
    return _dedupe(candidates)


def _opt_stage2_broad() -> list[dict]:
    baseline = _optimized_best_baseline()
    return _dedupe(_quant_grid(baseline, epochs=5, seed=2026))


def _opt_stage3_cross() -> list[dict]:
    source_baseline = _optimized_best_baseline()
    other_baselines = [baseline for baseline in BASELINES if baseline != source_baseline]
    if not other_baselines:
        return []
    target_baseline = other_baselines[0]
    rows = _read_rows_if_exists(OUTPUT_DIR / "opt_stage2_broad_results.csv")
    if not rows:
        rows = _read_rows_if_exists(OUTPUT_DIR / "stage1_results.csv")
    rows = [
        row for row in rows
        if row.get("baseline") == source_baseline
        and row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    candidates = [_ising(target_baseline, epochs=5, seed=2026, method="none", bits=8)]
    for row in _optimized_forced_set(rows):
        if row.get("ising_coupling_quant_method") == "none":
            continue
        candidates.append(
            _ising(
                target_baseline,
                epochs=5,
                seed=2026,
                method=row["ising_coupling_quant_method"],
                bits=int(float(row["ising_coupling_quant_bits"])),
                target=row["ising_coupling_quant_target"],
            )
        )
    return _dedupe(candidates)


def _opt_stage4_formal20() -> list[dict]:
    rows = _optimized_quant_rows()
    selected = _optimized_forced_set(rows)
    candidates = [_classic(20, 2026)]
    for row in selected:
        candidates.append(_candidate_from_row(row, epochs=20))
    return _dedupe(candidates)


def _opt_stage5_target() -> list[dict]:
    rows = _read_rows_if_exists(OUTPUT_DIR / "opt_stage4_formal20_results.csv")
    if not rows:
        rows = _read_rows_if_exists(OUTPUT_DIR / "stage2_results.csv")
    rows = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
        and row.get("ising_coupling_quant_method", "").startswith("int")
        and row.get("ising_coupling_quant_bits") in {"6", "4"}
    ]
    selected = _dedupe_rows(
        [
            row for row in [
                _best_row(rows, lambda item: item.get("ising_coupling_quant_bits") == "6"),
                _best_row(rows, lambda item: item.get("ising_coupling_quant_bits") == "4"),
            ]
            if row
        ]
    )
    candidates = []
    for row in selected:
        for target in ["both", "J_only", "H_only"]:
            candidates.append(_candidate_from_row(row, epochs=20, target=target))
    return _dedupe(candidates)


def _opt_stage6_frozen() -> list[dict]:
    rows = _read_rows_if_exists(OUTPUT_DIR / "opt_stage4_formal20_results.csv")
    if not rows:
        rows = _read_rows_if_exists(OUTPUT_DIR / "stage2_results.csv")
    actual = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    selected = _dedupe_rows(
        [
            row for row in [
                _best_row(actual, lambda item: item.get("ising_coupling_quant_method") == "none"),
                _best_row(actual, lambda item: item.get("ising_coupling_quant_method") != "none"),
            ]
            if row
        ]
    )
    return _dedupe([_candidate_from_row(row, epochs=5, compute_scale_mode="frozen_scale_control") for row in selected])


def _opt_stage7_long100() -> list[dict]:
    rows = []
    for name in ["opt_stage4_formal20_results.csv", "opt_stage5_target_results.csv", "stage2_results.csv", "stage3_results.csv"]:
        rows.extend(_read_rows_if_exists(OUTPUT_DIR / name))
    actual = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    selected = [
        _best_row(actual, lambda item: item.get("ising_coupling_quant_method") == "none"),
        _best_row(actual, lambda item: item.get("ising_coupling_quant_method") != "none"),
    ]
    candidates = [_classic(100, 2026)]
    for row in _dedupe_rows([row for row in selected if row]):
        candidates.append(_candidate_from_row(row, epochs=100))
    return _dedupe(candidates)


def _opt_stage8_multiseed() -> list[dict]:
    rows = _read_rows_if_exists(OUTPUT_DIR / "opt_stage7_long100_results.csv")
    if not rows:
        rows = _read_rows_if_exists(OUTPUT_DIR / "stage4_results.csv")
    candidates = []
    for row in rows:
        for seed in SEEDS:
            if row.get("mode") == "classic":
                candidates.append(_classic(100, seed))
            else:
                candidates.append(_candidate_from_row(row, epochs=100, seed=seed))
    return _dedupe(candidates)


def _int8_supplement_group(method: str) -> str:
    if method == "none":
        return "none"
    if method.endswith("_shared_jh"):
        return "shared_jh"
    if method.endswith("_augmented"):
        return "augmented_fixed_spin"
    return "legacy_separate"


def _opt_stage9_int8_shared_aug() -> list[dict]:
    baseline = _optimized_best_baseline()
    candidates = [_ising(baseline, epochs=5, seed=2026, method="none", bits=8)]
    for method in INT8_SUPPLEMENT_METHODS:
        candidates.append(_ising(baseline, epochs=5, seed=2026, method=method, bits=8))
    return _dedupe(candidates)


def _opt_stage10_int8_shared_aug_formal20() -> list[dict]:
    rows = _read_rows_if_exists(OUTPUT_DIR / "opt_stage9_int8_shared_aug_results.csv")
    rows = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    selected = sorted(rows, key=_score_row, reverse=True)[:4]
    for group in ["none", "legacy_separate", "shared_jh", "augmented_fixed_spin"]:
        row = _best_row(rows, lambda item, group=group: _int8_supplement_group(item.get("ising_coupling_quant_method") or "") == group)
        if row:
            selected.append(row)
    candidates = [_classic(20, 2026)]
    for row in _dedupe_rows(selected):
        candidates.append(_candidate_from_row(row, epochs=20))
    return _dedupe(candidates)


def _opt_stage11_global_quant_long100() -> list[dict]:
    candidates = [
        _classic(100, 2026),
        _ising("legacy_migrated_s4", epochs=100, seed=2026, method="none", bits=8),
    ]
    for baseline, method, bits in GLOBAL_UNIFIED_LONG100_METHODS:
        candidates.append(_ising(baseline, epochs=100, seed=2026, method=method, bits=bits))
    return _dedupe(candidates)


def _opt_stage12_int8_target_formal20() -> list[dict]:
    baseline = "legacy_migrated_s4"
    method = "int_affine_tensor"
    return _dedupe(
        [
            _ising(baseline, epochs=20, seed=2026, method=method, bits=8, target=target)
            for target in ["both", "J_only", "H_only"]
        ]
    )


def _opt_stage13_fig2a_bs1024_long100() -> list[dict]:
    """Dedicated Fig.2a 100-epoch convergence curves at batch size 1024."""
    batch_size = 1024
    candidates = _dedupe(
        [
            _classic(100, 2026, batch_size=batch_size),
            _ising("legacy_migrated_s4", epochs=100, seed=2026, method="none", bits=8, batch_size=batch_size),
            _ising("current", epochs=100, seed=2026, method="fp8_e5m2", bits=8, batch_size=batch_size),
            _ising("legacy_migrated_s4", epochs=100, seed=2026, method="log2_sym_augmented", bits=6, batch_size=batch_size),
            _ising("legacy_migrated_s4", epochs=100, seed=2026, method="int_affine_augmented", bits=4, batch_size=batch_size),
        ]
    )
    for candidate in candidates:
        candidate["compute_profile"] = False
        candidate["compute_profile_interval"] = 0
        candidate["ising_diagnostics"] = False
        candidate["ising_diagnostics_interval"] = 0
    return candidates


def _stage0() -> list[dict]:
    candidates = [_classic(1, 2026)]
    for baseline in BASELINES:
        for method in ["none", "int_sym_row_h", "fp8_e4m3"]:
            candidates.append(_ising(baseline, epochs=1, seed=2026, method=method, bits=8))
            candidates.append(_ising(baseline, epochs=1, seed=2026, method=method, bits=8, compute_scale_mode="frozen_scale_control"))
    return _dedupe(candidates)


def _stage1() -> list[dict]:
    candidates = [_classic(5, 2026)]
    for baseline in BASELINES:
        candidates.extend(_quant_grid(baseline, epochs=5, seed=2026))
    return _dedupe(candidates)


def _stage2() -> list[dict]:
    path = OUTPUT_DIR / "stage1_results.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    candidates = [_classic(20, 2026)]
    for baseline in BASELINES:
        for row in _forced_top_set(rows, baseline):
            candidates.append(
                _ising(
                    baseline,
                    epochs=20,
                    seed=2026,
                    method=row["ising_coupling_quant_method"],
                    bits=int(float(row["ising_coupling_quant_bits"])),
                    target=row["ising_coupling_quant_target"],
                )
            )
        for row in _forced_top_set(rows, baseline)[:3]:
            candidates.append(
                _ising(
                    baseline,
                    epochs=5,
                    seed=2026,
                    method=row["ising_coupling_quant_method"],
                    bits=int(float(row["ising_coupling_quant_bits"])),
                    target=row["ising_coupling_quant_target"],
                    compute_scale_mode="frozen_scale_control",
                )
            )
    return _dedupe(candidates)


def _stage3() -> list[dict]:
    rows = list(csv.DictReader((OUTPUT_DIR / "stage2_results.csv").open("r", encoding="utf-8-sig", newline="")))
    candidates = []
    for baseline in BASELINES:
        subset = [
            row for row in rows
            if row.get("baseline") == baseline
            and row.get("mode") == "ising"
            and row.get("compute_profile_scale_mode") == "actual"
            and row.get("ising_coupling_quant_method") != "none"
            and row.get("ising_coupling_quant_method") not in FP8_METHODS
            and row.get("ising_coupling_quant_bits") in {"4", "6"}
        ]
        selected = _dedupe_rows(sorted(subset, key=lambda row: float(row.get("final_test_acc") or 0.0), reverse=True)[:2])
        for row in selected:
            for target in ["J_only", "H_only", "both"]:
                candidates.append(
                    _ising(
                        baseline,
                        epochs=20,
                        seed=2026,
                        method=row["ising_coupling_quant_method"],
                        bits=int(float(row["ising_coupling_quant_bits"])),
                        target=target,
                    )
                )
    return _dedupe(candidates)


def _stage4() -> list[dict]:
    rows = _load_stage_results(OUTPUT_DIR)
    actual = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("epochs") == "20"
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    best_quant = max(
        [row for row in actual if row.get("ising_coupling_quant_method") != "none"],
        key=lambda row: float(row.get("final_test_acc") or 0.0),
    )
    best_none = max(
        [row for row in actual if row.get("ising_coupling_quant_method") == "none"],
        key=lambda row: float(row.get("final_test_acc") or 0.0),
    )
    candidates = [_classic(100, 2026)]
    for row in [best_quant, best_none]:
        candidates.append(
            _ising(
                row["baseline"],
                epochs=100,
                seed=2026,
                method=row["ising_coupling_quant_method"],
                bits=int(float(row["ising_coupling_quant_bits"])),
                target=row["ising_coupling_quant_target"],
            )
        )
    frozen = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") == "frozen_scale_control"
        and float(row.get("final_test_acc") or 0.0) >= 97.0
    ]
    if frozen:
        row = max(frozen, key=lambda item: float(item.get("final_test_acc") or 0.0))
        candidates.append(
            _ising(
                row["baseline"],
                epochs=100,
                seed=2026,
                method=row["ising_coupling_quant_method"],
                bits=int(float(row["ising_coupling_quant_bits"])),
                target=row["ising_coupling_quant_target"],
                compute_scale_mode="frozen_scale_control",
            )
        )
    return _dedupe(candidates)


def _stage5() -> list[dict]:
    rows = list(csv.DictReader((OUTPUT_DIR / "stage4_results.csv").open("r", encoding="utf-8-sig", newline="")))
    candidates = []
    for row in rows:
        for seed in SEEDS:
            if row["mode"] == "classic":
                candidates.append(_classic(100, seed))
            else:
                candidates.append(
                    _ising(
                        row["baseline"],
                        epochs=100,
                        seed=seed,
                        method=row["ising_coupling_quant_method"],
                        bits=int(float(row["ising_coupling_quant_bits"])),
                        target=row["ising_coupling_quant_target"],
                        compute_scale_mode=row["compute_profile_scale_mode"],
                    )
                )
    return _dedupe(candidates)


def build_candidates(profile: str) -> list[dict]:
    match profile:
        case "smoke" | "stage0":
            return _stage0()
        case "opt_stage1_baseline":
            return _opt_stage1_baseline()
        case "opt_stage2_broad":
            return _opt_stage2_broad()
        case "opt_stage3_cross":
            return _opt_stage3_cross()
        case "opt_stage4_formal20":
            return _opt_stage4_formal20()
        case "opt_stage5_target":
            return _opt_stage5_target()
        case "opt_stage6_frozen":
            return _opt_stage6_frozen()
        case "opt_stage7_long100":
            return _opt_stage7_long100()
        case "opt_stage8_multiseed":
            return _opt_stage8_multiseed()
        case "opt_stage9_int8_shared_aug":
            return _opt_stage9_int8_shared_aug()
        case "opt_stage10_int8_shared_aug_formal20":
            return _opt_stage10_int8_shared_aug_formal20()
        case "opt_stage11_global_quant_long100":
            return _opt_stage11_global_quant_long100()
        case "opt_stage12_int8_target_formal20":
            return _opt_stage12_int8_target_formal20()
        case "opt_stage13_fig2a_bs1024_long100":
            return _opt_stage13_fig2a_bs1024_long100()
        case "stage1":
            return _stage1()
        case "stage2":
            return _stage2()
        case "stage3":
            return _stage3()
        case "stage4":
            return _stage4()
        case "stage5":
            return _stage5()
    raise ValueError(f"Unsupported profile: {profile}")


def _history_path(output_dir: Path, name: str) -> Path:
    return output_dir / "histories" / f"{name}.json"


def _checkpoint_path(output_dir: Path, name: str) -> Path:
    return output_dir / "checkpoints" / f"{name}.pt"


def _status_path(output_dir: Path, name: str) -> Path:
    return output_dir / "status" / f"{name}.json"


def _read_history(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, list) else None


def _history_valid(history: list[dict] | None, expected_epochs: int, *, require_compute_profile: bool = True) -> bool:
    if not history or len(history) != expected_epochs:
        return False
    return all(
        entry.get("compile_model") is True
        and entry.get("compile_active") is True
        and entry.get("drop_last_train") is True
        and (entry.get("compute_profile_enabled") is True or not require_compute_profile)
        for entry in history
    )


def _numbers(values) -> list[float]:
    return [float(value) for value in values if value is not None]


def _tail_std(values: list[float]) -> float:
    tail = values[-5:]
    return float(statistics.stdev(tail)) if len(tail) >= 2 else 0.0


def _max_second_half_drop(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    start = len(values) // 2
    return float(max([values[i - 1] - values[i] for i in range(start + 1, len(values))], default=0.0))


def _epoch_to(values: list[float], threshold: float):
    for index, value in enumerate(values, start=1):
        if value >= threshold:
            return index
    return None


def _flatten_compute(history_last: dict) -> dict:
    profile = history_last.get("compute_profile") or {}
    totals = profile.get("totals") or {}
    ising_compute = history_last.get("ising_compute_stats") or {}
    ising_totals = {}
    for layer_payload in ising_compute.values():
        for key, value in layer_payload.items():
            if isinstance(value, (int, float)):
                ising_totals[key] = ising_totals.get(key, 0.0) + float(value)
    return {
        "effective_weight_grad_required": profile.get("effective_weight_grad_required"),
        "autograd_backward_mac_proxy": totals.get("autograd_backward_mac_proxy"),
        "effective_weight_grad_mac": totals.get("effective_weight_grad_mac"),
        "backward_input_mac": totals.get("backward_input_mac"),
        "binary_weight_adamw_skipped_element_ops": totals.get("binary_weight_adamw_skipped_element_ops"),
        "ising_extra_solver_mac": ising_totals.get("ising_solver_mac"),
        "ising_extra_j_mac": ising_totals.get("ising_j_mac"),
        "ising_extra_h_mac": ising_totals.get("ising_h_mac"),
        "ising_extra_initial_force_mac": ising_totals.get("ising_initial_force_mac"),
        "ising_quant_element_ops": ising_totals.get("ising_quant_element_ops_proxy"),
        "ising_j_aug_memory_writes": ising_totals.get("ising_j_aug_memory_writes"),
    }


def _flatten_quant(history_last: dict) -> dict:
    stats = history_last.get("ising_quantization_stats") or {}
    values = {}
    for layer_payload in stats.values():
        for key, value in layer_payload.items():
            if isinstance(value, (int, float)):
                values[key] = values.get(key, 0.0) + float(value)
    return {
        "J_relative_mse": values.get("J_relative_mse"),
        "H_relative_mse": values.get("H_relative_mse"),
        "J_max_abs_error": values.get("J_max_abs_error_max"),
        "H_max_abs_error": values.get("H_max_abs_error_max"),
        "J_saturation_rate": values.get("J_saturation_rate"),
        "H_saturation_rate": values.get("H_saturation_rate"),
        "joint_scale_mean": values.get("joint_scale_mean") or values.get("joint_scale"),
        "joint_augmented_elements": values.get("joint_augmented_elements"),
    }


def summarize(candidate: dict, history: list[dict], output_dir: Path, profile: str) -> dict:
    accs = _numbers(entry.get("test_acc") for entry in history)
    losses = _numbers(entry.get("train_loss") for entry in history)
    last = history[-1]
    row = {
        "profile": profile,
        "name": candidate["name"],
        "baseline": _baseline_from_name(candidate["name"]),
        "mode": candidate["mode"],
        "epochs": candidate["epochs"],
        "seed": candidate["seed"],
        "batch_size": candidate["batch_size"],
        "lr": candidate["lr"],
        "final_test_acc": accs[-1] if accs else None,
        "best_test_acc": max(accs) if accs else None,
        "accuracy_auc": sum(accs),
        "final_train_loss": losses[-1] if losses else None,
        "min_train_loss": min(losses) if losses else None,
        "epoch_to_98": _epoch_to(accs, 98.0),
        "epoch_to_98_5": _epoch_to(accs, 98.5),
        "epoch_to_99": _epoch_to(accs, 99.0),
        "tail5_test_acc_std_pp": _tail_std(accs),
        "max_second_half_drop_pp": _max_second_half_drop(accs),
        "history_path": str(_history_path(output_dir, candidate["name"])),
        "drop_last_train": last.get("drop_last_train"),
        "train_batches_per_epoch": last.get("train_batches_per_epoch"),
        "compile_model": last.get("compile_model"),
        "compile_active": last.get("compile_active"),
        "compile_backend": last.get("compile_backend"),
        "compute_profile_scale_mode": last.get("compute_profile_scale_mode"),
        "forward_total_sec": last.get("forward_total_sec"),
        "backward_total_sec": last.get("backward_total_sec"),
        "adam_step_total_sec": last.get("adam_step_total_sec"),
        "ising_step_total_sec": last.get("ising_step_total_sec"),
        "epoch_duration_sec": last.get("epoch_duration_sec"),
        "ising_sweeps": candidate.get("ising_sweeps"),
        "ising_beta_init": candidate.get("ising_beta_init"),
        "ising_beta_final": candidate.get("ising_beta_final"),
        "ising_update_prob": candidate.get("ising_update_prob"),
        "ising_eta": candidate.get("ising_eta"),
        "ising_coupling_quant_method": candidate.get("ising_coupling_quant_method"),
        "ising_coupling_quant_bits": candidate.get("ising_coupling_quant_bits"),
        "ising_coupling_quant_target": candidate.get("ising_coupling_quant_target"),
    }
    row.update(_flatten_compute(last))
    row.update(_flatten_quant(last))
    return row


def _baseline_from_name(name: str) -> str:
    for baseline in sorted(BASELINES, key=len, reverse=True):
        if f"mnist_ising_{baseline}_" in name:
            return baseline
    return ""


def _dedupe(candidates: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for candidate in candidates:
        if candidate["name"] in seen:
            continue
        seen.add(candidate["name"])
        result.append(candidate)
    return result


def _dedupe_rows(rows: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for row in rows:
        key = (row.get("baseline"), row.get("ising_coupling_quant_method"), row.get("ising_coupling_quant_bits"), row.get("ising_coupling_quant_target"), row.get("compute_profile_scale_mode"))
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


EXCLUDED_PROFILE_REASONS = {
    "smoke": "smoke_protocol_check",
    "stage0": "legacy_full_matrix_not_mainline",
    "stage1": "legacy_full_matrix_not_mainline",
    "stage2": "legacy_full_matrix_not_mainline",
    "stage3": "legacy_full_matrix_not_mainline",
    "stage4": "legacy_full_matrix_not_mainline",
    "stage5": "legacy_full_matrix_not_mainline",
    "opt_stage1_baseline": "baseline_gate_not_quant_conclusion",
    "opt_stage6_frozen": "frozen_scale_compute_control_only",
    "opt_stage7_long100": "duplicated_by_opt_stage8_multiseed",
}


PROFILE_PRIORITY = {
    "opt_stage8_multiseed": 100,
    "opt_stage11_global_quant_long100": 99,
    "opt_stage10_int8_shared_aug_formal20": 95,
    "opt_stage12_int8_target_formal20": 94,
    "opt_stage5_target": 90,
    "opt_stage4_formal20": 85,
    "opt_stage9_int8_shared_aug": 80,
    "opt_stage3_cross": 70,
    "opt_stage2_broad": 65,
}


MAIN_EVIDENCE_PROFILES = {
    "opt_stage4_formal20",
    "opt_stage5_target",
    "opt_stage8_multiseed",
    "opt_stage10_int8_shared_aug_formal20",
    "opt_stage11_global_quant_long100",
    "opt_stage12_int8_target_formal20",
}


SCREENING_PROFILES = {
    "opt_stage2_broad",
    "opt_stage3_cross",
    "opt_stage9_int8_shared_aug",
}


AGGREGATE_RESULT_FILENAMES = {
    "all_results.csv",
    "curated_results.csv",
    "excluded_results.csv",
    "main_evidence_results.csv",
    "screening_results.csv",
}


def _row_identity(row: dict) -> tuple:
    return (
        row.get("mode"),
        row.get("baseline") or "",
        row.get("epochs") or "",
        row.get("seed") or "",
        row.get("compute_profile_scale_mode") or "",
        row.get("ising_coupling_quant_method") or "",
        row.get("ising_coupling_quant_bits") or "",
        row.get("ising_coupling_quant_target") or "",
    )


def _is_frozen_control(row: dict) -> bool:
    return row.get("compute_profile_scale_mode") == "frozen_scale_control"


def _is_main_evidence_row(row: dict) -> bool:
    return (row.get("profile") or "") in MAIN_EVIDENCE_PROFILES and not _is_frozen_control(row)


def _is_screening_row(row: dict) -> bool:
    return (row.get("profile") or "") in SCREENING_PROFILES and not _is_frozen_control(row)


def _display_run_context(row: dict) -> str:
    profile = row.get("profile") or ""
    epochs = row.get("epochs") or ""
    seed = row.get("seed") or ""
    return f"{profile} / e{epochs} / seed{seed}"


def _display_mode_baseline(row: dict) -> str:
    if row.get("mode") == "classic":
        return "classic"
    return f"ising / {row.get('baseline') or ''}"


def _display_quant_level(row: dict) -> str:
    if row.get("mode") == "classic":
        return "classic / no J-H quant"
    method = row.get("ising_coupling_quant_method") or "none"
    bits = str(row.get("ising_coupling_quant_bits") or "")
    target = row.get("ising_coupling_quant_target") or ""
    if method == "none":
        return "none / FP32 J-H"
    if method == "fp8_e4m3":
        return f"FP8 E4M3 / {bits}bit / {target}"
    if method == "fp8_e5m2":
        return f"FP8 E5M2 / {bits}bit / {target}"
    if method.startswith("log2"):
        if method.endswith("_shared_jh"):
            return f"log2 shared J-H scale / {bits}bit / {target}"
        if method.endswith("_augmented"):
            return f"log2 augmented fixed-spin / {bits}bit / {target}"
        return f"log2 int-like / {bits}bit / {target}"
    if method.endswith("_shared_jh"):
        return f"integer shared J-H scale / {bits}bit / {target}"
    if method.endswith("_augmented"):
        return f"integer augmented fixed-spin / {bits}bit / {target}"
    return f"integer / {bits}bit / {target}"


def _result_role(row: dict) -> str:
    if row.get("exclusion_reason"):
        return "excluded"
    if _is_main_evidence_row(row):
        return "main_evidence"
    if _is_screening_row(row):
        return "screening"
    if _is_frozen_control(row):
        return "compute_control"
    return "curated_auxiliary"


def _annotate_result_rows(rows: list[dict]) -> list[dict]:
    annotated = []
    for row in rows:
        payload = dict(row)
        payload["result_role"] = _result_role(payload)
        payload["run_context"] = _display_run_context(payload)
        payload["mode_baseline_label"] = _display_mode_baseline(payload)
        payload["quant_level_label"] = _display_quant_level(payload)
        payload["main_evidence"] = str(_is_main_evidence_row(payload))
        payload["screening_evidence"] = str(_is_screening_row(payload))
        annotated.append(payload)
    return annotated


def _curate_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    candidates = []
    excluded = []
    for row in rows:
        profile = row.get("profile") or ""
        reason = EXCLUDED_PROFILE_REASONS.get(profile)
        if row.get("compute_profile_scale_mode") == "frozen_scale_control":
            reason = reason or "frozen_scale_compute_control_only"
        if reason:
            payload = dict(row)
            payload["exclusion_reason"] = reason
            excluded.append(payload)
        else:
            candidates.append(dict(row))

    best_by_key: dict[tuple, dict] = {}
    for row in candidates:
        key = _row_identity(row)
        current = best_by_key.get(key)
        row_priority = PROFILE_PRIORITY.get(row.get("profile") or "", 0)
        current_priority = PROFILE_PRIORITY.get(current.get("profile") or "", 0) if current else -1
        if current is None or row_priority > current_priority:
            if current is not None:
                payload = dict(current)
                payload["exclusion_reason"] = "duplicate_lower_priority_profile"
                excluded.append(payload)
            best_by_key[key] = row
        else:
            payload = dict(row)
            payload["exclusion_reason"] = "duplicate_lower_priority_profile"
            excluded.append(payload)

    curated = sorted(
        best_by_key.values(),
        key=lambda row: (
            PROFILE_PRIORITY.get(row.get("profile") or "", 0),
            float(row.get("final_test_acc") or 0.0),
            float(row.get("best_test_acc") or 0.0),
        ),
        reverse=True,
    )
    return curated, excluded


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_stage_results(output_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(output_dir.glob("*_results.csv")):
        if path.name in AGGREGATE_RESULT_FILENAMES:
            continue
        rows.extend(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    return rows


def _cleanup_checkpoints(output_dir: Path, name: str) -> None:
    checkpoint_dir = output_dir / "checkpoints"
    if not checkpoint_dir.exists():
        return
    for path in checkpoint_dir.glob(f"{name}*.pt"):
        path.unlink()


def _plot_bits(rows: list[dict], output_dir: Path) -> None:
    stage_rows = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("profile") in {"stage1", "stage2", "opt_stage2_broad", "opt_stage4_formal20"}
        and row.get("compute_profile_scale_mode") == "actual"
    ]
    if not stage_rows:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for baseline in sorted({row["baseline"] for row in stage_rows}):
        subset = [row for row in stage_rows if row["baseline"] == baseline and row.get("ising_coupling_quant_bits")]
        xs = [float(row["ising_coupling_quant_bits"]) for row in subset if row["ising_coupling_quant_method"] != "none"]
        ys = [float(row["final_test_acc"]) for row in subset if row["ising_coupling_quant_method"] != "none"]
        ax.scatter(xs, ys, label=baseline, alpha=0.75)
    ax.set_xlabel("J/H quant bits")
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("MNIST J/H quantization bits vs final accuracy")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "bits_vs_final_acc.png", dpi=180)
    plt.close(fig)


def _plot_compute(rows: list[dict], output_dir: Path) -> None:
    rows = [
        row for row in rows
        if row.get("profile") in {"smoke", "stage0", "stage1", "stage2", "opt_stage1_baseline", "opt_stage2_broad", "opt_stage3_cross", "opt_stage4_formal20"}
    ]
    if not rows:
        return
    top = sorted(rows, key=lambda row: float(row.get("final_test_acc") or 0.0), reverse=True)[:8]
    labels = [row["name"][:24] for row in top]
    backward = [float(row.get("backward_total_sec") or 0.0) for row in top]
    ising = [float(row.get("ising_step_total_sec") or 0.0) for row in top]
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 4.5))
    x = range(len(labels))
    ax.bar(x, backward, label="autograd backward")
    ax.bar(x, ising, bottom=backward, label="ising step")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Seconds / epoch")
    ax.set_title("Measured backward and Ising step time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "compute_time_stack.png", dpi=180)
    plt.close(fig)


def _plot_fp8_int8(rows: list[dict], output_dir: Path) -> None:
    subset = [
        row for row in rows
        if row.get("mode") == "ising"
        and row.get("ising_coupling_quant_method") in {"fp8_e4m3", "fp8_e5m2", "int_sym_tensor", "int_sym_row_h"}
        and row.get("ising_coupling_quant_bits") == "8"
    ]
    if not subset:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['baseline']}\n{row['ising_coupling_quant_method']}" for row in subset]
    values = [float(row["final_test_acc"]) for row in subset]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.55), 4.5))
    ax.bar(range(len(labels)), values, color="#2563eb")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("8-bit fp8 vs int8 J/H quantization")
    fig.tight_layout()
    fig.savefig(plot_dir / "fp8_vs_int8.png", dpi=180)
    plt.close(fig)


def _history_label(row: dict) -> str:
    if row.get("mode") == "classic":
        return "classic"
    method = row.get("ising_coupling_quant_method") or "none"
    bits = row.get("ising_coupling_quant_bits") or ""
    baseline = row.get("baseline") or ""
    if method == "none":
        return f"{baseline} / FP32 J-H"
    return f"{baseline} / {method} / {bits}bit"


def _plot_global_long100_curves(rows: list[dict], output_dir: Path) -> None:
    subset = [
        row for row in rows
        if row.get("profile") == "opt_stage11_global_quant_long100"
        and row.get("compute_profile_scale_mode") != "frozen_scale_control"
    ]
    if not subset:
        return
    histories = []
    for row in sorted(subset, key=lambda item: (item.get("mode") != "classic", _history_label(item))):
        path = Path(row.get("history_path") or "")
        if not path.exists():
            continue
        history = _read_history(path)
        if not history:
            continue
        histories.append((row, history))
    if not histories:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for metric, ylabel, filename in [
        ("test_acc", "Test accuracy (%)", "global_quant_long100_test_acc.png"),
        ("train_loss", "Train loss", "global_quant_long100_train_loss.png"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 6.2))
        for row, history in histories:
            epochs = [int(item.get("epoch") or idx + 1) for idx, item in enumerate(history)]
            values = [float(item.get(metric) or 0.0) for item in history]
            ax.plot(epochs, values, linewidth=1.6, alpha=0.9, label=_history_label(row))
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"MNIST global unified J/H quantization 100epoch {ylabel}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(plot_dir / filename, dpi=180)
        plt.close(fig)


def generate_report(rows: list[dict], output_dir: Path) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    curated_rows, excluded_rows = _curate_rows(rows)
    profiles = ", ".join(sorted({str(row.get("profile")) for row in curated_rows if row.get("profile")}))
    actual_rows = [row for row in curated_rows if row.get("compute_profile_scale_mode") != "frozen_scale_control"]
    main_evidence_rows = [row for row in actual_rows if _is_main_evidence_row(row)]
    screening_rows = [row for row in actual_rows if _is_screening_row(row)]
    raw_actual_rows = [row for row in rows if row.get("compute_profile_scale_mode") != "frozen_scale_control"]
    top_actual = sorted(
        main_evidence_rows,
        key=lambda row: float(row.get("final_test_acc") or 0.0),
        reverse=True,
    )[:20]
    top_screening = sorted(
        screening_rows,
        key=lambda row: float(row.get("final_test_acc") or 0.0),
        reverse=True,
    )[:12]
    top_frozen = sorted(
        [
            row for row in rows
            if row.get("compute_profile_scale_mode") == "frozen_scale_control"
            and row.get("profile") == "opt_stage6_frozen"
        ],
        key=lambda row: float(row.get("final_test_acc") or 0.0),
        reverse=True,
    )[:20]

    def _run_context(row: dict) -> str:
        return _display_run_context(row)

    def _mode_baseline_label(row: dict) -> str:
        return _display_mode_baseline(row)

    def _quant_level_label(row: dict) -> str:
        return _display_quant_level(row)

    def add_table(lines: list[str], table_rows: list[dict]) -> None:
        lines.extend(
            [
                "| run context | mode | baseline | quant level | method | final | best | loss | scale_mode | backward_sec | ising_sec | ew_grad_required |",
                "|---|---|---|---|---|---:|---:|---:|---|---:|---:|---|",
            ]
        )
        for row in table_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _run_context(row),
                        row.get("mode", ""),
                        row.get("baseline", ""),
                        _quant_level_label(row),
                        row.get("ising_coupling_quant_method") or "",
                        f"{float(row.get('final_test_acc') or 0.0):.2f}",
                        f"{float(row.get('best_test_acc') or 0.0):.2f}",
                        f"{float(row.get('final_train_loss') or 0.0):.4f}",
                        row.get("compute_profile_scale_mode") or "",
                        str(row.get("backward_total_sec") or ""),
                        str(row.get("ising_step_total_sec") or ""),
                        str(row.get("effective_weight_grad_required") or ""),
                    ]
                )
                + " |"
            )

    def _f(row: dict, field: str) -> float:
        try:
            return float(row.get(field) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _mean_std(table_rows: list[dict], field: str) -> tuple[float, float]:
        values = [_f(row, field) for row in table_rows]
        if not values:
            return 0.0, 0.0
        if len(values) == 1:
            return values[0], 0.0
        return statistics.mean(values), statistics.stdev(values)

    def _fmt_mean_std(table_rows: list[dict], field: str, digits: int = 3) -> str:
        mean, std = _mean_std(table_rows, field)
        return f"{mean:.{digits}f} ± {std:.{digits}f}"

    def _group_label(row: dict) -> str:
        if row.get("mode") == "classic":
            return "classic / no J-H quant"
        return f"{row.get('baseline') or ''} / {_quant_level_label(row)}"

    def _group_rows(table_rows: list[dict]) -> list[tuple[str, list[dict]]]:
        grouped: dict[str, list[dict]] = {}
        for row in table_rows:
            grouped.setdefault(_group_label(row), []).append(row)
        return sorted(grouped.items(), key=lambda item: statistics.mean([_f(row, "final_test_acc") for row in item[1]]), reverse=True)

    def add_multiseed_table(lines: list[str], table_rows: list[dict]) -> None:
        lines.extend(
            [
                "| group | seeds | final acc | best acc | AUC | final loss | tail5 std pp | max drop pp |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, group in _group_rows(table_rows):
            seeds = ", ".join(str(row.get("seed", "")) for row in sorted(group, key=lambda row: str(row.get("seed", ""))))
            lines.append(
                "| "
                + " | ".join(
                    [
                        label,
                        seeds,
                        _fmt_mean_std(group, "final_test_acc"),
                        _fmt_mean_std(group, "best_test_acc"),
                        _fmt_mean_std(group, "accuracy_auc", digits=2),
                        _fmt_mean_std(group, "final_train_loss", digits=4),
                        _fmt_mean_std(group, "tail5_test_acc_std_pp"),
                        _fmt_mean_std(group, "max_second_half_drop_pp"),
                    ]
                )
                + " |"
            )

    def add_compact_results_table(lines: list[str], table_rows: list[dict]) -> None:
        lines.extend(
            [
                "| run context | mode/baseline | quant level | method | final | best | AUC | loss |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for row in table_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _run_context(row),
                        _mode_baseline_label(row),
                        _quant_level_label(row),
                        row.get("ising_coupling_quant_method") or "",
                        f"{_f(row, 'final_test_acc'):.2f}",
                        f"{_f(row, 'best_test_acc'):.2f}",
                        f"{_f(row, 'accuracy_auc'):.2f}",
                        f"{_f(row, 'final_train_loss'):.4f}",
                    ]
                )
                + " |"
            )

    def _quant_level(row: dict) -> str:
        method = row.get("ising_coupling_quant_method") or "none"
        bits = row.get("ising_coupling_quant_bits") or ""
        if method == "none":
            return "none / FP32 J-H"
        if method in FP8_METHODS:
            return "FP8 E4M3 / 8bit" if method == "fp8_e4m3" else "FP8 E5M2 / 8bit"
        if method.endswith("_shared_jh"):
            return "8bit shared J-H scale"
        if method.endswith("_augmented"):
            return "8bit augmented fixed-spin"
        return f"{bits}bit int/log"

    def _level_sort_key(label: str) -> tuple[int, str]:
        order = {
            "none / FP32 J-H": 0,
            "8bit int/log": 1,
            "FP8 E4M3 / 8bit": 2,
            "FP8 E5M2 / 8bit": 3,
            "6bit int/log": 4,
            "4bit int/log": 5,
            "8bit shared J-H scale": 6,
            "8bit augmented fixed-spin": 7,
        }
        return order.get(label, 99), label

    def add_quant_level_table(lines: list[str], table_rows: list[dict], title: str) -> None:
        table_rows = [row for row in table_rows if row.get("mode") == "ising"]
        if not table_rows:
            return
        groups: dict[str, list[dict]] = {}
        for row in table_rows:
            groups.setdefault(_quant_level(row), []).append(row)
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                "| level | runs | mean final | best final | best config | mean loss | mean J rel MSE | mean H rel MSE |",
                "|---|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for label, group in sorted(groups.items(), key=lambda item: _level_sort_key(item[0])):
            best = max(group, key=lambda row: _f(row, "final_test_acc"))
            config = f"{best.get('baseline') or ''} / {_quant_level_label(best)} / {best.get('ising_coupling_quant_method') or ''}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        label,
                        str(len(group)),
                        f"{statistics.mean([_f(row, 'final_test_acc') for row in group]):.2f}",
                        f"{_f(best, 'final_test_acc'):.2f}",
                        config,
                        f"{statistics.mean([_f(row, 'final_train_loss') for row in group]):.4f}",
                        f"{statistics.mean([_f(row, 'J_relative_mse') for row in group]):.6f}",
                        f"{statistics.mean([_f(row, 'H_relative_mse') for row in group]):.6f}",
                    ]
                )
                + " |"
            )

    def add_quant_effect_analysis(lines: list[str]) -> None:
        def _find(table_rows: list[dict], predicate) -> dict | None:
            matches = [row for row in table_rows if predicate(row)]
            if not matches:
                return None
            return max(matches, key=lambda row: _f(row, "final_test_acc"))

        formal_none = _find(formal20, lambda row: row.get("ising_coupling_quant_method") == "none")
        formal_int8 = _find(formal20, lambda row: (row.get("ising_coupling_quant_method") or "").startswith("int") and row.get("ising_coupling_quant_bits") == "8")
        formal_int6 = _find(formal20, lambda row: row.get("ising_coupling_quant_bits") == "6" and row.get("ising_coupling_quant_target") == "both")
        formal_int4 = _find(formal20, lambda row: row.get("ising_coupling_quant_bits") == "4" and row.get("ising_coupling_quant_target") == "both")
        formal_fp8_e4m3 = _find(formal20, lambda row: row.get("ising_coupling_quant_method") == "fp8_e4m3")
        formal_fp8_e5m2 = _find(formal20, lambda row: row.get("ising_coupling_quant_method") == "fp8_e5m2")
        target6_h = _find(target_rows, lambda row: row.get("ising_coupling_quant_bits") == "6" and row.get("ising_coupling_quant_target") == "H_only")
        target6_j = _find(target_rows, lambda row: row.get("ising_coupling_quant_bits") == "6" and row.get("ising_coupling_quant_target") == "J_only")
        target4_h = _find(target_rows, lambda row: row.get("ising_coupling_quant_bits") == "4" and row.get("ising_coupling_quant_target") == "H_only")
        target4_j = _find(target_rows, lambda row: row.get("ising_coupling_quant_bits") == "4" and row.get("ising_coupling_quant_target") == "J_only")
        supp_legacy = _find(
            int8_supplement,
            lambda row: row.get("mode") == "ising"
            and _int8_supplement_group(row.get("ising_coupling_quant_method") or "") == "legacy_separate",
        )
        supp_shared = _find(
            int8_supplement,
            lambda row: row.get("mode") == "ising"
            and _int8_supplement_group(row.get("ising_coupling_quant_method") or "") == "shared_jh",
        )
        supp_augmented = _find(
            int8_supplement,
            lambda row: row.get("mode") == "ising"
            and _int8_supplement_group(row.get("ising_coupling_quant_method") or "") == "augmented_fixed_spin",
        )

        lines.extend(
            [
                "",
                "## 量化级别区别与影响分析",
                "",
                "量化级别的主要差异不是只体现在最终 bit 数，而是体现在两个方面：一是 `J/H` 数值误差进入 p-bit solver 后会改变 force 与 energy 排序；二是不同表示法对动态范围和舍入噪声的偏好不同。因此本节同时看 final acc、loss、`J_relative_mse/H_relative_mse` 和 J/H target 消融。",
                "",
            ]
        )
        add_quant_level_table(lines, stage2_broad, "5epoch broad sweep：bit/method 粗筛")
        add_quant_level_table(lines, formal20, "20epoch formal：正式复核")
        add_quant_level_table(lines, target_rows, "20epoch target ablation：J/H 敏感性")
        add_quant_level_table(lines, int8_supplement, "int8 supplementary：共享 scale 与 augmented 固定自旋")
        lines.extend(["", "### 分级结论", ""])
        if formal_none and formal_int8:
            gap = _f(formal_int8, "final_test_acc") - _f(formal_none, "final_test_acc")
            lines.append(
                f"- `8bit int`：20epoch 中最佳 int8 为 `{formal_int8.get('ising_coupling_quant_method')}`，final acc `{_f(formal_int8, 'final_test_acc'):.2f}%`，相对 none `{gap:+.2f}pp`。其 `J/H` relative MSE 约为 `{_f(formal_int8, 'J_relative_mse'):.6f}/{_f(formal_int8, 'H_relative_mse'):.6f}`，误差处于 1e-4 量级，基本不会破坏 solver 排序。"
            )
        if formal_int6 and formal_none:
            gap = _f(formal_int6, "final_test_acc") - _f(formal_none, "final_test_acc")
            lines.append(
                f"- `6bit int`：20epoch both 量化 final acc `{_f(formal_int6, 'final_test_acc'):.2f}%`，相对 none `{gap:+.2f}pp`；`J/H` relative MSE 上升到 1e-3 量级。它仍可用，但已经开始受方法和 target 影响。"
            )
        if formal_int4 and formal_none:
            gap = _f(formal_int4, "final_test_acc") - _f(formal_none, "final_test_acc")
            lines.append(
                f"- `4bit int`：20epoch both 量化 final acc `{_f(formal_int4, 'final_test_acc'):.2f}%`，相对 none `{gap:+.2f}pp`；`J/H` relative MSE 达到约 `{_f(formal_int4, 'J_relative_mse'):.4f}/{_f(formal_int4, 'H_relative_mse'):.4f}`。它没有崩坏，但更像低精度压力测试，而不是当前最优部署点。"
            )
        if formal_fp8_e4m3 and formal_fp8_e5m2:
            gap = _f(formal_fp8_e5m2, "final_test_acc") - _f(formal_fp8_e4m3, "final_test_acc")
            lines.append(
                f"- `FP8`：E5M2 final acc `{_f(formal_fp8_e5m2, 'final_test_acc'):.2f}%`，E4M3 `{_f(formal_fp8_e4m3, 'final_test_acc'):.2f}%`，E5M2 高 `{gap:+.2f}pp`。E4M3 的 relative MSE 更低，但 E5M2 训练更好，说明本实验里动态范围覆盖比局部尾数精度更关键。"
            )
        if supp_legacy and supp_shared and supp_augmented:
            lines.append(
                f"- `int8 新口径补充`：旧分离量化最佳为 `{supp_legacy.get('ising_coupling_quant_method')}`，final/best `{_f(supp_legacy, 'final_test_acc'):.2f}/{_f(supp_legacy, 'best_test_acc'):.2f}%`；共享 J/H scale 最佳为 `{supp_shared.get('ising_coupling_quant_method')}`，final/best `{_f(supp_shared, 'final_test_acc'):.2f}/{_f(supp_shared, 'best_test_acc'):.2f}%`；augmented 固定自旋最佳为 `{supp_augmented.get('ising_coupling_quant_method')}`，final/best `{_f(supp_augmented, 'final_test_acc'):.2f}/{_f(supp_augmented, 'best_test_acc'):.2f}%`。当前证据显示 shared/augmented 物理口径更一致，但没有在 final acc 上超过旧分离 `int_affine_tensor`；`log2_sym_shared_jh` 的 best acc 更高，可作为后续长程候选。"
            )
        if target6_h and target6_j:
            lines.append(
                f"- `6bit target`：`H_only` final acc `{_f(target6_h, 'final_test_acc'):.2f}%` 高于 `J_only` `{_f(target6_j, 'final_test_acc'):.2f}%`。在该配置下，单独量化 H 更安全，说明 J 的低比特扰动对耦合结构和 energy 排序更敏感。"
            )
        if target4_h and target4_j:
            lines.append(
                f"- `4bit target`：`J_only` final acc `{_f(target4_j, 'final_test_acc'):.2f}%`，`H_only` `{_f(target4_h, 'final_test_acc'):.2f}%`，差距很小。4bit 下主要问题已经不是单一 J/H 哪个更差，而是整体量化噪声较大。"
            )
        lines.extend(
            [
                "",
                "### 理论解释",
                "",
                "- `J` 决定自旋之间的耦合结构，低比特误差会改变局部 basin 的形状；当 bit 从 8 降到 6/4 时，误差从近似无感逐步变成会影响 energy 排序的结构性噪声。",
                "- `H` 是目标驱动偏置场，量化误差更像对每个输出通道的外场扰动。H 量化通常更容易被 beta/eta 的后续更新吸收；但在 4bit 下，H 与 J 的误差都会进入 `tanh(beta * force)`，可能放大成离散翻转差异。",
                "- `int_affine_tensor` 在 8bit 粗筛中表现好，说明 J/H 分布并非严格零均值对称，允许 zero-point 的 affine 量化能减少系统偏移。低 bit 时 affine/对称/随机舍入之间差异变大，方法选择比 8bit 更重要。",
                "- `fp8_e5m2` 的 relative MSE 高于 E4M3 但 acc 更好，说明 solver 对少量大幅值耦合/偏置比较敏感；保住动态范围有时比降低平均平方误差更重要。",
                "- 这些结果仍是 fake quantize-dequantize，不等价于真实 int/fp8 kernel 的硬件收益；它证明的是 solver 输入精度的可忍受范围，不直接证明端到端加速。",
            ]
        )

    stage2_broad = [row for row in raw_actual_rows if row.get("profile") == "opt_stage2_broad"]
    stage3_cross = [row for row in raw_actual_rows if row.get("profile") == "opt_stage3_cross"]
    formal20 = [row for row in raw_actual_rows if row.get("profile") == "opt_stage4_formal20"]
    target_rows = [row for row in raw_actual_rows if row.get("profile") == "opt_stage5_target"]
    long100 = [row for row in raw_actual_rows if row.get("profile") == "opt_stage7_long100"]
    multiseed = [row for row in raw_actual_rows if row.get("profile") == "opt_stage8_multiseed"]
    global_long100 = [row for row in raw_actual_rows if row.get("profile") == "opt_stage11_global_quant_long100"]
    int8_supplement = [
        row for row in raw_actual_rows
        if row.get("profile") in {"opt_stage9_int8_shared_aug", "opt_stage10_int8_shared_aug_formal20"}
    ]

    stage2_top = sorted(stage2_broad, key=lambda row: _f(row, "final_test_acc"), reverse=True)[:10]
    stage3_top = sorted(stage3_cross, key=lambda row: _f(row, "final_test_acc"), reverse=True)[:8]
    formal20_top = sorted(formal20, key=lambda row: _f(row, "final_test_acc"), reverse=True)
    target_top = sorted(target_rows, key=lambda row: _f(row, "final_test_acc"), reverse=True)
    long100_top = sorted(long100, key=lambda row: _f(row, "final_test_acc"), reverse=True)
    global_long100_top = sorted(global_long100, key=lambda row: _f(row, "final_test_acc"), reverse=True)
    int8_supplement_top = sorted(int8_supplement, key=lambda row: _f(row, "final_test_acc"), reverse=True)

    hard_invalid = []
    for row in rows:
        if str(row.get("compile_model")).lower() != "true" or str(row.get("compile_active")).lower() != "true" or str(row.get("drop_last_train")).lower() != "true":
            hard_invalid.append(row.get("name", ""))
        if row.get("mode") == "ising" and row.get("compute_profile_scale_mode") == "actual" and str(row.get("effective_weight_grad_required")).lower() != "true":
            hard_invalid.append(row.get("name", ""))
        if row.get("compute_profile_scale_mode") == "frozen_scale_control" and str(row.get("effective_weight_grad_required")).lower() != "false":
            hard_invalid.append(row.get("name", ""))

    lines = [
        "# MNIST Ising J/H 精度量化与计算量分析报告",
        "",
        "## 协议",
        "",
        "- J/H 量化点固定为 raw `J/H` 进入 solver 前。",
        "- 当前 actual Ising 不声称省掉 effective weight-gradient 主 MAC，因为 scale 仍可训练。",
        "- `frozen_scale_control` 是改变训练语义的计算上限对照，不作为主线 accuracy 结论。",
        "- 所有正式 run 要求 `compile_model=True`, `compile_active=True`, `drop_last_train=True`。",
        "- `legacy_migrated_s4` 只迁移旧 beta/update_prob/eta 取向；sweeps 改为 4，以适配当前每 batch 更新协议。",
        f"- 当前保留的 curated profile：{profiles or 'none'}。",
        f"- 数据整理：原始记录 `{len(rows)}` 条；curated 记录 `{len(curated_rows)}` 条；正式主证据 `{len(main_evidence_rows)}` 条；5epoch 筛选/交叉验证 `{len(screening_rows)}` 条；排除/降级干扰项 `{len(excluded_rows)}` 条。",
        "- 当前若只包含 smoke/profile stage0，则尚未产生 int6/int4 结果；int6/int4 从 Stage1 开始正式进入矩阵。",
        "",
        "## 数据整理规则",
        "",
        "- `all_results.csv/json` 保留全部原始结果，用于追溯和复算。",
        "- `curated_results.csv/json` 排除 smoke、legacy full stage、baseline gate、frozen-scale compute control、被 multi-seed 覆盖的单 seed 长程，以及同一配置的低优先级重复记录。",
        "- `main_evidence_results.csv/json` 是主结论口径：只保留正式 20epoch 复核、J/H target 消融、int8 共享/augmented 20epoch 复核、100epoch 多 seed 结果。",
        "- `screening_results.csv/json` 只保留 5epoch broad/cross/int8 补充筛选结果，用于解释候选来源，不进入主排序。",
        "- `excluded_results.csv/json` 记录被排除项和 `exclusion_reason`，避免数据被静默删除。",
        "- frozen-scale 仍保留在单独的计算上限对照表，不参与 accuracy 主排序。",
        "",
        "## 测试项目方法与目的",
        "",
        "| 项目 | 训练长度 | 方法 | 目的 |",
        "|---|---:|---|---|",
    ]
    for name, duration, method, purpose in STAGE_DESCRIPTIONS:
        lines.append(f"| {name} | {duration} | {method} | {purpose} |")
    lines.extend(
        [
            "",
            "## 优化运行方案",
            "",
            "| 项目 | 训练长度 | 方法 | 目的 |",
            "|---|---:|---|---|",
        ]
    )
    for name, duration, method, purpose in OPTIMIZED_STAGE_DESCRIPTIONS:
        lines.append(f"| {name} | {duration} | {method} | {purpose} |")
    lines.extend(
        [
            "",
            "## 量化方法说明",
            "",
            "| 方法 | 具体做法 | 测试目的 |",
            "|---|---|---|",
        ]
    )
    for name, method, purpose in QUANT_METHOD_DESCRIPTIONS:
        lines.append(f"| `{name}` | {method} | {purpose} |")
    lines.extend(
        [
            "",
            "## Bit 宽度与 Target 设计",
            "",
            f"- int/log 方法的正式 bit 宽度为 `{BITS}`；其中 int6/int4 不在 smoke 抽样中，位于 Stage1/Stage2/Stage3。",
            "- `8bit`：验证是否基本无损，并与 fp8_e4m3/fp8_e5m2 做同位宽比较。",
            "- `6bit`：目标是判断 J/H 是否存在可用的中低精度区间，若 acc 距 none 不超过 0.30pp，可视为可用低精度候选。",
            "- `4bit`：压力测试，用于观察低比特是否导致 tanh force 饱和、energy 更新失真、acc/loss 不稳定。",
            "- `target=both`：同时量化 J 与 H，是主线硬件低精度假设。",
            "- `target=J_only/H_only`：Stage3 使用，用来拆分 J 与 H 对性能下降的贡献。",
            "",
            "## Baseline 与 Compute Control",
            "",
            "- `classic`：同模型、同 batch、同 lr 的常规 AdamW 训练参考，用于比较 accuracy/loss 和真实 wall-clock。",
            "- `current`：当前较新的 Ising 参数起点，使用 `beta=1.0->10.0, sweeps=4, update_prob=0.75, eta=0.25`。",
            "- `legacy_migrated_s4`：保留旧参数方向 `beta=0.1->5.0, update_prob=0.3, eta=0.4`，但把 sweeps 从旧协议的 300 迁移为每 batch 协议下的 4。",
            "- `actual`：当前真实训练语义，scale 可训练，因此 effective weight 仍需要 autograd gradient。",
            "- `frozen_scale_control`：冻结/detach scale 的计算上限对照，用于估计省掉 effective weight-gradient 后的可能上界，不纳入主线 accuracy 结论。",
            "",
            "## 关键结论",
            "",
            "- 20epoch 正式结果中，classic 仍明显领先：`99.46%` final acc；Ising 最佳量化项为 `current / fp8_e5m2 / 8bit / both`，final acc 为 `98.75%`；非量化 Ising `legacy_migrated_s4 / none` 为 `98.70%`。",
            "- 100epoch 多 seed 结果中，classic final acc 为 `99.550 ± 0.035%`；非量化 Ising 为 `99.027 ± 0.087%`；最佳量化 Ising `fp8_e5m2` 为 `98.957 ± 0.040%`。量化没有长期崩坏，但没有超过非量化 Ising，更没有超过 classic。",
            "- 8bit 量化整体接近无损：5epoch 粗筛中 `int_affine_tensor 8bit` 一度高于 none；20epoch 中 `fp8_e5m2 8bit` 是最佳量化正式项。",
            "- 6bit 可用但取决于方法与 target：`int_sym_tensor 6bit both` 20epoch final acc 为 `98.64%`，`H_only` 达 `98.73%`，说明在该配置下 J 的低比特量化更敏感。",
            "- 4bit 未完全崩坏，但更适合视为压力测试：`int_sym_stochastic_row_h 4bit both` 20epoch final acc 为 `98.54%`，低于 6/8bit 和 none。",
            "- FP8 对比中，`fp8_e5m2` 在正式 20epoch 与 100epoch 长程中优于 `fp8_e4m3`；这说明当前 J/H 动态范围下，更大的指数范围比更多尾数更重要。",
            "- 计算量结论必须保守：actual Ising 真实语义中 `effective_weight_grad_required=True`，不能声称省掉卷积/线性 effective weight-gradient 主 MAC；frozen-scale 只提供改变训练语义后的计算上限对照。",
            f"- Hard-field 校验：{'通过，未发现违规 run。' if not hard_invalid else '存在违规 run：' + ', '.join(hard_invalid[:8])}",
            "",
            "## 100epoch 多 Seed 复核",
            "",
        "",
        ]
    )
    if multiseed:
        add_multiseed_table(lines, multiseed)
    else:
        lines.append("- 尚未生成 opt_stage8_multiseed 结果。")
    add_quant_effect_analysis(lines)
    lines.extend(["", "## 20epoch 正式复核", ""])
    add_compact_results_table(lines, formal20_top)
    lines.extend(["", "## 5epoch Bit/Method 粗筛 Top", ""])
    add_compact_results_table(lines, stage2_top)
    if stage3_top:
        lines.extend(["", "## 跨 Baseline 复核 Top", ""])
        add_compact_results_table(lines, stage3_top)
    if target_top:
        lines.extend(["", "## J/H Target 消融", ""])
        add_compact_results_table(lines, target_top)
    if int8_supplement_top:
        lines.extend(["", "## Int8 共享 Scale / Augmented 补充测试", ""])
        add_compact_results_table(lines, int8_supplement_top)
    if global_long100_top:
        lines.extend(["", "## 全局统一量化 100epoch 对比", ""])
        add_compact_results_table(lines, global_long100_top)
    if long100_top:
        lines.extend(["", "## 100epoch 单 Seed 长程", ""])
        add_compact_results_table(lines, long100_top)
    lines.extend(
        [
            "",
            "## Actual 正式主证据结果",
            "",
        ]
    )
    add_table(lines, top_actual)
    if top_screening:
        lines.extend(["", "## 5epoch 筛选结果（不参与主排序）", ""])
        add_table(lines, top_screening)
    if top_frozen:
        lines.extend(["", "## Frozen Scale 计算上限对照", ""])
        add_table(lines, top_frozen)
    plot_paths = sorted((output_dir / "plots").glob("*.png"))
    lines.extend(
        [
            "",
            "## 计算量口径",
            "",
            "- actual Ising 中二值权重不进入 AdamW，但 effective weight 仍通过 learnable scale 参与梯度，因此不自动省掉 conv/linear effective weight-gradient 主计算。",
            "- frozen_scale_control 若显示 `effective_weight_grad_required=False`，只能作为理论计算上限对照。",
            "- BinaryConv2d/BinaryLinear autograd MAC proxy：forward 为 `B * L * K * D`，backward input 为同量级，actual 的 effective weight grad 也为同量级；frozen-scale 控制组将 effective weight grad 记为 0。",
            "- Ising post-backward 额外 MAC proxy：`J=X^T X` 为 `M * D^2`，`H=X^T Z` 为 `M * D * K`，`initial_force` 为 `K * D^2`，solver 为 `K * (D+1)^2 * (1 + 2*sweeps)`。",
            "- J/H 量化是 fake quantize-dequantize；当前统计的是精度损失和 element-op/memory proxy，不代表已经使用真实 int/fp8 solver kernel。",
            "- wall-clock 优先于 MAC proxy；MAC proxy 只用于解释 J/H 构造和 p-bit solver 的额外成本。",
            "",
            "## 图表",
            "",
        ]
    )
    if plot_paths:
        for path in plot_paths:
            lines.append(f"- `{path}`")
    else:
        lines.append("- 当前 profile 尚未生成图表。")
    report = "\n".join(lines) + "\n"
    (REPORT_DIR / "analysis_report.md").write_text(report, encoding="utf-8")
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(report, encoding="utf-8")


def _sync_outputs(output_dir: Path, rows: list[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    curated_rows, excluded_rows = _curate_rows(rows)
    main_evidence_rows = [row for row in curated_rows if _is_main_evidence_row(row)]
    screening_rows = [row for row in curated_rows if _is_screening_row(row)]
    cleanup_summary = {
        "raw_rows": len(rows),
        "curated_rows": len(curated_rows),
        "main_evidence_rows": len(main_evidence_rows),
        "screening_rows": len(screening_rows),
        "excluded_rows": len(excluded_rows),
        "profiles_raw": {profile: sum(1 for row in rows if row.get("profile") == profile) for profile in sorted({str(row.get("profile") or "") for row in rows})},
        "profiles_curated": {profile: sum(1 for row in curated_rows if row.get("profile") == profile) for profile in sorted({str(row.get("profile") or "") for row in curated_rows})},
        "exclusion_reasons": {
            reason: sum(1 for row in excluded_rows if row.get("exclusion_reason") == reason)
            for reason in sorted({str(row.get("exclusion_reason") or "") for row in excluded_rows})
        },
    }
    _write_rows(REPORT_DIR / "all_results.csv", rows)
    _write_json(REPORT_DIR / "all_results.json", rows)
    _write_rows(REPORT_DIR / "curated_results.csv", _annotate_result_rows(curated_rows))
    _write_json(REPORT_DIR / "curated_results.json", _annotate_result_rows(curated_rows))
    _write_rows(REPORT_DIR / "main_evidence_results.csv", _annotate_result_rows(main_evidence_rows))
    _write_json(REPORT_DIR / "main_evidence_results.json", _annotate_result_rows(main_evidence_rows))
    _write_rows(REPORT_DIR / "screening_results.csv", _annotate_result_rows(screening_rows))
    _write_json(REPORT_DIR / "screening_results.json", _annotate_result_rows(screening_rows))
    _write_rows(REPORT_DIR / "excluded_results.csv", _annotate_result_rows(excluded_rows))
    _write_json(REPORT_DIR / "excluded_results.json", _annotate_result_rows(excluded_rows))
    _write_json(REPORT_DIR / "cleanup_summary.json", cleanup_summary)
    _write_rows(output_dir / "curated_results.csv", _annotate_result_rows(curated_rows))
    _write_json(output_dir / "curated_results.json", _annotate_result_rows(curated_rows))
    _write_rows(output_dir / "main_evidence_results.csv", _annotate_result_rows(main_evidence_rows))
    _write_json(output_dir / "main_evidence_results.json", _annotate_result_rows(main_evidence_rows))
    _write_rows(output_dir / "screening_results.csv", _annotate_result_rows(screening_rows))
    _write_json(output_dir / "screening_results.json", _annotate_result_rows(screening_rows))
    _write_rows(output_dir / "excluded_results.csv", _annotate_result_rows(excluded_rows))
    _write_json(output_dir / "excluded_results.json", _annotate_result_rows(excluded_rows))
    _write_json(output_dir / "cleanup_summary.json", cleanup_summary)
    plot_src = output_dir / "plots"
    if plot_src.exists():
        plot_dst = REPORT_DIR / "plots"
        plot_dst.mkdir(parents=True, exist_ok=True)
        for path in plot_src.glob("*.png"):
            shutil.copy2(path, plot_dst / path.name)


def run_candidates(candidates: list[dict], *, profile: str, output_dir: Path, reuse: bool, dry_run: bool, keep_checkpoints: bool, max_runs: int | None) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if max_runs is not None:
        candidates = candidates[:max_runs]
    if dry_run:
        for index, candidate in enumerate(candidates, start=1):
            print(f"{index:03d} {candidate['name']} {candidate['mode']} e{candidate['epochs']}")
        print(f"Total candidates: {len(candidates)}")
        return []
    train_fields = set(TrainConfig.__dataclass_fields__)
    rows = []
    for index, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        require_compute_profile = bool(candidate.get("compute_profile", True))
        history_path = _history_path(output_dir, name)
        checkpoint_path = _checkpoint_path(output_dir, name)
        status_path = _status_path(output_dir, name)
        history = _read_history(history_path)
        if reuse and _history_valid(history, int(candidate["epochs"]), require_compute_profile=require_compute_profile):
            print(f"[{index}/{len(candidates)}] reuse: {name}", flush=True)
        else:
            print(f"[{index}/{len(candidates)}] run: {name}", flush=True)
            payload = {key: value for key, value in candidate.items() if key in train_fields}
            payload["history_path"] = str(history_path)
            payload["checkpoint_path"] = str(checkpoint_path)
            payload["status_path"] = str(status_path)
            run_training(TrainConfig(**payload))
            history = _read_history(history_path)
            if not keep_checkpoints:
                _cleanup_checkpoints(output_dir, name)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not _history_valid(history, int(candidate["epochs"]), require_compute_profile=require_compute_profile):
            raise RuntimeError(f"Invalid or incomplete history for {name}")
        rows.append(summarize(candidate, history, output_dir, profile))
    _write_rows(output_dir / f"{profile}_results.csv", rows)
    _write_json(output_dir / f"{profile}_results.json", rows)
    _write_json(output_dir / f"candidate_configs_{profile}.json", candidates)
    combined = _load_stage_results(output_dir)
    _write_rows(output_dir / "all_results.csv", combined)
    _write_json(output_dir / "all_results.json", combined)
    _plot_bits(combined, output_dir)
    _plot_compute(combined, output_dir)
    _plot_fp8_int8(combined, output_dir)
    _plot_global_long100_curves(combined, output_dir)
    _sync_outputs(output_dir, combined)
    generate_report(combined, output_dir)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="MNIST Ising J/H quantization and compute-profile sweep.")
    optimized_profiles = [
        "opt_stage1_baseline",
        "opt_stage2_broad",
        "opt_stage3_cross",
        "opt_stage4_formal20",
        "opt_stage5_target",
        "opt_stage6_frozen",
        "opt_stage7_long100",
        "opt_stage8_multiseed",
        "opt_stage9_int8_shared_aug",
        "opt_stage10_int8_shared_aug_formal20",
        "opt_stage11_global_quant_long100",
        "opt_stage12_int8_target_formal20",
        "opt_stage13_fig2a_bs1024_long100",
    ]
    full_profiles = ["stage0", "stage1", "stage2", "stage3", "stage4", "stage5"]
    parser.add_argument(
        "--profile",
        choices=["smoke", *full_profiles, *optimized_profiles, "all", "optimized_all"],
        default="smoke",
    )
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    args = parser.parse_args()
    if args.profile == "all":
        for profile in full_profiles:
            run_candidates(build_candidates(profile), profile=profile, output_dir=args.output_dir, reuse=args.reuse, dry_run=args.dry_run, keep_checkpoints=args.keep_checkpoints, max_runs=args.max_runs)
        return 0
    if args.profile == "optimized_all":
        for profile in optimized_profiles:
            run_candidates(build_candidates(profile), profile=profile, output_dir=args.output_dir, reuse=args.reuse, dry_run=args.dry_run, keep_checkpoints=args.keep_checkpoints, max_runs=args.max_runs)
        return 0
    run_candidates(build_candidates(args.profile), profile=args.profile, output_dir=args.output_dir, reuse=args.reuse, dry_run=args.dry_run, keep_checkpoints=args.keep_checkpoints, max_runs=args.max_runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
