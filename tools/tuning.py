from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data_pipeline import build_datasets
from main import build_criterion, build_model, build_optimizers, resolve_learning_rate
from training import evaluate_model, get_device


def _progress_kwargs(*, leave: bool = True) -> dict:
    return {
        "leave": leave,
        "dynamic_ncols": True,
        "ascii": True,
        "mininterval": 2.0,
        "maxinterval": 5.0,
    }


def _build_tuning_components(
    *,
    num_sweeps: int,
    update_prob: float,
    eta: float,
    batch_size: int,
    device: torch.device,
    dataset: str = "mnist",
    model_variant: str = "mnist_tiny_cnn",
):
    model = build_model(dataset, device, model_variant=model_variant)
    lr = resolve_learning_rate(dataset, "ising", None, batch_size=batch_size)
    adam_optimizer, ising_optimizer = build_optimizers(
        model=model,
        mode="ising",
        lr=lr,
        ising_sweeps=num_sweeps,
        ising_beta_init=0.1,
        ising_beta_final=10.0,
        ising_beta_sweep_schedule="cosine",
        ising_update_prob=update_prob,
        ising_eta=eta,
        ising_gamma=0.1,
        ising_target_ema_decay=0.99,
        ising_target_rms_floor=1e-8,
        ising_target_step_rms_max=0.25,
        ising_stage_wise=True,
        ising_update_mode="probabilistic",
        ising_force_scale_mode="theoretical_bound",
        ising_coupling_quant_method="int_sym_augmented",
        ising_coupling_quant_bits=8,
        ising_accumulator_bits=0,
    )
    if ising_optimizer is not None and ising_optimizer.ising_solver.device != device:
        ising_optimizer.ising_solver.device = device
        ising_optimizer.ising_solver._refresh_betas()
    criterion = build_criterion()
    return model, adam_optimizer, ising_optimizer, criterion


def _evaluate_params(
    num_sweeps: int,
    update_prob: float,
    eta: float,
    train_loader,
    test_loader,
    device: torch.device,
    *,
    batch_size: int = 64,
    epochs: int = 2,
) -> float:
    model, adam_optimizer, ising_optimizer, criterion = _build_tuning_components(
        num_sweeps=num_sweeps,
        update_prob=update_prob,
        eta=eta,
        batch_size=batch_size,
        device=device,
    )

    for _ in range(epochs):
        model.train()
        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)
            adam_optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            adam_optimizer.step()
            ising_optimizer.step()

    return evaluate_model(model, test_loader, device)


def run_tuning(
    output_path: str = "outputs/tuning/tuning_results.json",
    data_dir: str = "./data",
    batch_size: int = 64,
    num_workers: int = 2,
    epochs: int = 2,
    seed: int = 2026,
):
    device = get_device()
    print(f"Using device: {device}")
    print(
        "Note: short-horizon subset tuning is a quick smoke screen only; "
        "formal hyperparameter selection requires multi-seed 20-50 epoch AUC and late-drop evaluation."
    )
    print("Loading datasets for tuning (using subset for speed)...")

    full_train_dataset, test_dataset = build_datasets("mnist", data_dir=data_dir)
    train_dataset = Subset(full_train_dataset, list(range(2048)))

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
    )
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False, num_workers=num_workers)

    sweeps_list = [4, 8]
    update_prob_list = [0.3, 0.5, 0.75]
    eta_list = [0.1, 0.2, 0.4]

    combinations = [
        (sweeps, prob, eta)
        for sweeps in sweeps_list
        for prob in update_prob_list
        for eta in eta_list
    ]
    results = []
    best_result = None

    print(f"Starting Whole-J_aug INT8 Low-Sweep Grid Search ({len(combinations)} combinations)...")
    for sweeps, prob, eta in tqdm(combinations, desc="Tuning", **_progress_kwargs(leave=True)):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        start_time = time.time()
        accuracy = _evaluate_params(
            sweeps,
            prob,
            eta,
            train_loader,
            test_loader,
            device,
            batch_size=batch_size,
            epochs=epochs,
        )
        result = {
            "num_sweeps": sweeps,
            "update_prob": prob,
            "eta": eta,
            "gamma": 0.1,
            "stage_wise": True,
            "coupling_quant_method": "int_sym_augmented",
            "coupling_quant_bits": 8,
            "accuracy": accuracy,
            "duration": round(time.time() - start_time, 2),
        }
        results.append(result)
        if best_result is None or result["accuracy"] > best_result["accuracy"]:
            best_result = result

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "whole_jaug_int8_low_sweep_direct_binary",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "history": results,
        "best": best_result,
    }
    destination.write_text(json.dumps(payload, indent=4), encoding="utf-8")

    print("Search Completed.")
    print(f"Best Accuracy: {best_result['accuracy']:.2f}%")
    print(f"Optimal Parameters: {best_result}")
    print(f"Results saved to {destination}")
