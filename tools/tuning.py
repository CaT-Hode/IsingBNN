from __future__ import annotations

import json
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data_pipeline import build_datasets
from main import build_criterion
from models.bnn import MNISTTinyCNN
from solver.cuda_ising import PBitCUDAIsingMachine
from solver.hybrid_optimizer import DynamicTargetQUBOOptimizer
from training import evaluate_model, get_device


def _progress_kwargs(*, leave: bool = True) -> dict:
    return {
        "leave": leave,
        "dynamic_ncols": True,
        "ascii": True,
        "mininterval": 2.0,
        "maxinterval": 5.0,
    }


def _evaluate_params(num_sweeps, update_prob, eta, train_loader, test_loader, device):
    model = MNISTTinyCNN(num_classes=10).to(device)
    ising_solver = PBitCUDAIsingMachine(
        num_sweeps=num_sweeps,
        beta_init=0.1,
        beta_final=5.0,
        update_prob=update_prob,
        device=device,
    )
    ising_optimizer = DynamicTargetQUBOOptimizer(model, ising_solver, eta=eta)

    binary_params = set()
    for module in model.modules():
        if "Binary" in str(type(module)):
            for parameter in module.parameters():
                binary_params.add(parameter)
    fp32_params = [parameter for parameter in model.parameters() if parameter not in binary_params]
    adam_optimizer = optim.Adam(fp32_params, lr=0.005)
    criterion = build_criterion()

    for _ in range(2):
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


def run_tuning(output_path: str = "tuning_results.json", data_dir: str = "./data", batch_size: int = 64, num_workers: int = 2):
    device = get_device()
    print(f"Using device: {device}")
    print("Loading datasets for tuning (using subset for speed)...")

    full_train_dataset, test_dataset = build_datasets("mnist", data_dir=data_dir)
    train_dataset = Subset(full_train_dataset, list(range(2048)))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False, num_workers=num_workers)

    sweeps_list = [50, 150]
    update_prob_list = [0.1, 0.3, 0.5]
    eta_list = [0.1, 0.2]

    combinations = [(sweeps, prob, eta) for sweeps in sweeps_list for prob in update_prob_list for eta in eta_list]
    results = []
    best_result = None

    print(f"Starting Grid Search ({len(combinations)} combinations)...")
    for sweeps, prob, eta in tqdm(combinations, desc="Tuning", **_progress_kwargs(leave=True)):
        start_time = time.time()
        accuracy = _evaluate_params(sweeps, prob, eta, train_loader, test_loader, device)
        result = {
            "num_sweeps": sweeps,
            "update_prob": prob,
            "eta": eta,
            "accuracy": accuracy,
            "duration": round(time.time() - start_time, 2),
        }
        results.append(result)
        if best_result is None or result["accuracy"] > best_result["accuracy"]:
            best_result = result

    payload = {"history": results, "best": best_result}
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)

    print("Search Completed.")
    print(f"Best Accuracy: {best_result['accuracy']:.2f}%")
    print(f"Optimal Parameters: {best_result}")
    print(f"Results saved to {output_path}")
