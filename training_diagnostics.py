import math
from dataclasses import dataclass

import torch

from solver.hybrid_optimizer import BinaryUpdateSnapshot
from training_state import capture_rng_state, restore_rng_state


def isolated_loss(model, criterion, data, target) -> float:
    training_flags = tuple((module, module.training) for module in model.modules())
    rng_state = capture_rng_state()
    try:
        model.eval()
        with torch.inference_mode():
            return float(criterion(model(data), target).item())
    finally:
        try:
            model.train()
            for module, training in training_flags:
                module.training = training
        finally:
            restore_rng_state(rng_state)


def apply_snapshot(
    model,
    snapshot: BinaryUpdateSnapshot,
    *,
    use_old: bool,
) -> None:
    modules = dict(model.named_modules())
    with torch.no_grad():
        for update in snapshot.layers:
            module = modules[update.name]
            source = update.old_weight if use_old else update.new_weight
            module.weight.copy_(source)


@dataclass(slots=True)
class LossDeltaTracker:
    current_sum: float = 0.0
    current_count: int = 0
    next_sum: float = 0.0
    next_count: int = 0

    @staticmethod
    def _finite_delta(value: float) -> float:
        delta = float(value)
        if not math.isfinite(delta):
            raise ValueError("loss delta must be finite")
        return delta

    def add_current(self, value: float) -> None:
        self.current_sum += self._finite_delta(value)
        self.current_count += 1

    def add_next(self, value: float) -> None:
        self.next_sum += self._finite_delta(value)
        self.next_count += 1

    @staticmethod
    def _mean(total: float, count: int) -> float | None:
        return float(total / count) if count else None

    def summary(self) -> dict[str, float | int | None]:
        return {
            "current_batch_loss_delta": self._mean(
                self.current_sum, self.current_count
            ),
            "current_batch_count": int(self.current_count),
            "next_batch_loss_delta": self._mean(self.next_sum, self.next_count),
            "next_batch_count": int(self.next_count),
        }
