import math
from dataclasses import dataclass

import torch

from models.bnn import BinaryConv2d, BinaryLinear
from solver.hybrid_optimizer import BinaryUpdateSnapshot
from training_state import capture_rng_state, restore_rng_state


def isolated_loss(model, criterion, data, target) -> float:
    training_flags = tuple((module, module.training) for module in model.modules())
    binary_caches = tuple(
        (module, module._fixed_weight)
        for module in model.modules()
        if isinstance(module, (BinaryConv2d, BinaryLinear))
    )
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
            for module, fixed_weight in binary_caches:
                module._fixed_weight = fixed_weight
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
            if isinstance(module, (BinaryConv2d, BinaryLinear)):
                training = module.training
                module.train()
                module.training = training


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

    @classmethod
    def _updated_sum(cls, total: float, value: float) -> float:
        updated = total + cls._finite_delta(value)
        if not math.isfinite(updated):
            raise ValueError("running loss delta sum must be finite")
        return updated

    def add_current(self, value: float) -> None:
        self.current_sum = self._updated_sum(self.current_sum, value)
        self.current_count += 1

    def add_next(self, value: float) -> None:
        self.next_sum = self._updated_sum(self.next_sum, value)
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
