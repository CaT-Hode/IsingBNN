# MNIST INT8 Update Probability / Acceptance Sweep (50 Epoch)

## Protocol

- Dataset/model: MNIST / `mnist_tiny_cnn`.
- Quantized Ising: `int_sym_augmented`, 8-bit, target=`both`.
- Fixed annealing point: `sweeps=4`, `beta_init=0.1`, `beta_init_end=0.3`, `beta_final=10`, `cosine_epoch`.
- Swept variable: `ising_update_prob`, interpreted here as update/acceptance probability. Includes 100%.
- Training: 50 epochs, seed=2026, batch size=1024, `compile_model=True`.

## Summary

- Best final accuracy: p=25% with final=98.55%, best=98.63%.

| p (%) | final acc | best acc | AUC | epoch to 98.5 | tail5 std | final loss | expected stale after 4 sweeps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 98.55 | 98.63 | 4850.11 | 37 | 0.038 | 0.1176 | 31.64% |
| 30 | 98.49 | 98.52 | 4856.58 | 44 | 0.021 | 0.1244 | 24.01% |
| 50 | 98.43 | 98.50 | 4850.55 | 42 | 0.055 | 0.1269 | 6.25% |
| 75 | 98.36 | 98.45 | 4828.72 |  | 0.022 | 0.1201 | 0.39% |
| 100 | 98.19 | 98.45 | 4846.31 |  | 0.087 | 0.1262 | 0.00% |

## Outputs

- `outputs\experiments\mnist_int8_update_prob_sweep50_bs1024\all_results.csv`
- `outputs\experiments\mnist_int8_update_prob_sweep50_bs1024\epoch_curves.csv`
- `outputs\experiments\mnist_int8_update_prob_sweep50_bs1024\plots`
- `outputs\consolidated\mnist_int8_update_prob_sweep50_bs1024\priority_results.csv`
