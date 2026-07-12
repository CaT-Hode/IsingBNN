# Ising Training Modernization: 50-Epoch Three-Seed Report

## Scope

This report validates the hardware-aligned Ising training refactor on MNIST and CIFAR-10. Every aggregate uses seeds 2026, 2027, and 2028 over 50 epochs.

Compared variants:

1. `classic`: conventional training.
2. `ising_channel_rms_all_layers`: whole-`J_aug` INT8 quantization and per-channel EMA-RMS targets, with all binary layers updated every batch and no Hamming penalty.
3. `ising_modernized`: whole-`J_aug` INT8 quantization, per-channel EMA-RMS targets, normalized Hamming trust region (`gamma=0.1`), and stage-wise alternating updates.

The pSA proposal and probabilistic parallel update mask are unchanged. No Metropolis acceptance is used.

Raw outputs are under `outputs/modernized_ising_comparison/formal50/`.

## Accuracy

| Dataset | Variant | Final accuracy, mean ± std | Best accuracy mean | Gap vs classic |
|---|---|---:|---:|---:|
| MNIST | Classic | 99.40 ± 0.04% | 99.42% | — |
| MNIST | Channel-RMS, all layers | 98.47 ± 0.04% | 98.58% | -0.93 pp |
| MNIST | Modernized | 98.54 ± 0.07% | 98.59% | -0.86 pp |
| CIFAR-10 | Classic | 81.18 ± 0.66% | 81.23% | — |
| CIFAR-10 | Channel-RMS, all layers | 62.38 ± 0.95% | 62.38% | -18.80 pp |
| CIFAR-10 | Modernized | 61.83 ± 0.70% | 62.59% | -19.34 pp |

The modernized path gives a small MNIST final-accuracy improvement of 0.07 pp over the all-layer Ising control. On CIFAR-10, its mean best accuracy is 0.21 pp higher, but its mean final accuracy is 0.54 pp lower. The current implementation therefore does not establish a CIFAR-10 accuracy improvement.

The 3-epoch smoke run showed a much larger apparent CIFAR-10 advantage for stage-wise training. The 50-epoch result reverses that final-accuracy ordering, demonstrating that short-run accuracy is not a reliable selection metric for this problem.

## Stability

| Dataset | Variant | Mean max second-half drop |
|---|---|---:|
| MNIST | Classic | 0.64 pp |
| MNIST | Channel-RMS, all layers | 0.56 pp |
| MNIST | Modernized | 0.56 pp |
| CIFAR-10 | Classic | 6.74 pp |
| CIFAR-10 | Channel-RMS, all layers | 17.97 pp |
| CIFAR-10 | Modernized | 7.57 pp |

Stage-wise alternating reduces the CIFAR-10 late-drop metric by 57.9% relative to the all-layer Ising control. One all-layer seed temporarily fell to 24.94% at epoch 28 before recovering. The modernized runs avoid a drop of that magnitude. Stability, rather than final mean accuracy, is the strongest current algorithmic result.

## Runtime

| Dataset | Variant | Mean epoch time | Mean Ising time per epoch |
|---|---|---:|---:|
| MNIST | Classic | 16.55 s | 0.00 s |
| MNIST | Channel-RMS, all layers | 18.03 s | 3.54 s |
| MNIST | Modernized | 18.63 s | 1.30 s |
| CIFAR-10 | Classic | 26.72 s | 0.00 s |
| CIFAR-10 | Channel-RMS, all layers | 49.16 s | 26.83 s |
| CIFAR-10 | Modernized | 31.44 s | 9.22 s |

Stage-wise alternating reduces measured Ising-step time by 63.3% on MNIST and 65.6% on CIFAR-10. CIFAR-10 total epoch time falls by 36.0%, from 49.16 s to 31.44 s. The modernized CIFAR-10 path is still 17.7% slower than classic software training, so these measurements do not yet support an end-to-end software speedup claim.

## Peak Allocated GPU Memory

| Dataset | Variant | Mean peak allocated memory |
|---|---|---:|
| MNIST | Classic | 751.73 MB |
| MNIST | Channel-RMS, all layers | 727.50 MB |
| MNIST | Modernized | 793.44 MB |
| CIFAR-10 | Classic | 1287.37 MB |
| CIFAR-10 | Channel-RMS, all layers | 1597.83 MB |
| CIFAR-10 | Modernized | 1985.12 MB |

The modernized path does not reduce measured PyTorch peak memory. Its CIFAR-10 peak is 24.2% higher than the all-layer control. This is consistent with the software path still materializing complete floating-point-backed `J_aug` tensors and with the largest active stage determining allocator peak. The result reinforces that low-bit memory benefits must be described as a hardware/offload projection until packed integer residency is implemented and measured.

## Code and Architecture Outcome

- Activated the Hamming trust region by folding its linear term into `H` before augmentation.
- Replaced global gradient standard deviation with per-output-channel EMA-RMS targets.
- Added deterministic MNIST layer-wise and CIFAR-10 `layer1/layer2/layer3` alternating updates.
- Preserved complete `J_aug` construction and whole-matrix quantization.
- Preserved parallel pSA proposals and masks; no Metropolis stage was added.
- Removed split J/H quantization APIs, NumPy solver returns, shadow-binary code, unwired fixed-point code, unused `Z` hook storage, and dead compatibility configuration.
- Replaced phase-level CUDA synchronizations with deferred CUDA-event timing.
- Added chunked convolutional normal-equation accumulation.

The quantization implementation was reduced from a multi-path J/H compatibility layer to one whole-`J_aug` hardware contract. The complete test suite passes (`63 passed`).

## Recommended Next Experiment

Do not present the current CIFAR-10 result as an accuracy improvement. The next controlled study should separate the two new mathematical mechanisms:

1. `stage_wise=True, gamma=0`;
2. `stage_wise=True, gamma∈{0.02, 0.05, 0.1}`;
3. optionally use stage-dependent gamma, with a stronger penalty in `layer1` and weaker penalties in `layer3`.

Selection should use 20-epoch multi-seed accuracy AUC plus late-drop, not 3-epoch final accuracy. The existing result already establishes that stage-wise scheduling substantially improves stability and pSA software time; the unresolved question is whether the normalized Hamming field is too strong for late CIFAR-10 optimization.
