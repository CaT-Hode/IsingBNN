# CIFAR-10 Shallow-Wide Ising BNN: Formal 50-Epoch Report

Date: 2026-07-15  
Branch: `codex/cifar-shallow-wide-ising`

## Executive summary

The shallow-wide BNN completed the prescribed Phase 0/1/2/3 workflow with deterministic, resumable artifacts. Phase 3 contains exactly 12 matched rows for seeds 2026, 2027, and 2028, with zero failures. The deployment-shaped low-sweep accumulator INT8 cohort reaches **63.33% mean accuracy**, above the 62.04% absolute target, but the Classic-minus-Ising gap is **19.92 percentage points**, so the stricter gap target of at most 8 pp is not met.

The most useful result is that the 4-bit accumulator improves whole-`J_aug` INT8 accuracy by **0.893 pp** over the no-accumulator control, while removing INT8 quantization in the otherwise identical complete-`J_aug` reference improves accuracy by **1.91 pp**. This isolates both effects without changing the model, seeds, schedule, stage-wise alternating updates, or parallel probabilistic pSA path.

## 1. Architecture and hardware contract

`CIFARShallowWideBNN` uses widths `[32, 64, 112]`, eight binary 3x3 convolutions, 269,568 binary weights, and 284,464 total parameters. The model stayed within the parameter-matched budget and passed the Phase 0 contract gate.

Every Ising case constructs the complete fixed-spin augmented matrix `J_aug`. Hardware-shaped rows apply exactly one whole-`J_aug` symmetric INT8 quantization. The software reference disables quantization but keeps the same complete matrix. The persistent accumulator is signed 4-bit state stored as `torch.int8` in `[-7, 7]`; changed binary weights reset their corresponding state. Stage-wise alternating updates and probabilistic parallel pSA are preserved. No Metropolis acceptance, serial proposal acceptance, split `J/H` quantization, or second accumulator decay path is used.

## 2. Phase 0 contract and memory gate

Phase 0 completed 3/3 cases with zero failures and `phase0_gate_passed=true`. The model contract was eight binary convolutions and 284,464 parameters. Peak reserved memory was 31.28% of the 16,375.5 MiB device capacity (5,122 MiB), below the 90% gate. The two Ising rows each recorded 199,347,296 complete `J_aug` elements and the same number of INT8 quantized element operations.

## 3. Phase 1 selection

The exact 11-row Phase 1 screen selected:

```text
update_prob = 0.75
sweeps       = 4
accumulator_mu = 0.25
```

Selection basis was deterministic low-sweep INT8 ranking. Loss ranking was disabled because the all-or-none observation requirement was not satisfied across candidates. Phase 1 results SHA-256 was `40ac822ee880dcecc2dbc1fb63c72f97416f1d5b5443a9804abd6494d20b456a`, with source fingerprint `1d0dee1b8153ffe3a6f87c705caf5a39411f012f91fa02d7b4c6b6f3819a9525`.

## 4. Phase 2 matched confirmation

Phase 2 completed 12/12 rows with seeds 2026/2027/2028 and zero failures. Mean final accuracies were:

| Variant | Mean accuracy |
|---|---:|
| Classic | 79.48% |
| INT8 no accumulator, 4 sweeps | 58.8567% |
| INT8 4-bit accumulator, 4 sweeps | 58.6267% |
| INT8 4-bit accumulator, 100 sweeps | 56.8267% |

The exact high-sweep gate was false for all three routes: AUC relative gain was -1.8936%, final accuracy gain was -1.80 pp, and the Hamming/loss route failed its threshold. Therefore Phase 3 correctly contains no 100-sweep cohort. Phase 2 results SHA-256 was `aa9aca733171230e9d53989a0a9124884e78bd0ac4a90f87e430453a5aaf905a`.

## 5. Phase 3 formal 50-epoch results

All 12 rows are complete, finite, fingerprint-valid, and matched by seed. Ising rows contain complete `J_aug` evidence; INT8 rows report whole-matrix quantized element operations, while unquantized rows report zero quantized operations.

| Seed | Classic | INT8 no-acc | INT8 accumulator | Unquantized accumulator |
|---:|---:|---:|---:|---:|
| 2026 | 82.55% | 62.89% | 63.75% | 65.16% |
| 2027 | 83.16% | 61.77% | 63.69% | 65.51% |
| 2028 | 84.04% | 62.65% | 62.55% | 65.05% |
| **Mean** | **83.25%** | **62.4367%** | **63.3300%** | **65.2400%** |

Derived paired effects:

- Classic-minus-accumulator gap: **19.92 pp** mean; per seed 18.80, 19.47, and 21.49 pp.
- Accumulator-minus-no-accumulator INT8 delta: **+0.8933 pp** mean.
- Unquantized-minus-INT8 accumulator delta: **+1.9100 pp** mean.
- The absolute accuracy condition passes: 63.33% >= 62.04%.
- The gap condition fails: 19.92 pp > 8.0 pp.

The formal conclusion is therefore **partial success**: the shallow-wide network plus accumulator recovers the requested absolute-accuracy floor, but not parity with Classic training.

## 6. Optimization and diagnostic evidence

The low-sweep accumulator INT8 cohort has mean accuracy AUC 2680.75, mean worst-tail accuracy 52.69%, mean late-drop 15.14 pp, mean accepted-Hamming rate 0.00421, and mean time per sweep 16.66 ms. The no-accumulator control has mean AUC 2739.62, worst-tail 60.76%, late-drop 3.86 pp, accepted-Hamming 0.00450, and 15.53 ms per sweep. The unquantized accumulator reference has mean AUC 2911.29, worst-tail 64.07%, late-drop 1.94 pp, and 14.90 ms per sweep.

These diagnostics indicate that the accumulator improves endpoint accuracy but does not eliminate late-stage instability. The unquantized reference shows that whole-matrix INT8 quantization remains a material source of error even after the accumulator is enabled.

Peak reserved memory across formal rows was at most 6,870 MiB, below half of the 16,375.5 MiB device capacity. These are measured PyTorch/CUDA timings, not chip latency.

## 7. Projected p-bit hardware sensitivity

Projected hardware time is reported as a model, not as a measurement:

```text
T = calls * (J_aug_bytes / bandwidth + ceil(K / parallel_channels)
            * sweeps * sweep_latency)
```

For the formal shallow-wide rows, the recorded complete-`J_aug` logical footprint is 613,133,976,000 elements. The sensitivity is monotonic: doubling bandwidth halves the matrix-load term; doubling sweep latency doubles the solve term; increasing parallel output channels reduces the number of waves. The deployment recommendation is therefore the selected 4-sweep INT8 cohort, while the unquantized case remains a software reference.

| Sweep latency | Bandwidth | Parallel output channels | Interpretation |
|---:|---:|---:|---|
| 1 ns | 1024 GB/s | 112 | optimistic lower-bound reference |
| 10 ns | 256 GB/s | 64 | central sensitivity point |
| 100 ns | 64 GB/s | 16 | conservative stress point |

The grid is intentionally labeled as a sensitivity analysis. It must not be presented as measured VCMA-MTJ silicon latency.

## 8. Provenance and reproducibility

- Phase 3 results SHA-256: `232405d49b44b4b98fd04f9f0f3e11a8f8a96eacec287dbfe535a077314ac817`.
- Phase 3 source fingerprint: `e1f3ba8303514e901cc5d3187ee17bc723997aedbe109b21a100c98973cf35ec`.
- Phase 2 input results SHA-256: `aa9aca733171230e9d53989a0a9124884e78bd0ac4a90f87e430453a5aaf905a`.
- Seeds: 2026, 2027, 2028.
- Phase 3 command:

```powershell
& '.venv\Scripts\python.exe' -m tools.cifar_shallow_wide_experiments `
  --phase phase3 --epochs 50 --seeds 2026 2027 2028 `
  --selection-input outputs/cifar_shallow_wide_ising/phase2 `
  --output-dir outputs/cifar_shallow_wide_ising/phase3
```

- Immutable legacy formal50 SHA-256 remains:
  `3965938B887220C964F1871B837E85E3F67794AF72DD27AC2E1D9A52C34EAE97`.

## 9. Limitations and next steps

The 19.92 pp gap is still dominated by the stochastic Ising update path rather than by the shallow-wide model capacity: Classic reaches 83.25%, while the best deployable Ising cohort reaches 63.33%. The accumulator helps, but the improvement is smaller than the INT8 quantization penalty. Future work should focus on residual-field calibration, quantization-aware training, and schedule/target stabilization while preserving whole-`J_aug` quantization and pSA parallelism. The unquantized and 100-sweep cases are references, not deployment recommendations.
