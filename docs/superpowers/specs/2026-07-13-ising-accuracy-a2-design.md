# Ising Accuracy A2 Design

## Objective

Improve MNIST and especially CIFAR-10 accuracy by correcting the scale of the
dynamic target and Hamming trust field without changing the hardware contract.
The implementation must preserve:

- complete fixed-spin `J_aug` construction;
- whole-`J_aug` INT8 quantization;
- parallel p-bit proposals and masked pSA updates;
- stage-wise alternating updates;
- no Metropolis acceptance stage.

The selected A2 outcome combines a corrected per-channel EMA-RMS target with a
residual-scaled Hamming field. The experiment is staged so that target step size
and trust strength remain separately identifiable.

## Verified Problem

The current target uses

```text
v_c <- rho v_c + (1-rho) E[g_c^2]
Z_tilde = Z_binary - eta * g / sqrt(v_c + 1e-8)
```

The `1e-8` is added in the second-moment domain, so the RMS divisor has a
`1e-4` floor. In the 50-epoch CIFAR-10 histories, 99.91% of saved divisor
statistics are within 0.1% of that floor. The intended per-channel scaling is
therefore mostly inactive.

The current trust field uses

```text
lambda = gamma * RMS(H)
H_prox = H - lambda * w_old
```

where `H` contains the reconstruction baseline `-2 J w_old` as well as the
gradient residual. Because `eta` decays with the learning rate while the
baseline remains, the trust penalty becomes progressively stronger relative to
the update-driving field.

## Target Normalization

Maintain the per-output-channel EMA of the raw gradient second moment:

```text
v_c <- rho v_c + (1-rho) mean(g_c^2)
rms_c = sqrt(v_c)
divisor_c = max(rms_c, rms_floor)
g_norm = g / divisor_c
```

`rms_floor` is defined in the RMS domain, not the variance domain. The initial
default is `1e-8`. The implementation records raw `rms_c` separately from the
clamped divisor so a floor-dominated run is visible.

The dynamic target is

```text
delta_Z = eta * g_norm
delta_Z <- channel_rms_clip(delta_Z, max_rms=target_step_rms_max)
Z_tilde = Z_binary - delta_Z
```

The clip rescales each output channel only when its target-step RMS exceeds the
configured maximum; it does not clip individual elements. The initial default
`target_step_rms_max=0.25` matches the largest eta in the planned calibration
and prevents isolated channels from exploding. `None` disables the clip only
for controlled tests; configured numeric values must be positive.

## Residual-Scaled Hamming Field

For each output channel, construct the gradient-driven field independently of
the reconstruction baseline:

```text
H_grad = H + 2 * (J @ w_old.T).T
lambda_c = gamma * RMS(H_grad_c)
H_prox_c = H_c - lambda_c * w_old_c
```

Shapes follow the existing batched convention: `H` and `w_old` are `[K,D]`,
`J` is `[D,D]`, and `lambda` is `[K,1]`. This makes trust strength decay with
the actual gradient residual and supports different output-channel scales.

The modified `H_prox` is folded into the complete fixed-spin `J_aug` before a
single whole-matrix quantization call. No J/H split quantization API is added.

## Unquantized Reference

Every decision-bearing A2 experiment includes a matched
`coupling_quant_method="none"` reference alongside the hardware-target
`int_sym_augmented/8-bit` case. Both cases still construct the same complete
fixed-spin `J_aug`; the reference bypasses only the numeric quantization step.
All other settings, seeds, data order, eta, gamma, stage schedule, and pSA
dynamics remain matched.

The unquantized case is a software upper-bound/reference, not a hardware
deployment claim. Reports must present the paired INT8-minus-unquantized delta
so target-update improvements are not confused with quantization loss.

## Diagnostics

The optimizer state and optional epoch diagnostics will expose:

- raw target RMS: mean/min/max by layer;
- clamped divisor RMS: mean/min/max and floor-hit rate;
- normalized gradient RMS;
- target-step RMS before and after clipping;
- per-layer effective residual gamma: mean/min/max;
- accepted solution Hamming distance from `w_old`;
- solver spin-flip rate and QUBO energy drop through the existing diagnostics.

Diagnostics are tensor reductions and must not alter solver decisions. Expensive
diagnostics remain interval-controlled.

## Configuration

Add only the controls needed for A2:

- `ising_target_rms_floor` (default `1e-8`);
- `ising_target_step_rms_max` (default `0.25`, optional `None`).

`ising_gamma` keeps its public name but its semantics become residual-scaled.
No compatibility mode for the old full-`H` scaling is retained. History records
must identify the semantics as `residual_rms`.

## Experiment Design

### Phase 0: correctness smoke

Use one seed and capped MNIST/CIFAR-10 batches. Verify finite loss, nonzero but
bounded Hamming updates, non-floor-dominated RMS statistics, and complete
`J_aug` INT8 quantization.

### Phase 1: eta calibration

Run CIFAR-10 for 20 epochs and seeds 2026, 2027, and 2028 with:

```text
gamma = 0
eta in {0.05, 0.10, 0.25}
stage_wise = true
quantization in {none, int_sym_augmented/8-bit}
```

Select using accuracy AUC first, then final accuracy, max late drop, worst-seed
accuracy, flip rate, and Hamming distance. Reject numerically unstable or frozen
runs even if one seed has high final accuracy.

### Phase 2: residual gamma calibration

Fix the selected eta and run:

```text
gamma in {0.02, 0.05, 0.10}
quantization in {none, int_sym_augmented/8-bit}
```

Include the Phase-1 `gamma=0` result as the control. The selected A2 setting must
improve stability without materially reducing AUC/final accuracy.

### Phase 3: formal confirmation

Run the selected A2 setting for 50 epochs and three seeds on MNIST and CIFAR-10.
Compare against the saved classic, all-layer Ising, and current modernized
formal50 results. Include matched unquantized and INT8 A2 cases. Do not
overwrite prior outputs.

## Success Criteria

The implementation gate requires:

- unit tests proving RMS-domain flooring, channel-RMS clipping, and the
  residual-field formula;
- tests proving complete `J_aug` construction and whole-`J_aug` quantization are
  unchanged;
- the full test suite passes;
- Phase-0 smoke runs complete without non-finite metrics.

The experiment gate requires:

- improved CIFAR-10 20-epoch accuracy AUC over the current modernized path;
- no seed with catastrophic divergence;
- target floor-hit rate no longer near 100%;
- nonzero, bounded Hamming updates across all three stages;
- the formal report separates verified accuracy improvements from runtime and
  hardware projections.

## Non-Goals

- Metropolis or serial accept/reject logic;
- split J/H quantization;
- pSA sweep/update-probability tuning;
- per-output-system quantization scales;
- architecture, data augmentation, or general optimizer-recipe changes;
- backward compatibility for the old full-`H` gamma semantics.

Those are separate follow-up studies after A2 is isolated.

## Failure Handling

- Reject negative `rms_floor`, negative `gamma`, non-positive numeric target
  step limits, and invalid EMA decay.
- Treat non-finite RMS, target steps, `H_grad`, or `J_aug` as explicit errors
  during diagnostic/smoke runs rather than silently clamping them.
- A run failure is written to the experiment failure manifest and does not
  remove completed cases.
- Long experiments remain resumable at completed-case granularity.
