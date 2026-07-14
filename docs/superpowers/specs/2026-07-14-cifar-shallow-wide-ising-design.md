# CIFAR-10 Shallow-Wide Ising BNN Design

## Objective

Replace the CIFAR-10 BResNet20 experiment target with a shallower, wider BNN and add a hardware-compatible persistent gradient accumulator so that the primary formal objective is:

1. reduce the matched Ising-minus-Classic accuracy gap from 19.13 percentage points to at most 8 percentage points; and
2. keep 50-epoch Ising final accuracy at or above the current 62.04% result.

The comparison must use the same new architecture, seeds, data path, base learning rate, and training budget for Classic and Ising. A smaller gap caused only by a worse Classic model is insufficient unless the Ising accuracy floor is also met.

## Fixed Constraints

- The new model's total parameter count must remain within ±20% of the current BResNet20.
- Always construct the complete fixed-spin `J_aug`.
- Hardware-target cases apply one whole-`J_aug` symmetric INT8 quantization operation.
- Reference cases use the same complete `J_aug` with quantization disabled.
- Preserve stage-wise alternating binary-layer updates.
- Preserve probabilistic parallel pSA updates.
- Do not add Metropolis, serial proposal acceptance, or split J/H quantization.
- The persistent accumulator uses one signed 4-bit state per binary weight.
- Existing outputs under `outputs/modernized_ising_comparison/formal50/` and `outputs/ising_accuracy_a2/` are immutable.
- Run Python through `.venv\Scripts\python.exe`.

## Evidence Motivating the Design

The completed A2 formal study gives three controlling observations:

- CIFAR-10 Classic reaches 81.18% mean final accuracy, while A2 whole-`J_aug` INT8 reaches 62.04%, a 19.13 pp gap.
- Disabling `J_aug` quantization recovers only 0.04 pp of final accuracy, so INT8 explains about 0.21% of the final Classic–Ising gap.
- CIFAR-10 A2 INT8 proposes about 52.0% spin changes but accepts only 0.144% normalized Hamming distance; 91.6% of layer-epoch diagnostic summaries report zero accepted change.

The new design therefore targets depth-induced coordination, loss of cross-batch gradient memory, and proposal-to-accept collapse. It does not treat quantization as the principal cause.

## Considered Approaches

### Architecture-only replacement

A shallower, wider network reduces the number of coupled binary transformations but leaves the missing shadow-weight memory and pSA proposal radius unchanged. It is useful as an ablation, not as the primary solution.

### Shallow-wide network plus 4-bit persistent accumulator

This is the selected approach. It keeps the pSA update parallel while accumulating consistent gradient evidence across batches in a small hardware state. A matched no-accumulator case isolates the accumulator's effect.

### Multi-batch normal-equation accumulation

Accumulating `X^T X` and `X^T Z_tilde` across batches could reduce surrogate noise, but it adds larger persistent matrices and more complex consistency rules. It is deferred until the accumulator and proposal-radius experiments identify whether the main limit is temporal gradient memory or the local QUBO surrogate itself.

## Model Architecture

Add `CIFARShallowWideBNN` with the following topology:

| Component | Configuration |
|---|---|
| Stem | Existing quantized/FP32-compatible 3×3 convolution, 3→32, followed by BN |
| Stage 1 | Width 32, two `BNextBlock` residual blocks, stride 1 |
| Stage 2 | Width 64, one `BNextBlock`, first convolution stride 2 |
| Stage 3 | Width 112, one `BNextBlock`, first convolution stride 2 |
| Head | Adaptive average pooling and FP32 linear classifier, 112→10 |

The model has eight binary 3×3 convolutions instead of eighteen. Its binary-weight count is:

\[
4(32^2)(3^2)
+ (32\cdot64+64^2)(3^2)
+ (64\cdot112+112^2)(3^2)
=269{,}568.
\]

The current BResNet20 has 267,264 binary convolution weights, so the selected model differs by about +0.86%. FP32 stem, shortcuts, and head keep total model parameters well inside the ±20% envelope.

The maximum convolution fan-in rises from 576 to 1,008. Therefore, the largest shared QUBO matrix grows from `577×577` to `1009×1009` after fixed-spin augmentation. The design accepts this per-layer cost in exchange for 56% fewer binary layers, but records logical `J_aug` size and solver timing explicitly.

The existing `layer1`, `layer2`, and `layer3` names are preserved so stage-wise scheduling requires no architecture-specific special case.

## Persistent Accumulator Mathematics

For one output channel, let the pre-regularization QUBO be

\[
E_t(w)=w^T J_t w+H_t^T w,
\qquad w\in\{-1,+1\}^d.
\]

The gradient residual at the current binary weight is

\[
r_t=H_t+2J_t w_t.
\]

Under the existing target construction, `r_t` is proportional to the local weight-gradient signal induced by the normalized activation target. Normalize it per output channel:

\[
\hat r_t=\frac{r_t}{\operatorname{RMS}(r_t)+\epsilon}.
\]

Convert the residual into a ternary desired-spin vote:

\[
q_t=-\operatorname{sign}(\hat r_t)
\mathbf{1}\left(|\hat r_t|\ge\tau\right),
\qquad \tau=0.25.
\]

Maintain signed 4-bit state `a_t` with representable values `[-7, 7]`:

\[
a_{t+1}=\operatorname{clip}(a_t+q_t,-7,7).
\]

There is no separate decay operation. Opposing votes cancel arithmetically, and saturation bounds stale evidence. Convert the state to a residual-scaled linear field:

\[
H_{\mathrm{acc},t}
=-\mu\,\operatorname{RMS}(r_t)\frac{a_{t+1}}{7}.
\]

The final field before augmentation is

\[
H_{\mathrm{total},t}
=H_t
-\gamma\,\operatorname{RMS}(r_t)w_t
+H_{\mathrm{acc},t}.
\]

The implementation must compute `r_t` from the unregularized `H_t`, then apply residual Hamming and accumulator fields. `H_total` is folded into the complete fixed-spin `J_aug`, and the hardware case quantizes that complete matrix exactly once.

After the pSA solver returns `w_{t+1}`, set accumulator entries where `w_{t+1} != w_t` to zero. Unchanged entries retain their accumulated evidence. This reset is vectorized and does not introduce serial acceptance.

### Configuration

Expose only the controls required by the study:

- `ising_accumulator_bits`: allowed values `0` and `4`; `0` disables the feature.
- `ising_accumulator_mu`: finite, non-negative; initial study values `{0.125, 0.25, 0.5}`.
- `ising_accumulator_deadzone`: finite in `[0, 1)`; study default `0.25`.

The optimizer stores accumulator tensors as `torch.int8`, validates their shapes against each binary weight tensor, and serializes them through `state_dict()`/`load_state_dict()` so interrupted experiments resume exactly.

## Proposal-Radius And Sweep Controls

The pSA kernel remains unchanged in kind: every sweep generates all p-bit proposals in parallel and applies a probabilistic parallel mask. The study varies:

- `update_prob ∈ {0.15, 0.30, 0.50, 0.75}`;
- low-cost `sweeps ∈ {4, 8}`;
- one gated high-budget `sweeps=100` reference.

The 100-sweep case is not part of a full Cartesian grid. It uses the selected `update_prob` and accumulator coefficient so it can answer whether insufficient search budget, rather than the surrogate, limits accuracy.

Accepted Hamming in the range 0.5%–5% is an exploratory operating window, not an acceptance criterion by itself. Accuracy AUC, final accuracy, tail risk, energy improvement, and current/next-batch loss deltas control selection.

## Diagnostics

Add per-layer and aggregate diagnostics:

- accumulator mean absolute value;
- accumulator saturation rate;
- nonzero vote rate;
- accumulator/desired-vote sign agreement;
- accumulator reset rate;
- proposal spin-flip rate;
- accepted Hamming distance;
- initial, final, and best QUBO energy;
- current-batch loss delta attributable to the binary update;
- next-batch loss delta after an accepted binary update;
- complete `J_aug` elements, logical bytes, quantized element operations, and solver time;
- time normalized per sweep.

Current-batch and next-batch loss diagnostics must be opt-in and sampled at a configurable interval because an additional evaluation forward pass can materially increase training time. They are enabled in smoke and screening, then sampled sparsely in longer phases.

## Experiment Workflow

All experiment phases write to new directories under `outputs/cifar_shallow_wide_ising/`. Case names include architecture, mode, accumulator state, quantization, update probability, sweeps, mu, epochs, and seed. Resume skips only cases with readable, exact-length histories and matching configuration provenance.

### Phase 0: Smoke

Run shallow-wide Classic, no-accumulator Ising, and accumulator Ising for two epochs with bounded train/test batches. Validate finite loss and accuracy, exact model parameter bounds, eight binary layers, complete `J_aug`, post-clip target RMS, 4-bit saturation, reset behavior, diagnostics, and nonzero quantized operations only for INT8.

### Phase 1: Five-epoch radius screening

Using seed 2026:

1. hold `mu=0.25`, `sweeps=4`, and test four update probabilities;
2. run `sweeps=8` for the two best update probabilities;
3. test `mu={0.125,0.5}` at the current best radius/budget;
4. run a matched no-accumulator low-sweep control;
5. run accumulator and no-accumulator `sweeps=100` references at the selected update probability.

This is a sequential screen, not a pre-expanded Cartesian matrix. Each selection writes validated provenance before the next subphase starts.

### Phase 2: Twenty-epoch, three-seed confirmation

Run seeds 2026–2028 for:

1. shallow-wide Classic;
2. shallow-wide no-accumulator INT8 at the selected low sweep count;
3. the best shallow-wide accumulator INT8 low-sweep configuration;
4. the matched accumulator INT8 100-sweep reference.

Select the deployable low-sweep configuration using mean AUC, final accuracy, gap versus matched Classic, late-drop, worst-tail accuracy, and solver diagnostics. The 100-sweep result is reported as a search-budget ceiling and does not automatically win the deployable ranking.

### Phase 3: Fifty-epoch formal confirmation

The base formal matrix contains four matched cases per seed, twelve total:

1. shallow-wide Classic;
2. shallow-wide no-accumulator whole-`J_aug` INT8;
3. shallow-wide accumulator whole-`J_aug` INT8;
4. shallow-wide accumulator complete unquantized `J_aug` reference.

Advance the accumulator 100-sweep configuration to formal50 only if Phase 2 satisfies at least one of:

- mean AUC improves by at least 1% versus the matched best 4/8-sweep configuration;
- mean final accuracy improves by at least 1 pp;
- accepted Hamming and next-batch loss both improve without a material final-accuracy regression.

If advanced, add one 100-sweep INT8 case per seed, for fifteen formal cases. Otherwise preserve the Phase 2 result as a negative high-budget reference.

## Selection And Success Rules

The final study succeeds only if the selected low-sweep accumulator INT8 configuration satisfies both:

- matched shallow-wide Ising–Classic mean final-accuracy gap `<= 8 pp`; and
- mean Ising final accuracy `>= 62.04%`.

Also report, without converting them into hidden selection rules:

- accumulator versus no-accumulator paired deltas;
- whole-`J_aug` INT8 versus complete unquantized `J_aug` deltas;
- accepted Hamming and energy changes;
- 4/8/100-sweep accuracy-latency Pareto;
- current and next-batch loss alignment;
- software timing separately from projected p-bit hardware timing.

Any non-finite result, incomplete seed/variant cohort, frozen diagnostic path, unreadable history, configuration mismatch, or missing selection provenance disqualifies the cohort. A failed 100-sweep reference must not block valid low-sweep results.

## State, Resume, And Failure Handling

- Checkpoints include model, AdamW, scheduler, stage index/counts, accumulator tensors, and all accumulator hyperparameters.
- Loading rejects missing or shape-incompatible accumulator state when a case declares `bits=4`.
- Selection files are written atomically after exact cohort validation.
- Prior phase selections are invalidated if source rows or configuration fingerprints change.
- Exceptions append structured entries to `failures.json`; completed exact cases remain resumable.
- New runners reject output paths inside either immutable prior formal tree before creating files.

## Testing Strategy

Use test-first development for every behavior change.

### Model tests

- CIFAR model resolution selects the new variant explicitly without changing old checkpoint resolution.
- Forward output is `[batch, 10]`.
- Exactly eight binary convolutions are present.
- Binary and total parameter counts remain within the specified budget.
- Stage names remain `layer1`, `layer2`, and `layer3`.

### Accumulator mathematics tests

- Same-direction votes accumulate and saturate at ±7.
- Opposing votes cancel.
- Deadzone produces zero vote.
- Positive accumulator produces the correct negative linear field for a preferred `+1` spin.
- Residual Hamming and accumulator fields use the unregularized residual.
- Changed bits reset while unchanged bits persist.
- Disabled mode is mathematically identical to the A2 no-accumulator path.
- Complete unquantized and whole-matrix INT8 `J_aug` reach the solver in the correct order.

### Persistence tests

- Optimizer state round-trips accumulator values, stage index, and counts.
- Resume with mismatched architecture or accumulator shape fails clearly.
- Interrupted and uninterrupted short runs are numerically identical under fixed seeds.

### Runner tests

- Sequential Phase 1 case construction produces only the intended cases.
- Phase 2 contains exact matched Classic/no-acc/accumulator/100-sweep cohorts.
- Phase 3 contains twelve base rows and fifteen only when the high-sweep gate passes.
- Selection uses deployable INT8 rows and rejects incomplete or non-finite cohorts.
- Immutable output trees are rejected before writes.

## Reporting

The final report separates four conclusions:

1. whether the shallow-wide architecture reduces the matched optimizer gap;
2. whether the 4-bit accumulator restores useful cross-batch evidence;
3. whether 100 sweeps shows that solver budget is a limiting factor;
4. how much whole-`J_aug` INT8 costs relative to the complete unquantized reference.

The report must not call a lower gap a success unless the absolute Ising accuracy floor is met. It must not present the unquantized reference or 100-sweep software result as the preferred hardware deployment configuration.
