# CIFAR-10 Shallow-Wide Ising BNN Design

## Objective

Replace the CIFAR-10 BResNet20 experiment target with a shallower, wider BNN and add a hardware-compatible persistent gradient accumulator so that the primary formal objective is:

1. reduce the matched Classic-minus-Ising accuracy gap from 19.13 percentage points to at most 8 percentage points; and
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

The current BResNet20 has 267,264 binary convolution weights, so the selected model differs by about +0.86%. Including stem, shortcuts, normalization, activation, and head parameters, the selected model has 284,464 parameters versus 275,776 for BResNet20, a +3.15% change inside the ±20% envelope.

The maximum convolution fan-in rises from 576 to 1,008. The current solver materializes one complete matrix per output channel, so the largest batched tensor is `[112, 1009, 1009]`, or 114,025,072 elements. This is 434.97 MiB at FP32 runtime or 108.74 MiB as logical INT8 storage. The current largest tensor is `[64, 577, 577]`, or 21,307,456 elements, making the new largest tensor 5.35× larger by element count. Whole-matrix fake quantization also creates temporary floating-point and integer tensors. The design accepts this per-layer cost in exchange for 56% fewer binary layers, but Phase 0 must record peak allocated/reserved CUDA memory and reject the architecture before longer experiments if it OOMs or exceeds 90% of total device memory.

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

The optimizer stores accumulator tensors as `torch.int8`, validates their shapes against each binary weight tensor, and serializes them through `state_dict()`/`load_state_dict()`. Exact resume also includes target second moments, current eta, absolute beta-schedule position, stage index/counts, diagnostic step indices, and configuration values that affect the trajectory.

## Proposal-Radius And Sweep Controls

The pSA kernel remains unchanged in kind: every sweep generates all p-bit proposals in parallel and applies a probabilistic parallel mask. The study varies:

- `update_prob ∈ {0.25, 0.30, 0.50, 0.75}`;
- low-cost `sweeps ∈ {4, 8}`;
- one gated high-budget `sweeps=100` reference.

The 100-sweep case is not part of a full Cartesian grid. It uses the selected `update_prob` and accumulator coefficient so it can answer whether insufficient search budget, rather than the surrogate, limits accuracy.

The minimum probability is 0.25 because the preserved solver requires `sweeps >= ceil(1/update_prob)` and the initial radius screen uses four sweeps. Accepted Hamming in the range 0.5%–5% is an exploratory operating window, not an acceptance criterion by itself. Accuracy AUC, final accuracy, tail risk, energy improvement, and current/next-batch loss deltas control selection.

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

Current-batch and next-batch loss diagnostics are active-stage aggregates, with the sign defined as `post-Ising loss - pre-Ising loss`; negative values indicate improvement. They must not mutate BN statistics, consume dropout randomness, or advance the data iterator:

1. after AdamW and before Ising, snapshot training flags and CPU/CUDA/Python/NumPy RNG, switch the model to evaluation mode, and compute pre-Ising loss under `inference_mode()` on the current batch;
2. restore flags/RNG, perform the Ising update, then repeat the isolated evaluation to obtain current-batch post-Ising loss;
3. retain only the old/new binary tensors for the changed active stage;
4. when the next normal training batch is fetched, evaluate it once with the new tensors and once with the old tensors under the same isolated evaluation procedure, restore the new tensors, and continue normal training without an extra iterator advance.

The loss diagnostic is opt-in and sampled at interval 1 in smoke, every 10 eligible Ising steps in Phase 1, and every 50 eligible Ising steps in Phase 2/3. The final processed batch of every epoch is never eligible, including when `max_train_batches_per_epoch` shortens the epoch, so every delayed next-batch measurement resolves before that epoch's history and checkpoint are finalized. The delayed result belongs to the epoch in which its Ising update occurred.

A gate that uses next-batch loss requires at least 20 matched observations per case. Loss-delta ranking is all-or-none across the compared candidate set: include it only if every candidate has at least 20 observations; otherwise omit that ranking dimension for every candidate. Cases with fewer observations may still report accuracy but cannot pass a loss-based high-sweep advancement gate.

## Experiment Workflow

All experiment phases write to new directories under `outputs/cifar_shallow_wide_ising/`. Case names include architecture, mode, accumulator state, quantization, update probability, sweeps, mu, epochs, and seed. Resume skips only cases with readable, exact-length histories and matching configuration provenance.

### Phase 0: Smoke

Run shallow-wide Classic, no-accumulator Ising, and accumulator Ising for two epochs with bounded train/test batches. Validate finite loss and accuracy, exact model parameter bounds, eight binary layers, complete `J_aug`, post-clip target RMS, 4-bit saturation, reset behavior, diagnostics, and nonzero quantized operations only for INT8.

### Phase 1: Five-epoch radius screening

Using seed 2026:

1. hold `mu=0.25`, `sweeps=4`, and test update probabilities `{0.25,0.30,0.50,0.75}`;
2. run `sweeps=8` for the two best update probabilities;
3. test `mu={0.125,0.5}` at the current best radius/budget;
4. run a matched no-accumulator low-sweep control;
5. run accumulator and no-accumulator `sweeps=100` references at the selected update probability.

This is a sequential screen, not a pre-expanded Cartesian matrix. It produces exactly eleven cases: four radius cases, two eight-sweep cases, two alternate-mu cases, one matched no-accumulator low-sweep control, and two 100-sweep references. Each selection writes validated provenance before the next subphase starts.

### Phase 2: Twenty-epoch, three-seed confirmation

Run seeds 2026–2028 for exactly twelve cases:

1. shallow-wide Classic;
2. shallow-wide no-accumulator INT8 at the selected low sweep count;
3. the best shallow-wide accumulator INT8 low-sweep configuration;
4. the matched accumulator INT8 100-sweep reference.

Select the deployable low-sweep configuration using the deterministic rules below. The 100-sweep result is reported as a search-budget ceiling and does not automatically win the deployable ranking.

### Phase 3: Fifty-epoch formal confirmation

The base formal matrix contains four matched cases per seed, twelve total:

1. shallow-wide Classic;
2. shallow-wide no-accumulator whole-`J_aug` INT8;
3. shallow-wide accumulator whole-`J_aug` INT8;
4. shallow-wide accumulator complete unquantized `J_aug` reference.

Advance the accumulator 100-sweep configuration to formal50 only if Phase 2 satisfies at least one of:

- mean AUC improves by at least 1% versus the matched best 4/8-sweep configuration;
- mean final accuracy improves by at least 1 pp;
- mean accepted Hamming is at least `max(1.25×Hamming_low, Hamming_low+0.001)` in normalized units, mean next-batch loss delta is at least 0.005 lower and no greater than zero, and mean final accuracy regresses by no more than 0.5 pp, with at least 20 matched loss observations per case.

The AUC threshold is relative: `(AUC_100 - AUC_low) / AUC_low >= 0.01`. If advanced, add one 100-sweep INT8 case per seed, for fifteen formal cases. Otherwise preserve the Phase 2 result as a negative high-budget reference.

## Frozen Training Controls And Deterministic Selection

All comparisons freeze the inherited A2 CIFAR-10 controls unless the case name explicitly varies one of them:

- batch size 256 and 195 training batches per full epoch;
- base learning rate 0.01 with cosine annealing;
- `eta=0.1` with LR-ratio schedule;
- residual-scaled `gamma=0.1`;
- target EMA decay 0.99, RMS floor `1e-8`, and target-step RMS cap 0.25;
- pSA beta `1.0→10.0` with cosine sweep schedule and constant epoch schedule;
- probabilistic update mode, stage-wise scheduling, and theoretical `1/fan_in` force scaling;
- weight decay `1e-4`, label smoothing 0, identical data augmentation, and seeds 2026–2028.

Define `gap_pp = mean_classic_final_accuracy - mean_ising_final_accuracy`, so a smaller non-negative value is better and a negative value means Ising is better. Phase 1 excludes non-finite, incomplete, frozen, or provenance-invalid cases, then ranks candidates lexicographically by accuracy AUC descending, final accuracy descending, worst-tail accuracy descending, late-drop ascending, mean next-batch loss delta ascending only when every candidate has at least 20 observations, Ising time ascending, update probability ascending, sweeps ascending, and mu ascending. “Two best” and “current best” always refer to this ordering.

Phase 2 ranks only complete deployable low-sweep INT8 cohorts lexicographically by mean final accuracy descending, matched `gap_pp` ascending, mean AUC descending, mean worst-tail accuracy descending, mean late-drop ascending, mean next-batch loss delta ascending only when every candidate cohort has at least 20 observations per case, sweeps ascending, update probability ascending, and mu ascending. If any candidate lacks the required loss observations, omit the loss dimension for the entire ranking. All floating ties use exact unrounded values before the final numeric tie-breaks.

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

- `epochs` is a total target epoch, not an additional-epochs count. Resume from epoch `e` runs absolute epochs `e+1...epochs`, and all LR/eta/beta schedules use that absolute position.
- At every completed epoch, atomically replace the latest checkpoint after the history/status files are durable.
- Checkpoints include model, best model, AdamW, LR scheduler, EMA state when enabled, full Ising optimizer state, target second moments, current eta, absolute beta schedule position, stage index/counts, accumulator tensors, diagnostic indices, and all accumulator hyperparameters.
- Checkpoints include Python, NumPy, Torch CPU, every CUDA-device RNG state, dataloader generator/sampler state, and the next absolute epoch.
- A fingerprint covers architecture, dataset/data transforms, batch/drop policy, optimizer and scheduler controls, all Ising/quantization/accumulator controls, diagnostics sampling, seed, and total target epochs. Resume rejects a trajectory-affecting mismatch.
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
- Interrupted and uninterrupted short runs are numerically identical under fixed seeds, including model, AdamW, scheduler, accumulator, target EMA, stage, history, and RNG state.

### Runner tests

- Phase 0 contains exactly three Classic/no-accumulator/accumulator smoke cases.
- Sequential Phase 1 case construction produces exactly eleven intended cases.
- Phase 2 contains exactly twelve matched Classic/no-acc/accumulator/100-sweep cases.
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
