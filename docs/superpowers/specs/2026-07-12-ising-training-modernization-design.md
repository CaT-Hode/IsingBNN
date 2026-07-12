# Ising Training Modernization Design

## Goal

Improve the mathematical stability and runtime efficiency of the Ising BNN training path while preserving the hardware contract that the complete augmented coupling matrix `J_aug` is constructed and quantized as one unit.

The implementation adds three algorithmic changes:

1. a Hamming trust region,
2. a per-output-channel EMA-RMS target preconditioner,
3. stage-wise alternating binary-layer updates.

Metropolis acceptance is explicitly out of scope because it would weaken the highly parallel pSA update model. Backward compatibility is not required.

## Mathematical Design

### Hamming trust region

For each output row, the existing direct binary objective is

\[
E(w)=w^T Jw+H^T w.
\]

Add the proximal term

\[
\frac{\gamma_l}{2}\lVert w-w_{old}\rVert_2^2.
\]

For binary spins, this differs from `-gamma_l * w_old^T w` only by a constant. The optimizer therefore applies

\[
H_{prox}=H-\gamma_l w_{old}.
\]

`gamma` becomes an active non-negative scalar. `gamma=0` disables the trust region. The default experiment value is normalized per layer as `gamma * rms(H)` so the CLI value remains comparable across different fan-ins and datasets.

### Per-channel EMA-RMS target

Replace the global standard deviation normalization with

\[
v_{l,k}^{(t)}=\rho v_{l,k}^{(t-1)}+(1-\rho)\operatorname{mean}(g_{l,k}^2)
\]

and

\[
\widetilde Z_{l,k}=Z_{l,k}-\eta_l\frac{g_{l,k}}{\sqrt{v_{l,k}^{(t)}}+\epsilon}.
\]

For convolutions, the mean is over batch and spatial dimensions. For linear layers, it is over the batch dimension. EMA state is kept in FP32 on the gradient device and is reset when tensor shape or device changes. Bias correction is not used because the target only needs a stable relative scale and the first observation initializes the EMA directly.

### Stage-wise alternating updates

Binary layers are grouped automatically:

- CIFAR-10 `BResNet20`: `layer1`, `layer2`, and `layer3`.
- MNIST models: each top-level binary convolution or linear layer is its own stage.
- Other models: layers sharing the same top-level module prefix form a stage.

Only the active stage records hook tensors and receives Ising updates. After a successful optimizer step, the stage index advances round-robin. This lowers activation retention and prevents one stale forward/backward record from changing every binary layer in a deep network.

## Hardware-Aligned Quantization Contract

The optimizer must construct the full per-output-channel augmented matrix

\[
J_{aug,k}=\begin{bmatrix}J&H_k/2\\H_k^T/2&0\end{bmatrix}
\]

before quantization. Quantization operates on the whole `J_aug` tensor, never on split `J` and `H` tensors.

Supported production methods are restricted to whole-augmented-matrix methods:

- `none`,
- `fp8_e4m3`,
- `fp8_e5m2`,
- `int_sym_augmented`,
- `int_affine_augmented`,
- `int_sym_stochastic_augmented`,
- `log2_sym_augmented`.

Split-target modes (`J_only`, `H_only`), shared-J/H quantizers, row-H quantizers, and legacy aliases are removed. The solver accepts `J_aug` and returns a tensor on the caller device. Hardware export and integer-MAC diagnostics consume the same whole-matrix integer codes used by training.

## Runtime and Code Simplification

The refactor will:

- remove the solver's GPU-to-NumPy-to-GPU return path;
- remove the unused forward-output `Z` hook record;
- record hooks only for the active stage;
- replace unconditional timing synchronizations with CUDA events in profiling mode;
- accumulate convolutional Gram and cross-correlation statistics in chunks to cap `unfold` peak memory;
- remove the unused shadow-binary and unwired fixed-point solver paths;
- remove ignored or single-choice configuration fields, including `gamma_ignored`, `target_domain`, and split quantization targets;
- consolidate augmented-matrix construction and quantization into one typed result object;
- keep the parallel pSA proposal and probabilistic mask unchanged.

The refactor does not introduce a custom CUDA or Triton kernel in this iteration. Kernel fusion is deferred until the mathematical changes and tensor-only path have stable profiling evidence.

## Interfaces

The optimizer exposes the following meaningful controls:

- `eta: float`,
- `gamma: float`,
- `target_ema_decay: float`,
- `stage_wise: bool`,
- pSA sweep, beta, and update-probability settings,
- one whole-`J_aug` quantization method and bit width.

Training history records:

- active stage per step and stage update counts,
- effective per-layer proximal strength,
- per-channel RMS summary statistics,
- `J_aug` quantization statistics,
- Ising step time and peak allocated memory.

## Testing

All behavior changes follow test-driven development.

Unit tests must prove:

1. the Hamming term changes only the linear field before augmentation;
2. convolutional and linear EMA-RMS statistics have the correct channel shape and recurrence;
3. stage groups and round-robin selection are deterministic;
4. inactive stages do not retain hook tensors or update weights;
5. every supported quantizer operates on the complete `J_aug` tensor;
6. split quantization modes and dead configuration fields no longer exist;
7. the solver returns a device-local tensor and preserves the fixed auxiliary spin;
8. chunked convolution statistics match the unchunked reference on small tensors.

Verification proceeds through targeted tests, the complete pytest suite, 3-epoch MNIST/CIFAR-10 smoke runs, then formal 50-epoch three-seed runs for both datasets.

## Experiment Design

The formal comparison uses identical data, architecture, seed, batch size, and learning-rate settings for each paired run:

- existing classic baseline,
- existing Ising baseline reproduced on the modernized runtime with all three new features disabled where meaningful,
- modernized Ising with trust region, EMA-RMS target, and stage-wise alternating enabled.

Primary metrics are final and best test accuracy, accuracy AUC, best-to-final drop, wall-clock epoch time, Ising-step time, and peak allocated GPU memory. All reported aggregates use three seeds. A formal run is excluded only for an explicit runtime failure; it is never silently replaced.

## Non-Goals

- Metropolis or loss-aware acceptance gates.
- Splitting `J_aug` into separately quantized `J` and `H` storage.
- Preserving old CLI/config compatibility.
- Rewriting the network architectures.
- Claiming hardware speedup from software timing alone.
