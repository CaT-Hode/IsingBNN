# Draft Blue-Section Replacements for Fig.4-Fig.6

This file is a text-only replacement draft for the colored manuscript draft at
`D:\WeChat\download\WeChat Files\cth878966785\FileStorage\File\2026-07\草稿.docx`.
It does not modify the DOCX and does not insert figures.

## 1. Replacement Map

| Draft location | Current role | Action | Replacement source |
|---|---|---|---|
| Paragraphs 16, 18, 20, 22 | BNN-to-Ising mapping and p-bit sampling | Replace | Section 2.1 below |
| Paragraphs 23, 25 | Acceptance-gated stochastic update | Replace | Section 2.2 below |
| Paragraphs 44, 45 | Device-to-system validation, accuracy and update control | Replace | Section 3.1 and 3.2 below |
| Paragraph 46 | Memory efficiency claim | Replace | Section 3.3 below |
| Orange architecture paragraphs 38-41 | Array mapping | Keep if space is tight; otherwise align wording with Section 4 | Section 4 below |
| Red device paragraphs 28-35 | VCMA-MTJ device characterization | Keep | These appear to depend on external device measurements rather than this software project. |

Recommended figure numbering after the existing device figures:

| Manuscript figure | Project artifact | Use in text |
|---|---|---|
| Fig. 4 | `outputs/consolidated/iedm_pbit_pe_quantized_ising/figures/fig2_3_quantization_hardware_composite.png` | Quantized `J/H` accuracy window and PE operating envelope |
| Fig. 5 | `outputs/consolidated/iedm_pbit_pe_quantized_ising/figures/fig4_annealing_control_sweet_spot.png` | Annealing, sweep-budget, and update-gate control window |
| Fig. 6 | `outputs/consolidated/iedm_pbit_pe_quantized_ising/figures/fig5_memory_storage_advantage.png` | Forward/backward memory workset proxy |

## 2. BNN-to-Ising Mapping and Acceptance-Gated Update

### 2.1 Replacement for paragraphs 16, 18, 20, and 22

Binary neural network training can be represented as a sequence of layer-local binary optimization problems. We encode each binary weight or activation state as an Ising spin, \(s_i \in \{-1,+1\}\), and express the local training objective as a Dynamic Target-QUBO. For a given mini-batch and layer, the target-induced coupling term \(J\) and linear field \(H\) define an effective Hamiltonian

\[
E(S)=S^T J S + H^T S .
\]

To match a row-stationary processing-element implementation, the linear field is
folded into an augmented coupling matrix using a fixed auxiliary spin
\(s_{N+1}=+1\):

\[
S_{\mathrm{ext}}=[S,1], \quad
E(S)=S_{\mathrm{ext}}^T J_{\mathrm{aug}} S_{\mathrm{ext}} .
\]

This form removes the need for a separate field data path in the conceptual PE mapping. The extended spin vector \(S_{\mathrm{ext}}\) can be broadcast across the array, while each PE stores one local row of \(J_{\mathrm{aug}}\) in SRAM and evaluates the local Hamiltonian field by an integer dot product.

During a p-bit sweep, the local field for spin \(i\) is obtained from the augmented Hamiltonian as

\[
f_i=-2\left(J_{\mathrm{aug}}S_{\mathrm{ext}}\right)_i .
\]

The candidate spin state is then sampled from a Bernoulli p-bit activation,

\[
P(s_i^{\mathrm{prop}}=+1)
=\frac{1+\tanh(\beta \alpha f_i)}{2},
\]

where \(\beta\) is the annealing inverse-temperature control and \(\alpha\) denotes the force-scaling factor. A small effective \(\beta \alpha\) keeps the
spin update exploratory, whereas a larger value makes the update more deterministic. This formulation turns BNN training into a hardware-compatible stochastic spin evolution problem with compact binary states and low-precision Hamiltonian storage.

### 2.2 Replacement for paragraphs 23 and 25

A direct p-bit update commits every sampled candidate state to the spin array.
For dense or weakly biased local fields, this can introduce redundant
back-and-forth switching and late-stage oscillation. We therefore use an
acceptance-gated update in which the sampled candidate is committed only when a
binary update gate is active:

\[
s_i^{t+1}=a_i s_i^{\mathrm{prop}} + (1-a_i)s_i^t,
\quad a_i \in \{0,1\}.
\]

In the software experiments, this gate is represented by the probabilistic
update mask `update_prob`; in a VCMA-MTJ array, the same role can be implemented
by an acceptance p-bit or a locally controlled stochastic update line. The gate
does not remove p-bit randomness. It retains the old spin state when the update
is not accepted, thereby reducing unnecessary switching while preserving
stochastic exploration.

The acceptance probability is a programmable control knob. Higher acceptance
rates increase the effective update volume and can accelerate early exploration,
whereas partial acceptance preserves old-spin retention and suppresses unstable
late-stage fluctuations. Consequently, the acceptance path should be treated as
a device-level stochastic damping mechanism rather than a deterministic
post-filter. This interpretation is consistent with the update-probability
sweeps in Fig. 5, where the `update_prob=1.0` case is an ungated fully-updated
p-bit sweep. It still uses Bernoulli p-bit activation, but removes the
old-spin-retention gate and therefore exposes lower-tail reliability and
late-stage regression risk.

## 3. Device-to-System Validation

### 3.1 Replacement for paragraph 44

The system-level behavior is evaluated using MNIST BNN training and the
hardware-mapped Ising formulation. Fig. 4 summarizes the algorithm-to-hardware
evidence chain. The left part shows that low-bit `J/H` representation preserves
the Ising accuracy window: the 20-epoch MNIST reference reaches 98.70% with
FP32-Ising, while INT8 reaches 98.71%, FP8 E5M2 reaches 98.75%, INT6 remains
usable at 98.64%, and INT4 marks the stress region at 98.54%. The classic FP32
training result is retained only as an external reference, not as the main
quantized-Ising claim. The right part of Fig. 4 translates this quantized
Hamiltonian into a PE operating envelope. For the INT8 augmented Hamiltonian,
the maximum observed integer force is 344, the required signed accumulator
width is about 10 bits, and the INT16 overflow proxy is 0. These results support
the feasibility of PE-local low-bit Hamiltonian storage and compact integer
accumulation before VCMA-MTJ p-bit sampling.

### 3.2 Replacement for paragraph 45

Fig. 5 further shows that the p-bit PE array requires programmable annealing,
sweep-budget, and update-gate controls. The INT8 high-beta sweep identifies a
bounded operating window rather than a monotonic dependence on inverse
temperature. The best tested MNIST row reaches 98.78% final accuracy with
`beta_init_end=0.3` and `beta_final=10.0`. Increasing the number of Ising sweeps
also raises solver cost without guaranteeing monotonic accuracy improvement,
which motivates a programmable iteration budget instead of a fixed maximum
sweep count. Finally, the update-probability study separates partially accepted
p-bit updates from the `update_prob=1.0` ungated fully-updated sweep. The latter
still samples Bernoulli p-bit candidates, but it no longer retains old spin
states through the acceptance gate. Therefore, the supported claim is improved
operating-window control, lower-tail reliability, and reduced late-stage
regression risk, not deterministic failure of the 100% update case.

### 3.3 Replacement for paragraph 46

Memory efficiency is evaluated with a storage-location-aware forward/backward
workset proxy rather than measured end-to-end PyTorch VRAM. The current PyTorch
implementation dequantizes low-bit couplings into FP32 tensors, so it should be
reported as an FP32-backed software control. The publishable memory claim is
that the binary-weight update workset can be moved from GPU-resident FP32
training state and batch-scaled binary-gradient operands to PE-local Ising
solver storage. As shown in Fig. 6, at batch size 1024 the CIFAR10 classic
forward/backward workset is 9756.75 MB, whereas the Ising + INT8 `J/H` workset
proxy is 3370.70 MB, saving 6386.05 MB. For MNIST at the same batch size, the
corresponding saving is 686.45 MB. The comparison excludes p-bit solver runtime
allocation and explicitly keeps shared activations, non-binary FP32 training
state, packed 1-bit binary weight codes, and forward-only INT8 `J_aug`/`J-H`
buffers. This framing supports a PE-local storage advantage without claiming
that the present simulator already realizes packed INT end-to-end GPU residency.

## 4. Optional Architecture Paragraph Alignment

Use this only if the orange array-architecture section is revised. It aligns the
architecture text with the current IEDM figure pack without changing the red
device-characterization paragraphs.

Based on the VCMA-MTJ stochastic source and the augmented Ising representation,
the array can be organized as a row-stationary p-bit PE fabric. Each PE stores a
local row of \(J_{\mathrm{aug}}\) in SRAM and receives the broadcast extended
state \(S_{\mathrm{ext}}\). The local field is computed by a low-precision
integer dot product, and the resulting effective field drives VCMA-MTJ p-bit
sampling. A separate acceptance p-bit or stochastic update line determines
whether the sampled candidate state is committed or whether the previous spin
state is retained. In this organization, field and coupling terms are unified in
the same augmented Hamiltonian domain, reducing the need for a separate bias
datapath and improving locality for binary-state updates.

The main architectural benefit is not that the current software simulator
reduces all measured GPU memory, but that the hardware-mapped solver state can
reside near the PE array. For MNIST, the isolated FP32 dense solver-state proxy
is 24.43 MB and decreases to 6.11 MB under packed INT8 residency. For CIFAR10,
the corresponding proxy decreases from 490.09 MB to 122.55 MB. These storage
numbers motivate PE-local SRAM and low-bit Hamiltonian residency, while the
neural-network forward/backward workset analysis in Fig. 6 accounts for the
remaining GPU-side activations and non-binary training state.

## 5. Figure Reference Text and Captions

### Fig. 4 reference text

As shown in Fig. 4, the proposed mapping connects quantized `J/H` robustness
with the PE-level p-bit operating envelope. The algorithmic panel verifies that
INT8 and FP8 preserve the FP32-Ising accuracy window, while the hardware panel
shows that the augmented INT8 Hamiltonian fits a compact signed-accumulator
datapath.

**Fig. 4. Quantized Ising accuracy window and p-bit PE operating envelope.**
Dynamic Target-QUBO training is represented by an augmented Hamiltonian in which
the field term `H` is folded into `J_aug` with a fixed auxiliary spin. The
quantization panels show that low-bit `J/H` preserves the MNIST Ising accuracy
window, with INT8 matching the FP32-Ising reference within run-level variation,
INT6 remaining usable, and INT4 defining the stress region. The PE operating
panels report the INT8 Hamiltonian accumulated field and p-bit spin probability
distributions, supporting compact integer accumulation and programmable
stochastic sampling.

### Fig. 5 reference text

Fig. 5 demonstrates that annealing strength, sweep budget, and acceptance-gate
probability must be treated as programmable controls. The experiments identify
a finite operating window rather than a simple "larger beta" or "more sweeps"
rule.

**Fig. 5. Annealing, sweep-budget, and update-gate control window.** The INT8
high-beta sweep identifies a bounded operating region, with the best tested
MNIST row reaching 98.78% at `beta_init_end=0.3` and `beta_final=10.0`.
Sweep-budget results show that additional Ising sweeps increase solver time
without monotonic accuracy gain. Update-probability results separate partially
accepted p-bit updates from the `update_prob=1.0` ungated fully-updated sweep;
the latter still uses Bernoulli p-bit activation but removes old-spin retention,
so the evidence is interpreted as lower-tail reliability and late-stage
regression risk.

### Fig. 6 reference text

Fig. 6 evaluates the memory benefit using a forward/backward workset proxy. This
proxy is storage-location-aware and should be used instead of measured PyTorch
peak VRAM for the low-bit hardware claim.

**Fig. 6. Forward/backward memory workset proxy for PE-offloaded Ising
training.** The comparison excludes p-bit solver runtime allocation and includes
shared activations, non-binary FP32 training state, packed 1-bit binary weight
codes, and forward-only `J_aug`/`J-H` buffers. At batch size 1024, Ising + INT8
`J/H` reduces the CIFAR10 front/backward workset proxy from 9756.75 MB to
3370.70 MB, saving 6386.05 MB, and saves 686.45 MB on MNIST. The result should
be interpreted as a PE-local storage and workset proxy advantage, not as a
measured total-GPU-memory reduction from packed INT execution in the current
PyTorch simulator.

## 6. Claim Boundary Notes

Use these constraints when copying the text back into the manuscript:

- Do not state that the current PyTorch implementation demonstrates a measured
  total-GPU-memory reduction from packed INT execution. It is FP32-backed after
  dequantization.
- Do not state that `update_prob=1.0` removes all randomness. It still samples
  Bernoulli p-bit candidates; it only removes the old-spin-retention gate.
- Do not state that the 100% update case always fails. The supported claim is
  lower-tail reliability and late-stage regression risk.
- Do not present Fig. 5 as measured circuit-level VCMA-MTJ energy or silicon
  validation. It is an algorithm/control-window experiment.
- Do not present Fig. 6 as a full runtime allocation measurement. It is a
  forward/backward workset proxy with explicit exclusions.
- Keep Classic FP32 as a reference baseline. The central result is quantized
  Ising and the PE-local hardware mapping.

## 7. Data Sources Checked

- Quantized accuracy: `outputs/consolidated/iedm_pbit_pe_quantized_ising/tables/table_i_algorithm_result_summary.csv`
- Quantization robustness: `outputs/consolidated/iedm_pbit_pe_quantized_ising/tables/table_ii_quantization_robustness.csv`
- PE datapath proxy: `outputs/consolidated/iedm_pbit_pe_quantized_ising/tables/table_iii_pe_hardware_proxy.csv`
- Forward/backward workset proxy: `outputs/consolidated/iedm_pbit_pe_quantized_ising/tables/table_iv_forward_backward_memory_proxy.csv`
- Solver-state storage proxy: `outputs/consolidated/iedm_pbit_pe_quantized_ising/tables/table_v_solver_state_memory_proxy.csv`
- Figure narrative boundary: `outputs/consolidated/iedm_pbit_pe_quantized_ising/README_IEDM_figures.md`
