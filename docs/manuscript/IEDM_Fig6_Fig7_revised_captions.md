# Unified Fig. 6 caption

## Figure

Use panels (a)-(d) from
`outputs/consolidated/iedm_pbit_pe_quantized_ising/figures/fig2_3_quantization_hardware_composite_no_classic`.
The four panels are:

- (a) Quantized Ising trajectories
- (b) `J/H` precision window
- (c) Error versus accuracy
- (d) Target ablation

## Caption

**Fig. 6. Accuracy and precision analysis of quantized Ising training.**
(a) Training trajectories for Ising with FP32, INT8, FP8, INT6 and INT4
quantized \(J_{aug}\). (b) Final accuracy as a function of relative
quantization error for \(J_{aug}\), \(H\)-only and \(J\)-only targets.
(c) Final accuracy under different \(J_{aug}\) precision formats. (d) Target ablation
with 8-bit, 6-bit and 4-bit representations. INT8 preserves the FP32-Ising
accuracy, while the target ablation shows the different precision sensitivities
of the coupling and field terms.

## Short paragraph for the main text

Fig. 6 evaluates the precision requirement of the Ising training path.
INT8 reaches 98.71% compared with 98.70% for Ising FP32, while FP8, INT6 and
INT4 reach 98.75%, 98.64% and 98.54%, respectively. The error-accuracy plot
shows that the `J+H` target remains accurate at low relative error, whereas
the `J-only` and `H-only` targets exhibit different precision sensitivities.
The target ablation further confirms that the required precision depends on
the target term, supporting nonuniform precision allocation in the PE array.

## Revised Section V paragraph

Fig. 6 evaluates the impact of Hamiltonian quantization on Ising training.
INT8 achieves 98.71% accuracy, matching the 98.70% FP32-Ising reference and
confirming negligible degradation from 8-bit quantization, while INT4 approaches
the stability limit of the quantized update. Compared with separate \(H\)-only
or \(J\)-only quantization, joint \(J_{aug}\) quantization gives lower relative
error and more stable accuracy. Fig. 7 characterizes the PE
datapath requirements for the quantized Hamiltonian. The INT8 accumulated field
remains bounded by \(\left|f_H^{int}\right|\leq 344\), requiring only a 10-bit
signed accumulator without overflow. This supports PE-local low-bit
\(J_{aug}\) storage and compact integer accumulation before VCMA-MTJ p-bit
sampling. Fig. 8 then determines the Ising control parameters. Figs. 8(a)-(b)
select \(\beta_{init}=0.3\) and \(\beta_{final}=10\), achieving the highest
accuracy of 98.78%. Fig. 8(c) identifies five sweeps as a favorable
accuracy-cost trade-off, while Fig. 8(d) selects \(p_{acc}=30\%\), improving
the worst-seed accuracy from 98.19% to 98.40% over the fully updated case.
Finally, Fig. 9 evaluates the training-path memory footprint. At a batch size
of 1024, the proposed framework reduces GPU VRAM by 6.2 GB (65.5%) on CIFAR-10
and 686.45 MB (51.0%) on MNIST compared with FP32 baselines. Together, these
results establish a hardware-efficient operating point combining FP32-level
accuracy, compact INT8 storage, a 10-bit accumulator, reduced training memory
and acceptance-gated stability. The selected parameters provide a direct
algorithm-to-array configuration for VCMA-MTJ p-bit BNN training.
