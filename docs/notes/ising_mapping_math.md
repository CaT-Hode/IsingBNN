# Rigorous Mathematical Analysis of Ising Hamiltonian Mappings

This document mathematically proves the correctness of the BNN and INT8 bit-expansion Ising mappings used in our Hybrid Quantum-Classical Optimizer.

## 1. General Framework: Target-Propagation

In our optimizer, each discrete layer receives a gradient-derived target feature map $\tilde{Z} = Z_{old} - \eta \cdot \Delta Z$.
The objective for the Ising solver is to find discrete weights that minimize the Mean Squared Error (MSE) to this target, constrained by a proximal penalty to the layer's continuous (shadow) weights.

### Objective Function
For a flattened matrix $X_{mat}$ of shape $(M, FanIn)$ and $Z_{mat}$ of shape $(M, C_{out})$, the loss per output channel $k$ is:
$$ \mathcal{L}(W_k) = \frac{1}{M} \| \tilde{Z}_k - X_{mat} W_k \|_2^2 + \gamma \| W_k - W_{prox, k} \|_2^2 $$

Where $W_{prox}$ is the continuous shadow weight mapped to the same normalized scale as the discrete states.

## 2. INT8 Fixed-Point Bit-Expansion Formulation

For INT8 quantization, the weights are mapped symmetrically according to BNext logic:
$W_{real} = TotalScale \cdot W_{norm}$
Where $W_{norm} \in [-1, 1]$ and maps to integers $[-127, 127]$.

We decompose $W_{norm}$ into 7 symmetric Ising spins $s \in \{-1, 1\}^7$:
$$ W_{norm}^{(i)} = c^T s^{(i)} $$
where $c = [2^0, 2^1, \dots, 2^6]^T / 127.0$.

For all inputs in a neuron, let $s$ be the concatenated spin vector $s = [s^{(1)}, \dots, s^{(N)}]^T$, and $K = I_N \otimes c^T$ be the expansion operator. Thus, $W_{norm} = K s$.

### Ising Expansion Mathematics
Substitute $W_k = TotalScale \cdot K s$ into the objective, and setting $\tilde{Z}_{norm} = \tilde{Z} / TotalScale$:
$$ \mathcal{L}(s) = \frac{1}{M} \| \tilde{Z}_{norm} - X K s \|^2 + \gamma \| K s - W_{prox} \|^2 $$

Expand the quadratics:
$$ \mathcal{L}(s) = s^T K^T \left( \frac{1}{M} X^T X + \gamma I \right) K s - 2 \left( \frac{1}{M} \tilde{Z}_{norm}^T X + \gamma W_{prox}^T \right) K s + Const $$

Using Kronecker properties: $K^T A K = (I \otimes c) A (I \otimes c^T) = A \otimes (cc^T)$.
Let $J_{base} = \frac{1}{M} X^T X$ and $H_{base} = -2 \frac{1}{M} X^T \tilde{Z}_{norm}$.
This gives our exact implementation:
$$ J_{expanded} = (J_{base} + \gamma I) \otimes (cc^T) $$
$$ H_{expanded} = (H_{base}^T - 2\gamma W_{prox}) \otimes c $$

**Conclusion (INT8)**: The code implements the exact, strictly sound quadratic relaxation for a multi-bit Hamiltonian. The $\gamma I$ addition inside the Kronecker product accurately represents the auto-correlation $W_{norm}^T W_{norm}$ penalty.

## 3. Binary (1-bit) BNext Formulation

For Binary layers, $W_{bin} \in \{-1, 1\}$.
The objective is simplified:
$$ \mathcal{L}(W_{bin}) = \frac{1}{M} \| \tilde{Z}_{norm} - X W_{bin} \|_2^2 + \gamma \| W_{bin} - W_{prox} \|_2^2 $$

Expanding gives:
$$ \mathcal{L}(W_{bin}) = W_{bin}^T (\frac{1}{M} X^T X) W_{bin} - 2 (\frac{1}{M} \tilde{Z}_{norm}^T X_{mat}) W_{bin} + \gamma (W_{bin}^T W_{bin} - 2 W_{prox}^T W_{bin}) $$

Since $W_{bin} \in \{-1, 1\}$, the term $W_{bin}^T W_{bin} = N$ (a strict constant). Therefore, it vanishes from the optimization target (unlike the INT8 case where $\| W_{norm} \|^2$ fluctuates).
$$ J_{binary} = \frac{1}{M} X^T X $$
$$ H_{binary} = -2\frac{1}{M} X^T \tilde{Z}_{norm} - 2\gamma W_{prox} $$

**Conclusion (Binary)**: For pure BNNs, we do *not* add $\gamma I$ to the $J$ matrix. The proximal pull is entirely absorbed into the linear bias $H$. 

> [!NOTE] 
> To achieve mathematical perfection, the implemented $\gamma$ bias in the code should use the continuous normalized trace `W_prox` instead of discrete sign traces, ensuring the Ising model captures the distance (confidence) of FP32 parameters correctly. This is the ultimate refinement applied to our BNN layers.
