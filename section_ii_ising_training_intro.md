## Ising-Accelerated Training Formulation

Unlike inference-side accelerators that execute a fixed set of trained weights, the proposed Ising path is embedded in the training loop and updates the binary weights themselves. For each mini-batch, the classical path first evaluates the forward pass and backpropagates the classification loss, producing the activation-gradient signal for each binary layer. This signal defines a Dynamic Target-QUBO pseudo-target

$$
\tilde{\mathbf{Z}}^{(k)} = \mathbf{Z}^{(k)} - \eta \nabla_{\mathbf{Z}^{(k)}} \mathcal{L}_{\mathrm{CE}},
$$

after which the discrete training update is written as a layer-local target-matching problem:

$$
\min_{\mathbf{W}^{(k)} \in \{-1,+1\}^{d_{\mathrm{out}}\times d_{\mathrm{in}}}}
\left\| \mathbf{A}^{(k)} {\mathbf{W}^{(k)}}^{T} - \tilde{\mathbf{Z}}^{(k)} \right\|_{F}^{2}.
$$

The corresponding QUBO is assembled from the mini-batch activations and targets, with $\mathbf{J}={\mathbf{A}}^{T}\mathbf{A}$ and output-channel fields $\mathbf{H}$, so the Ising solver participates in iterative weight optimization rather than post-training deployment. In the implementation, $\mathbf{J}$ and the batched $\mathbf{H}$ vectors are constructed on GPU, the field term can be folded into an augmented coupling matrix $\mathbf{J}_{\mathrm{aug}}$ with a fixed $+1$ auxiliary spin, and all output-channel subproblems are processed by a p-bit annealing solver with programmable sweeps, inverse temperature, and update probability. Thus, the proposed acceleration target is the discrete binary-weight update inside training, while the classical forward/backward path remains responsible for loss evaluation, target construction, and continuous-parameter learning.
