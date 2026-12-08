import numpy as np

class SimulatedAnnealingIsingMachine:
    """
    CPU serial Metropolis-Hastings Simulated Annealing reference solver for
    the Ising Hamiltonian:
    Minimize: E(s) = s^T J s + h^T s
    Where s in {-1, 1}^N

    Reference-only CPU implementation kept for unit verification
    (``tests/test_ising.py``). Active neural-network training uses the batched
    hardware-aligned parallel pSA solver ``PBitCUDAIsingMachine`` in
    ``solver/cuda_ising.py`` (without Metropolis acceptance).
    """
    def __init__(self, num_sweeps=100, beta_init=0.1, beta_final=10.0, seed=None):
        self.num_sweeps = num_sweeps
        self.beta_init = beta_init
        self.beta_final = beta_final
        if seed is not None:
            np.random.seed(seed)
            
    def solve(self, J, h, init_state=None):
        """
        Solve the Ising model using Simulated Annealing.
        
        Args:
            J: Symmetric coupling matrix (N x N), ideally diagonal is 0.
            h: Linear bias field vector (N,).
            init_state: Initial state vector in {-1, 1}^N. If None, randomly initialized.
            
        Returns:
            s: Optimized binary state in {-1, 1}^N.
        """
        N = len(h)
        # Ensure zero diagonal for proper Ising formulation (diagonal only adds constant energy)
        J_diag_zero = J.copy()
        np.fill_diagonal(J_diag_zero, 0)
        
        if init_state is not None:
            s = init_state.copy()
        else:
            s = np.random.choice([-1, 1], size=N).astype(float)
            
        betas = np.linspace(self.beta_init, self.beta_final, self.num_sweeps)
        
        # Simulated Annealing Loop
        for beta in betas:
            # One sweep corresponds to N attempted spin flips
            # To vectorize partly and improve CPU speed, we randomize order
            indices = np.random.permutation(N)
            for i in indices:
                # Compute local field: 2 * sum(J_ij * s_j) + h_i
                # The energy change for flipping spin s_i -> -s_i is:
                # Delta E = -2 * s_i * (2 * J_i.T @ s + h_i)
                # Note: Because J is symmetric, s^T J s term for i is 2 * s_i * J[i, :] @ s
                local_field = 2.0 * np.dot(J_diag_zero[i, :], s) + h[i]
                delta_E = -2.0 * s[i] * local_field
                
                # Metropolis-Hastings criterion
                if delta_E < 0:
                    s[i] *= -1
                else:
                    prob = np.exp(-beta * delta_E)
                    if np.random.rand() < prob:
                        s[i] *= -1
                        
        return s
    
    def batched_solve(self, J, h, init_state=None, num_replicas=5):
        """
        Batched solving with multiple replicas to find a better global minimum.
        """
        best_s = None
        best_energy = float('inf')
        
        for _ in range(num_replicas):
            s = self.solve(J, h, init_state)
            # Eval energy
            energy = np.dot(s, np.dot(J, s)) + np.dot(h, s)
            if energy < best_energy:
                best_energy = energy
                best_s = s
                
        return best_s
