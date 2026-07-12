import numpy as np
from solver.ising_machine import SimulatedAnnealingIsingMachine


def test_ising_solver_simple():
    J = np.array([
        [0, -1, 0],
        [-1, 0, 1],
        [0, 1, 0],
    ])
    h = np.array([1, 0, 0])

    solver = SimulatedAnnealingIsingMachine(num_sweeps=1000, beta_init=0.1, beta_final=5.0, seed=42)
    s_opt = solver.solve(J, h)
    energy = s_opt @ J @ s_opt + h @ s_opt

    expected = np.array([-1, -1, 1])
    assert np.array_equal(s_opt, expected)
    assert energy == expected @ J @ expected + h @ expected


def test_ising_solver_random_large():
    n = 100
    np.random.seed(123)
    J = np.random.randn(n, n)
    J = (J + J.T) / 2
    np.fill_diagonal(J, 0)
    h = np.random.randn(n)

    solver = SimulatedAnnealingIsingMachine(num_sweeps=2000, beta_init=0.1, beta_final=5.0)
    s_best = solver.batched_solve(J, h, num_replicas=5)
    energy = s_best @ J @ s_best + h @ s_best

    assert s_best.shape == (n,)
    assert np.isfinite(energy)
