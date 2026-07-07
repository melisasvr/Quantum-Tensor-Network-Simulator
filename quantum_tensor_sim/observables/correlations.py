"""
Correlation functions, structure factors, and Loschmidt echo.
"""

import numpy as np
from ..core.mps import MPS, spin_operators


def spin_correlation(mps: MPS, op_name: str = "Sz") -> np.ndarray:
    """
    C[i,j] = <O_i O_j> - <O_i><O_j>  (connected correlation)
    Returns (N x N) array.
    """
    ops = spin_operators()
    op  = ops[op_name]
    N   = mps.N
    exp_vals = np.array([mps.expect_single(op, i) for i in range(N)])
    C = np.zeros((N, N), dtype=complex)
    for i in range(N):
        for j in range(i, N):
            two = mps.expect_two(op, i, op, j)
            C[i, j] = two - exp_vals[i] * exp_vals[j]
            C[j, i] = C[i, j]
    return np.real(C)


def structure_factor(mps: MPS, op_name: str = "Sz") -> np.ndarray:
    """
    S(k) = (1/N) Σ_{i,j} e^{ik(i-j)} C[i,j]
    Returns k-values and S(k).
    """
    N   = mps.N
    C   = spin_correlation(mps, op_name)
    ks  = 2 * np.pi * np.arange(N) / N
    Sk  = np.zeros(N, dtype=complex)
    for i in range(N):
        for j in range(N):
            Sk += C[i, j] * np.exp(1j * ks * (i - j))
    return ks, np.real(Sk) / N


def loschmidt_echo(psi0: np.ndarray, psi_t: np.ndarray) -> float:
    """L(t) = |<psi(0)|psi(t)>|^2."""
    overlap = np.dot(psi0.conj(), psi_t)
    return float(abs(overlap)**2)


def loschmidt_echo_mps(mps0: MPS, mps_t: MPS) -> float:
    """Loschmidt echo for MPS states."""
    return float(abs(mps0.overlap(mps_t))**2)


def return_rate(echo: np.ndarray, N: int) -> np.ndarray:
    """
    r(t) = -(1/N) log L(t)
    Non-analyticities = Dynamical Quantum Phase Transitions (DQPTs).
    """
    return -np.log(np.maximum(echo, 1e-300)) / N


def time_averaged_imbalance(magnetization: np.ndarray) -> float:
    """
    Imbalance I = (<n_even> - <n_odd>) / (<n_even> + <n_odd>)
    MBL signature: persists to late times.
    magnetization: (N,) array of <Sz_i> values.
    """
    even = magnetization[0::2].sum()
    odd  = magnetization[1::2].sum()
    denom = abs(even) + abs(odd)
    return float((even - odd) / denom) if denom > 1e-12 else 0.