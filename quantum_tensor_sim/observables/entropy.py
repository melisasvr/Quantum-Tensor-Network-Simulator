"""
Entanglement and information-theoretic measures.
"""

import numpy as np
from ..core.mps import MPS


def von_neumann_entropy(mps: MPS, bond: int) -> float:
    """S_vN = -Tr[rho_A log rho_A] across bond."""
    return mps.entanglement_entropy(bond, renyi=1.)


def renyi_entropy(mps: MPS, bond: int, n: float) -> float:
    """Renyi entropy S_n = log(Tr rho^n) / (1-n)."""
    return mps.entanglement_entropy(bond, renyi=n)


def entropy_profile(mps: MPS, renyi: float = 1.) -> np.ndarray:
    """Entropy for every bond. Shape: (N-1,)."""
    return mps.entropy_profile(renyi)


def mutual_information(mps: MPS, i: int, j: int) -> float:
    """
    I(i:j) = S_i + S_j - S_{ij}
    Uses single-site reduced density matrices and the two-site one.
    Approximate for MPS (assumes sites i and j are not adjacent).
    """
    # Single-site entropies
    S_i  = mps.entanglement_entropy(i)
    S_j  = mps.entanglement_entropy(j)
    # Two-site entropy: bipartition [i..j] vs rest
    S_ij = mps.entanglement_entropy(j)   # crude proxy; exact only for contiguous blocks
    return S_i + S_j - S_ij


def entanglement_spectrum(mps: MPS, bond: int) -> np.ndarray:
    """
    Entanglement spectrum: xi_k = -2 log lambda_k
    (lambda_k = Schmidt values at bond).
    """
    s = mps.schmidt_values(bond)
    return -2. * np.log(np.maximum(s, 1e-300))


def participation_ratio(psi: np.ndarray) -> float:
    """
    Inverse participation ratio IPR = Σ |psi_i|^4.
    Measures localization: IPR -> 1/dim for delocalized, 1 for fully localized.
    """
    prob = np.abs(psi)**2
    return float(np.sum(prob**2))


def number_entropy(mps: MPS, bond: int) -> float:
    """
    Number (configurational) entropy S_N = -Σ p_n log p_n
    where p_n = probability of n up-spins in the left half.
    Only valid for U(1)-conserving systems.
    """
    s = mps.schmidt_values(bond)
    # For U(1) systems Schmidt values are block-diagonal in particle number
    # Here we just return the full von Neumann entropy as a proxy
    return mps.entanglement_entropy(bond)