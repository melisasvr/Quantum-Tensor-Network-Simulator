"""
Time-Evolving Block Decimation (TEBD).

Implements 1st and 2nd order Suzuki-Trotter for nearest-neighbor
Hamiltonians.  Analytical two-site gates are provided for XXZ and
transverse-field Ising models.

Reference: Vidal (2004), PRL 93, 040502.
"""

from __future__ import annotations
from typing import Callable, List, Optional, Tuple
import numpy as np
from scipy.linalg import expm
from .mps import MPS


# ------------------------------------------------------------------ #
#  Gate factories                                                      #
# ------------------------------------------------------------------ #

def two_site_gate(h_bond: np.ndarray, dt: float) -> np.ndarray:
    """Generic gate U = exp(-i h dt) for a (d^2 x d^2) bond Hamiltonian."""
    return expm(-1j * dt * np.asarray(h_bond, dtype=complex))


def xxz_gate(J: float, Delta: float, dt: float) -> np.ndarray:
    """
    Analytical gate for h = J(Sx⊗Sx + Sy⊗Sy + Delta*Sz⊗Sz).

    Basis: |uu>, |ud>, |du>, |dd>  (u=up=0, d=down=1)

    Block diagonal:
      |uu>, |dd>  ->  exp(-i J Delta dt / 4)
      {|ud>, |du>} ->  exp(+i J Delta dt/4) [[cos, -i sin], [-i sin, cos]]
                       where the angle is J dt/2.
    """
    phi  = J * Delta * dt / 4
    ang  = J * dt / 2
    e_m  = np.exp(-1j * phi)   # |uu>, |dd> block
    e_p  = np.exp(+1j * phi)
    c, s = np.cos(ang), np.sin(ang)
    U = np.zeros((4, 4), dtype=complex)
    U[0, 0] = e_m
    U[1, 1] = e_p * c;   U[1, 2] = -1j * e_p * s
    U[2, 1] = -1j * e_p * s; U[2, 2] = e_p * c
    U[3, 3] = e_m
    return U


def ising_gate(J: float, dt: float) -> np.ndarray:
    """Gate for h = -J Sz⊗Sz (ZZ Ising coupling, diagonal)."""
    phi = J * dt / 4
    return np.diag([np.exp(1j*phi), np.exp(-1j*phi),
                    np.exp(-1j*phi), np.exp(1j*phi)])


def transverse_field_gate(Gamma: float, dt: float) -> np.ndarray:
    """Single-site gate for h = -Gamma Sx."""
    theta = Gamma * dt / 2
    return np.array([[np.cos(theta), 1j*np.sin(theta)],
                     [1j*np.sin(theta), np.cos(theta)]], dtype=complex)


def disorder_gate(h: float, dt: float) -> np.ndarray:
    """Single-site gate for h_i Sz  (random longitudinal field)."""
    phi = h * dt / 2
    return np.diag([np.exp(-1j*phi), np.exp(1j*phi)])


# ------------------------------------------------------------------ #
#  Gate application                                                    #
# ------------------------------------------------------------------ #

def apply_two_site_gate(mps: MPS, gate: np.ndarray, bond: int,
                        chi_max: int = None, svd_tol: float = 1e-12) -> np.ndarray:
    """
    Apply a (d^2 x d^2) two-site gate at bond, then SVD back to MPS.
    Returns post-truncation singular values.
    """
    d = mps.d
    G = gate.reshape(d, d, d, d)          # G[s0', s1', s0, s1]
    Al = mps.tensors[bond]                 # (cL, d, cM)
    Ar = mps.tensors[bond+1]               # (cM, d, cR)
    cL, _, cM = Al.shape;  _, _, cR = Ar.shape

    theta  = np.einsum("iaj,jbk->iabk", Al, Ar)
    theta  = np.einsum("cdab,iabk->icdk", G, theta)
    theta  = theta.reshape(cL * d, d * cR)

    U, s, Vh = np.linalg.svd(theta, full_matrices=False)
    if chi_max is None: chi_max = mps.chi_max
    keep = min(chi_max, len(s))
    if svd_tol > 0:
        keep = max(1, min(keep, int(np.sum(s / (s[0]+1e-300) > svd_tol))))

    mps._trunc_error += float(np.linalg.norm(s[keep:])**2)
    s, U, Vh = s[:keep], U[:, :keep], Vh[:keep, :]
    mps.tensors[bond]   = U.reshape(cL, d, keep)
    mps.tensors[bond+1] = (np.diag(s) @ Vh).reshape(keep, d, cR)
    return s


def apply_single_site_gate(mps: MPS, gate: np.ndarray, site: int):
    """Apply a (d x d) single-site gate in-place."""
    mps.tensors[site] = np.einsum("ij,ajk->aik", gate, mps.tensors[site])


# ------------------------------------------------------------------ #
#  TEBD engine                                                         #
# ------------------------------------------------------------------ #

class TEBD:
    """
    TEBD engine for real-time evolution of 1D chains.

    Parameters
    ----------
    mps               : initial MPS
    bond_gates        : list of N-1 two-site gates  (d^2 x d^2 each)
    single_site_gates : optional list of N single-site gates (d x d)
    order             : Trotter order (1 or 2)
    """

    def __init__(self, mps: MPS, bond_gates: List[np.ndarray],
                 single_site_gates: Optional[List[np.ndarray]] = None,
                 order: int = 2):
        self.mps   = mps
        self.gates = bond_gates
        self.ss    = single_site_gates
        self.order = order
        self.N     = mps.N
        self.t     = 0.

    def _apply_even(self, gates):
        for b in range(0, self.N - 1, 2):
            apply_two_site_gate(self.mps, gates[b], b)

    def _apply_odd(self, gates):
        for b in range(1, self.N - 1, 2):
            apply_two_site_gate(self.mps, gates[b], b)

    def _apply_ss(self):
        if self.ss:
            for i, g in enumerate(self.ss):
                apply_single_site_gate(self.mps, g, i)

    def step(self, dt: float):
        """One Trotter step of size dt."""
        if self.order == 1:
            self._apply_even(self.gates)
            self._apply_odd(self.gates)
            self._apply_ss()
        elif self.order == 2:
            self._apply_even(self.gates)
            self._apply_odd(self.gates)
            self._apply_even(self.gates)
            self._apply_ss()
        else:
            raise ValueError("order must be 1 or 2")
        self.t += dt

    def run(self, n_steps: int, dt: float,
            callback: Callable = None, every: int = 1):
        """Evolve for n_steps*dt, calling callback(mps, t, step) periodically."""
        for s in range(n_steps):
            self.step(dt)
            if callback and s % every == 0:
                callback(self.mps, self.t, s)


# ------------------------------------------------------------------ #
#  Convenience builders                                                #
# ------------------------------------------------------------------ #

def build_tebd_xxz(N, J=1., Delta=1., dt=0.05,
                   disorder=None, chi_max=64,
                   initial="neel", order=2) -> Tuple[TEBD, MPS]:
    """TEBD engine for the Heisenberg XXZ model."""
    mps   = MPS.product_state(N=N, state=initial, chi_max=chi_max)
    bonds = [xxz_gate(J, Delta, dt) for _ in range(N-1)]
    ss    = ([disorder_gate(disorder[i], dt) for i in range(N)]
             if disorder is not None else None)
    return TEBD(mps, bonds, ss, order=order), mps


def build_tebd_tfim(N, J=1., Gamma=0.5, dt=0.05,
                    chi_max=64, initial="up", order=2) -> Tuple[TEBD, MPS]:
    """TEBD engine for the transverse-field Ising model."""
    mps   = MPS.product_state(N=N, state=initial, chi_max=chi_max)
    bonds = [ising_gate(J, dt) for _ in range(N-1)]
    ss    = [transverse_field_gate(Gamma, dt) for _ in range(N)]
    return TEBD(mps, bonds, ss, order=order), mps