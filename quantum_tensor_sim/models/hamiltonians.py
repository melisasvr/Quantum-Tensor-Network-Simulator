"""
Physical Hamiltonians: full dense/sparse matrices for exact diagonalization,
and bond-operator dictionaries for TEBD.

Models
------
- Heisenberg XXZ (with disorder → MBL)
- Transverse-field Ising (TFIM)
- Floquet-driven XXZ
- Lindblad dissipators for open systems
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from scipy.sparse import kron as sp_kron, eye as sp_eye, csr_matrix
from scipy.sparse.linalg import eigsh

# ── Pauli / spin operators ──────────────────────────────────────────
_I2 = np.eye(2, dtype=complex)
_Sz = np.array([[.5, 0.],[0., -.5]], dtype=complex)
_Sp = np.array([[0., 1.],[0., 0.]], dtype=complex)
_Sm = np.array([[0., 0.],[1., 0.]], dtype=complex)
_Sx = (_Sp + _Sm) / 2.
_Sy = (_Sp - _Sm) / 2j


def _embed(op, site, N):
    """Embed single-site op into full 2^N Hilbert space."""
    ops = [_I2] * N
    ops[site] = op
    result = ops[0]
    for o in ops[1:]:
        result = np.kron(result, o)
    return result


def _embed_sp(op, site, N):
    ops = [sp_eye(2, format="csr")] * N
    ops[site] = csr_matrix(op)
    result = ops[0]
    for o in ops[1:]:
        result = sp_kron(result, o, format="csr")
    return result


# ── Heisenberg XXZ ───────────────────────────────────────────────────

@dataclass
class XXZModel:
    """
    H = J Σ_i (Sx_i Sx_{i+1} + Sy_i Sy_{i+1} + Delta Sz_i Sz_{i+1})
        + Σ_i h_i Sz_i   (h_i ~ U[-W, W])
    """
    N:     int
    J:     float = 1.
    Delta: float = 1.
    W:     float = 0.
    seed:  Optional[int] = None
    pbc:   bool  = False

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.disorder: np.ndarray = rng.uniform(-self.W, self.W, self.N)

    def bond_hamiltonian(self) -> np.ndarray:
        """4x4 two-site Hamiltonian in {uu,ud,du,dd} basis."""
        return self.J * (np.kron(_Sx, _Sx) + np.kron(_Sy, _Sy)
                         + self.Delta * np.kron(_Sz, _Sz))

    def full_hamiltonian(self) -> np.ndarray:
        dim = 2**self.N
        H   = np.zeros((dim, dim), dtype=complex)
        bonds = list(range(self.N - 1)) + ([self.N-1] if self.pbc else [])
        for i in bonds:
            j = (i+1) % self.N
            for oa, ob in [(_Sx,_Sx),(_Sy,_Sy)]:
                H += self.J * (_embed(oa,i,self.N) @ _embed(ob,j,self.N))
            H += self.J*self.Delta * (_embed(_Sz,i,self.N) @ _embed(_Sz,j,self.N))
        for i in range(self.N):
            H += self.disorder[i] * _embed(_Sz, i, self.N)
        return H

    def full_hamiltonian_sparse(self) -> csr_matrix:
        N = self.N
        bonds = list(range(N-1)) + ([N-1] if self.pbc else [])
        H = csr_matrix((2**N, 2**N), dtype=complex)
        for i in bonds:
            j = (i+1) % N
            for oa, ob in [(_Sx,_Sx),(_Sy,_Sy)]:
                H = H + self.J * (_embed_sp(oa,i,N).dot(_embed_sp(ob,j,N)))
            H = H + self.J*self.Delta * (_embed_sp(_Sz,i,N).dot(_embed_sp(_Sz,j,N)))
        for i in range(N):
            H = H + self.disorder[i] * _embed_sp(_Sz, i, N)
        return H

    def ground_state(self) -> Tuple[float, np.ndarray]:
        E, V = eigsh(self.full_hamiltonian_sparse(), k=1, which="SA")
        return float(E[0]), V[:, 0]


# ── Transverse-field Ising ───────────────────────────────────────────

@dataclass
class TFIMModel:
    """
    H = -J Σ Sz_i Sz_{i+1}  -  Gamma Σ Sx_i
    Critical point: Gamma/J = 1.
    """
    N:     int
    J:     float = 1.
    Gamma: float = 0.5
    pbc:   bool  = False

    def full_hamiltonian(self) -> np.ndarray:
        dim = 2**self.N
        H   = np.zeros((dim, dim), dtype=complex)
        bonds = list(range(self.N-1)) + ([self.N-1] if self.pbc else [])
        for i in bonds:
            j = (i+1) % self.N
            H -= self.J * (_embed(_Sz,i,self.N) @ _embed(_Sz,j,self.N))
        for i in range(self.N):
            H -= self.Gamma * _embed(_Sx, i, self.N)
        return H


# ── Floquet driving ──────────────────────────────────────────────────

@dataclass
class FloquetXXZ:
    """
    Stroboscopic Floquet unitary per period T:
      U_F = exp(-i H T/2) exp(-i H_kick) exp(-i H T/2)
    where H_kick = kick_strength * Σ Sz_i.
    """
    N:              int
    J:              float = 1.
    Delta:          float = 1.
    W:              float = 0.
    kick_strength:  float = 0.5
    period:         float = 2.
    seed:           Optional[int] = None

    def __post_init__(self):
        self._static = XXZModel(N=self.N, J=self.J, Delta=self.Delta,
                                W=self.W, seed=self.seed)

    def floquet_unitary(self) -> np.ndarray:
        from scipy.linalg import expm
        H = self._static.full_hamiltonian()
        H_kick = sum(self.kick_strength * _embed(_Sz,i,self.N)
                     for i in range(self.N))
        T  = self.period
        U1 = expm(-1j * H * T/2)
        Uk = expm(-1j * H_kick)
        return U1 @ Uk @ U1

    def quasi_energies(self) -> np.ndarray:
        vals = np.linalg.eigvals(self.floquet_unitary())
        return np.sort(np.angle(vals) / self.period)


# ── Lindblad ─────────────────────────────────────────────────────────

@dataclass
class LindbladDissipators:
    """
    Lindblad jump operators for open system dynamics.
    gamma_decay : amplitude damping (spontaneous emission)
    gamma_deph  : pure dephasing
    """
    N:           int
    gamma_decay: float = 0.
    gamma_deph:  float = 0.

    def jump_operators(self) -> List[np.ndarray]:
        ops = []
        for i in range(self.N):
            if self.gamma_decay > 0:
                ops.append(np.sqrt(self.gamma_decay) * _embed(_Sm, i, self.N))
            if self.gamma_deph > 0:
                ops.append(np.sqrt(self.gamma_deph)  * _embed(_Sz, i, self.N))
        return ops

    def lindblad_superoperator(self, H: np.ndarray) -> np.ndarray:
        """
        Build full Lindblad superoperator L acting on vectorized rho.
        d rho / dt = L @ vec(rho)
        """
        dim = H.shape[0]
        I   = np.eye(dim, dtype=complex)
        L   = -1j * (np.kron(H, I) - np.kron(I, H.T))
        for Lk in self.jump_operators():
            LdL = Lk.conj().T @ Lk
            L += (np.kron(Lk, Lk.conj())
                  - .5 * np.kron(LdL, I)
                  - .5 * np.kron(I, LdL.T))
        return L