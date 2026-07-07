"""
Matrix Product State (MPS) for 1D quantum spin chains.

Conventions
-----------
tensors[i] has shape (chi_L, d, chi_R)
  chi_L / chi_R : left / right bond dimensions
  d             : local Hilbert-space dimension (2 for spin-1/2)
  boundary      : chi_L[0] = chi_R[N-1] = 1

Spin basis: |0> = |up>, |1> = |down>
"""

from __future__ import annotations
from typing import List, Optional
import numpy as np
from scipy.linalg import svd as sp_svd


def spin_operators() -> dict:
    I  = np.eye(2, dtype=complex)
    Sz = np.array([[0.5, 0.], [0., -0.5]], dtype=complex)
    Sp = np.array([[0., 1.], [0., 0.]], dtype=complex)
    Sm = np.array([[0., 0.], [1., 0.]], dtype=complex)
    Sx = (Sp + Sm) / 2.
    Sy = (Sp - Sm) / 2j
    return {"I": I, "Sz": Sz, "Sp": Sp, "Sm": Sm, "Sx": Sx, "Sy": Sy}


class MPS:
    """
    Matrix Product State with full canonical form support,
    SVD truncation, and entanglement diagnostics.
    """

    def __init__(self, N: int, d: int = 2, chi_max: int = 128,
                 tensors: Optional[List[np.ndarray]] = None, dtype=complex):
        self.N = N
        self.d = d
        self.chi_max = chi_max
        self.dtype = dtype
        self._trunc_error = 0.0
        if tensors is not None:
            self.tensors = [t.astype(dtype) for t in tensors]
        else:
            self._init_product("up")

    # ------------------------------------------------------------------ #
    #  Constructors                                                        #
    # ------------------------------------------------------------------ #

    def _init_product(self, state: str = "up"):
        self.tensors = []
        for i in range(self.N):
            if   state == "up":     vec = np.array([1., 0.], dtype=self.dtype)
            elif state == "down":   vec = np.array([0., 1.], dtype=self.dtype)
            elif state == "plus":   vec = np.array([1., 1.], dtype=self.dtype) / np.sqrt(2)
            elif state == "neel":
                vec = np.array([1., 0.], dtype=self.dtype) if i % 2 == 0 \
                      else np.array([0., 1.], dtype=self.dtype)
            else:
                raise ValueError(f"Unknown state '{state}'")
            self.tensors.append(vec.reshape(1, self.d, 1))

    @classmethod
    def product_state(cls, N, state="neel", d=2, chi_max=128, dtype=complex):
        mps = cls(N=N, d=d, chi_max=chi_max, dtype=dtype)
        mps._init_product(state)
        return mps

    @classmethod
    def from_statevector(cls, psi: np.ndarray, d=2, chi_max=512, svd_tol=0., dtype=complex):
        """SVD-decompose a full statevector |psi> into MPS form."""
        N = round(np.log(len(psi)) / np.log(d))
        assert d**N == len(psi)
        mps = cls(N=N, d=d, chi_max=chi_max, dtype=dtype)
        mps.tensors = []
        psi_curr = np.array(psi, dtype=dtype).reshape(1, -1)
        for i in range(N - 1):
            chi_L = psi_curr.shape[0]
            psi_curr = psi_curr.reshape(chi_L * d, d**(N - i - 1))
            U, s, Vh = sp_svd(psi_curr, full_matrices=False)
            keep = max(1, min(chi_max, int(np.sum(s > svd_tol * s[0] + 1e-300))))
            U, s, Vh = U[:, :keep], s[:keep], Vh[:keep, :]
            mps.tensors.append(U.reshape(chi_L, d, keep))
            psi_curr = np.diag(s) @ Vh
        chi_L = psi_curr.shape[0]
        mps.tensors.append(psi_curr.reshape(chi_L, d, 1))
        return mps

    @classmethod
    def random(cls, N, d=2, chi=4, dtype=complex):
        mps = cls(N=N, d=d, chi_max=chi, dtype=dtype)
        mps.tensors = []
        chi_L = 1
        for i in range(N):
            chi_R = chi if i < N - 1 else 1
            A = np.random.randn(chi_L, d, chi_R).astype(dtype)
            if np.iscomplexobj(A):
                A += 1j * np.random.randn(chi_L, d, chi_R)
            mps.tensors.append(A)
            chi_L = chi_R
        mps.normalize()
        return mps

    # ------------------------------------------------------------------ #
    #  Canonical forms                                                     #
    # ------------------------------------------------------------------ #

    def left_canonicalize(self, upto: int = -1):
        """Left-canonical (A†A = I) for sites 0 .. upto-1."""
        if upto < 0: upto = self.N - 1
        for i in range(upto):
            A = self.tensors[i]
            cL, d, cR = A.shape
            Q, R = np.linalg.qr(A.reshape(cL * d, cR))
            self.tensors[i] = Q.reshape(cL, d, Q.shape[1])
            self.tensors[i+1] = np.einsum("ab,bcd->acd", R, self.tensors[i+1])
        return self

    def right_canonicalize(self, downto: int = 0):
        """Right-canonical (BB† = I) for sites downto+1 .. N-1."""
        for i in range(self.N - 1, downto, -1):
            A = self.tensors[i]
            cL, d, cR = A.shape
            Q, R = np.linalg.qr(A.reshape(cL, d * cR).T)
            self.tensors[i] = Q.T.reshape(Q.shape[1], d, cR)
            self.tensors[i-1] = np.einsum("abc,cd->abd", self.tensors[i-1], R.T)
        return self

    def mixed_canonicalize(self, center: int) -> np.ndarray:
        """Mixed canonical with orthogonality center at `center`.
        Returns Schmidt values at the left bond of center."""
        self.left_canonicalize(upto=center)
        self.right_canonicalize(downto=center)
        A = self.tensors[center]
        cL, d, cR = A.shape
        _, s, _ = sp_svd(A.reshape(cL * d, cR), full_matrices=False)
        return s

    # ------------------------------------------------------------------ #
    #  SVD update (called by TEBD after two-site gate)                    #
    # ------------------------------------------------------------------ #

    def svd_bond(self, bond: int, chi_max: int = None, eps: float = 0.) -> np.ndarray:
        """SVD across bond, truncate, update tensors in place. Returns singular values."""
        if chi_max is None: chi_max = self.chi_max
        Al, Ar = self.tensors[bond], self.tensors[bond+1]
        cL, d, cM = Al.shape
        cM2, d2, cR = Ar.shape
        assert cM == cM2 and d == d2
        theta = np.einsum("asc,ctd->astd", Al, Ar).reshape(cL * d, d * cR)
        U, s, Vh = sp_svd(theta, full_matrices=False)
        keep = max(1, min(chi_max, int(np.sum(s > eps * s[0] + 1e-300))))
        self._trunc_error += float(np.linalg.norm(s[keep:])**2)
        s, U, Vh = s[:keep], U[:, :keep], Vh[:keep, :]
        self.tensors[bond]   = U.reshape(cL, d, keep)
        self.tensors[bond+1] = (np.diag(s) @ Vh).reshape(keep, d, cR)
        return s

    # ------------------------------------------------------------------ #
    #  Norms & inner products                                              #
    # ------------------------------------------------------------------ #

    def norm(self) -> float:
        C = np.ones((1, 1), dtype=self.dtype)
        for A in self.tensors:
            C = np.einsum("ab,asc,bsd->cd", C, A.conj(), A)
        return float(np.sqrt(abs(C[0, 0])))

    def normalize(self):
        n = self.norm()
        if n > 0: self.tensors[0] /= n
        return self

    def overlap(self, other: "MPS") -> complex:
        C = np.ones((1, 1), dtype=self.dtype)
        for Abra, Aket in zip(other.tensors, self.tensors):
            C = np.einsum("ab,asc,bsd->cd", C, Abra.conj(), Aket)
        return complex(C[0, 0])

    # ------------------------------------------------------------------ #
    #  Expectation values                                                  #
    # ------------------------------------------------------------------ #

    def expect_single(self, op: np.ndarray, site: int) -> complex:
        C = np.ones((1, 1), dtype=self.dtype)
        for i, A in enumerate(self.tensors):
            if i == site:
                C = np.einsum("ab,asc,st,btd->cd", C, A.conj(), op, A)
            else:
                C = np.einsum("ab,asc,bsd->cd", C, A.conj(), A)
        return complex(C[0, 0])

    def expect_two(self, op1, site1, op2, site2) -> complex:
        if site1 > site2:
            site1, site2, op1, op2 = site2, site1, op2, op1
        C = np.ones((1, 1), dtype=self.dtype)
        for i, A in enumerate(self.tensors):
            if i == site1 == site2:
                C = np.einsum("ab,asc,st,tu,bud->cd", C, A.conj(), op1, op2, A)
            elif i == site1:
                C = np.einsum("ab,asc,st,btd->cd", C, A.conj(), op1, A)
            elif i == site2:
                C = np.einsum("ab,asc,st,btd->cd", C, A.conj(), op2, A)
            else:
                C = np.einsum("ab,asc,bsd->cd", C, A.conj(), A)
        return complex(C[0, 0])

    def magnetization(self) -> np.ndarray:
        Sz = spin_operators()["Sz"]
        return np.array([np.real(self.expect_single(Sz, i)) for i in range(self.N)])

    # ------------------------------------------------------------------ #
    #  Entanglement                                                        #
    # ------------------------------------------------------------------ #

    def schmidt_values(self, bond: int) -> np.ndarray:
        s = self.copy().mixed_canonicalize(bond)
        return s / np.linalg.norm(s)

    def entanglement_entropy(self, bond: int, renyi: float = 1.) -> float:
        s = self.schmidt_values(bond)
        lam = s**2
        lam = lam[lam > 1e-15]
        if renyi == 1.:
            return float(-np.sum(lam * np.log(lam)))
        elif np.isinf(renyi):
            return float(-np.log(lam[0]))
        else:
            return float(np.log(np.sum(lam**renyi)) / (1 - renyi))

    def entropy_profile(self, renyi: float = 1.) -> np.ndarray:
        return np.array([self.entanglement_entropy(b, renyi) for b in range(self.N - 1)])

    # ------------------------------------------------------------------ #
    #  Full statevector (small N only)                                     #
    # ------------------------------------------------------------------ #

    def to_statevector(self) -> np.ndarray:
        if self.N > 22:
            raise MemoryError("N > 22: statevector too large")
        psi = self.tensors[0].reshape(self.d, -1)
        for A in self.tensors[1:]:
            cL, d, cR = A.shape
            psi = np.einsum("...i,ijk->...jk", psi.reshape(-1, cL), A).reshape(-1, cR)
        return psi.reshape(-1)

    # ------------------------------------------------------------------ #
    #  Utilities                                                           #
    # ------------------------------------------------------------------ #

    def bond_dims(self) -> List[int]:
        return [A.shape[2] for A in self.tensors[:-1]]

    def copy(self) -> "MPS":
        new = MPS(N=self.N, d=self.d, chi_max=self.chi_max, dtype=self.dtype)
        new.tensors = [A.copy() for A in self.tensors]
        new._trunc_error = self._trunc_error
        return new

    def __repr__(self):
        return (f"MPS(N={self.N}, d={self.d}, chi_max={self.chi_max}, "
                f"bonds={self.bond_dims()}, trunc_err={self._trunc_error:.2e})")