"""
Exact diagonalization (ED) for small systems.
Used to validate TEBD results and study ground-state properties.
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import expm, eigh
from scipy.sparse.linalg import eigsh
from typing import Dict, List, Optional, Tuple

from ..models.hamiltonians import XXZModel, TFIMModel, _embed, _Sz, _Sp, _Sm, _Sx


class ExactDiag:
    """
    Exact diagonalization for a spin-1/2 chain (N <= 20 feasible).

    Builds the full Hamiltonian and provides:
    - Ground state energy + wavefunction
    - Real-time evolution
    - All observables (entropy, correlations, Loschmidt)
    """

    def __init__(self, model):
        """
        model : XXZModel or TFIMModel instance
        """
        self.model = model
        self.N     = model.N
        self.dim   = 2**model.N
        self._H    = None
        self._evals = None
        self._evecs = None

    @property
    def H(self) -> np.ndarray:
        if self._H is None:
            self._H = self.model.full_hamiltonian()
        return self._H

    def diagonalize(self):
        """Full diagonalization. O(dim^3)."""
        if self._evals is None:
            self._evals, self._evecs = eigh(self.H)
        return self._evals, self._evecs

    def ground_state(self) -> Tuple[float, np.ndarray]:
        """Return (E0, psi0)."""
        E, V = self.diagonalize()
        return float(E[0]), V[:, 0]

    def evolve(self, psi0: np.ndarray, t: float) -> np.ndarray:
        """
        Time-evolve |psi0> to time t:
          |psi(t)> = exp(-i H t) |psi0> = V exp(-i E t) V† |psi0>
        """
        E, V = self.diagonalize()
        c    = V.conj().T @ psi0          # coefficients in energy eigenbasis
        ct   = np.exp(-1j * E * t) * c   # time-evolved coefficients
        return V @ ct

    def time_series(
        self,
        psi0:     np.ndarray,
        times:    np.ndarray,
        observables: Optional[List[str]] = None,
    ) -> Dict:
        """
        Compute observables at all requested times.

        observables : list of "entropy", "magnetization", "loschmidt", "imbalance"
        """
        if observables is None:
            observables = ["entropy", "magnetization", "loschmidt"]

        E, V = self.diagonalize()
        c0   = V.conj().T @ psi0
        mid  = self.N // 2

        results = {k: [] for k in observables}
        results["times"] = times

        for t in times:
            ct   = np.exp(-1j * E * t) * c0
            psi  = V @ ct

            if "entropy" in observables:
                results["entropy"].append(self._entanglement_entropy(psi, mid))
            if "magnetization" in observables:
                results["magnetization"].append(self._magnetization(psi))
            if "loschmidt" in observables:
                ov = np.dot(psi0.conj(), psi)
                results["loschmidt"].append(float(abs(ov)**2))
            if "imbalance" in observables:
                results["imbalance"].append(self._imbalance(psi))

        for k in observables:
            results[k] = np.array(results[k])
        return results

    # ── Private observables ──────────────────────────────────────────

    def _entanglement_entropy(self, psi: np.ndarray, bond: int) -> float:
        """Von Neumann entropy of bipartition at bond via SVD."""
        dA = 2**(bond)
        dB = self.dim // dA
        M  = psi.reshape(dA, dB)
        _, s, _ = np.linalg.svd(M, full_matrices=False)
        s2 = s**2
        s2 = s2[s2 > 1e-15]
        return float(-np.sum(s2 * np.log(s2)))

    def _magnetization(self, psi: np.ndarray) -> np.ndarray:
        mag = np.zeros(self.N)
        prob = np.abs(psi)**2
        for mask in range(self.dim):
            for i in range(self.N):
                spin = 0.5 if ((mask >> i) & 1) == 0 else -0.5
                mag[i] += spin * prob[mask]
        return mag

    def _imbalance(self, psi: np.ndarray) -> float:
        mag = self._magnetization(psi)
        even = mag[0::2].sum()
        odd  = mag[1::2].sum()
        denom = abs(even) + abs(odd)
        return float((even - odd) / denom) if denom > 1e-10 else 0.


def compare_tebd_vs_ed(
    N: int = 8, J: float = 1., Delta: float = 1., W: float = 0.,
    T_max: float = 4., dt: float = 0.05, chi_max: int = 64,
    seed: int = 42
) -> Dict:
    """
    Run both TEBD and ED, compare entanglement entropy and magnetization.
    Returns dict with both results for plotting.
    """
    from ..simulation.dynamics import run_quench
    from ..core.mps import MPS

    rng = np.random.default_rng(seed)
    disorder = rng.uniform(-W, W, N) if W > 0 else np.zeros(N)

    # Build Neel initial state
    model = XXZModel(N=N, J=J, Delta=Delta, W=W, seed=seed)
    model.disorder = disorder

    # ── TEBD ──
    tebd_result = run_quench(
        N=N, J=J, Delta=Delta, W=W, dt=dt, T_max=T_max,
        chi_max=chi_max, initial="neel", seed=seed
    )

    # ── ED ──
    psi0_idx = sum(1 << i for i in range(1, N, 2))  # Neel state index
    psi0 = np.zeros(2**N, dtype=complex)
    psi0[psi0_idx] = 1.

    ed = ExactDiag(model)
    times = tebd_result.times
    ed_results = ed.time_series(psi0, times, ["entropy","magnetization","loschmidt"])

    return {
        "times":        times,
        "tebd_entropy": tebd_result.entropy_mid,
        "ed_entropy":   ed_results["entropy"],
        "tebd_mag":     tebd_result.magnetization,
        "ed_mag":       ed_results["magnetization"],
        "loschmidt_ed": ed_results["loschmidt"],
        "tebd_trunc_err": tebd_result.model_params.get("trunc_err", 0.),
    }