"""
High-level simulation drivers for:
  - Quantum quench dynamics
  - Floquet (periodic driving)
  - Open-system evolution (Lindblad)
  - Disorder-averaged observables (MBL studies)
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..core.mps import MPS
from ..core.tebd import TEBD, build_tebd_xxz, build_tebd_tfim, xxz_gate, ising_gate
from ..models.hamiltonians import XXZModel, TFIMModel, LindbladDissipators
from ..observables.entropy import entropy_profile
from ..observables.correlations import loschmidt_echo_mps, spin_correlation


@dataclass
class SimResult:
    """Container for simulation results."""
    times:            np.ndarray
    entropy_mid:      np.ndarray          # S(t) at midchain bond
    entropy_profiles: List[np.ndarray]    # S(bond) at sampled times
    magnetization:    np.ndarray          # shape (n_times, N)
    loschmidt:        np.ndarray          # L(t)
    bond_dims:        List[List[int]]     # chi(bond) at sampled times
    model_params:     dict = field(default_factory=dict)

    @property
    def return_rate(self) -> np.ndarray:
        N = self.magnetization.shape[1]
        return -np.log(np.maximum(self.loschmidt, 1e-300)) / N


# ------------------------------------------------------------------ #
#  Quench dynamics                                                     #
# ------------------------------------------------------------------ #

def run_quench(
    N:           int,
    J:           float,
    Delta:       float,
    W:           float      = 0.,
    dt:          float      = 0.05,
    T_max:       float      = 10.,
    chi_max:     int        = 64,
    initial:     str        = "neel",
    order:       int        = 2,
    measure_every: int      = 5,
    seed:        Optional[int] = None,
) -> SimResult:
    """
    Quench dynamics of the Heisenberg XXZ chain.

    Starts from `initial` product state and evolves under H_XXZ + disorder.
    Records entanglement entropy, magnetization, and Loschmidt echo.
    """
    # Disorder realization
    rng      = np.random.default_rng(seed)
    disorder = rng.uniform(-W, W, N) if W > 0 else None

    engine, mps = build_tebd_xxz(
        N=N, J=J, Delta=Delta, dt=dt,
        disorder=disorder, chi_max=chi_max,
        initial=initial, order=order
    )
    mps0 = mps.copy()   # save initial state for Loschmidt echo
    mid  = N // 2 - 1  # midchain bond

    n_steps = int(T_max / dt)
    n_meas  = n_steps // measure_every + 1

    times      = np.zeros(n_meas)
    S_mid      = np.zeros(n_meas)
    S_profiles = []
    mag        = np.zeros((n_meas, N))
    L_echo     = np.zeros(n_meas)
    bonds      = []
    idx        = 0

    def record(mps, t, step):
        nonlocal idx
        if step % measure_every != 0 and step > 0:
            return
        times[idx]  = t
        S_mid[idx]  = mps.entanglement_entropy(mid)
        mag[idx]    = mps.magnetization()
        L_echo[idx] = loschmidt_echo_mps(mps0, mps)
        if idx % 10 == 0:
            S_profiles.append(entropy_profile(mps))
        bonds.append(mps.bond_dims())
        idx += 1

    record(mps, 0., 0)
    engine.run(n_steps, dt, callback=record, every=measure_every)

    return SimResult(
        times=times[:idx], entropy_mid=S_mid[:idx],
        entropy_profiles=S_profiles,
        magnetization=mag[:idx], loschmidt=L_echo[:idx],
        bond_dims=bonds,
        model_params=dict(N=N, J=J, Delta=Delta, W=W, chi_max=chi_max)
    )


# ------------------------------------------------------------------ #
#  Floquet dynamics                                                    #
# ------------------------------------------------------------------ #

def run_floquet(
    N:            int,
    J:            float    = 1.,
    Delta:        float    = 1.,
    kick_strength: float   = 0.5,
    n_periods:    int      = 50,
    dt_per_period: float   = 0.05,
    chi_max:      int      = 64,
    initial:      str      = "neel",
) -> SimResult:
    """
    Stroboscopic Floquet evolution (kicked XXZ).
    Records observables at each full period.
    """
    period      = 1.  # normalized period
    steps_half  = max(1, int(period / (2 * dt_per_period)))
    dt          = period / (2 * steps_half)

    # Pre-quench half-period gates
    gates_half = [xxz_gate(J, Delta, dt) for _ in range(N-1)]
    # Kick: exp(-i kick_strength Sz dt) at each site
    from ..core.tebd import disorder_gate
    kick_gates = [disorder_gate(kick_strength, 1.) for _ in range(N)]

    mps = MPS.product_state(N=N, state=initial, chi_max=chi_max)
    mps0 = mps.copy()
    mid  = N // 2 - 1

    from ..core.tebd import apply_two_site_gate, apply_single_site_gate

    times_list, S_mid_list, mag_list, L_list = [], [], [], []

    for period_idx in range(n_periods):
        # Half-period forward
        for _ in range(steps_half):
            for b in range(0, N-1, 2): apply_two_site_gate(mps, gates_half[b], b)
            for b in range(1, N-1, 2): apply_two_site_gate(mps, gates_half[b], b)
        # Kick
        for i, g in enumerate(kick_gates):
            apply_single_site_gate(mps, g, i)
        # Half-period backward (time-reversal symmetric Floquet)
        for _ in range(steps_half):
            for b in range(0, N-1, 2): apply_two_site_gate(mps, gates_half[b], b)
            for b in range(1, N-1, 2): apply_two_site_gate(mps, gates_half[b], b)

        t = (period_idx + 1) * period
        times_list.append(t)
        S_mid_list.append(mps.entanglement_entropy(mid))
        mag_list.append(mps.magnetization())
        L_list.append(loschmidt_echo_mps(mps0, mps))

    return SimResult(
        times=np.array(times_list),
        entropy_mid=np.array(S_mid_list),
        entropy_profiles=[],
        magnetization=np.array(mag_list),
        loschmidt=np.array(L_list),
        bond_dims=[],
        model_params=dict(N=N, J=J, Delta=Delta, kick_strength=kick_strength)
    )


# ------------------------------------------------------------------ #
#  Open-system (Lindblad) via quantum trajectories                    #
# ------------------------------------------------------------------ #

def run_lindblad_trajectories(
    N:           int,
    J:           float  = 1.,
    Delta:       float  = 1.,
    gamma_deph:  float  = 0.1,
    dt:          float  = 0.05,
    T_max:       float  = 5.,
    chi_max:     int    = 32,
    n_trajectories: int = 20,
    initial:     str    = "neel",
) -> Dict:
    """
    Quantum trajectory (Monte Carlo wave function) simulation
    for the Lindblad master equation with dephasing noise.

    Returns trajectory-averaged observables.
    """
    model = XXZModel(N=N, J=J, Delta=Delta)
    diss  = LindbladDissipators(N=N, gamma_deph=gamma_deph)

    from ..core.tebd import disorder_gate

    n_steps   = int(T_max / dt)
    S_list, mag_list = [], []

    for traj in range(n_trajectories):
        engine, mps = build_tebd_xxz(N=N, J=J, Delta=Delta, dt=dt,
                                     chi_max=chi_max, initial=initial)
        mid = N // 2 - 1
        S_traj, mag_traj = [], []

        for step in range(n_steps):
            engine.step(dt)

            # Quantum jump: randomly apply jump operator with prob gamma_deph * dt
            for site in range(N):
                p_jump = gamma_deph * dt
                if np.random.random() < p_jump:
                    # Dephasing: measure Sz, project
                    Sz_expect = float(np.real(engine.mps.expect_single(
                        np.array([[0.5,0],[0,-0.5]], dtype=complex), site)))
                    proj = np.diag([1., 0.] if Sz_expect > 0 else [0., 1.])
                    from ..core.tebd import apply_single_site_gate
                    apply_single_site_gate(engine.mps, proj, site)
                    engine.mps.normalize()

            S_traj.append(engine.mps.entanglement_entropy(mid))
            mag_traj.append(engine.mps.magnetization())

        S_list.append(S_traj)
        mag_list.append(mag_traj)

    return {
        "S_avg":  np.mean(S_list, axis=0),
        "S_std":  np.std(S_list, axis=0),
        "mag_avg": np.mean(mag_list, axis=0),
        "times":   np.arange(1, n_steps+1) * dt,
    }