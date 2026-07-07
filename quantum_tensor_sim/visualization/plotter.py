"""
Matplotlib / Plotly visualization utilities for quantum dynamics results.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from typing import Optional, List

from ..simulation.dynamics import SimResult
from ..observables.correlations import return_rate


def plot_entanglement_growth(result: SimResult, ax: plt.Axes = None, label: str = ""):
    """
    S(t) at midchain bond with volume-law reference line.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    N = result.model_params.get("N", 0)
    ax.plot(result.times, result.entropy_mid, lw=2, label=f"S_mid {label}")
    ax.axhline(np.log(2) * N // 2, ls="--", color="gray", alpha=0.6,
               label="Volume law (N/2 ln2)")
    ax.set_xlabel("Time (ℏ/J)")
    ax.set_ylabel("Entanglement entropy S")
    ax.legend(fontsize=9)
    ax.set_title("Midchain Entanglement Entropy S(t)")
    return ax


def plot_entropy_profile(result: SimResult, n_snapshots: int = 6, ax: plt.Axes = None):
    """
    S(bond) at multiple time snapshots — shows light-cone propagation.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    profs = result.entropy_profiles
    if not profs:
        ax.set_title("No entropy profiles recorded")
        return ax
    n = min(n_snapshots, len(profs))
    cmap = plt.cm.plasma
    for k, prof in enumerate(profs[:n]):
        color = cmap(k / max(n - 1, 1))
        bonds = np.arange(len(prof))
        ax.plot(bonds, prof, "-o", color=color, ms=4, lw=1.5,
                label=f"t={result.times[k * max(1, len(result.times) // n)]:.1f}")
    ax.set_xlabel("Bond index")
    ax.set_ylabel("S(bond)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Entropy Profile S(bond) at Various Times")
    return ax


def plot_spin_heatmap(result: SimResult, ax: plt.Axes = None):
    """
    ⟨Sz_i⟩(t) as a 2D colormap. Light-cone structure visible for short-range models.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    mag = result.magnetization    # shape (n_times, N)
    img = ax.imshow(
        mag.T,
        aspect="auto",
        origin="lower",
        extent=[result.times[0], result.times[-1], -0.5, mag.shape[1] - 0.5],
        cmap="RdBu_r",
        vmin=-0.5, vmax=0.5,
    )
    plt.colorbar(img, ax=ax, label="⟨Sz⟩")
    ax.set_xlabel("Time (ℏ/J)")
    ax.set_ylabel("Site")
    ax.set_title("Local Magnetization ⟨Sz_i⟩(t)")
    return ax


def plot_loschmidt(result: SimResult, ax: plt.Axes = None):
    """
    Loschmidt echo L(t) and return rate r(t). Kinks → DQPTs.
    """
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    else:
        axes = [ax, ax]
    N  = result.model_params.get("N", 1)
    rr = return_rate(result.loschmidt, N)

    axes[0].plot(result.times, result.loschmidt, lw=2, color="teal")
    axes[0].set_xlabel("Time"); axes[0].set_ylabel("L(t)")
    axes[0].set_title("Loschmidt Echo L(t) = |⟨ψ(0)|ψ(t)⟩|²")

    axes[1].plot(result.times, rr, lw=2, color="darkorange")
    axes[1].set_xlabel("Time"); axes[1].set_ylabel("r(t)")
    axes[1].set_title("Return Rate r(t) = -ln L / N  (kinks = DQPTs)")
    return axes


def plot_bond_dimension(result: SimResult, ax: plt.Axes = None):
    """Max bond dimension chi_max(t) — shows entanglement growth cost."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3))
    if not result.bond_dims:
        return ax
    max_chi = [max(bd) for bd in result.bond_dims]
    times   = result.times[:len(max_chi)]
    ax.plot(times, max_chi, lw=2, color="slateblue")
    chi_cap = result.model_params.get("chi_max", 64)
    ax.axhline(chi_cap, ls="--", color="red", alpha=0.6, label=f"chi_max={chi_cap}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Max bond dim χ")
    ax.set_title("MPS Bond Dimension Growth")
    ax.legend(fontsize=9)
    return ax


def full_dashboard(result: SimResult, figsize=(14, 10)):
    """
    4-panel summary dashboard:
    top-left:  S(t) | top-right: S(bond) profiles
    bot-left: heatmap | bot-right: Loschmidt
    """
    fig = plt.figure(figsize=figsize)
    gs  = GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    plot_entanglement_growth(result, ax=ax1)
    plot_entropy_profile(result, ax=ax2)
    plot_spin_heatmap(result, ax=ax3)
    plot_loschmidt(result, ax=ax4)
    p = result.model_params
    fig.suptitle(f"Quantum Quench Dynamics  N={p.get('N')}  "
                 f"J={p.get('J')}  Δ={p.get('Delta')}  W={p.get('W')}",
                 fontsize=13, fontweight="bold")
    return fig