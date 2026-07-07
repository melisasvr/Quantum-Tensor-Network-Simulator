"""
Main demo runner — Quantum Tensor Network Simulator.

Run:
    python main.py --demo quench         # Heisenberg quench
    python main.py --demo mbl            # Many-body localization
    python main.py --demo floquet        # Floquet driving
    python main.py --demo compare        # TEBD vs exact diag
    python main.py --demo scaling        # Scaling with chi_max
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

from quantum_tensor_sim.simulation.dynamics import run_quench, run_floquet
from quantum_tensor_sim.benchmarks.exact_diag import compare_tebd_vs_ed
from quantum_tensor_sim.visualization.plotter import full_dashboard, plot_entanglement_growth
from quantum_tensor_sim.core.mps import MPS
from quantum_tensor_sim.models.hamiltonians import XXZModel


def demo_quench():
    print("=== Heisenberg XXZ Quench (Néel → H) ===")
    result = run_quench(
        N=12, J=1., Delta=1., W=0.,
        dt=0.05, T_max=8.,
        chi_max=64, initial="neel", seed=0
    )
    print(f"Final S_mid = {result.entropy_mid[-1]:.4f}")
    print(f"Truncation error = {result.model_params.get('trunc_err', 'N/A')}")
    fig = full_dashboard(result)
    plt.savefig("quench_dashboard.png", dpi=150, bbox_inches="tight")
    plt.show()


def demo_mbl():
    print("=== Many-Body Localization (W = 3) ===")
    result_clean = run_quench(N=12, J=1., Delta=1., W=0.,
                               dt=0.05, T_max=10., chi_max=64, seed=0)
    result_mbl   = run_quench(N=12, J=1., Delta=1., W=3.,
                               dt=0.05, T_max=10., chi_max=64, seed=0)

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_entanglement_growth(result_clean, ax=ax, label="W=0 (ergodic)")
    plot_entanglement_growth(result_mbl,   ax=ax, label="W=3 (MBL)")
    ax.set_title("Entanglement Growth: Ergodic vs MBL")
    # Logarithmic fit for MBL
    t  = result_mbl.times[5:]
    S  = result_mbl.entropy_mid[5:]
    if len(t) > 3:
        p  = np.polyfit(np.log(t + 0.1), S, 1)
        ax.plot(result_mbl.times, p[0] * np.log(result_mbl.times + 0.1) + p[1],
                "--", alpha=0.6, label=f"log fit: slope={p[0]:.3f}")
    ax.legend()
    plt.savefig("mbl_entropy.png", dpi=150, bbox_inches="tight")
    plt.show()


def demo_floquet():
    print("=== Floquet Dynamics (kicked XXZ) ===")
    result = run_floquet(N=10, J=1., Delta=1., kick_strength=0.4,
                         n_periods=60, chi_max=32)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(result.times, result.entropy_mid, lw=2)
    axes[0].set_xlabel("Period"); axes[0].set_ylabel("S_mid")
    axes[0].set_title("Floquet Entanglement Growth")
    axes[1].plot(result.times, result.loschmidt, lw=2, color="teal")
    axes[1].set_xlabel("Period"); axes[1].set_ylabel("L")
    axes[1].set_title("Loschmidt Echo (stroboscopic)")
    plt.tight_layout()
    plt.savefig("floquet.png", dpi=150, bbox_inches="tight")
    plt.show()


def demo_compare():
    print("=== TEBD vs Exact Diagonalization (N=8) ===")
    data = compare_tebd_vs_ed(N=8, J=1., Delta=1., W=0., T_max=4.,
                               dt=0.05, chi_max=64, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(data["times"], data["tebd_entropy"], "b-",  lw=2, label="TEBD")
    axes[0].plot(data["times"], data["ed_entropy"],   "r--", lw=2, label="Exact diag")
    axes[0].set_xlabel("Time"); axes[0].set_ylabel("S_mid")
    axes[0].set_title("TEBD vs ED: Entanglement Entropy")
    axes[0].legend()

    err = np.abs(data["tebd_entropy"] - data["ed_entropy"])
    axes[1].semilogy(data["times"], err + 1e-16, "k-", lw=2)
    axes[1].set_xlabel("Time"); axes[1].set_ylabel("|S_TEBD - S_ED|")
    axes[1].set_title("TEBD Error vs Exact Diagonalization")
    plt.tight_layout()
    plt.savefig("tebd_vs_ed.png", dpi=150, bbox_inches="tight")
    plt.show()


def demo_scaling():
    print("=== Scaling: chi_max vs accuracy ===")
    chi_values = [4, 8, 16, 32, 64]
    ref   = compare_tebd_vs_ed(N=8, J=1., Delta=1., W=0., T_max=4., dt=0.05,
                                chi_max=128, seed=0)
    errs  = []
    for chi in chi_values:
        data = compare_tebd_vs_ed(N=8, J=1., Delta=1., W=0., T_max=4., dt=0.05,
                                   chi_max=chi, seed=0)
        errs.append(np.max(np.abs(data["tebd_entropy"] - ref["tebd_entropy"])))
        print(f"chi={chi:3d}  max |err| = {errs[-1]:.6f}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(chi_values, errs, "o-", lw=2)
    ax.set_xlabel("Bond dimension χ_max")
    ax.set_ylabel("Max |S error|")
    ax.set_title("TEBD Accuracy vs Bond Dimension")
    plt.savefig("scaling.png", dpi=150, bbox_inches="tight")
    plt.show()


DEMOS = {
    "quench":  demo_quench,
    "mbl":     demo_mbl,
    "floquet": demo_floquet,
    "compare": demo_compare,
    "scaling": demo_scaling,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", choices=list(DEMOS.keys()), default="quench")
    args = parser.parse_args()
    DEMOS[args.demo]()