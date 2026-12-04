#!/usr/bin/env python3
"""Test 7 -- free-surface radiation outflow (EDGEOUTFLOW; Ni, Deng & Bai 2025, Sec. 2.5; slide 9). Sanity test.

A 3D slab of gas (16 x 16 x 16 cells on a lattice, periodic in x and y) floats in an empty, periodic 1 x 1 x 4 box,
so it has two free surfaces, at z = 1.5 and z = 2.5. Each cell sums the solid angles of the cones from its centre to
its MFM faces (Hopkins et al. 2018 style); cells whose faces leave an open solid angle Delta Omega > 0.1 pi
(EdgeOutflow_MinOpenSolidAngle) are free-surface cells, from which radiation escapes along the outward normal at the
rate c~ exp(-tau) Delta Omega L^2 / V (tau = half-cell optical depth), as in Ni+2025. The slab holds a
uniform, isotropic radiation field (no opacity, hydro frozen).
On this lattice the interior cells cover 3.90 pi, and the surface cells leave ~0.17 pi open (not 2 pi: the one-sided
MFM gradient matrix of a surface cell enlarges its remaining faces), above the 0.1 pi threshold.
Pass criteria:
  - interior cells (> 2 cells from the surfaces): mean covered solid angle within 5% of 4 pi and no cell flagged as
    a free surface (open solid angle < 0.1 pi);
  - surface cells: all flagged (open solid angle > 0.1 pi) with the outward normal along +/- z (|n_z| > 0.95);
  - after 2 light-crossing times of the slab: radiation has escaped (total E_r dropped by > 20%) and the flux in the
    surface cells points outwards.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "07_free_surface"
N1, Z0, Z1 = 16, 1.5, 2.5
CONFIG = ["BOX_PERIODIC", "BOX_LONG_Z=4", "SELFGRAVITY_OFF", "HYDRO_MESHLESS_FINITE_MASS", "KERNEL_FUNCTION=3",
          "FREEZE_HYDRO", "PREVENT_PARTICLE_MERGE_SPLIT", "RT_M1", "M1RT_ORDER2", "M1RT_USE_HLL_RIEMANNSOLVER",
          "READ_RT_FROM_IC", "EDGEOUTFLOW", "M1RT_MEAN_MOLECULAR_WEIGHT=(2.33)", "RT_SPEEDOFLIGHT_REDUCTION=(1.0)",
          "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]
E0 = 1.0
T_END = 2 * (Z1 - Z0) / T.C_LIGHT


def write_ic(path):
    d = 1.0 / N1
    g = (np.arange(N1) + 0.5) * d
    x, y, z = np.meshgrid(g, g, Z0 + g, indexing="ij")
    pos = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    n = len(pos)
    u = 10. * T.K_BOLTZMANN / (2.33 * (2. / 3.) * T.M_PROTON)
    T.write_ic(path, pos, np.zeros((n, 3)), 1e-3 * d ** 3 * np.ones(n), u * np.ones(n), E=E0 * np.ones(n), F=np.zeros((n, 3)))


def main(args):
    exe = None if args.analyze_only else T.build_gizmo("freesurface", CONFIG, force=args.rebuild)
    if args.build_only:
        return True
    run_dir = os.path.join(T.WORK_DIR, NAME, "slab")
    params = {"TimeMax": T_END, "TimeBetSnapshot": T_END / 2, "DesNumNgb": 32, "MaxHsml": 0.5, "BoxSize": 1.0,
              "M1RT_Kappa_Absorption": 0.0, "M1RT_Kappa_Scattering": 0.0}
    if not args.analyze_only:
        T.run_gizmo(exe, run_dir, params, nproc=args.np, ic_writer=write_ic, force=args.force)
    fields = ("Coordinates", "Masses", "Density", "PhotonEnergy", "PhotonFluxDensity", "RT_SolidAngleCovered", "RT_FreeSurfaceNormal", "ParticleIDs")
    snaps = [T.read_snapshot(f, fields=fields) for f in T.snapshot_list(run_dir)]
    s0, s1 = snaps[0], snaps[-1]
    z = s1["Coordinates"][:, 2]
    d = 1.0 / N1
    depth = np.minimum(z - Z0, Z1 - z) / d            # in cells; surface cells have depth 0.5
    omega = s1["RT_SolidAngleCovered"]
    nrm = s1["RT_FreeSurfaceNormal"]
    interior = depth > 2.6
    surface = depth < 0.6
    open_surf = (4 * np.pi - omega[surface]) / np.pi
    zsign = np.sign(z[surface] - 0.5 * (Z0 + Z1))
    V1 = s1["Masses"] / s1["Density"]; V0 = s0["Masses"] / s0["Density"]
    Etot0, Etot1 = np.sum(s0["PhotonEnergy"] * V0), np.sum(s1["PhotonEnergy"] * V1)
    fz_surf = s1["PhotonFluxDensity"][surface, 2] * zsign
    checks = [T.check("interior: |mean covered solid angle / 4pi - 1|", abs(np.mean(omega[interior]) / (4 * np.pi) - 1), 0.05),
              T.check("interior: max open solid angle / pi (closed: < 0.1)", np.max((4 * np.pi - omega[interior]) / np.pi), 0.1),
              T.check("surface: min open solid angle / pi (open: > 0.1)", np.min(open_surf), 0.1, mode=">"),
              T.check("surface: min outward normal component n_z * sign(z)", np.min(nrm[surface, 2] * zsign), 0.95, mode=">"),
              T.check("E_r(total) after 2 crossing times / initial", Etot1 / Etot0, 0.8),
              T.check("surface: min outward flux F_z * sign(z) / (c E)", np.min(fz_surf / (T.C_LIGHT * np.maximum(s1["PhotonEnergy"][surface], 1e-300))), 0.0, mode=">")]
    plt = T.setup_matplotlib()
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
    axs[0].scatter(depth, omega / np.pi, s=4, c="k")
    axs[0].axhline(4, color="gray", ls=":"); axs[0].axhline(3.9, color="tab:orange", ls="--", lw=0.8, label=r"$4\pi-0.1\pi$ (threshold)")
    axs[0].legend(fontsize=8)
    axs[0].set_xlabel("depth below the free surface (cells)"); axs[0].set_ylabel(r"covered solid angle / $\pi$")
    for s, c in zip(snaps, ["k", "tab:blue", "tab:red"]):
        zz = s["Coordinates"][:, 2]; o = np.argsort(zz)
        axs[1].plot(zz[o], s["PhotonEnergy"][o], ".", ms=2, color=c, label="t = %.2g s" % s["Time"])
    axs[1].set_xlabel(r"$z$"); axs[1].set_ylabel(r"$E_\mathrm{r}$")
    axs[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, markerscale=3)
    fig.tight_layout()
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    return T.save_result(NAME, checks, extra={"mean_interior_omega_over_pi": float(np.mean(omega[interior]) / np.pi),
                                               "surface_open_omega_over_pi_mean": float(np.mean(open_surf)),
                                               "Etot_ratio": float(Etot1 / Etot0)})


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
