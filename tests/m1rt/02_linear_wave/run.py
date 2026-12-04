#!/usr/bin/env python3
"""Test 2 -- free-streaming linear radiation wave in an absorbing medium (Ni, Deng & Bai 2025, App. A.2, Fig. 9;
slide 3, right).

A 2D periodic box (Lx, Ly) = (2, 1) cm with 2N x N cells. Initially E_r = E_bkg + eps sin(2 pi k.r / lambda) with
E_bkg = 1, eps = 1e-6, lambda = 2/sqrt(5), k = (1, 2)/sqrt(5), and the free-streaming flux F_r = c E_r k. The gas is
static and cold (T = 10 K, so its emission aT^4 ~ 1e-10 is negligible) with kappa rho lambda = 0.1. The radiation
then streams along k at c (f = 1 is preserved) and is absorbed uniformly, so at t = lambda/c the exact solution is
the initial field times exp(-kappa rho lambda). The uniform absorption factor is integrated by the (first-order)
implicit source update; to isolate the transport error, the L1 error of E_r is measured with respect to the initial
field times the measured decay factor g = <E(t)>/<E(0)> of the mean (and g is checked separately against
exp(-0.1)). N = 8, 16, 32, 64, 128 with piecewise-linear (PL, default) and piecewise-constant (PC,
M1RT_PIECEWISE_CONSTANT) face reconstruction.
Pass: PL converges at ~2nd order (local order between N = 64 and 128 > 1.7, fitted slope for N >= 32 < -1.6), PC at
~1st order (-1.3 < fitted slope for N >= 16 < -0.7), PL is more accurate than PC at every N, and
|g/exp(-0.1) - 1| < 1e-3 at N = 128. (At coarse N the slope limiter clips the extrema of the wave, so the asymptotic
order is reached only for N >~ 32.)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "02_linear_wave"
RHO, E_BKG, EPS, MU, GAMMA, T_GAS = 1.0, 1.0, 1e-6, 2.33, 5. / 3., 10.0
LAMBDA = 2. / np.sqrt(5.)
KVEC = np.array([1., 2., 0.]) / np.sqrt(5.)
KAPPA = 0.1 / (RHO * LAMBDA)  # kappa rho lambda = 0.1  (= sqrt(5)/20)
T_END = LAMBDA / T.C_LIGHT
RESOLUTIONS = [8, 16, 32, 64, 128]

BASE_CONFIG = ["BOX_SPATIAL_DIMENSION=2", "BOX_PERIODIC", "BOX_LONG_X=2", "BOX_LONG_Y=1", "SELFGRAVITY_OFF",
               "HYDRO_MESHLESS_FINITE_MASS", "EOS_GAMMA=(5.0/3.0)", "KERNEL_FUNCTION=3", "FREEZE_HYDRO",
               "PREVENT_PARTICLE_MERGE_SPLIT", "RT_M1", "M1RT_ORDER2", "M1RT_USE_HLL_RIEMANNSOLVER", "READ_RT_FROM_IC",
               "M1RT_MEAN_MOLECULAR_WEIGHT=(2.33)", "RT_SPEEDOFLIGHT_REDUCTION=(1.0)",
               "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]
SCHEMES = {"PL": BASE_CONFIG, "PC": BASE_CONFIG + ["M1RT_PIECEWISE_CONSTANT"]}


def make_ic(N):
    def writer(path):
        nx, ny = 2 * N, N
        dx, dy = 2.0 / nx, 1.0 / ny
        xg, yg = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy)
        x, y = xg.ravel(), yg.ravel()
        n = len(x)
        pos = np.zeros((n, 3)); pos[:, 0] = x; pos[:, 1] = y
        E = E_BKG + EPS * np.sin(2 * np.pi * (KVEC[0] * x + KVEC[1] * y) / LAMBDA)
        F = np.outer(E * T.C_LIGHT, KVEC)
        u = T_GAS * T.K_BOLTZMANN / (MU * (GAMMA - 1.) * T.M_PROTON)
        T.write_ic(path, pos, np.zeros((n, 3)), RHO * dx * dy * np.ones(n), u * np.ones(n), E=E, F=F)
    return writer


def l1_error(run_dir):
    snaps = T.snapshot_list(run_dir)
    s0, s1 = T.read_snapshot(snaps[0]), T.read_snapshot(snaps[-1])
    # match particles by ID (cells do not move: FREEZE_HYDRO)
    o0, o1 = np.argsort(s0["ParticleIDs"]), np.argsort(s1["ParticleIDs"])
    E0, E1 = s0["PhotonEnergy"][o0], s1["PhotonEnergy"][o1]
    g = np.mean(E1) / np.mean(E0)  # numerical absorption factor of the (uniform) background
    g_exact = np.exp(-KAPPA * RHO * T.C_LIGHT * s1["Time"])
    return np.mean(np.abs(E1 - g * E0)), s1["Time"], g / g_exact - 1


def main(args):
    exes = {s: None if args.analyze_only else T.build_gizmo("wave_%s" % s, cfg, force=args.rebuild)
            for s, cfg in SCHEMES.items()}
    if args.build_only:
        return True
    errors = {}
    for scheme in SCHEMES:
        exe = exes[scheme]
        errors[scheme] = []; errors[scheme + "_g"] = []
        for N in RESOLUTIONS:
            run_dir = os.path.join(T.WORK_DIR, NAME, "%s_N%d" % (scheme, N))
            params = {"TimeMax": T_END, "TimeBetSnapshot": T_END, "DesNumNgb": 12, "MaxHsml": 0.5,
                      "M1RT_Kappa_Absorption": KAPPA, "M1RT_Kappa_Scattering": 0.0}
            if not args.analyze_only:
                T.run_gizmo(exe, run_dir, params, nproc=min(args.np, 1 + (N >= 64) * 3), ic_writer=make_ic(N), force=args.force)
            err, t, gerr = l1_error(run_dir)
            errors[scheme + "_g"].append(gerr)
            if abs(t / T_END - 1) > 1e-6:
                raise RuntimeError("last snapshot of %s is not at t_end" % run_dir)
            errors[scheme].append(err)
    N = np.array(RESOLUTIONS, dtype=float)
    ePL, ePC = np.array(errors["PL"]), np.array(errors["PC"])
    sl_PL = np.polyfit(np.log(N[2:]), np.log(ePL[2:]), 1)[0]
    sl_PC = np.polyfit(np.log(N[1:]), np.log(ePC[1:]), 1)[0]
    order_PL = np.log(ePL[-2] / ePL[-1]) / np.log(N[-1] / N[-2])
    checks = [T.check("PL: local order of convergence, N=64->128", order_PL, 1.7, mode=">"),
              T.check("PL: L1-error slope vs N (N>=32)", sl_PL, -1.6),
              T.check("PC: L1-error slope vs N (N>=16), < -0.7", sl_PC, -0.7),
              T.check("PC: L1-error slope vs N (N>=16), > -1.3", sl_PC, -1.3, mode=">"),
              T.check("max over N of error(PL)/error(PC)", np.max(ePL / ePC), 1.0),
              T.check("PL N=128: |absorption factor / exp(-0.1) - 1|", abs(errors["PL_g"][-1]), 1e-3)]
    plt = T.setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot(N, ePL, "-o", color="blueviolet", mfc="none", label="PL")
    ax.plot(N, ePC, "-s", color="#FDB927", mfc="none", label="PC")
    Ns = np.geomspace(8, 128, 50)
    ax.plot(Ns, ePL[-1] * 0.5 * (Ns / 128.) ** -2, "k-.", lw=1.5, label=r"$\mathcal{N}^{-2}$")
    ax.plot(Ns, ePC[-1] * 0.5 * (Ns / 128.) ** -1, "k:", lw=1.5, label=r"$\mathcal{N}^{-1}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\mathcal{N}$"); ax.set_ylabel(r"$|\delta E_\mathrm{r}|$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    return T.save_result(NAME, checks, extra={"N": RESOLUTIONS, "L1_PL": list(ePL), "L1_PC": list(ePC),
                                               "slope_PL_N32+": sl_PL, "slope_PC_N16+": sl_PC, "order_PL_64_128": order_PL})


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
