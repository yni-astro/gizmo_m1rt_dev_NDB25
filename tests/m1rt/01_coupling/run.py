#!/usr/bin/env python3
"""Test 1 -- radiation-matter coupling (Ni, Deng & Bai 2025, App. A.1, Fig. 8; slide 3, left).

A static, uniform absorbing gas out of thermal equilibrium with a radiation field that holds almost all of the energy
(rho = 1e-7 g/cm^3, E_r = 1e12 erg/cm^3, kappa = 0.4 cm^2/g, mu = 0.6, gamma = 5/3, c~ = c). Starting from a hot
(rho u = 1e10 erg/cm^3) or a cold (rho u = 1e2 erg/cm^3) gas, rho u(t) relaxes to the equilibrium value. The test
is 0D (8 cells of a periodic 1D box). Reference: the exact solution of
    d(rho u)/dt = rho kappa c (E - a T^4),   dE/dt = -d(rho u)/dt,   T = (gamma-1) mu m_p u / k_B
integrated with a stiff ODE solver.
The coupling update is backward Euler (first order), and the hot start begins with a cooling time ~1e-14 s, far
shorter than the radiation timestep (1.7e-12 s here): the error at early times is ~dt/t. Pass criteria:
  - |rho u / exact - 1| < 10% for t >= 1e-11 s, < 1% for t >= 2e-10 s, < 1e-3 for t >= 1e-8 s (both starts);
  - first-order convergence: rerunning the hot start with dt/8 reduces the error at 1e-11 < t < 1e-10 s by > 4x;
  - total (gas + radiation) energy conserved to 1e-10 (relative to the first snapshot).
"""
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "01_coupling"
RHO, E0, KAPPA, MU, GAMMA = 1e-7, 1e12, 0.4, 0.6, 5. / 3.
STARTS = {"hot": 1e10, "cold": 1e2}  # rho*u at t=0
N_CELLS, T_END = 8, 1e-7

CONFIG = ["BOX_SPATIAL_DIMENSION=1", "BOX_PERIODIC", "BOX_LONG_X=1", "SELFGRAVITY_OFF", "HYDRO_MESHLESS_FINITE_MASS",
          "EOS_GAMMA=(5.0/3.0)", "KERNEL_FUNCTION=3", "FREEZE_HYDRO", "PREVENT_PARTICLE_MERGE_SPLIT",
          "RT_M1", "M1RT_ORDER2", "M1RT_USE_HLL_RIEMANNSOLVER", "READ_RT_FROM_IC", "M1RT_MEAN_MOLECULAR_WEIGHT=(0.6)",
          "RT_SPEEDOFLIGHT_REDUCTION=(1.0)", "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]
OUTPUT_TIMES = np.unique(np.concatenate([np.logspace(-13, -7, 61)]))


def make_ic(U0):
    def writer(path):
        dx = 1.0 / N_CELLS
        x = (np.arange(N_CELLS) + 0.5) * dx
        pos = np.zeros((N_CELLS, 3)); pos[:, 0] = x
        T.write_ic(path, pos, np.zeros((N_CELLS, 3)), RHO * dx * np.ones(N_CELLS), U0 / RHO * np.ones(N_CELLS),
                   E=E0 * np.ones(N_CELLS), F=np.zeros((N_CELLS, 3)))
    return writer


def exact_solution(U0, t_eval):
    fac = (GAMMA - 1.) * MU * T.M_PROTON / (T.K_BOLTZMANN * RHO)  # T = fac * U
    def rhs(t, y):
        U, E = y
        dU = RHO * KAPPA * T.C_LIGHT * (E - T.A_RAD * (fac * U) ** 4)
        return [dU, -dU]
    sol = solve_ivp(rhs, (0, t_eval[-1]), [U0, E0], method="Radau", t_eval=t_eval, rtol=1e-11, atol=[1e-12 * U0, 1e-3])
    return sol.y[0], sol.y[1]


DT_DEFAULT = 0.4 * (1.0 / N_CELLS) / T.C_LIGHT  # GIZMO's radiation Courant step (CourantFac=0.4)


def load(run_dir):
    t, U, E = [], [], []
    for fn in T.snapshot_list(run_dir):
        s = T.read_snapshot(fn)
        t.append(s["Time"]); U.append(np.mean(s["InternalEnergy"] * s["Density"])); E.append(np.mean(s["PhotonEnergy"]))
    return np.array(t), np.array(U), np.array(E)


def rel_error(start, t, U):
    ok = t > 0
    Uex, _ = exact_solution(STARTS[start], t[ok])
    return t[ok], U[ok] / Uex - 1


def main(args):
    exe = None if args.analyze_only else T.build_gizmo("coupling", CONFIG, force=args.rebuild)
    if args.build_only:
        return True
    params = {"TimeMax": T_END, "DesNumNgb": 4, "MaxHsml": 1.0, "M1RT_Kappa_Absorption": KAPPA, "M1RT_Kappa_Scattering": 0.0}
    data = {}
    runs = {"hot": ("hot", params), "cold": ("cold", params), "hot_dt8": ("hot", dict(params, MaxSizeTimestep=DT_DEFAULT / 8.))}
    for name, (start, prm) in runs.items():
        run_dir = os.path.join(T.WORK_DIR, NAME, name)
        if not args.analyze_only:
            T.run_gizmo(exe, run_dir, prm, nproc=1, ic_writer=make_ic(STARTS[start]), output_times=OUTPUT_TIMES, force=args.force)
        data[name] = load(run_dir)

    checks = []
    for start in ["hot", "cold"]:
        t, U, E = data[start]
        tt, err = rel_error(start, t, U)
        for tmin, thr in [(1e-11, 0.10), (2e-10, 0.01), (1e-8, 1e-3)]:
            w = tt >= tmin * (1 - 1e-6)
            checks.append(T.check("%s start: max |rho u/exact - 1| for t >= %.0e s" % (start, tmin), np.max(np.abs(err[w])), thr))
        etot = U + E
        checks.append(T.check("%s start: total energy conservation" % start, np.max(np.abs(etot / etot[0] - 1)), 1e-10))
    t1, e1 = rel_error("hot", data["hot"][0], data["hot"][1])
    t8, e8 = rel_error("hot", data["hot_dt8"][0], data["hot_dt8"][1])
    w = (t1 > 1e-11) & (t1 < 1e-10)
    ratio = np.mean(np.abs(e1[w])) / np.mean(np.abs(np.interp(t1[w], t8, e8)))
    checks.append(T.check("hot start: error(dt)/error(dt/8) at 1e-11<t<1e-10 s (first order: ~8)", ratio, 4.0, mode=">"))
    data.pop("hot_dt8")

    plt = T.setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    style = {"hot": dict(marker="s", c="blueviolet", ls="-.", lab="hot start"), "cold": dict(marker="d", c="#FDB927", ls=":", lab="cold start")}
    for start, (t, U, E) in data.items():
        tt = np.logspace(-13, np.log10(T_END), 400)
        Uex, _ = exact_solution(STARTS[start], tt)
        ok = t > 0
        st = style[start]
        ax.scatter(t[ok], U[ok], marker=st["marker"], facecolor="none", edgecolor=st["c"], s=30, lw=0.9, label="%s (simulation)" % st["lab"], zorder=3)
        ax.plot(tt, Uex, color="k", ls=st["ls"], lw=1.5, label="%s (exact)" % st["lab"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-11, 1e-7); ax.set_ylim(3e1, 3e10)
    ax.set_xlabel(r"$t\,(\mathrm{s})$"); ax.set_ylabel(r"$\rho u\,(\mathrm{erg\,cm^{-3}})$")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    return T.save_result(NAME, checks)


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
