#!/usr/bin/env python3
"""Test 6 -- Mach 50 radiation-pressure-dominated shock (slides 7-8; Lowrie & Edwards 2008 setup with
the equilibrium-diffusion solution of Lowrie & Rauenzahn 2007) with N_sub = 1 and N_sub = 8 radiation subcycles.

A steady shock in its rest frame: gas (gamma = 5/3, mu = 0.6) enters from the left with Mach 50, P0 = a T0^4/(rho0 a0^2)
= 1e-4, c/a0 = 1732, P_r = E_r/3 (M1RT_EDDINGTON_APPROXIMATION), absorption only with kappa rho = 784.37 cm^-1
(M1RT_Kappa_Absorption = 784.37 cm^2/g at 1 g/cm^3 with density index -1). In cgs: a0 = c/1732, T0 = 1.31e6 K,
rho0 = 0.736 g/cm^3, v0 = 50 a0 = 8.7e8 cm/s. The initial condition is the analytic (equilibrium-diffusion)
profile, sampled with N equal-mass particles, with 1 cm of uniform upstream / downstream gas on each side; the
simulation must keep it stationary. The radiation pressure dominates downstream (P_r ~ 5 p_gas), so the implicit
momentum exchange is tested, not only the energy exchange.
Slides 7-8 used N = 30000 particles; this test uses N = 3000 by default (M1RT_M50_N to change), which still puts
~150 cells across the precursor, and compares at the same time, t = 6.933e-10 s (gas crosses ~0.6 cm, i.e. 4 times
the precursor width). Riemann solver GLF, kernel 7, DesNumNgb 6 (as for slides 7-8).
Pass criteria for both N_sub = 1 and 8: for each of T, T_rad, F_r, p_gas, rho and v the L1 deviation from the analytic
profile over the shock region, normalized by the jump of the quantity, is < 2%, and the shock (rho = 3.75 rho0) has
moved by less than 0.01 cm.
"""
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "06_m50_shock"
GAMMA, MU, MACH, P0, C_OVER_A0 = 5. / 3., 0.6, 50., 1e-4, 1.732e3
KAPPA_RHO = 784.37                      # cm^-1
N_PART = int(os.environ.get("M1RT_M50_N", "3000"))
T_END = 6.933e-10
NSUB = [1, 8]
CONFIG = ["BOX_SPATIAL_DIMENSION=1", "SELFGRAVITY_OFF", "HYDRO_MESHLESS_FINITE_MASS", "KERNEL_FUNCTION=7",
          "EOS_GAMMA=(5.0/3.0)", "PREVENT_PARTICLE_MERGE_SPLIT", "RT_M1", "M1RT_ORDER2", "READ_RT_FROM_IC",
          "M1RT_EDDINGTON_APPROXIMATION", "M1RT_MEAN_MOLECULAR_WEIGHT=(0.6)", "RT_SPEEDOFLIGHT_REDUCTION=(1.0)",
          "RT_SUBCYCLING", "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]

# --- units of the dimensionless problem (length unit 1 cm) ---
A0 = T.C_LIGHT / C_OVER_A0
T0 = A0 ** 2 * MU * T.M_PROTON / (GAMMA * T.K_BOLTZMANN)
RHO0 = T.A_RAD * T0 ** 3 * MU * T.M_PROTON / (GAMMA * T.K_BOLTZMANN * P0)
E_UNIT = T.A_RAD * T0 ** 4 / P0          # so that a T^4 = P0 t^4 in units of E_UNIT
F_UNIT = E_UNIT * A0
KAPPA_ODE = P0 * C_OVER_A0 / (3. * KAPPA_RHO)   # radiation diffusion coefficient (dimensionless, per cm)


# --- Lowrie & Rauenzahn (2007) equilibrium-diffusion solution, t = T/T0 ---
def m_(t):
    return 0.5 * (GAMMA * MACH ** 2 + 1) + GAMMA * P0 / 6. * (1 - t ** 4)


def rho_(t):
    m = m_(t)
    return (m - np.sqrt(m ** 2 - GAMMA * MACH ** 2 * t)) / t


def f3_(t):
    r = rho_(t)
    return 6 * r ** 2 * (t - 1) / (GAMMA - 1) + 3 * (1 - r ** 2) * MACH ** 2 + 8 * P0 * (t ** 4 - r) * r


def analytic_profile(eps=3e-9):
    tg = np.linspace(1.5, 0.5 * MACH ** 2, 200001)    # downstream equilibrium: the root of f3 (rho(t) real only for
    with np.errstate(invalid="ignore"):              # m^2 >= gamma M^2 t, i.e. t < ~88 here)
        fg = f3_(tg)
    ok = np.isfinite(fg)
    tg, fg = tg[ok], fg[ok]
    i = np.where(np.sign(fg[1:]) != np.sign(fg[:-1]))[0][-1]
    T1 = brentq(f3_, tg[i], tg[i + 1], xtol=1e-14, rtol=1e-15)
    sol = solve_ivp(lambda t, x: 24 * KAPPA_ODE * rho_(t) ** 2 * t ** 3 / (MACH * f3_(t)), (T1 - eps, 1. + eps), [0.],
                    rtol=1e-10, atol=1e-12, dense_output=False, max_step=0.05)
    t, x = sol.t, sol.y[0]
    o = np.argsort(x)
    x, t = x[o], t[o]
    r = rho_(t)
    v = MACH / r
    E = P0 * t ** 4
    F = -C_OVER_A0 / (3. * KAPPA_RHO) * np.gradient(E, x) + 4. / 3. * v * E
    return dict(x=x, T=t, rho=r, v=v, E=E, F=F, p=r * t / GAMMA, T1=T1)


def particle_setup(prof, n):
    """equal-mass sampling of the profile with 1 cm of uniform gas on each side (dimensionless units)"""
    x0, x1 = prof["x"][0], prof["x"][-1]
    xu = np.linspace(x0 - 1., x0, 2001)[:-1]
    xd = np.linspace(x1, x1 + 1., 2001)[1:]
    xg = np.concatenate([xu, prof["x"], xd])
    def ext(key, up, down):
        return np.concatenate([np.full(len(xu), up), prof[key], np.full(len(xd), down)])
    rg = ext("rho", 1., prof["rho"][-1])
    edges = np.concatenate([[xg[0] - 0.5 * (xg[1] - xg[0])], 0.5 * (xg[1:] + xg[:-1]), [xg[-1] + 0.5 * (xg[-1] - xg[-2])]])
    mcell = rg * np.diff(edges)
    medge = np.concatenate([[0.], np.cumsum(mcell)])
    mp = medge[-1] / n
    mt = (np.arange(n) + 0.5) * mp
    idx = np.clip(np.searchsorted(medge, mt, side="right") - 1, 0, len(mcell) - 1)
    xp = edges[idx] + (mt - medge[idx]) / mcell[idx] * np.diff(edges)[idx]
    fields = {k: np.interp(xp, xg, ext(k, up, dn)) for k, up, dn in
              [("T", 1., prof["T"][-1]), ("v", MACH, prof["v"][-1]), ("E", P0, prof["E"][-1]), ("F", prof["F"][0], prof["F"][-1])]}
    shift = -(xp[0] - 0.5 * (xp[1] - xp[0]))         # left edge of the first particle at x = 0
    return xp + shift, mp, fields, shift


def write_ic(path):
    prof = analytic_profile()
    xp, mp, f, shift = particle_setup(prof, N_PART)
    n = len(xp)
    pos = np.zeros((n, 3)); pos[:, 0] = xp
    vel = np.zeros((n, 3)); vel[:, 0] = f["v"] * A0
    u = T.K_BOLTZMANN * f["T"] * T0 / (MU * T.M_PROTON * (GAMMA - 1.))
    F = np.zeros((n, 3)); F[:, 0] = f["F"] * F_UNIT
    T.write_ic(path, pos, vel, mp * RHO0 * np.ones(n), u, E=f["E"] * E_UNIT, F=F)


def load(run_dir):
    s = T.read_snapshot(T.snapshot_list(run_dir)[-1])
    o = np.argsort(s["Coordinates"][:, 0])
    x = s["Coordinates"][o, 0]
    rho = s["Density"][o] / RHO0
    tg = s["InternalEnergy"][o] * MU * T.M_PROTON * (GAMMA - 1.) / T.K_BOLTZMANN / T0
    tr = (np.maximum(s["PhotonEnergy"][o], 0) / T.A_RAD) ** 0.25 / T0
    return dict(t=s["Time"], x=x, T=tg, Tr=tr, F=s["PhotonFluxDensity"][o, 0] / F_UNIT, p=rho * tg / GAMMA,
                rho=rho, v=s["Velocities"][o, 0] / A0)


def main(args):
    exe = None if args.analyze_only else T.build_gizmo("m50", CONFIG, force=args.rebuild)
    if args.build_only:
        return True
    prof = analytic_profile()
    _, _, _, shift = particle_setup(prof, N_PART)
    xa = prof["x"] + shift
    ana = {"T": prof["T"], "Tr": prof["T"], "F": prof["F"], "p": prof["p"], "rho": prof["rho"], "v": prof["v"]}
    x_sh_ana = np.interp(3.75, prof["rho"], xa)
    res, checks = {}, []
    for nsub in NSUB:
        run_dir = os.path.join(T.WORK_DIR, NAME, "N%d_nsub%d" % (N_PART, nsub))
        params = {"TimeMax": T_END, "TimeBetSnapshot": T_END, "DesNumNgb": 6, "MaxHsml": 1.0,
                  "M1RT_Kappa_Absorption": KAPPA_RHO, "M1RT_Kappa_Scattering": 0.0, "M1RT_Kappa_Density_Ref": 1.0,
                  "M1RT_Kappa_Density_Index": -1.0, "N_RT_Subcycles": nsub}
        if not args.analyze_only:
            T.run_gizmo(exe, run_dir, params, nproc=1, ic_writer=write_ic, force=args.force)
        r = load(run_dir)
        if abs(r["t"] / T_END - 1) > 1e-6:
            raise RuntimeError("last snapshot of %s is not at t_end" % run_dir)
        res[nsub] = r
        win = (r["x"] > xa[0] - 0.05) & (r["x"] < xa[-1] + 0.05)
        for q in ["T", "Tr", "F", "p", "rho", "v"]:
            qa = np.interp(r["x"][win], xa, ana[q], left=ana[q][0], right=ana[q][-1])
            err = np.mean(np.abs(r[q][win] - qa)) / (np.max(ana[q]) - np.min(ana[q]))
            checks.append(T.check("Nsub=%d: L1(%s - analytic) / jump" % (nsub, q), err, 0.02))
        i = np.argmax(r["rho"] >= 3.75)                 # first upward crossing from the upstream side (the far
        x_sh = np.interp(3.75, r["rho"][i - 1:i + 1], r["x"][i - 1:i + 1])  # downstream edge is a rarefaction)
        checks.append(T.check("Nsub=%d: |shock displacement| (cm)" % nsub, abs(x_sh - x_sh_ana), 0.01))

    plt = T.setup_matplotlib()
    fig, axs = plt.subplots(3, 2, figsize=(7.0, 8.4), sharex=True)
    labels = {"T": r"$T$", "Tr": r"$T_r$", "F": r"$F_r$", "p": r"$P$", "rho": r"$\rho$", "v": r"$v$"}
    for ax, q in zip(axs.flat, ["T", "Tr", "F", "p", "rho", "v"]):
        for nsub, st in zip(NSUB, ["k-", "b--"]):
            ax.plot(res[nsub]["x"] - x_sh_ana, res[nsub][q], st, lw=1.6, label=r"$N_\mathrm{sub}=%d$" % nsub)
        ax.plot(xa - x_sh_ana, ana[q], "r:", lw=2, label="analytical")
        lo, hi = np.min(ana[q]), np.max(ana[q]); pad = 0.08 * (hi - lo)
        ax.set_ylabel(labels[q]); ax.set_xlim(-0.25, 0.05); ax.set_ylim(lo - pad, hi + pad)
    axs[0, 0].legend(fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel(r"$x$ (cm, relative to the shock)")
    fig.tight_layout()
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    return T.save_result(NAME, checks, extra={"N_particles": N_PART, "T1": prof["T1"], "rho0_cgs": RHO0, "T0_K": T0})


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
