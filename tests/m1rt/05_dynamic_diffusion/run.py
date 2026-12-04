#!/usr/bin/env python3
"""Test 5 -- dynamical diffusion: a radiation pulse trapped in moving, optically thick gas (slide 6; O(v/c) terms of the implicit coupling).

1D periodic box 0 < x < 20 (1280 cells), c~ = c. A Gaussian pulse E_r = exp(-40 (x-10)^2) sits in gas moving
uniformly at v = 1 with a pure scattering opacity; the initial flux is the diffusion + advection flux
F = -D dE/dx + (4/3) v E with D = c/(3 kappa_s rho) = 1/120. The trapped radiation must be carried along with the gas
by the O(v/c) terms of the (implicit) momentum exchange while it diffuses:
    E_r(x,t) = (1 + 160 D t)^(-1/2) exp(-40 (x - 10 - v t)^2 / (1 + 160 D t))    (plus periodic images).
Slide 6 used code units 1 cm, 1 g, c/1000 (c = 1000, v/c = 1e-3, kappa_s rho = 4e4: 3.3e6 radiation steps, ~6 h).
By default this test uses c = 100 (UnitVelocity = c/100) and kappa_s rho = 4e3, which keeps D, v, the Peclet number
and tau v/c (dynamical-diffusion regime) identical, with v/c = 1e-2 and 62 optical depths per cell, at 1/10 of the
cost. Set M1RT_DYNDIFF_C=1000 for the exact slide parameters.
To keep the gas velocity uniform (as in the analytic solution) the gas is made heavy, rho = 1e6 with kappa_s scaled
to keep kappa_s rho; the radiation force then changes v by < 1e-4.
Pass criteria at t = 4, 8 and 16: the peak position agrees with 10 + v t (mod 20) to 1 cell, the peak value with the
analytic one to 2%, and |log10(E_sim/E_exact)| < 0.1 wherever E_exact > 1e-4 E_exact,peak (about 4 decades).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "05_dynamic_diffusion"
C_TARGET = float(os.environ.get("M1RT_DYNDIFF_C", "100"))   # speed of light in code units (slide: 1000)
UNIT_V = T.C_LIGHT / C_TARGET
C_CODE = T.C_LIGHT / UNIT_V
RHO, V0, LBOX, N_CELLS, X0 = 1e6, 1.0, 20.0, 1280, 10.0
KAPPA_S = 40. * C_TARGET / RHO                                # kappa_s rho = 4e4 for c = 1000 (slide), 4e3 for c = 100
D_COEF = C_CODE / (3. * KAPPA_S * RHO)
TIMES = [0., 4., 8., 16.]
CONFIG = ["BOX_SPATIAL_DIMENSION=1", "BOX_PERIODIC", "BOX_LONG_X=(20)", "SELFGRAVITY_OFF", "HYDRO_MESHLESS_FINITE_MASS",
          "KERNEL_FUNCTION=3", "EOS_GAMMA=(5.0/3.0)", "PREVENT_PARTICLE_MERGE_SPLIT", "RT_M1", "M1RT_ORDER2",
          "M1RT_USE_HLL_RIEMANNSOLVER", "READ_RT_FROM_IC", "M1RT_MEAN_MOLECULAR_WEIGHT=(2.33)", "RT_SPEEDOFLIGHT_REDUCTION=(1.0)",
          "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]


def exact(x, t):
    w = 1. + 160. * D_COEF * t
    xc = X0 + V0 * t
    return sum(np.exp(-40. * (x - xc - n * LBOX) ** 2 / w) for n in range(-2, 3)) / np.sqrt(w)


def write_ic(path):
    dx = LBOX / N_CELLS
    x = (np.arange(N_CELLS) + 0.5) * dx
    pos = np.zeros((N_CELLS, 3)); pos[:, 0] = x
    vel = np.zeros((N_CELLS, 3)); vel[:, 0] = V0
    E = exact(x, 0.)
    dEdx = sum(-80. * (x - X0 - n * LBOX) * np.exp(-40. * (x - X0 - n * LBOX) ** 2) for n in range(-2, 3))
    F = np.zeros((N_CELLS, 3)); F[:, 0] = -D_COEF * dEdx + 4. / 3. * V0 * E
    cs = 1e-3                                   # cold gas: sound speed 1e-6 c
    u = cs ** 2 / ((5. / 3.) * (2. / 3.))
    # E, F in code units of energy density / flux (UnitVelocity = c/1000): the IC holds physical code-unit values
    T.write_ic(path, pos, vel, RHO * dx * np.ones(N_CELLS), u * np.ones(N_CELLS), E=E, F=F)


def main(args):
    exe = None if args.analyze_only else T.build_gizmo("dyndiff", CONFIG, force=args.rebuild)
    if args.build_only:
        return True
    run_dir = os.path.join(T.WORK_DIR, NAME, "c%g" % C_TARGET)
    params = {"TimeMax": TIMES[-1], "DesNumNgb": 6, "MaxHsml": 1.0, "UnitVelocity_in_cm_per_s": UNIT_V,
              "M1RT_Kappa_Absorption": 0.0, "M1RT_Kappa_Scattering": KAPPA_S}
    if not args.analyze_only:
        T.run_gizmo(exe, run_dir, params, nproc=1, ic_writer=write_ic, output_times=TIMES, force=args.force)
    snaps = [T.read_snapshot(f) for f in T.snapshot_list(run_dir)]
    dx = LBOX / N_CELLS
    checks, curves = [], []
    for s in snaps:
        t = s["Time"]
        o = np.argsort(s["Coordinates"][:, 0])
        x, E = s["Coordinates"][o, 0], s["PhotonEnergy"][o]
        Ex = exact(x, t)
        curves.append((t, x, E, Ex))
        if t < 1:
            continue
        xpk = x[np.argmax(E)]
        dpk = (xpk - (X0 + V0 * t)) % LBOX
        dpk = min(dpk, LBOX - dpk)
        ok = Ex > 1e-4 * Ex.max()
        checks += [T.check("t=%g: |peak position - (10 + v t)| / dx" % t, dpk / dx, 1.0001),
                   T.check("t=%g: |peak value / exact - 1|" % t, abs(E.max() / Ex.max() - 1), 0.02),
                   T.check("t=%g: max |log10(E/E_exact)| where E_exact > 1e-4 peak" % t, np.max(np.abs(np.log10(np.maximum(E[ok], 1e-300) / Ex[ok]))), 0.1)]
    vmax = max(np.max(np.abs(s["Velocities"][:, 0] - V0)) for s in snaps)
    checks.append(T.check("max |v - v0| (gas velocity stays uniform)", vmax, 1e-3))

    plt = T.setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    cols = ["k", "tab:blue", "tab:green", "tab:red"]
    for (t, x, E, Ex), c in zip(curves, cols):
        ax.plot(x, E, "-", color=c, lw=1.4, label=r"$t=%g$" % t)
        ax.plot(x, Ex, ":", color="orange", lw=1.6)
    ax.plot([], [], ":", color="orange", lw=1.6, label="analytic")
    ax.set_yscale("log"); ax.set_ylim(1e-5, 2); ax.set_xlim(0, LBOX)
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$E_\mathrm{r}$")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    return T.save_result(NAME, checks, extra={"D": D_COEF, "c_code": C_CODE, "max_dv": vmax})


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
