#!/usr/bin/env python3
"""Test 3 -- shadow behind an opaque cloud (Ni, Deng & Bai 2025, App. A.3, Figs. 10-11; slide 4; setup after
Gonzalez, Audit & Huynh 2007).

A 2D box (Lx, Ly) = (1.2, 0.24) cm with 336 x 160 cells. The density is rho0 = 1e-3 g/cm^3 with an embedded
elliptical clump of rho1 = 1 g/cm^3 centred at (0.5, 0.12) with semi-axes (0.1, 0.06) and a smooth edge,
    rho = rho0 + (rho1 - rho0) / (1 + exp(Delta)),   Delta = 10 [((x-0.5)/0.1)^2 + ((y-0.12)/0.06)^2 - 1].
The opacity is kappa = 100 (rho / 1e-3 g cm^-3) cm^2/g, i.e. sigma = kappa rho = 0.1 (rho/rho0)^2 cm^-1 (tau ~ 0.1
across the ambient gas, ~1e4 across the clump). Cells at x < 0.1 hold a collimated beam (T_rad = 1740 K, f = 1 along
+x) and cells at x > 1.1 are kept empty (E_r ~ 0: a perfectly absorbing outflow boundary, as in the run of the slide);
both are fixed-radiation boundary cells (M1RT_FIXED_RADIATION_BOUNDARY: they have the lowest particle IDs). The rest
starts with T_rad = 290 K and F = 0. (With a 290 K field in the x > 1.1 cells instead, some of it leaks back into the
dark shadow through the HLL dissipation and raises the shadow core at x ~ 1 to ~200 K.)
As in Ni+2025, this is a pure-absorption transport test: the gas is kept at T = 1 K so that its emission is negligible
(the opacity is temperature-independent here; the absorbed energy changes T by < 1e-5 K). Hydro is frozen.
Run to t = 3.33564e-10 s (10 light-crossing times of 1 cm) with HLL/GLF Riemann solvers and PL/PC reconstruction.

Reference: the exact solution for a perfectly collimated beam, T_rad(y) = 1740 K exp(-tau(y)/4), with tau(y) the
optical depth along x from 0.1 to the cut. The cut is the last column of cells before x = 1 (as in the paper).
Pass criteria (the M1 closure cannot keep a beam perfectly collimated, so the reference only bounds the error):
  - HLL-PL: |T_rad/T_exact - 1| < 3% in the illuminated part of the cut (y < 0.02);
  - HLL-PL: T_rad < 0.2 x 1740 K in the core of the shadow (|y - 0.12| < 0.02; i.e. E_r < 0.16% of the beam) and the
    50% point of the shadow edge lies within 0.015 of that of the exact solution;
  - the L1 error of T_rad over the cut (y in [0, 0.12]) obeys HLL-PL < HLL-PC < GLF-PC and GLF-PL < GLF-PC
    (second-order reconstruction and the HLL solver both sharpen the shadow).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "03_shadow"
LX, LY, NX, NY = 1.2, 0.24, 336, 160
RHO0, RHO1, XC, YC, AX, BY = 1e-3, 1.0, 0.5, 0.12, 0.1, 0.06
KAPPA0 = 100.0             # cm^2/g at rho = RHO0, scaling as rho^1
T_BEAM, T_BKG, T_GAS, MU, GAMMA = 1740.0, 290.0, 1.0, 2.33, 5. / 3.
X_BEAM, X_OUT = 0.1, 1.1   # fixed-radiation buffers: x < X_BEAM (beam), x > X_OUT (empty: absorbing outflow)
T_END = 3.33564095198152e-10

BASE_CONFIG = ["BOX_SPATIAL_DIMENSION=2", "BOX_PERIODIC", "BOX_LONG_X=1.2", "BOX_LONG_Y=0.24", "SELFGRAVITY_OFF",
               "HYDRO_MESHLESS_FINITE_MASS", "EOS_GAMMA=(5.0/3.0)", "KERNEL_FUNCTION=3", "FREEZE_HYDRO",
               "PREVENT_PARTICLE_MERGE_SPLIT", "RT_M1", "M1RT_ORDER2", "READ_RT_FROM_IC", "M1RT_FIXED_RADIATION_BOUNDARY",
               "M1RT_MEAN_MOLECULAR_WEIGHT=(2.33)", "RT_SPEEDOFLIGHT_REDUCTION=(1.0)",
               "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]
SCHEMES = {"HLL-PL": ["M1RT_USE_HLL_RIEMANNSOLVER"], "HLL-PC": ["M1RT_USE_HLL_RIEMANNSOLVER", "M1RT_PIECEWISE_CONSTANT"],
           "GLF-PL": [], "GLF-PC": ["M1RT_PIECEWISE_CONSTANT"]}
COLORS = {"HLL-PL": "black", "HLL-PC": "goldenrod", "GLF-PL": "blueviolet", "GLF-PC": "green"}


def density(x, y):
    delta = 10. * (((x - XC) / AX) ** 2 + ((y - YC) / BY) ** 2 - 1.)
    return RHO0 + (RHO1 - RHO0) / (1. + np.exp(np.minimum(delta, 700.)))


def grid():
    dx, dy = LX / NX, LY / NY
    xg, yg = np.meshgrid((np.arange(NX) + 0.5) * dx, (np.arange(NY) + 0.5) * dy)
    return xg.ravel(), yg.ravel(), dx, dy


def n_boundary():
    x, _, _, _ = grid()
    return int(np.sum((x < X_BEAM) | (x > X_OUT)))


def write_ic(path):
    x, y, dx, dy = grid()
    n = len(x)
    order = np.argsort(~((x < X_BEAM) | (x > X_OUT)), kind="stable")  # boundary cells first -> lowest IDs
    x, y = x[order], y[order]
    pos = np.zeros((n, 3)); pos[:, 0] = x; pos[:, 1] = y
    E = T.A_RAD * T_BKG ** 4 * np.ones(n)
    F = np.zeros((n, 3))
    beam, out = x < X_BEAM, x > X_OUT
    E[beam] = T.A_RAD * T_BEAM ** 4
    F[beam, 0] = T.C_LIGHT * E[beam]
    E[out] = T.A_RAD * 1e-8 ** 4   # empty: outflowing radiation is absorbed, nothing flows back
    F[out, 0] = T.C_LIGHT * E[out]
    u = T_GAS * T.K_BOLTZMANN / (MU * (GAMMA - 1.) * T.M_PROTON)
    T.write_ic(path, pos, np.zeros((n, 3)), density(x, y) * dx * dy, u * np.ones(n), E=E, F=F, ids=np.arange(1, n + 1))


def exact_cut(y, x_cut):
    """T_rad of a perfectly collimated beam entering at x = X_BEAM, at x = x_cut."""
    xs = np.linspace(X_BEAM, x_cut, 20001)
    tau = np.array([np.trapz(KAPPA0 * density(xs, yy) ** 2 / RHO0, xs) for yy in y])
    return T_BEAM * np.exp(-tau / 4.)


def load_cut(run_dir):
    s = T.read_snapshot(T.snapshot_list(run_dir)[-1])
    x, y = s["Coordinates"][:, 0], s["Coordinates"][:, 1]
    dx = LX / NX
    sel = (x > 1. - dx) & (x < 1.)
    o = np.argsort(y[sel])
    trad = (np.maximum(s["PhotonEnergy"], 0) / T.A_RAD) ** 0.25
    return y[sel][o], trad[sel][o], x[sel][0], s


def edge_y50(y, t, t_ref):
    """first y (from 0 upwards) where T_rad drops below 50% of t_ref"""
    w = np.where(t < 0.5 * t_ref)[0]
    if len(w) == 0:
        return np.nan
    i = w[0]
    return np.interp(0.5 * t_ref, [t[i], t[i - 1]], [y[i], y[i - 1]])


def main(args):
    params = {"TimeMax": T_END, "TimeBetSnapshot": T_END, "DesNumNgb": 16, "MaxHsml": 1.0,
              "M1RT_Kappa_Absorption": KAPPA0, "M1RT_Kappa_Scattering": 0.0,
              "M1RT_Kappa_Density_Ref": RHO0, "M1RT_Kappa_Density_Index": 1.0,
              "M1RT_BoundaryParticle_MaxID": n_boundary()}
    exes = {s: None if args.analyze_only else T.build_gizmo("shadow_%s" % s, BASE_CONFIG + extra, force=args.rebuild)
            for s, extra in SCHEMES.items()}
    if args.build_only:
        return True
    cuts = {}
    for scheme in SCHEMES:
        exe = exes[scheme]
        run_dir = os.path.join(T.WORK_DIR, NAME, scheme)
        if not args.analyze_only:
            T.run_gizmo(exe, run_dir, params, nproc=args.np, ic_writer=write_ic, force=args.force)
        cuts[scheme] = load_cut(run_dir)
    y, _, x_cut, s_hllpl = cuts["HLL-PL"]
    if abs(s_hllpl["Time"] / T_END - 1) > 1e-6:
        raise RuntimeError("last snapshot is not at t_end")
    t_ex = exact_cut(y, x_cut)
    half = y < YC
    l1 = {k: np.mean(np.abs(v[1][half] - t_ex[half])) / T_BEAM for k, v in cuts.items()}
    t_pl = cuts["HLL-PL"][1]
    lit = y < 0.02
    core = np.abs(y - YC) < 0.02
    y50_sim, y50_ex = edge_y50(y[half], t_pl[half], T_BEAM), edge_y50(y[half], t_ex[half], T_BEAM)
    checks = [T.check("HLL-PL: max |T_rad/T_exact - 1| in the lit region (y<0.02)", np.max(np.abs(t_pl[lit] / t_ex[lit] - 1)), 0.03),
              T.check("HLL-PL: max T_rad in the shadow core (|y-0.12|<0.02) / 1740 K", np.max(t_pl[core]) / T_BEAM, 0.2),
              T.check("HLL-PL: |y50(sim) - y50(exact)| of the shadow edge", abs(y50_sim - y50_ex), 0.015),
              T.check("L1(HLL-PL) / L1(HLL-PC)", l1["HLL-PL"] / l1["HLL-PC"], 1.0),
              T.check("L1(HLL-PC) / L1(GLF-PC)", l1["HLL-PC"] / l1["GLF-PC"], 1.0),
              T.check("L1(GLF-PL) / L1(GLF-PC)", l1["GLF-PL"] / l1["GLF-PC"], 1.0)]

    plt = T.setup_matplotlib()
    fig = plt.figure(figsize=(9.0, 3.4))
    ax0 = fig.add_axes([0.06, 0.30, 0.52, 0.62])
    cax = fig.add_axes([0.06, 0.12, 0.52, 0.04])
    s = s_hllpl
    trad = (np.maximum(s["PhotonEnergy"], 0) / T.A_RAD) ** 0.25
    h = ax0.hist2d(s["Coordinates"][:, 0], s["Coordinates"][:, 1], bins=[NX, NY], range=[[0, LX], [0, LY]],
                   weights=trad, cmap="inferno", vmin=0, vmax=T_BEAM)
    ax0.set_xlim(0, 1); ax0.set_aspect("equal"); ax0.set_xlabel(r"$x$"); ax0.set_ylabel(r"$y$")
    ax0.set_title("HLL-PL", fontsize=10)
    cb = fig.colorbar(h[3], cax=cax, orientation="horizontal"); cb.set_label(r"$T_\mathrm{rad}\,(\mathrm{K})$")
    ax1 = fig.add_axes([0.68, 0.17, 0.30, 0.75])
    for k, (yy, tt, _, _) in cuts.items():
        ax1.plot(yy, tt, color=COLORS[k], label=k)
    ax1.plot(y, t_ex, "k:", lw=1, label="collimated beam")
    ax1.set_xlim(0, 0.12); ax1.set_ylim(0, 1800)
    ax1.set_xlabel(r"$y$ (at $x\approx1$)"); ax1.set_ylabel(r"$T_\mathrm{rad}\,(\mathrm{K})$")
    ax1.legend(fontsize=7.5, loc="lower left")
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    return T.save_result(NAME, checks, extra={"L1_over_T_beam": l1, "y50_sim": y50_sim, "y50_exact": y50_ex})


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
