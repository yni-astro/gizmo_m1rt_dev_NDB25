#!/usr/bin/env python3
"""Test 4 -- sub- and supercritical radiative shocks (Ni, Deng & Bai 2025, App. A.4, Fig. 12; slide 5; setup of
Ensman 1994 as in Hayes & Norman 2003, Gonzalez et al. 2007, Commercon et al. 2011).

1D gas with rho0 = 7.78e-10 g/cm^3, T0 = 10 K (mu = 1, gamma = 1.4), constant opacity kappa = 0.39846 cm^2/g
(kappa rho0 = 3.1e-10 cm^-1), in 0 < x < 1e11 cm (1463 cells, dx = 7e10/1024). The gas moves towards the reflecting
wall at x = 0 with u = 6 km/s (subcritical, c~ = 1e-3 c, t = 3.8e4 s) or u = 20 km/s (supercritical, c~ = 0.1 c,
t = 7.5e3 s); the far end is open (it lies ~10 mean free paths beyond the radiative precursor). The radiation-matter
coupling is the implicit solver (absorption/emission and momentum exchange), the transport is HLL with PL.
Profiles are shown against x - u t, the frame of the upstream gas (u < 0 here).

Pass criteria (physical characteristics of the two regimes; the exact profiles have no closed form):
  - subcritical: the post-shock equilibrium temperature T2 agrees with the (non-radiative) Rankine-Hugoniot value of
    the piston problem to 10% (radiative losses are small); T_rad = T_gas there to 5%; the gas temperature just ahead
    of the shock T_- < 0.5 T2 (subcritical) and there is a temperature spike, max T_gas > 1.1 T2;
  - supercritical: T_- > 0.8 T2 (the precursor heats the upstream gas almost to T2) and max T_gas > 1.2 T2; T_rad =
    T_gas downstream to 5%;
  - both: total energy (gas internal + kinetic + radiation, the latter as the evolved c/c~-inflated E_r) conserved to
    1e-3 (it is only changed by the MinGasTemp floor).
"""
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import m1rt_testlib as T

NAME = "04_radiative_shocks"
RHO0, T0, MU, GAMMA = 7.78e-10, 10.0, 1.0, 1.4
KAPPA = 3.1e-10 / RHO0
L, N_CELLS = 1e11, 1463
CASES = {"subcritical": dict(u=6e5, rsol=1e-3, t_end=3.8e4, ngb=12),
         "supercritical": dict(u=2e6, rsol=0.1, t_end=7.5e3, ngb=6)}
CONFIG = ["BOX_SPATIAL_DIMENSION=1", "BOX_PERIODIC", "BOX_LONG_X=(1e11)", "BOX_REFLECT_X=-1", "SELFGRAVITY_OFF",
          "HYDRO_MESHLESS_FINITE_MASS", "KERNEL_FUNCTION=7", "EOS_GAMMA=(1.4)", "PREVENT_PARTICLE_MERGE_SPLIT",
          "RT_M1", "M1RT_ORDER2", "M1RT_USE_HLL_RIEMANNSOLVER", "READ_RT_FROM_IC", "M1RT_MEAN_MOLECULAR_WEIGHT=(1.0)",
          "INPUT_IN_DOUBLEPRECISION", "OUTPUT_IN_DOUBLEPRECISION"]


def u_of_T(temp):
    return temp * T.K_BOLTZMANN / (MU * (GAMMA - 1.) * T.M_PROTON)


def make_ic(u):
    def writer(path):
        dx = L / N_CELLS
        x = (np.arange(N_CELLS) + 0.5) * dx
        pos = np.zeros((N_CELLS, 3)); pos[:, 0] = x
        vel = np.zeros((N_CELLS, 3)); vel[:, 0] = -u
        T.write_ic(path, pos, vel, RHO0 * dx * np.ones(N_CELLS), u_of_T(T0) * np.ones(N_CELLS),
                   E=T.A_RAD * T0 ** 4 * np.ones(N_CELLS), F=np.zeros((N_CELLS, 3)))
    return writer


def rankine_hugoniot_T2(u):
    """post-shock temperature for gas hitting a wall at speed u (downstream at rest), pure hydro"""
    p1 = RHO0 * T.K_BOLTZMANN * T0 / (MU * T.M_PROTON)
    def resid(D):
        w1, w2 = u + D, D
        rho2 = RHO0 * w1 / w2
        p2 = p1 + RHO0 * w1 ** 2 - rho2 * w2 ** 2
        h1, h2 = GAMMA / (GAMMA - 1) * p1 / RHO0, GAMMA / (GAMMA - 1) * p2 / rho2
        return (h1 + 0.5 * w1 ** 2) - (h2 + 0.5 * w2 ** 2)
    D = brentq(resid, 1e-3 * u, 10 * u)
    rho2 = RHO0 * (u + D) / D
    p2 = p1 + RHO0 * (u + D) ** 2 - rho2 * D ** 2
    return p2 * MU * T.M_PROTON / (rho2 * T.K_BOLTZMANN), D


def analyze(run_dir, case):
    snaps = T.snapshot_list(run_dir)
    s0, s1 = T.read_snapshot(snaps[0]), T.read_snapshot(snaps[-1])
    infl = 1. / case["rsol"]
    def etot(s):
        V = s["Masses"] / s["Density"]
        return np.sum(s["Masses"] * (s["InternalEnergy"] + 0.5 * s["Velocities"][:, 0] ** 2)) + np.sum(s["PhotonEnergy"] * V) * infl
    o = np.argsort(s1["Coordinates"][:, 0])
    x = s1["Coordinates"][o, 0]
    rho = s1["Density"][o]
    tgas = s1["InternalEnergy"][o] * MU * (GAMMA - 1.) * T.M_PROTON / T.K_BOLTZMANN
    trad = (np.maximum(s1["PhotonEnergy"][o], 0) / T.A_RAD) ** 0.25
    fx = s1["PhotonFluxDensity"][o, 0] / (T.C_LIGHT * np.maximum(s1["PhotonEnergy"][o], 1e-300))  # f = F/(c E) (physical E, F)
    shocked = np.where(rho > 2 * RHO0)[0]
    i_sh = shocked.max()                      # last (right-most) shocked cell = shock front
    i_up = min(i_sh + 3, len(x) - 1)          # just upstream of the front
    down = np.arange(int(0.2 * i_sh), int(0.8 * i_sh) + 1)  # downstream, away from the wall and the front
    T2 = np.median(tgas[down])
    res = dict(t=s1["Time"], x=x, s=x + case["u"] * s1["Time"], tgas=tgas, trad=trad, f=fx, rho=rho,
               T2=T2, T_minus=tgas[i_up], T_max=np.max(tgas[3:]), trad_over_tgas_down=np.median(trad[down] / tgas[down]),
               x_shock=x[i_sh], dE=etot(s1) / etot(s0) - 1)
    return res


def main(args):
    exes = {n: None if args.analyze_only else
            T.build_gizmo("shock_%s" % n, CONFIG + ["RT_SPEEDOFLIGHT_REDUCTION=(%g)" % c["rsol"]], force=args.rebuild)
            for n, c in CASES.items()}
    if args.build_only:
        return True
    out = {}
    for name, case in CASES.items():
        exe = exes[name]
        run_dir = os.path.join(T.WORK_DIR, NAME, name)
        params = {"TimeMax": case["t_end"], "TimeBetSnapshot": case["t_end"], "DesNumNgb": case["ngb"], "MaxHsml": 1e20,
                  "MinGasTemp": T0, "M1RT_Kappa_Absorption": KAPPA, "M1RT_Kappa_Scattering": 0.0}
        if not args.analyze_only:
            T.run_gizmo(exe, run_dir, params, nproc=1, ic_writer=make_ic(case["u"]), force=args.force)
        out[name] = analyze(run_dir, case)
        if abs(out[name]["t"] / case["t_end"] - 1) > 1e-6:
            raise RuntimeError("last snapshot of %s is not at t_end" % run_dir)
    T2_rh, D_rh = rankine_hugoniot_T2(CASES["subcritical"]["u"])
    sub, sup = out["subcritical"], out["supercritical"]
    checks = [T.check("sub: |T2 / T2(Rankine-Hugoniot) - 1|  (T2_RH = %.0f K)" % T2_rh, abs(sub["T2"] / T2_rh - 1), 0.10),
              T.check("sub: |T_rad/T_gas - 1| downstream", abs(sub["trad_over_tgas_down"] - 1), 0.05),
              T.check("sub: T_- / T2 (subcritical)", sub["T_minus"] / sub["T2"], 0.5),
              T.check("sub: max T_gas / T2 (spike)", sub["T_max"] / sub["T2"], 1.1, mode=">"),
              T.check("sub: |total energy change|", abs(sub["dE"]), 1e-3),
              T.check("super: T_- / T2 (supercritical)", sup["T_minus"] / sup["T2"], 0.8, mode=">"),
              T.check("super: max T_gas / T2 (spike)", sup["T_max"] / sup["T2"], 1.2, mode=">"),
              T.check("super: |T_rad/T_gas - 1| downstream", abs(sup["trad_over_tgas_down"] - 1), 0.05),
              T.check("super: |total energy change|", abs(sup["dE"]), 1e-3)]

    plt = T.setup_matplotlib()
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.5))
    for ax, (name, lim) in zip(axs, [("subcritical", ((2.5, 6.5), (0, 1100))), ("supercritical", ((1.53, 7.0), (0, 7000)))]):
        r = out[name]
        ax.plot(r["s"] / 1e10, r["trad"], "--", color="goldenrod", lw=2, label=r"$T_\mathrm{rad}$")
        ax.scatter(r["s"] / 1e10, r["tgas"], s=14, marker="d", facecolor="none", edgecolor="green", lw=0.8, label=r"$T_\mathrm{gas}$")
        if name == "subcritical":
            ax.axhline(T2_rh, color="gray", lw=0.8, ls="-.", label=r"$T_2$ (R-H)")
        ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1])
        ax.set_xlabel(r"$x-ut\,(10^{5}\,\mathrm{km})$"); ax.set_ylabel(r"$T\,(\mathrm{K})$")
        ax.set_title("%s, $u=%g$ km/s, $t=%g$ s" % (name, CASES[name]["u"] / 1e5, CASES[name]["t_end"]), fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(r["s"] / 1e10, r["f"], ":", color="blueviolet", lw=2, label=r"$f_x$")
        ax2.set_ylim(0, 1); ax2.set_ylabel(r"$f_x$")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
    fig.tight_layout()
    os.makedirs(T.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(T.RESULTS_DIR, NAME + ".png"))
    extra = {k: {kk: float(v[kk]) for kk in ["T2", "T_minus", "T_max", "trad_over_tgas_down", "x_shock", "dE"]} for k, v in out.items()}
    extra["T2_rankine_hugoniot_sub"] = T2_rh
    return T.save_result(NAME, checks, extra=extra)


if __name__ == "__main__":
    sys.exit(0 if main(T.common_args()) else 1)
