# The `M1RT_ORDER2` radiation-hydrodynamics module

`M1RT_ORDER2` extends GIZMO's M1 radiation-transport framework (`RT_M1`, Hopkins & Grudić 2019) for the
meshless-finite-mass (MFM) hydro solver. It was developed by Yang Ni and Hongping Deng for the radiation-hydrodynamic
simulations of self-gravitating protoplanetary disks in Ni, Deng & Bai (2025, ApJ 995, 96; "Ni+2025" below) and
Ni, Deng & Bai (2026, submitted to ApJ, arXiv:2609.37984), and extended in 2026 by the implicit O(v/c) coupling and
radiation subcycling. Please cite these papers if you use it.

What the module adds:

| feature | flag | status |
|---|---|---|
| HLL (or GLF) M1 transport with piecewise-linear reconstruction of (E_r, f) on the MFM faces, ~2nd order | `M1RT_ORDER2`, `M1RT_USE_HLL_RIEMANNSOLVER` | Ni+2025 |
| implicit radiation-matter coupling: stiff absorption/emission **and** the O(v/c) terms incl. momentum exchange, conserving total energy and momentum in every update | `M1RT_ORDER2` | Ni+2025 (energy), new in 2026 (O(v/c), momentum) |
| free-surface radiation outflow through the solid angle not covered by a cell's face cones | `EDGEOUTFLOW` | Ni+2025 §2.5 |
| radiation subcycling: N_sub radiation substeps per gas step | `RT_SUBCYCLING` | new in 2026 |
| test utilities: fixed-radiation boundary cells, radiation read from ICs, Eddington approximation | `M1RT_FIXED_RADIATION_BOUNDARY`, `READ_RT_FROM_IC`, `M1RT_EDDINGTON_APPROXIMATION` | |

Everything is switched off unless `M1RT_ORDER2` is set; without it the code is the public GIZMO it is based on
(public GIZMO `c70c760`, 2025-02-25).

## 1. Quick start

`Config.sh`:
```
RT_M1
M1RT_ORDER2
M1RT_USE_HLL_RIEMANNSOLVER      # recommended (otherwise GLF)
RT_SPEEDOFLIGHT_REDUCTION=0.01  # reduced speed of light c~ = 0.01 c (optional)
#READ_RT_FROM_IC                # read PhotonEnergy / PhotonFluxDensity from the ICs (else: start in LTE with the gas)
#RT_SUBCYCLING                  # N_RT_Subcycles radiation substeps per gas step
#EDGEOUTFLOW                    # free-surface outflow (3D)
HYDRO_MESHLESS_FINITE_MASS      # required
```
`M1RT_ORDER2` sets `RT_DISK_GAS` (the single grey thermal band), `RT_DISABLE_RAD_PRESSURE` (the radiation force
is part of the implicit update) and `RT_SOURCES=0` (gas emission is part of the implicit update), and always writes
the radiation flux to snapshots.

Parameter file:

| parameter | meaning | default |
|---|---|---|
| `M1RT_Kappa_Absorption` | absorption opacity kappa_0 [cm^2/g] (Planck = flux mean; grey) | required |
| `M1RT_Kappa_Scattering` | scattering opacity sigma_0 [cm^2/g] | required |
| `M1RT_Kappa_Density_Ref`, `M1RT_Kappa_Density_Index` | kappa ∝ (rho/rho_ref)^a, rho in g/cm^3 | 1, 0 |
| `M1RT_Kappa_Temperature_Ref`, `M1RT_Kappa_Temperature_Index` | kappa ∝ (T/T_ref)^b, T the gas temperature in K | 1, 0 |
| `N_RT_Subcycles` (`RT_SUBCYCLING`) | radiation substeps per gas step (1 = standard scheme) | 1 |
| `EdgeOutflow_MinOpenSolidAngle` (`EDGEOUTFLOW`) | a cell is a free-surface cell if its open solid angle exceeds this [units of pi] | 0.1 |
| `M1RT_BoundaryParticle_MaxID` (`M1RT_FIXED_RADIATION_BOUNDARY`) | gas cells with ID <= this keep the radiation state of the ICs | required |

Both opacities scale with the same power law, `kappa = kappa_0 (rho/rho_ref)^a (T/T_ref)^b`. For other opacity
laws (tables, dust models) edit `rt_kappa_R()`, `rt_kappa_P()` and `rt_kappa_scatter()` at the top of
`radiation/rt_m1_order2.c`; nothing else needs to change. The mean molecular weight used to convert u <-> T is
`M1RT_MEAN_MOLECULAR_WEIGHT` (compile-time, default 4/(3+5X), GIZMO's fully ionized value).

**Units and the reduced speed of light.** The module evolves `E_r = (c/c~) E_phys` (Ni+2025, eq. 6) together with
the physical flux `F_r`, so that `f = |F_r|/(c~ E_r) = |F_phys|/(c E_phys)` and the M1 closure, the diffusion
coefficient c/(3 kappa rho) and the gas heating/cooling rates are those of the true c; only the propagation speed of
the radiation is reduced. **Initial conditions and snapshots always contain the physical quantities**:
`PhotonEnergy` = E_phys [energy/volume] and `PhotonFluxDensity` = F_phys [energy/area/time], both in code units
(snapshot header attributes `M1RT_ReducedSpeedOfLight_Fraction` and `M1RT_PhotonEnergy_Is_Physical_Energy_Density`).
A snapshot can therefore be used as an IC with `READ_RT_FROM_IC`, also with a different c~.

## 2. Equations

Gas (density rho, velocity v, specific internal energy u) and radiation (E_r, F_r, pressure tensor P_r = D E_r with the
M1 Eddington tensor D):

    dE_r/dt + div F_r            = -c G^0
    dF_r/dt + c c~ div P_r       = -c c~ G
    rho dv/dt  (+ hydro)         = G
    d(rho e)/dt (+ hydro)        = c G^0
    G^0 = rho kP ((c~/c) E_r - a T^4 - 2 v.F_r/c^2) + rho kF v/c^2 . (F_r - (c~/c) E_r v - (c~/c) v.P_r)
    G   = rho kP ((c~/c) E_r - a T^4 - 2 v.F_r/c^2) v/c + rho kF/c (F_r - (c~/c) E_r v - (c~/c) v.P_r)

with kP the Planck (energy-mean) absorption opacity and kF = kappa_R,abs + sigma the flux-mean total opacity (both
equal to `M1RT_Kappa_Absorption`(+`M1RT_Kappa_Scattering`) here). The implicit scheme for the source terms is
described in Sec. 3.

## 3. Numerical method

**Transport** (`radiation/rt_riemann.h`, evaluated on the MFM faces in the hydro loop). E_r and the reduced flux
f are reconstructed piecewise-linearly to the face midpoint from slope-limited least-squares gradients (computed in
`hydro/gradients.c` with GIZMO's limiter); the flux direction is taken from the cell centre, F_face = c~ E_face
f_face n_F. Face values are limited pairwise with GIZMO's face limiter; its tolerance is
`M1RT_SLOPE_LIMITER_TOLERANCE` (default `SLOPE_LIMITER_TOLERANCE`, i.e. 1: GIZMO's standard, ~2nd order on smooth
problems; 0 = strict, most robust at sharp fronts but ~N^-1.4 on smooth problems; 2 = aggressive). The face flux
is HLL with the M1 eigenvalues of Skinner & Ostriker (2013, eq. 41a) for the face-averaged f and its angle to the
face, or global Lax-Friedrichs (lambda = ±c~) without `M1RT_USE_HLL_RIEMANNSOLVER`; the face moves with the mean
particle velocity (times c~/c, Ni+2025). In the diffusion regime the numerical diffusion of the energy flux is
reduced by 1/(1 + 1.5 tau_ap) (asymptotic-preserving correction), with tau_ap = (1 - f_face) min(tau_i, tau_j) the
optical depth of the thinner of the two cells, weighted by how far the radiation at the face is from free streaming
(f_face is the face-averaged reduced flux); free-streaming radiation (f_face -> 1) keeps the full upwind flux.
Capacity limiters keep a face from moving more than half of a cell's content in one update.
`M1RT_PIECEWISE_CONSTANT` switches the reconstruction off (first order; for tests).

**Time integration.** The radiation follows GIZMO's kick-drift-kick: half-step kicks of the conserved E_r, F_r with
the transport rates, a drift of the predicted values that are used to compute the rates, and the source terms
inside every kick/drift (operator split, transport then source). With individual timesteps the transport between
cells on different time bins is not exactly conservative (as in GIZMO's standard M1 module). The radiation
Courant condition is dt <= CourantFac L_cell / c~ (CourantFac = 0.4 in public GIZMO).

**Implicit radiation-matter coupling** (`rt_update_driftkick()` in `radiation/rt_m1_order2.c`). In each update the
cell's total momentum p0 = rho v + F_r/(c c~) and total energy eps0 = rho u + rho v^2/2 + E_r are conserved; v and u
are eliminated with them, the emission term a T^4 is linearized in E_r around the current iterate, and a 4x4 linear
system for (E_r, F_r) is solved by backward Euler. The iteration (for v, T and D) is repeated to a relative accuracy
of 1e-4 (at most 300 iterations; a warning is printed otherwise). The update is stable for any dt and conserves
total energy and momentum to round-off; it reduces to the exact equilibrium in the stiff limit.

**Subcycling** (`RT_SUBCYCLING`, `radiation/rt_subcycling.c`). The transport is evaluated in a separate,
radiation-only neighbor loop (same faces as the hydro loop), and each gas step dt is split into N_sub radiation
substeps dt/N_sub: outer half-kicks of dt_sub/2 (kicks.c), and in between N_sub transport walks with N_sub-1
combined kicks of dt_sub, each including the implicit coupling (so energy and momentum are still exchanged with the
gas in every substep). Positions, face geometry, velocities and the reconstruction gradients are frozen during the
substeps. The radiation Courant condition is relaxed by N_sub. N_sub = 1 is identical to the standard scheme.

**Free surfaces** (`EDGEOUTFLOW`, `radiation/rt_free_surface.c`, 3D only; Ni+2025 §2.5). Each MFM face A_ij of a
cell is the base of a cone with apex at the cell; the solid angles Omega_ij of these cones (exact for a disk on axis,
an interpolated projected-radius form for tilted faces) are summed after every hydro loop. Interior cells close the
sphere; cells with an open solid angle Delta Omega = 4 pi - sum Omega_ij > `EdgeOutflow_MinOpenSolidAngle` pi lose
radiation through it at the rate c~ exp(-tau) Delta Omega L^2/V (tau = rho (kappa + sigma) L/2), with the escaping
radiation streaming along the open direction n_out. No ghost cells and no free parameter (besides the threshold).

## 4. Tests

`tests/m1rt/` contains seven test problems with quantitative pass criteria (setups, run times and how to run them
in `tests/m1rt/README.md`; `python3 tests/m1rt/run_all.py` runs all of them). Each test writes a figure and a JSON
file with the measured numbers to `tests/m1rt/results/`, collected in `tests/m1rt/results/SUMMARY.md`. All tests
pass:

| test | setup | result |
|---|---|---|
| `01_coupling` | radiation-matter energy exchange in a static gas, hot and cold start, vs the exact solution (Ni+2025 App. A.1, Fig. 8) | error < 2e-4 after 1e-8 s, first order in dt; total energy conserved to 1e-11 |
| `02_linear_wave` | free-streaming oblique wave in an absorbing medium, N = 8-128 (Ni+2025 App. A.2, Fig. 9) | piecewise-linear converges at order 1.8-1.9, piecewise-constant at 0.8 |
| `03_shadow` | collimated beam on an opaque elliptical cloud, HLL/GLF x PL/PC (Ni+2025 App. A.3, Figs. 10-11) | lit region within 0.2% of the exact beam, shadow core at 1.5% of the beam temperature; HLL-PL is the most accurate |
| `04_radiative_shocks` | Ensman (1994) sub- and supercritical radiative shocks (Ni+2025 App. A.4, Fig. 12) | subcritical T2 within 3.5% of Rankine-Hugoniot; supercritical precursor T-/T2 = 0.93; T_rad = T_gas downstream; energy conserved to 1e-4 |
| `05_dynamic_diffusion` | radiation pulse carried by optically thick moving gas while diffusing, vs the analytic solution | peak within about half a cell and 0.15% of the analytic value up to t = 16 |
| `06_m50_shock` | Mach-50 radiation-pressure-dominated shock (Lowrie & Edwards 2008), N_sub = 1 and 8 | L1 deviation from the analytic profile 0.04-0.2% of the jump; the shock stays in place |
| `07_free_surface` | 3D slab with two free surfaces | interior cells closed, surface cells open with outward normals; 83% of the radiation escapes within two crossing times |

Tests 01-04 are the tests of Ni+2025 (App. A); see Figs. 8-12 there. The results of the other tests:

![05_dynamic_diffusion](../tests/m1rt/results/05_dynamic_diffusion.png)

**`05_dynamic_diffusion`.** A Gaussian radiation pulse in optically thick, purely scattering gas that moves at v = 1
through a periodic box of length 20: E_r at t = 0, 4, 8 and 16 (solid) and the analytic solution (dotted). The pulse
is carried along with the gas while it diffuses.

![06_m50_shock](../tests/m1rt/results/06_m50_shock.png)

**`06_m50_shock`.** The Mach-50 radiation-pressure-dominated shock in its rest frame, in the dimensionless units of
Lowrie & Edwards (2008): gas temperature T, radiation temperature T_r, radiation flux F_r, gas pressure P, density
rho and velocity v for N_sub = 1 (solid) and N_sub = 8 radiation substeps (dashed), and the analytic solution
(dotted).

![07_free_surface](../tests/m1rt/results/07_free_surface.png)

**`07_free_surface`.** A 16^3 lattice slab with free surfaces at z = 1.5 and 2.5. Left: solid angle covered by the
face cones of each cell vs its depth below the surface; the surface cells (depth 0.5) lie below the threshold and
are flagged as free-surface cells, all other cells lie above it. Right: E_r across the slab at three times as the
radiation escapes through the two free surfaces.

## 5. Files

New: `radiation/rt_m1_order2.c` (opacities, reconstruction, closure, implicit coupling, initialization, fixed
boundaries), `radiation/rt_riemann.h` (face flux), `radiation/rt_subcycling.c`, `radiation/rt_free_surface.c`,
`tests/m1rt/`, `docs/`.
Modified (all changes inside `#if(n)def M1RT_ORDER2 / RT_SUBCYCLING / EDGEOUTFLOW / ...` blocks): `allvars.h`
(options, fields, parameters), `begrun.c` (parameters, checks), `io.c` and `read_ic.c` (I/O of the radiation fields
and solid angles), `hydro/gradients.c` (gradients and limiters of E_r and f), `hydro/hydro_toplevel.c` and
`hydro/hydro_evaluate.h` (face flux in the hydro loop), `kicks.c`, `predict.c`, `run.c`, `timestep.c`, `proto.h`,
`radiation/rt_utilities.c`, `Makefile`, `Makefile.systype`, `Template_Config.sh`.
