# Tests of the `M1RT_ORDER2` module

These scripts build GIZMO with the needed `Config.sh` options, write the initial conditions and parameter files,
run the code, compare with the analytic/reference solution, and write a figure (`results/<test>.png`) and the
measured numbers (`results/<test>.json`). They reproduce the test figures of the GIZMO-workshop slides; tests 01-04
are the tests of Ni, Deng & Bai (2025, ApJ 995, 96, App. A, Figs. 8-12).

| test | slide | what is checked | config | cost (8-core laptop) |
|---|---|---|---|---|
| `01_coupling` | 3 | radiation-matter energy exchange vs the exact ODE solution (hot and cold start), first-order convergence in dt, energy conservation | 0D (1D, 8 cells) | 1 min |
| `02_linear_wave` | 3 | free-streaming oblique wave in an absorbing medium: PL ~ N^-2, PC ~ N^-1 | 2D, N = 8..128 | 4 min |
| `03_shadow` | 4 | collimated beam on an opaque cloud: shadow vs the exact collimated-beam profile, HLL/GLF x PL/PC | 2D, 336 x 160 | 4 x 1 h (np=4); 4 x 13 min on 32 cores |
| `04_radiative_shocks` | 5 | Ensman (1994) sub-/supercritical shocks: R-H post-shock temperature, T_rad = T_gas downstream, sub/supercritical precursor, temperature spike, energy conservation | 1D, 1463 cells | 20 min + 7 h (supercritical, c~ = 0.1 c); serial |
| `05_dynamic_diffusion` | 6 | radiation pulse advected by optically thick moving gas while diffusing (O(v/c) terms) vs analytic | 1D, 1280 cells | 30 min (c = 100); ~6 h with `M1RT_DYNDIFF_C=1000` (slide units) |
| `06_m50_shock` | 7-8 | Mach-50 radiation-pressure-dominated shock (Lowrie & Edwards 2008) stays on the analytic profile, N_sub = 1 and N_sub = 8 | 1D, 3000 cells (`M1RT_M50_N`) | 40 + 15 min |
| `07_free_surface` | 9 | free-surface detection by the face-cone solid angles and radiation outflow (sanity test) | 3D, 16^3 slab | 1 min |

## Running

```bash
python3 tests/m1rt/run_all.py --np 4                 # all tests
python3 tests/m1rt/run_all.py --only 01,02           # some tests
python3 tests/m1rt/02_linear_wave/run.py --np 4      # one test
python3 tests/m1rt/02_linear_wave/run.py --analyze-only   # re-analyze existing runs
python3 tests/m1rt/run_all.py --build-only           # only build (e.g. on a cluster login node)
```
Options: `--force` reruns existing runs, `--rebuild` forces rebuilding the executables, `--build-only` only builds
them. Environment variables: `M1RT_SYSTYPE` (the `SYSTYPE` of `Makefile.systype` used for the builds; default
`Homebrew`), `M1RT_MPIRUN` (default `mpirun`), `M1RT_TEST_WORKDIR` (default
`tests/m1rt/_work`; builds and runs go there), `M1RT_NP`, `M1RT_LOG_EVERY` (see below). Requirements: Python 3 with
numpy, scipy, h5py, matplotlib; a GIZMO build environment (MPI, GSL, HDF5).

GIZMO's stdout goes to `gizmo.log` in each run directory. Of the per-timestep reports only every
`M1RT_LOG_EVERY`-th (default 1000) is kept, plus the last 20 and any report containing an error or warning keyword
(with the 20 before it); all start-up output is kept. Set `M1RT_LOG_EVERY=1` for the full log.

A run is skipped if its directory contains a `DONE` file, so long runs can also be done elsewhere (e.g. on a cluster,
with the same scripts and `M1RT_TEST_WORKDIR`) and analyzed locally with `--analyze-only` after copying the
`output/` directories and `DONE` files back. On a cluster, build on a login node with `--build-only` (with the same
`M1RT_SYSTYPE` and `M1RT_TEST_WORKDIR` as the batch job), then run the script in a batch job (e.g. with
`M1RT_MPIRUN=mpiexec`): the executables are reused as long as the source and configuration are unchanged.

## Notes on the setups

* Code units are cgs unless stated otherwise. ICs contain the physical radiation energy density and flux
  (`PhotonEnergy`, `PhotonFluxDensity`) and are read with `READ_RT_FROM_IC`.
* `03_shadow`: the buffer cells (x < 0.1: beam; x > 1.1: empty, i.e. an absorbing outflow boundary) are
  `M1RT_FIXED_RADIATION_BOUNDARY` cells (lowest particle IDs), and the test is pure absorption: the emission is made
  negligible by a 1 K gas with a temperature-independent opacity kappa = 100 (rho/1e-3) cm^2/g (the absorbed energy
  cannot change the gas temperature measurably).
* `05_dynamic_diffusion`: the gas is made heavy (rho = 1e6) at fixed kappa rho, so that the radiation force does not
  change its velocity (the analytic solution assumes uniform v). By default c = 100 code units with kappa rho = 4e3
  (same D, v, Peclet number and tau v/c as the slide setup, which used c = 1000, kappa rho = 4e4); set
  `M1RT_DYNDIFF_C=1000` for the exact slide parameters.
* `06_m50_shock`: the analytic profile is the equilibrium-diffusion solution of Lowrie & Rauenzahn (2007) for the
  Lowrie & Edwards (2008) M = 50 case (P0 = 1e-4, c/a0 = 1732), with kappa rho = 784.37 cm^-1 and the Eddington
  approximation P_r = E_r/3 (`M1RT_EDDINGTON_APPROXIMATION`). The slides used 30000 particles; 3000 are used here
  (`M1RT_M50_N` to change).
* `07_free_surface` is a sanity test of the free-surface detection and outflow on a lattice.

## Results

See `results/*.json` for all measured numbers; summary in `results/SUMMARY.md` (written by `run_all.py`).
