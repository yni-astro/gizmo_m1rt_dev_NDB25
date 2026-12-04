# M1RT_ORDER2 test results

| test | result | date |
|---|---|---|
| 01_coupling | PASS | 2026-12-04 04:19:31 |
| 02_linear_wave | PASS | 2026-12-04 04:21:18 |
| 03_shadow | PASS | 2026-12-04 04:47:36 |
| 04_radiative_shocks | PASS | 2026-12-04 11:54:35 |
| 05_dynamic_diffusion | PASS | 2026-12-04 04:31:54 |
| 06_m50_shock | PASS | 2026-12-04 04:48:15 |
| 07_free_surface | PASS | 2026-12-04 04:21:28 |

## 01_coupling

![01_coupling](01_coupling.png)

| check | value | threshold | |
|---|---|---|---|
| hot start: max \|rho u/exact - 1\| for t >= 1e-11 s | 0.08931 | < 0.1 | PASS |
| hot start: max \|rho u/exact - 1\| for t >= 2e-10 s | 0.005362 | < 0.01 | PASS |
| hot start: max \|rho u/exact - 1\| for t >= 1e-08 s | 0.0001572 | < 0.001 | PASS |
| hot start: total energy conservation | 1.171e-11 | < 1e-10 | PASS |
| cold start: max \|rho u/exact - 1\| for t >= 1e-11 s | 2.275e-06 | < 0.1 | PASS |
| cold start: max \|rho u/exact - 1\| for t >= 2e-10 s | 2.275e-06 | < 0.01 | PASS |
| cold start: max \|rho u/exact - 1\| for t >= 1e-08 s | 2.275e-06 | < 0.001 | PASS |
| cold start: total energy conservation | 1.173e-11 | < 1e-10 | PASS |
| hot start: error(dt)/error(dt/8) at 1e-11<t<1e-10 s (first order: ~8) | 6.785 | > 4 | PASS |

## 02_linear_wave

![02_linear_wave](02_linear_wave.png)

| check | value | threshold | |
|---|---|---|---|
| PL: local order of convergence, N=64->128 | 1.902 | > 1.7 | PASS |
| PL: L1-error slope vs N (N>=32) | -1.787 | < -1.6 | PASS |
| PC: L1-error slope vs N (N>=16), < -0.7 | -0.7667 | < -0.7 | PASS |
| PC: L1-error slope vs N (N>=16), > -1.3 | -0.7667 | > -1.3 | PASS |
| max over N of error(PL)/error(PC) | 0.3848 | < 1 | PASS |
| PL N=128: \|absorption factor / exp(-0.1) - 1\| | 2.173e-05 | < 0.001 | PASS |

## 03_shadow

![03_shadow](03_shadow.png)

| check | value | threshold | |
|---|---|---|---|
| HLL-PL: max \|T_rad/T_exact - 1\| in the lit region (y<0.02) | 0.001758 | < 0.03 | PASS |
| HLL-PL: max T_rad in the shadow core (\|y-0.12\|<0.02) / 1740 K | 0.01504 | < 0.2 | PASS |
| HLL-PL: \|y50(sim) - y50(exact)\| of the shadow edge | 0.007137 | < 0.015 | PASS |
| L1(HLL-PL) / L1(HLL-PC) | 0.5572 | < 1 | PASS |
| L1(HLL-PC) / L1(GLF-PC) | 0.4852 | < 1 | PASS |
| L1(GLF-PL) / L1(GLF-PC) | 0.4001 | < 1 | PASS |

## 04_radiative_shocks

![04_radiative_shocks](04_radiative_shocks.png)

| check | value | threshold | |
|---|---|---|---|
| sub: \|T2 / T2(Rankine-Hugoniot) - 1\|  (T2_RH = 886 K) | 0.0347 | < 0.1 | PASS |
| sub: \|T_rad/T_gas - 1\| downstream | 2.377e-05 | < 0.05 | PASS |
| sub: T_- / T2 (subcritical) | 0.4007 | < 0.5 | PASS |
| sub: max T_gas / T2 (spike) | 1.193 | > 1.1 | PASS |
| sub: \|total energy change\| | 7.332e-05 | < 0.001 | PASS |
| super: T_- / T2 (supercritical) | 0.9289 | > 0.8 | PASS |
| super: max T_gas / T2 (spike) | 1.529 | > 1.2 | PASS |
| super: \|T_rad/T_gas - 1\| downstream | 0.0007587 | < 0.05 | PASS |
| super: \|total energy change\| | 1.36e-05 | < 0.001 | PASS |

## 05_dynamic_diffusion

![05_dynamic_diffusion](05_dynamic_diffusion.png)

| check | value | threshold | |
|---|---|---|---|
| t=4: \|peak position - (10 + v t)\| / dx | 0.5 | < 1.0001 | PASS |
| t=4: \|peak value / exact - 1\| | 4.825e-05 | < 0.02 | PASS |
| t=4: max \|log10(E/E_exact)\| where E_exact > 1e-4 peak | 0.05374 | < 0.1 | PASS |
| t=8: \|peak position - (10 + v t)\| / dx | 0.5001 | < 1.0001 | PASS |
| t=8: \|peak value / exact - 1\| | 0.0009261 | < 0.02 | PASS |
| t=8: max \|log10(E/E_exact)\| where E_exact > 1e-4 peak | 0.06642 | < 0.1 | PASS |
| t=16: \|peak position - (10 + v t)\| / dx | 0.5002 | < 1.0001 | PASS |
| t=16: \|peak value / exact - 1\| | 0.001436 | < 0.02 | PASS |
| t=16: max \|log10(E/E_exact)\| where E_exact > 1e-4 peak | 0.05353 | < 0.1 | PASS |
| max \|v - v0\| (gas velocity stays uniform) | 3.519e-06 | < 0.001 | PASS |

## 06_m50_shock

![06_m50_shock](06_m50_shock.png)

| check | value | threshold | |
|---|---|---|---|
| Nsub=1: L1(T - analytic) / jump | 0.001022 | < 0.02 | PASS |
| Nsub=1: L1(Tr - analytic) / jump | 0.001234 | < 0.02 | PASS |
| Nsub=1: L1(F - analytic) / jump | 0.001782 | < 0.02 | PASS |
| Nsub=1: L1(p - analytic) / jump | 0.00123 | < 0.02 | PASS |
| Nsub=1: L1(rho - analytic) / jump | 0.001216 | < 0.02 | PASS |
| Nsub=1: L1(v - analytic) / jump | 0.0003974 | < 0.02 | PASS |
| Nsub=1: \|shock displacement\| (cm) | 6.499e-05 | < 0.01 | PASS |
| Nsub=8: L1(T - analytic) / jump | 0.001028 | < 0.02 | PASS |
| Nsub=8: L1(Tr - analytic) / jump | 0.001234 | < 0.02 | PASS |
| Nsub=8: L1(F - analytic) / jump | 0.001522 | < 0.02 | PASS |
| Nsub=8: L1(p - analytic) / jump | 0.001002 | < 0.02 | PASS |
| Nsub=8: L1(rho - analytic) / jump | 0.000991 | < 0.02 | PASS |
| Nsub=8: L1(v - analytic) / jump | 0.0003729 | < 0.02 | PASS |
| Nsub=8: \|shock displacement\| (cm) | 4.644e-06 | < 0.01 | PASS |

## 07_free_surface

![07_free_surface](07_free_surface.png)

| check | value | threshold | |
|---|---|---|---|
| interior: \|mean covered solid angle / 4pi - 1\| | 0.02418 | < 0.05 | PASS |
| interior: max open solid angle / pi (closed: < 0.1) | 0.09672 | < 0.1 | PASS |
| surface: min open solid angle / pi (open: > 0.1) | 0.1711 | > 0.1 | PASS |
| surface: min outward normal component n_z * sign(z) | 1 | > 0.95 | PASS |
| E_r(total) after 2 crossing times / initial | 0.1728 | < 0.8 | PASS |
| surface: min outward flux F_z * sign(z) / (c E) | 1 | > 0 | PASS |
