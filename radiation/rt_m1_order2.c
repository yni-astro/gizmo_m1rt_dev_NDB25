#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include "../allvars.h"
#include "../proto.h"
#include "../kernel.h"

/*! \file rt_m1_order2.c
 *  \brief core routines of the M1RT_ORDER2 radiation-hydrodynamics module
 *
 *  This file contains the cell-local parts of the M1RT_ORDER2 module:
 *    - grey opacities of the single thermal band (RT_DISK_GAS), as a power law in density and temperature;
 *    - the face reconstruction/limiter used by the HLL/GLF transport (radiation/rt_riemann.h);
 *    - the M1 (Levermore 1984) closure;
 *    - the implicit radiation-matter coupling ('source') update, rt_update_driftkick(), which replaces the
 *      generic GIZMO routine of the same name when M1RT_ORDER2 is set;
 *    - the initialization of the radiation variables (rt_set_simple_inits());
 *    - optional fixed-radiation boundary cells (M1RT_FIXED_RADIATION_BOUNDARY), used e.g. for the shadow test.
 *
 *  Conventions (see docs/M1RT_MODULE.md):
 *    - the module evolves E_r = (c/c~) E_phys (Ni, Deng & Bai 2025, eq. 6), where c~ = RT_SPEEDOFLIGHT_REDUCTION*c;
 *      F_r is the physical flux. SphP[i].Rad_E_gamma = E_r*V and SphP[i].Rad_Flux = F_r*V (code units).
 *      Initial conditions (READ_RT_FROM_IC) and snapshots use the physical E_phys and F_r (as densities).
 *    - the reduced flux is f = |F_r|/(c~ E_r) (=|F_phys|/(c E_phys)), 0 <= f <= 1.
 *
 *  Source terms (docs/M1RT_MODULE.md, Sec. 2): with kappa_P (Planck/energy mean absorption),
 *  kappa_F = kappa_R,abs + sigma (flux mean absorption + scattering) and D the Eddington tensor,
 *      dE_r/dt = -rho kP c~ E_r + rho kP c aR T^4 + rho (2 kP - kF) v.F_r/c + rho kF c~ E_r v.(I+D).v/c^2
 *      dF_r/dt = -rho kF c~ F_r - rho kP (c~^2/c) E_r v + rho kP c~ aR T^4 v + rho kF (c~^2/c) E_r (I+D).v
 *                + 2 rho kP c~ (v.F_r) v/c^2
 *  together with total momentum and energy conservation in each cell,
 *      p0 = rho v + F_r/(c c~),   eps0 = rho u + rho v^2/2 + E_r.
 *  Each update is backward Euler: v and u are eliminated with the two invariants, the emission term is linearized
 *  in E_r around the current iterate, and the resulting 4x4 linear system for X=(E_r,F_r) is solved; v (from p0)
 *  and the M1 Eddington tensor are then updated and the iteration repeated until convergence. Total energy and
 *  momentum of the cell (gas+radiation) are conserved to round-off by construction.
 *
 *  Written by Yang Ni (ny22@mails.tsinghua.edu.cn) and Hongping Deng, on top of the GIZMO RT framework of
 *  Phil Hopkins (phopkins@caltech.edu). Methods: Ni, Deng & Bai 2025, ApJ 995, 96; docs/M1RT_MODULE.md.
 */

#ifdef M1RT_ORDER2


/* ------------------------------------------------------------------------------------------------------------------ */
/*  grey opacities of the thermal band                                                                                */
/* ------------------------------------------------------------------------------------------------------------------ */

/*! gas temperature [K] from the specific internal energy [code units], with the module's mean molecular weight */
double m1rt_gas_temperature(double u_specific)
{
    return M1RT_U_TO_TEMP * u_specific;
}

/*! dimensionless scaling of the power-law opacity law kappa = kappa_0 (rho/rho_ref)^a (T/T_ref)^b. The temperature
    is that of the (predicted) gas internal energy, so the opacity is consistent between the transport and the
    source update within a step. */
static double m1rt_opacity_scaling(int i)
{
    double fac = 1;
    if(All.M1RT_Kappa_Density_Index != 0)
    {
        double rho_cgs = SphP[i].Density * All.cf_a3inv * UNIT_DENSITY_IN_CGS;
        if(rho_cgs > 0 && All.M1RT_Kappa_Density_Ref > 0) {fac *= pow(rho_cgs / All.M1RT_Kappa_Density_Ref, All.M1RT_Kappa_Density_Index);}
    }
    if(All.M1RT_Kappa_Temperature_Index != 0)
    {
        double T = m1rt_gas_temperature(SphP[i].InternalEnergyPred);
        if(T > 0 && All.M1RT_Kappa_Temperature_Ref > 0) {fac *= pow(T / All.M1RT_Kappa_Temperature_Ref, All.M1RT_Kappa_Temperature_Index);}
    }
    if(!isfinite(fac) || fac > MAX_REAL_NUMBER) {fac = MAX_REAL_NUMBER;}
    return fac;
}

/*! flux-mean (Rosseland) absorption opacity [code units, length^2/mass] */
double rt_kappa_R(int i, int k_freq)
{
    if(k_freq == RT_FREQ_BIN_DISK_GAS) {return All.M1RT_Kappa_Absorption * UNIT_SURFDEN_IN_CGS * m1rt_opacity_scaling(i);}
    return 0;
}

/*! Planck (= energy-mean) absorption opacity [code units]. The module is grey: kappa_P = kappa_R,abs */
double rt_kappa_P(int i, int k_freq)
{
    if(k_freq == RT_FREQ_BIN_DISK_GAS) {return All.M1RT_Kappa_Absorption * UNIT_SURFDEN_IN_CGS * m1rt_opacity_scaling(i);}
    return 0;
}

/*! isotropic elastic scattering opacity [code units] */
double rt_kappa_scatter(int i, int k_freq)
{
    if(k_freq == RT_FREQ_BIN_DISK_GAS) {return All.M1RT_Kappa_Scattering * UNIT_SURFDEN_IN_CGS * m1rt_opacity_scaling(i);}
    return 0;
}

/*! optical depth of a cell, tau = L_cell rho (max(kappa_R,kappa_P) + sigma); used to recover the diffusion limit
    of the HLL energy flux (radiation/rt_riemann.h) */
double m1rt_cell_optical_depth(int i, int k_freq)
{
    return Get_Particle_Size(i) * All.cf_atime * (DMAX(rt_kappa_R(i,k_freq), rt_kappa_P(i,k_freq)) + rt_kappa_scatter(i,k_freq)) * SphP[i].Density * All.cf_a3inv;
}


/* ------------------------------------------------------------------------------------------------------------------ */
/*  face reconstruction                                                                                               */
/* ------------------------------------------------------------------------------------------------------------------ */

/*! Extrapolate the cell-centred value Q (with its slope-limited gradient) of cells i and j to their common face.
    The face values are additionally limited pairwise as in GIZMO's hydro reconstruction, with the tolerances set by
    M1RT_SLOPE_LIMITER_TOLERANCE (see below); one-signed quantities keep their sign. mode=0 returns the cell values
    (piecewise-constant, first-order reconstruction).
    Output convention (as in GIZMO's hydro reconstruction): Q_R is the face value on the side of i, Q_L that of j. */
void rt_reconstruct_face_states(double Q_i, MyFloat Grad_Q_i[3], double Q_j, MyFloat Grad_Q_j[3],
                                double distance_from_i[3], double distance_from_j[3], double *Q_L, double *Q_R, int mode)
{
    if(mode == 0) {*Q_R = Q_i; *Q_L = Q_j; return;} /* zeroth-order (piecewise-constant) reconstruction */
    if(Q_i == Q_j) {*Q_L = *Q_R = Q_i; return;} /* trivial case of equal values on both sides */

    /* first-order (piecewise-linear) extrapolation to the face */
    *Q_R = Q_i + Grad_Q_i[0] * distance_from_i[0] + Grad_Q_i[1] * distance_from_i[1] + Grad_Q_i[2] * distance_from_i[2];
    *Q_L = Q_j + Grad_Q_j[0] * distance_from_j[0] + Grad_Q_j[1] * distance_from_j[1] + Grad_Q_j[2] * distance_from_j[2];

    /* pair-wise limiter (as GIZMO's hydro reconstruct_face_states): each face value may overshoot the pair range
       [Qmin,Qmax] by fac_minmax*(Qmax-Qmin) and deviate from the mid-point Qmed by fac_meddev*(Qmax-Qmin) towards its
       own cell. M1RT_SLOPE_LIMITER_TOLERANCE=0 is the strict version (face values between the own cell value and Qmed:
       most robust, but only ~N^-1.4 on smooth problems); 1 (default) is GIZMO's standard tolerance (~N^-2 on smooth
       problems); 2 is GIZMO's aggressive setting. */
#if (M1RT_SLOPE_LIMITER_TOLERANCE == 0)
    double fac_minmax = 0.0, fac_meddev = 0.0;
#elif (M1RT_SLOPE_LIMITER_TOLERANCE == 2)
    double fac_minmax = 0.75, fac_meddev = 0.40;
#else
    double fac_minmax = 0.5, fac_meddev = 0.375;
#endif
    double Qmed = 0.5 * (Q_i + Q_j), Qmax, Qmin;
    if(Q_i < Q_j) {Qmax = Q_j; Qmin = Q_i;} else {Qmax = Q_i; Qmin = Q_j;}
    double fac = fac_minmax * (Qmax - Qmin), Qmax_eff = Qmax + fac, Qmin_eff = Qmin - fac;
    /* do not let the overshoot tolerance change the sign of a quantity that has the same sign on both sides
       (re-interpreted as a logarithmic derivative): keeps E_r > 0 and f >= 0 */
    if(Qmax < 0) {if(Qmax_eff > 0) {Qmax_eff = Qmax * Qmax / (Qmax - (Qmax_eff - Qmax));}}
    if(Qmin > 0) {if(Qmin_eff < 0) {Qmin_eff = Qmin * Qmin / (Qmin + (Qmin - Qmin_eff));}}
    fac = fac_meddev * (Qmax - Qmin);
    double Qmed_max = DMIN(Qmed + fac, Qmax_eff), Qmed_min = DMAX(Qmed - fac, Qmin_eff);
    if(Q_i < Q_j)
    {
        if(*Q_R < Qmin_eff) {*Q_R = Qmin_eff;}
        if(*Q_R > Qmed_max) {*Q_R = Qmed_max;}
        if(*Q_L > Qmax_eff) {*Q_L = Qmax_eff;}
        if(*Q_L < Qmed_min) {*Q_L = Qmed_min;}
    } else {
        if(*Q_R > Qmax_eff) {*Q_R = Qmax_eff;}
        if(*Q_R < Qmed_min) {*Q_R = Qmed_min;}
        if(*Q_L < Qmin_eff) {*Q_L = Qmin_eff;}
        if(*Q_L > Qmed_max) {*Q_L = Qmed_max;}
    }
}


/* ------------------------------------------------------------------------------------------------------------------ */
/*  M1 closure                                                                                                        */
/* ------------------------------------------------------------------------------------------------------------------ */

/*! Eddington tensor D (P_r = D E_r) of the M1 closure (Levermore 1984) for the moments (E_r, F_r) [any consistent
    units, with E_r the c~-normalized moment so that f=|F_r|/(c~ E_r)]. Output in GIZMO's ordering
    ET[0]=xx, ET[1]=yy, ET[2]=zz, ET[3]=xy, ET[4]=yz, ET[5]=xz. With M1RT_EDDINGTON_APPROXIMATION the isotropic
    tensor D=I/3 is returned (non-equilibrium diffusion closure, e.g. for the Lowrie & Edwards 2008 shocks). */
void m1rt_eddington_tensor_from_moments(double Er, double Frx, double Fry, double Frz, double ET[6])
{
#ifdef M1RT_EDDINGTON_APPROXIMATION
    ET[0] = ET[1] = ET[2] = 1./3.; ET[3] = ET[4] = ET[5] = 0; return;
#endif
    double cr = C_LIGHT_CODE_REDUCED, fmag = sqrt(Frx*Frx + Fry*Fry + Frz*Frz), n[3] = {0,0,0}, f = 0;
    if((fmag > 0) && (Er > 0)) {f = fmag / (cr * Er); n[0] = Frx/fmag; n[1] = Fry/fmag; n[2] = Frz/fmag;}
    f = DMAX(1.e-30, DMIN(1. - 1.e-30, f)); /* physical range 0 <= f <= 1 */
    double chi = (3. + 4.*f*f) / (5. + 2.*sqrt(4. - 3.*f*f)); /* Eddington factor */
    double c_iso = 0.5 * (1. - chi), c_n = 0.5 * (3.*chi - 1.);
    ET[0] = c_iso + c_n * n[0]*n[0]; ET[1] = c_iso + c_n * n[1]*n[1]; ET[2] = c_iso + c_n * n[2]*n[2];
    ET[3] = c_n * n[0]*n[1]; ET[4] = c_n * n[1]*n[2]; ET[5] = c_n * n[0]*n[2];
}


/* ------------------------------------------------------------------------------------------------------------------ */
/*  implicit radiation-matter coupling                                                                                */
/* ------------------------------------------------------------------------------------------------------------------ */

/*! solve the 4x4 linear system A x = b by Gauss-Jordan elimination with partial pivoting (in long double).
    returns 0 if the system is (numerically) singular or the result is not finite. */
static int m1rt_solve_4x4(double A_in[4][4], double b_in[4], double x[4])
{
    int i, j, k; long double a[4][5];
    for(i=0;i<4;i++) {for(j=0;j<4;j++) {a[i][j] = A_in[i][j];} a[i][4] = b_in[i];}
    for(i=0;i<4;i++)
    {
        int piv = i; long double amax = fabsl(a[i][i]);
        for(k=i+1;k<4;k++) {if(fabsl(a[k][i]) > amax) {amax = fabsl(a[k][i]); piv = k;}}
        if(!(amax > 0)) {return 0;}
        if(piv != i) {for(j=0;j<5;j++) {long double tmp = a[i][j]; a[i][j] = a[piv][j]; a[piv][j] = tmp;}}
        long double inv = 1.0L / a[i][i];
        for(j=0;j<5;j++) {a[i][j] *= inv;}
        for(k=0;k<4;k++) {if(k == i) {continue;} long double fac = a[k][i]; if(fac != 0) {for(j=0;j<5;j++) {a[k][j] -= fac * a[i][j];}}}
    }
    for(i=0;i<4;i++) {x[i] = (double) a[i][4]; if(!isfinite(x[i])) {return 0;}}
    return 1;
}

/*! Backward-Euler update of the radiation-matter coupling in one cell (all quantities physical code units).
    Inputs : rho, dt, the opacities kP (=kappa_P) and kF (=kappa_R,abs+sigma) [length^2/mass], the state at the
             beginning of the update E0 (E_r, c~-normalized), F0, v0, u0, the Eddington tensor ET0, and the floors
             u_floor (specific internal energy) and E_floor.
    Outputs: E, F, v, u at the end of the update. Returns the number of iterations (negative if not converged). */
static int m1rt_implicit_coupling_update(double rho, double dt, double kP, double kF, double E0, double F0[3], double v0[3],
                                         double u0, double ET0[6], double u_floor, double E_floor,
                                         double *E_out, double F_out[3], double v_out[3], double *u_out)
{
    const double c = C_LIGHT_CODE, cr = C_LIGHT_CODE_REDUCED, aR = M1RT_A_RAD_CODE, Tc = M1RT_U_TO_TEMP; /* T = Tc*u */
    const double alphaR = aR * Tc*Tc*Tc*Tc; /* aR T^4 = alphaR u^4 */
    const double eps_converge = 1.e-4; int max_iterations = 300;
    int k, kk, iter, converged = 0;

    /* conserved total momentum and energy of the cell (gas + radiation) */
    double p0[3], v2_0 = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2];
    for(k=0;k<3;k++) {p0[k] = F0[k] / (c * cr) + rho * v0[k];}
    double eps0 = E0 + 0.5 * rho * v2_0 + rho * u0;

    /* current iterate (the temperature floor is the GIZMO MinGasTemp floor, and strictly positive) */
    double T_floor = DMAX(Tc * u_floor, 1.e-30), E = E0, F[3] = {F0[0],F0[1],F0[2]}, v[3] = {v0[0],v0[1],v0[2]}, ET[6], T = DMAX(Tc * u0, T_floor);
    for(k=0;k<6;k++) {ET[k] = ET0[k];}

    /* initial guess for E_r: one linearized backward-Euler step of the (velocity-free) energy exchange */
    if(kP > 0)
    {
        double denom = 1. / (kP * rho * dt) + cr + 4. * aR * c * T*T*T * Tc / rho;
        E += (c * aR * T*T*T*T - cr * E) / denom;
        if(E < E_floor) {E = E_floor;}
    }

    for(iter=1; iter<=max_iterations; iter++)
    {
        double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
        /* linearization point of the emission: rho*u implied by energy conservation (bounded below by the floor) */
        double rho_u = eps0 - E - 0.5 * rho * v2; if(rho_u < rho * u_floor) {rho_u = rho * u_floor;}
        double Eterm = -2. * rho_u, Eterm3 = Eterm*Eterm*Eterm, rho3 = rho*rho*rho, rho4 = rho3*rho;
        double IpDv[3]; /* (I+D).v */
        IpDv[0] = v[0] + ET[0]*v[0] + ET[3]*v[1] + ET[5]*v[2];
        IpDv[1] = v[1] + ET[3]*v[0] + ET[1]*v[1] + ET[4]*v[2];
        IpDv[2] = v[2] + ET[5]*v[0] + ET[4]*v[1] + ET[2]*v[2];
        double vIpDv = v[0]*IpDv[0] + v[1]*IpDv[1] + v[2]*IpDv[2];

        /* (I - dt J) X = X^n + dt L : linearized backward Euler for X=(E_r,F_r) at fixed v and D */
        double A[4][4], b[4], X[4];
        A[0][0] = 1. + cr*dt*kP*rho - (c*dt*alphaR*kP*Eterm3) / (2.*rho3) - (cr*dt*rho*vIpDv*kF) / (c*c);
        for(k=0;k<3;k++)
        {
            A[0][k+1] = -(dt/c) * v[k] * rho * (2.*kP - kF);
            A[k+1][0] = (cr*dt / (2.*c*rho3)) * (v[k]*kP*(2.*cr*rho4 - c*alphaR*Eterm3) - 2.*cr*IpDv[k]*rho4*kF);
            for(kk=0;kk<3;kk++) {A[k+1][kk+1] = ((k==kk) ? (1. + cr*dt*rho*kF) : 0.) - 2.*cr*dt*rho*kP*v[k]*v[kk] / (c*c);}
        }
        double pref = alphaR * kP * Eterm3 / (16. * rho3), Elin = Eterm - 8.*E; /* constant part of the linearized emission */
        b[0] = E0 + c*dt*pref*Elin;
        for(k=0;k<3;k++) {b[k+1] = F0[k] + cr*dt*v[k]*pref*Elin;}
        if(!m1rt_solve_4x4(A, b, X)) {break;} /* keep the last valid iterate */

        /* eliminate v and u with the conserved momentum and energy */
        double E_new = X[0], F_new[3] = {X[1],X[2],X[3]}, v_new[3];
        for(k=0;k<3;k++) {v_new[k] = (p0[k] - F_new[k] / (c * cr)) / rho;}
        double v2_new = v_new[0]*v_new[0] + v_new[1]*v_new[1] + v_new[2]*v_new[2];
        double T_new = Tc * (eps0 - E_new - 0.5 * rho * v2_new) / rho;
        /* limit the temperature change per iteration (keeps the linearization valid), and the floor;
           E_r is then re-set from energy conservation, so the iterate always conserves eps0 */
        double T_lim = T_new;
        if(T_lim > 1.5 * T) {T_lim = 1.5 * T;}
        if(T_lim < 0.3 * T) {T_lim = 0.3 * T;}
        if(T_lim < T_floor) {T_lim = T_floor;}
        if(T_lim != T_new) {T_new = T_lim; E_new = eps0 - rho * T_new / Tc - 0.5 * rho * v2_new;}

        /* convergence test: relative changes of T, E_r, F_r and of the gas momentum per unit mass */
        double dF2 = 0, F2 = 0, dv2 = 0;
        for(k=0;k<3;k++) {dF2 += (F_new[k]-F[k])*(F_new[k]-F[k]); F2 += F[k]*F[k]; dv2 += (v_new[k]-v[k])*(v_new[k]-v[k]);}
        double Fscale = sqrt(F2) + 1.e-10 * cr * fabs(E), vscale = sqrt(v2) + sqrt(F2) / (rho * c * cr) + 1.e-10 * cr;
        converged = (fabs(T_new - T) <= eps_converge * T) && (fabs(E_new - E) <= eps_converge * fabs(E))
                    && (sqrt(dF2) <= eps_converge * Fscale) && (sqrt(dv2) <= eps_converge * vscale);

        /* accept the iterate */
        E = E_new; T = T_new; for(k=0;k<3;k++) {F[k] = F_new[k]; v[k] = v_new[k];}
        m1rt_eddington_tensor_from_moments(E, F[0], F[1], F[2], ET);
        if(converged) {break;}
    }

    /* outputs: consistent with the conserved momentum and energy by construction */
    double v2_out = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    *E_out = E; for(k=0;k<3;k++) {F_out[k] = F[k]; v_out[k] = v[k];}
    *u_out = (eps0 - E - 0.5 * rho * v2_out) / rho;
    if(converged) {return iter;} else {return -iter;}
}


/*! Radiation 'drift/kick' operation of the M1RT_ORDER2 module for gas cell i:
      1. apply the explicit transport increment accumulated in Dt_Rad_E_gamma/Dt_Rad_Flux over dt_entr;
      2. implicit (backward-Euler) radiation-matter coupling over dt_entr (rt_update_driftkick above);
      3. (optional) free-surface outflow (EDGEOUTFLOW) and fixed-radiation boundary cells.
    mode=0: kick (operates on the conserved Rad_E_gamma, Rad_Flux, Vel, InternalEnergy);
    mode=1: drift (operates on the predicted Rad_E_gamma_Pred, Rad_Flux_Pred, VelPred, InternalEnergyPred). */
void rt_update_driftkick(int i, double dt_entr, int mode)
{
    if((P[i].Type != 0) || (P[i].Mass <= 0) || (SphP[i].Density <= 0)) {return;}
    int k, kf;
    double rho = SphP[i].Density * All.cf_a3inv, vol = P[i].Mass / rho, vol_inv = 1. / vol;
    double u_floor = All.MinEgySpec, E_floor = MIN_REAL_NUMBER; /* floors: only to avoid non-positive values */
    static long n_warnings = 0;

    for(kf=0; kf<N_RT_FREQ_BINS; kf++)
    {
        double E0, F0[3], v0[3], u0, ET0[6];
        /* state after the explicit transport increment (operator splitting: transport, then source) */
        if(mode == 0)
        {
            E0 = (SphP[i].Rad_E_gamma[kf] + SphP[i].Dt_Rad_E_gamma[kf] * dt_entr) * vol_inv;
            for(k=0;k<3;k++) {F0[k] = (SphP[i].Rad_Flux[kf][k] + SphP[i].Dt_Rad_Flux[kf][k] * dt_entr) * vol_inv; v0[k] = P[i].Vel[k] / All.cf_atime;}
            u0 = SphP[i].InternalEnergy;
        } else {
            E0 = (SphP[i].Rad_E_gamma_Pred[kf] + SphP[i].Dt_Rad_E_gamma[kf] * dt_entr) * vol_inv;
            for(k=0;k<3;k++) {F0[k] = (SphP[i].Rad_Flux_Pred[kf][k] + SphP[i].Dt_Rad_Flux[kf][k] * dt_entr) * vol_inv; v0[k] = SphP[i].VelPred[k] / All.cf_atime;}
            u0 = SphP[i].InternalEnergyPred;
        }
        if(E0 < E_floor) {E0 = E_floor;}
        if(u0 < u_floor) {u0 = u_floor;}
        double fmag0 = sqrt(F0[0]*F0[0] + F0[1]*F0[1] + F0[2]*F0[2]);
        if(fmag0 > C_LIGHT_CODE_REDUCED * E0) {for(k=0;k<3;k++) {F0[k] *= C_LIGHT_CODE_REDUCED * E0 / fmag0;}} /* causality: f <= 1 */
        for(k=0;k<6;k++) {ET0[k] = SphP[i].ET[kf][k];}

        double E1 = E0, F1[3] = {F0[0],F0[1],F0[2]}, v1[3] = {v0[0],v0[1],v0[2]}, u1 = u0;
        if(dt_entr > 0)
        {
            double kP = rt_kappa_P(i,kf), kF = rt_kappa_R(i,kf) + rt_kappa_scatter(i,kf);
            int n_it = m1rt_implicit_coupling_update(rho, dt_entr, kP, kF, E0, F0, v0, u0, ET0, u_floor, E_floor, &E1, F1, v1, &u1);
            if((n_it < 0) && (n_warnings < 100))
            {
                n_warnings++;
                printf("WARNING: M1RT_ORDER2 implicit coupling did not converge in %d iterations (task %d, ID %llu, rho=%g dt=%g E0=%g E1=%g u0=%g u1=%g |v0|=%g)\n",
                       -n_it, ThisTask, (unsigned long long) P[i].ID, rho, dt_entr, E0, E1, u0, u1, sqrt(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]));
                fflush(stdout);
            }
            if(!(isfinite(E1) && isfinite(u1) && isfinite(F1[0]) && isfinite(F1[1]) && isfinite(F1[2]) && isfinite(v1[0]) && isfinite(v1[1]) && isfinite(v1[2])))
            {
                /* should never happen: fall back to the state after transport, without coupling */
                E1 = E0; u1 = u0; for(k=0;k<3;k++) {F1[k] = F0[k]; v1[k] = v0[k];}
            }
        }
        if(E1 < E_floor) {E1 = E_floor;}
        if(u1 < u_floor) {u1 = u_floor;}
        double fmag1 = sqrt(F1[0]*F1[0] + F1[1]*F1[1] + F1[2]*F1[2]);
        if(fmag1 > C_LIGHT_CODE_REDUCED * E1) {for(k=0;k<3;k++) {F1[k] *= C_LIGHT_CODE_REDUCED * E1 / fmag1;} fmag1 = C_LIGHT_CODE_REDUCED * E1;}
        double fn1 = fmag1 / (C_LIGHT_CODE_REDUCED * E1);

        if(mode == 0)
        {
            SphP[i].Rad_E_gamma[kf] = E1 * vol;
            for(k=0;k<3;k++) {SphP[i].Rad_Flux[kf][k] = F1[k] * vol; P[i].Vel[k] = v1[k] * All.cf_atime;}
            SphP[i].InternalEnergy = u1;
            SphP[i].Rad_FN[kf] = fn1;
        } else {
            SphP[i].Rad_E_gamma_Pred[kf] = E1 * vol;
            for(k=0;k<3;k++) {SphP[i].Rad_Flux_Pred[kf][k] = F1[k] * vol; SphP[i].VelPred[k] = v1[k] * All.cf_atime;}
            SphP[i].InternalEnergyPred = u1;
            SphP[i].Rad_FN_Pred[kf] = fn1;
        }
    } // loop over frequencies

#ifdef EDGEOUTFLOW
    rt_apply_free_surface_outflow(i, dt_entr, mode); /* geometric outflow of radiation through the uncovered solid angle */
#endif
#ifdef M1RT_FIXED_RADIATION_BOUNDARY
    m1rt_apply_fixed_radiation_boundary(i, mode); /* boundary cells keep their initial radiation state */
#endif
    if(mode > 0) {rt_eddington_update_calculation(i);} /* update the Eddington tensor (from the conserved values, as in GIZMO) */
}


/* ------------------------------------------------------------------------------------------------------------------ */
/*  fixed-radiation boundary cells                                                                                    */
/* ------------------------------------------------------------------------------------------------------------------ */

#ifdef M1RT_FIXED_RADIATION_BOUNDARY
/*! gas cells with 0 < ID <= M1RT_BoundaryParticle_MaxID are radiation boundary cells: their radiation energy density
    and flux are held at the values they were initialized with (e.g. a collimated beam entering a box). Their gas
    evolves normally. */
int m1rt_is_fixed_radiation_boundary_cell(int i)
{
    return ((P[i].Type == 0) && (P[i].ID > 0) && (P[i].ID <= (MyIDType) All.M1RT_BoundaryParticle_MaxID));
}

void m1rt_apply_fixed_radiation_boundary(int i, int mode)
{
    if(!m1rt_is_fixed_radiation_boundary_cell(i)) {return;}
    int k, kf; double vol = P[i].Mass / (SphP[i].Density * All.cf_a3inv);
    for(kf=0; kf<N_RT_FREQ_BINS; kf++)
    {
        double E = SphP[i].Rad_E_density_BC[kf], F[3], fmag = 0;
        for(k=0;k<3;k++) {F[k] = SphP[i].Rad_Flux_density_BC[kf][k]; fmag += F[k]*F[k];}
        fmag = sqrt(fmag);
        double fn = (E > 0) ? DMIN(1., fmag / (C_LIGHT_CODE_REDUCED * E)) : 0;
        if(mode == 0)
        {
            SphP[i].Rad_E_gamma[kf] = E * vol; for(k=0;k<3;k++) {SphP[i].Rad_Flux[kf][k] = F[k] * vol;} SphP[i].Rad_FN[kf] = fn;
        } else {
            SphP[i].Rad_E_gamma_Pred[kf] = E * vol; for(k=0;k<3;k++) {SphP[i].Rad_Flux_Pred[kf][k] = F[k] * vol;} SphP[i].Rad_FN_Pred[kf] = fn;
        }
    }
}
#endif


/* ------------------------------------------------------------------------------------------------------------------ */
/*  initialization                                                                                                    */
/* ------------------------------------------------------------------------------------------------------------------ */

/*! initialize the radiation variables of all gas cells (not called for restarts from binary restart files).
    With READ_RT_FROM_IC (or when restarting from a snapshot), Rad_E_gamma and Rad_Flux_Pred contain the physical
    radiation energy density E_phys and flux F_r read from the file; they are converted here to the module's
    conserved variables E_r*V = (c/c~) E_phys V and F_r*V. Otherwise (fresh start without READ_RT_FROM_IC) the
    radiation is initialized in LTE with the gas, E_phys = aR T^4, with zero flux. */
void rt_set_simple_inits(int RestartFlag)
{
    if(RestartFlag == 1) {return;}
    int i, k, kf;
    for(i=0; i<NumPart; i++)
    {
        if(P[i].Type != 0) {continue;}
        double vol = (SphP[i].Density > 0) ? P[i].Mass / (SphP[i].Density * All.cf_a3inv) : 0;
        for(kf=0; kf<N_RT_FREQ_BINS; kf++)
        {
            double E_phys = SphP[i].Rad_E_gamma[kf], F[3]; /* densities as read from the file */
            for(k=0;k<3;k++) {F[k] = SphP[i].Rad_Flux_Pred[kf][k];}
#ifndef READ_RT_FROM_IC
            if(RestartFlag == 0)
            {
                double T = m1rt_gas_temperature(SphP[i].InternalEnergy);
                E_phys = M1RT_A_RAD_CODE * T*T*T*T; for(k=0;k<3;k++) {F[k] = 0;}
            }
#endif
            double E_r = DMAX(E_phys * M1RT_E_INFLATION, MIN_REAL_NUMBER), fmag = sqrt(F[0]*F[0] + F[1]*F[1] + F[2]*F[2]);
            if(fmag > C_LIGHT_CODE_REDUCED * E_r) {for(k=0;k<3;k++) {F[k] *= C_LIGHT_CODE_REDUCED * E_r / fmag;} fmag = C_LIGHT_CODE_REDUCED * E_r;}
            SphP[i].Rad_E_gamma[kf] = SphP[i].Rad_E_gamma_Pred[kf] = E_r * vol;
            SphP[i].Dt_Rad_E_gamma[kf] = 0;
            SphP[i].Rad_Je[kf] = 0;
            for(k=0;k<3;k++) {SphP[i].Rad_Flux[kf][k] = SphP[i].Rad_Flux_Pred[kf][k] = F[k] * vol; SphP[i].Dt_Rad_Flux[kf][k] = 0;}
            SphP[i].Rad_FN[kf] = SphP[i].Rad_FN_Pred[kf] = fmag / (C_LIGHT_CODE_REDUCED * E_r);
#ifdef M1RT_FIXED_RADIATION_BOUNDARY
            SphP[i].Rad_E_density_BC[kf] = E_r; for(k=0;k<3;k++) {SphP[i].Rad_Flux_density_BC[kf][k] = F[k];}
#endif
            SphP[i].Rad_Kappa[kf] = rt_kappa(i,kf);
        }
#ifdef RT_FLUXLIMITER
        for(kf=0; kf<N_RT_FREQ_BINS; kf++) {SphP[i].Rad_Flux_Limiter[kf] = 1;}
#endif
        rt_eddington_update_calculation(i);
    }
}


#endif /* M1RT_ORDER2 */
