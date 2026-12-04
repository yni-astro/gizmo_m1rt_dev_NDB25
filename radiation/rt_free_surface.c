#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include "../allvars.h"
#include "../proto.h"
#include "../kernel.h"

/*! \file rt_free_surface.c
 *  \brief geometric free-surface radiation outflow for the M1RT_ORDER2 module (EDGEOUTFLOW)
 *
 *  Lagrangian (MFM) simulations have no ghost cells at free surfaces (e.g. the surface of a disk), so radiation
 *  would otherwise accumulate at the edge of the gas distribution. Following Ni, Deng & Bai (2025, ApJ 995, 96,
 *  Sec. 2.5), each MFM face A_ij of cell i is treated as the base of an (oblique) cone with apex at the cell, and the
 *  solid angle Omega_ij it subtends is computed as in GIZMO's solid-angle scheme for mechanical feedback
 *  (Hopkins et al. 2018a, MNRAS 477, 1578; App. E of Hopkins et al. 2018b, MNRAS 480, 800). For interior cells the
 *  face cones close the sphere, Omega_total = sum_j Omega_ij ~ 4 pi. At a free surface a gap
 *      Delta Omega_empty = 4 pi - Omega_total
 *  opens, and radiation escapes through it in a free-streaming manner:
 *      d(E_r V)/dt = - c~ E_r exp(-tau) Delta Omega_empty L^2 ,    d(F_r V)/dt = + c~^2 E_r exp(-tau) Delta Omega_empty L^2 n_out
 *  where L is the cell size, tau = rho (kappa_abs + sigma) L / 2 the optical depth from the cell centre to its surface,
 *  and n_out the direction of the uncovered solid angle (opposite to the solid-angle-weighted mean direction of the
 *  faces). No ghost cells are needed and the free surfaces are identified automatically. The energy update is
 *  integrated exactly over the step (exponential decay), so it is unconditionally positive.
 *
 *  rt_solidangle_collection() computes Omega_total and n_out for all active cells (called after the hydro loop);
 *  rt_apply_free_surface_outflow() applies the outflow inside every radiation kick/drift (rt_update_driftkick).
 *
 *  Notes: (1) the scheme is approximate (faces are polygons, not disks) and outflow-only; it matters only where the
 *  surface cells are optically thin (rho kappa L << 1). (2) The face-cone sum is noisy at the ~0.1 pi level, so open
 *  angles below EdgeOutflow_MinOpenSolidAngle (in units of pi) are ignored. (3) Requires a 3D simulation.
 *
 *  Written by Yang Ni (ny22@mails.tsinghua.edu.cn) and Hongping Deng; reorganized for the M1RT_ORDER2 module.
 */

#ifdef EDGEOUTFLOW

#if (NUMDIMS != 3)
#error "EDGEOUTFLOW (free-surface radiation outflow) requires a 3D simulation"
#endif

/* same kernel structure as in hydro/hydro_toplevel.c, so that hydro/compute_finitevol_faces.h can be included verbatim */
struct kernel_hydra
{
    double dp[3];
    double r, vsig, sound_i, sound_j;
    double dv[3], vdotr2;
    double wk_i, wk_j, dwk_i, dwk_j;
    double h_i, h_j, dwk_ij, rho_ij_inv;
    double spec_egy_u_i;
};

#define CORE_FUNCTION_NAME rt_solidangle_evaluate
#define INPUTFUNCTION_NAME particle2in_rt_solidangle
#define OUTPUTFUNCTION_NAME out2particle_rt_solidangle
#define CONDITIONFUNCTION_FOR_EVALUATION if((P[i].Type==0)&&(P[i].Mass>0)&&(TimeBinActive[P[i].TimeBin]))
#include "../system/code_block_xchange_initialize.h"

struct INPUT_STRUCT_NAME
{
    MyDouble Pos[3];
    MyFloat Hsml;
    MyFloat Mass;
    MyFloat Density;
    MyFloat ConditionNumber;
    MyLongDouble NV_T[3][3];
#if defined(KERNEL_CRK_FACES)
    MyFloat Tensor_CRK_Face_Corrections[16];
#endif
#if defined(HYDRO_TENSOR_FACE_CORRECTIONS)
    MyFloat Tensor_MFM_Face_Corrections[9];
#endif
#ifndef DONOTUSENODELIST
    int NodeList[NODELISTLENGTH];
#endif
}
*DATAIN_NAME, *DATAGET_NAME;

struct OUTPUT_STRUCT_NAME
{
    MyDouble Omega_Sum;         /* sum of the solid angles of the face cones */
    MyDouble Omega_Vec[3];      /* solid-angle-weighted sum of the unit vectors from i towards its neighbors */
}
*DATARESULT_NAME, *DATAOUT_NAME;

static inline void particle2in_rt_solidangle(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k, j;
    for(k=0;k<3;k++) {in->Pos[k] = P[i].Pos[k];}
    in->Hsml = PPP[i].Hsml; in->Mass = P[i].Mass; in->Density = SphP[i].Density; in->ConditionNumber = SphP[i].ConditionNumber;
    for(j=0;j<3;j++) {for(k=0;k<3;k++) {in->NV_T[j][k] = SphP[i].NV_T[j][k];}}
#if defined(KERNEL_CRK_FACES)
    for(k=0;k<16;k++) {in->Tensor_CRK_Face_Corrections[k] = SphP[i].Tensor_CRK_Face_Corrections[k];}
#endif
#if defined(HYDRO_TENSOR_FACE_CORRECTIONS)
    for(k=0;k<9;k++) {in->Tensor_MFM_Face_Corrections[k] = SphP[i].Tensor_MFM_Face_Corrections[k];}
#endif
}

static inline void out2particle_rt_solidangle(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{
    int k;
    ASSIGN_ADD(SphP[i].SolidAngleSum_Around_Cell, out->Omega_Sum, mode);
    for(k=0;k<3;k++) {ASSIGN_ADD(SphP[i].SolidAngle_Normal_Out[k], out->Omega_Vec[k], mode);}
}

/*! solid angle subtended at the apex (cell i) by a disk of area A whose centre is at distance d along the axis to
    neighbor j, tilted by the angle theta between its normal and that axis (cos_t = |cos theta|). On axis (theta=0)
    this is the exact 2 pi (1 - d/sqrt(d^2+a^2)) of a disk of radius a=sqrt(A/pi); tilted disks use the interpolated
    projected-radius expression of Ni+2025 (smoothly regularized where the disk edge passes the apex). */
static double rt_face_cone_solid_angle(double A, double d, double cos_t)
{
    if((A <= 0) || (d <= 0)) {return 0;}
    double d2 = d*d, a2 = A / M_PI, sin2 = DMAX(0., 1. - cos_t*cos_t);
    double denom = (d2 - a2*sin2)*(d2 - a2*sin2) + (0.01*a2)*(0.01*a2);
    double x2 = a2 * cos_t * 0.5 * (1./d2 + (d2 + a2*sin2) / denom); /* effective (a/d)^2 */
    return 2. * M_PI * (1. - 1./sqrt(1. + x2));
}

int rt_solidangle_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int j, k, n, startnode, numngb, listindex = 0;
    double hinv_i, hinv3_i, hinv4_i, hinv_j, hinv3_j, hinv4_j, V_i, V_j, r2, rinv, u, Face_Area_Norm, Face_Area_Vec[3];
    struct kernel_hydra kernel;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    memset(&kernel, 0, sizeof(struct kernel_hydra));
    if(mode == 0) {particle2in_rt_solidangle(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    if(local.Mass <= 0 || local.Hsml <= 0 || local.Density <= 0) {if(mode==0) {out2particle_rt_solidangle(&out,target,0,loop_iteration);} else {DATARESULT_NAME[target]=out;} return 0;}

    kernel.h_i = local.Hsml;
    kernel_hinv(kernel.h_i, &hinv_i, &hinv3_i, &hinv4_i);
    V_i = local.Mass / local.Density;
    double Particle_Size_i = pow(V_i, 1.0/NUMDIMS) * All.cf_atime;
    double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER)*((double)CONDITION_NUMBER_DANGER) - local.ConditionNumber*local.ConditionNumber;

    if(mode == 0) {startnode = All.MaxPart;}
    else
    {
#ifndef DONOTUSENODELIST
        startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode;
#else
        startnode = All.MaxPart;
#endif
    }
    while(startnode >= 0)
    {
        while(startnode >= 0)
        {
            numngb = ngb_treefind_pairs_threads(local.Pos, kernel.h_i, target, &startnode, mode, exportflag, exportnodecount, exportindex, ngblist);
            if(numngb < 0) {return -2;}
            for(n = 0; n < numngb; n++)
            {
                j = ngblist[n];
                if((P[j].Type != 0) || (P[j].Mass <= 0) || (SphP[j].Density <= 0)) {continue;}
                for(k=0;k<3;k++) {kernel.dp[k] = local.Pos[k] - P[j].Pos[k];}
                NEAREST_XYZ(kernel.dp[0], kernel.dp[1], kernel.dp[2], 1);
                r2 = kernel.dp[0]*kernel.dp[0] + kernel.dp[1]*kernel.dp[1] + kernel.dp[2]*kernel.dp[2];
                kernel.h_j = PPP[j].Hsml;
                if((r2 >= kernel.h_i*kernel.h_i) && (r2 >= kernel.h_j*kernel.h_j)) {continue;}
                if(r2 <= 0) {continue;}
                kernel.r = sqrt(r2); rinv = 1. / kernel.r;
                V_j = P[j].Mass / SphP[j].Density;
                double Particle_Size_j = Get_Particle_Size(j) * All.cf_atime;
                if(kernel.r < kernel.h_i) {u = kernel.r * hinv_i; kernel_main(u, hinv3_i, hinv4_i, &kernel.wk_i, &kernel.dwk_i, 0);} else {kernel.dwk_i = kernel.wk_i = 0;}
                if(kernel.r < kernel.h_j) {kernel_hinv(kernel.h_j, &hinv_j, &hinv3_j, &hinv4_j); u = kernel.r * hinv_j; kernel_main(u, hinv3_j, hinv4_j, &kernel.wk_j, &kernel.dwk_j, 0);} else {kernel.dwk_j = kernel.wk_j = 0;}

                /* MFM face between i and j (identical to the hydro loop) */
#include "../hydro/compute_finitevol_faces.h"
                if(Face_Area_Norm <= 0) {continue;}

                /* cone with apex at i and base = the face, centred at the pair mid-point (distance r/2 along -dp) */
                double d = 0.5 * kernel.r * All.cf_atime, cos_t = fabs(Face_Area_Vec[0]*kernel.dp[0] + Face_Area_Vec[1]*kernel.dp[1] + Face_Area_Vec[2]*kernel.dp[2]) * rinv / Face_Area_Norm;
                double Omega_ij = rt_face_cone_solid_angle(Face_Area_Norm, d, DMIN(1., cos_t));
                out.Omega_Sum += Omega_ij;
                for(k=0;k<3;k++) {out.Omega_Vec[k] += -Omega_ij * kernel.dp[k] * rinv;} /* unit vector from i towards j, weighted by Omega_ij */
            }
        }
#ifndef DONOTUSENODELIST
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                startnode = DATAGET_NAME[target].NodeList[listindex];
                if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;}
            }
        }
#endif
    }
    if(mode == 0) {out2particle_rt_solidangle(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
}


/*! compute the covered solid angle and the outward normal of the uncovered solid angle for all active gas cells */
void rt_solidangle_collection(void)
{
    PRINT_STATUS(" ..computing face-cone solid angles for the free-surface radiation outflow");
    int i, k;
    for(i = FirstActiveParticle; i >= 0; i = NextActiveParticle[i])
    {
        if(P[i].Type != 0) {continue;}
        SphP[i].SolidAngleSum_Around_Cell = 0; for(k=0;k<3;k++) {SphP[i].SolidAngle_Normal_Out[k] = 0;}
    }
    #include "../system/code_block_xchange_perform_ops_malloc.h"
    #include "../system/code_block_xchange_perform_ops.h"
    #include "../system/code_block_xchange_perform_ops_demalloc.h"
    for(i = FirstActiveParticle; i >= 0; i = NextActiveParticle[i])
    {
        if(P[i].Type != 0) {continue;}
        /* the uncovered solid angle opens opposite to the solid-angle-weighted mean direction of the faces */
        double nmag = 0; for(k=0;k<3;k++) {nmag += SphP[i].SolidAngle_Normal_Out[k]*SphP[i].SolidAngle_Normal_Out[k];}
        nmag = sqrt(nmag);
        for(k=0;k<3;k++) {SphP[i].SolidAngle_Normal_Out[k] = (nmag > 0) ? -SphP[i].SolidAngle_Normal_Out[k] / nmag : 0;}
    }
    CPU_Step[CPU_RTNONFLUXOPS] += measure_time();
}

#include "../system/code_block_xchange_finalize.h"


/*! free-surface outflow of radiation from cell i over dt_entr (mode=0: conserved variables, mode=1: predicted ones) */
void rt_apply_free_surface_outflow(int i, double dt_entr, int mode)
{
    if((dt_entr <= 0) || (P[i].Type != 0) || (P[i].Mass <= 0) || (SphP[i].Density <= 0)) {return;}
    double dOmega = 4.*M_PI - SphP[i].SolidAngleSum_Around_Cell;
    if(dOmega < All.EdgeOutflow_MinOpenSolidAngle * M_PI) {return;} /* closed cell (interior): no outflow */
    dOmega = DMIN(dOmega, 4.*M_PI);
    int k, kf; double rho = SphP[i].Density * All.cf_a3inv, vol = P[i].Mass / rho, L = Get_Particle_Size(i) * All.cf_atime, *nout = SphP[i].SolidAngle_Normal_Out;
    for(kf = 0; kf < N_RT_FREQ_BINS; kf++)
    {
        double tau = 0.5 * rho * L * (DMAX(rt_kappa_R(i,kf), rt_kappa_P(i,kf)) + rt_kappa_scatter(i,kf)); /* centre-to-surface optical depth */
        if(tau > 50.) {continue;}
        double rate = C_LIGHT_CODE_REDUCED * exp(-tau) * dOmega * L * L / vol; /* escape rate [1/time] */
        MyFloat *E = (mode == 0) ? &SphP[i].Rad_E_gamma[kf] : &SphP[i].Rad_E_gamma_Pred[kf];
        MyFloat *F = (mode == 0) ? SphP[i].Rad_Flux[kf] : SphP[i].Rad_Flux_Pred[kf];
        double E_old = *E, E_new = E_old * exp(-rate * dt_entr);
        *E = E_new;
        for(k=0;k<3;k++) {F[k] += C_LIGHT_CODE_REDUCED * (E_old - E_new) * nout[k];} /* escaping radiation streams along n_out */
        double fmag = sqrt(F[0]*F[0] + F[1]*F[1] + F[2]*F[2]);
        if(fmag > C_LIGHT_CODE_REDUCED * E_new) {for(k=0;k<3;k++) {F[k] *= C_LIGHT_CODE_REDUCED * E_new / fmag;} fmag = C_LIGHT_CODE_REDUCED * E_new;}
        double fn = (E_new > 0) ? fmag / (C_LIGHT_CODE_REDUCED * E_new) : 0;
        if(mode == 0) {SphP[i].Rad_FN[kf] = fn;} else {SphP[i].Rad_FN_Pred[kf] = fn;}
    }
}

#endif /* EDGEOUTFLOW */
