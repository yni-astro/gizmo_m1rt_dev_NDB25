#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_math.h>
#include "../allvars.h"
#include "../proto.h"
#include "../kernel.h"

/*! \file rt_subcycling.c
 *  \brief radiation subcycling for the M1RT_ORDER2 module (RT_SUBCYCLING)
 *
 *  The (explicit) M1 transport is evaluated in a radiation-only neighbor loop, separate from the hydro loop, and the
 *  radiation is advanced with N_sub = N_RT_Subcycles substeps of size dt_sub = dt/N_sub per gas step dt, each made of a
 *  transport evaluation and an implicit radiation-matter coupling update ('kick') that still exchanges energy and
 *  momentum with the gas. During the substeps the hydro state that enters the transport (positions, face geometry,
 *  velocities, gradients of the radiation quantities, opacities) is frozen at its value at the beginning of the
 *  step. Inside GIZMO's kick-drift-kick (KDK) integration (cf. Pakmor et al. 2016; Kannan et al. 2019):
 *
 *      kicks.c, first half-kick K1 :  rt_update_driftkick(dt_sub/2, kick)      [rates from the last walk of the previous step]
 *      predict.c, drift            :  rt_update_driftkick(dt, drift)            [predicted values for the loops below]
 *      hydro loop (densities, gradients, hydro forces), then this routine:
 *          for s = 0..N_sub-1 :  W (transport walk -> rates) ;  if s < N_sub-1: K(dt_sub) [combined K2+K1 of substeps s,s+1]
 *      kicks.c, second half-kick K2:  rt_update_driftkick(dt_sub/2, kick)      [rates from the last walk W]
 *
 *  For N_sub = 1 this is identical to evaluating the transport in the hydro loop (the standard scheme): one walk, no
 *  intermediate kick. The radiation timestep constraint (timestep.c) is relaxed by a factor N_sub.
 *
 *  Each pair of cells is evaluated from both sides with antisymmetric face fluxes (rt_riemann.h), so the transport is
 *  conservative when the two cells share a timestep. As in GIZMO's standard M1 module, fluxes into inactive
 *  neighbors (individual timesteps) are not written back.
 *
 *  Written by Yang Ni (ny22@mails.tsinghua.edu.cn), 2026, for GIZMO's M1RT_ORDER2 module.
 */

#ifdef RT_SUBCYCLING

/* same kernel structure as in hydro/hydro_toplevel.c, so that the face construction (hydro/compute_finitevol_faces.h)
   and the face flux (radiation/rt_riemann.h) can be included verbatim */
struct kernel_hydra
{
    double dp[3];
    double r, vsig, sound_i, sound_j;
    double dv[3], vdotr2;
    double wk_i, wk_j, dwk_i, dwk_j;
    double h_i, h_j, dwk_ij, rho_ij_inv;
    double spec_egy_u_i;
};

#define CORE_FUNCTION_NAME rt_subcycle_force_evaluate
#define INPUTFUNCTION_NAME particle2in_rt_subcycle
#define OUTPUTFUNCTION_NAME out2particle_rt_subcycle
#define CONDITIONFUNCTION_FOR_EVALUATION if((P[i].Type==0)&&(P[i].Mass>0)&&(TimeBinActive[P[i].TimeBin]))
#include "../system/code_block_xchange_initialize.h"


/* ---- input structure: geometry and (predicted) radiation state needed for the face fluxes ---- */
struct INPUT_STRUCT_NAME
{
    MyDouble Pos[3];
    MyFloat Vel[3];
    MyFloat Hsml;
    MyFloat Mass;
    MyFloat Density;
    MyFloat ConditionNumber;
    integertime Timestep;
    struct
    {
        MyDouble Rad_E_density[N_RT_FREQ_BINS][3];
        MyDouble Rad_FN[N_RT_FREQ_BINS][3];
    } Gradients;
    MyLongDouble NV_T[3][3];
#if defined(KERNEL_CRK_FACES)
    MyFloat Tensor_CRK_Face_Corrections[16];
#endif
#if defined(HYDRO_TENSOR_FACE_CORRECTIONS)
    MyFloat Tensor_MFM_Face_Corrections[9];
#endif
    MyDouble Rad_E_gamma[N_RT_FREQ_BINS];
    MyDouble ET[N_RT_FREQ_BINS][6];
    MyDouble Rad_Flux[N_RT_FREQ_BINS][3];
    MyDouble Rad_FN[N_RT_FREQ_BINS];
    MyDouble TauCell[N_RT_FREQ_BINS];
#ifndef DONOTUSENODELIST
    int NodeList[NODELISTLENGTH];
#endif
}
*DATAIN_NAME, *DATAGET_NAME;

/* ---- output structure: transport rates ---- */
struct OUTPUT_STRUCT_NAME
{
    MyFloat Dt_Rad_E_gamma[N_RT_FREQ_BINS];
    MyFloat Dt_Rad_Flux[N_RT_FREQ_BINS][3];
}
*DATARESULT_NAME, *DATAOUT_NAME;


static inline void particle2in_rt_subcycle(struct INPUT_STRUCT_NAME *in, int i, int loop_iteration)
{
    int k, j;
    for(k = 0; k < 3; k++) {in->Pos[k] = P[i].Pos[k]; in->Vel[k] = SphP[i].VelPred[k];} /* velocities are frozen during the substeps */
    in->Hsml = PPP[i].Hsml;
    in->Mass = P[i].Mass;
    in->Density = SphP[i].Density;
    in->ConditionNumber = SphP[i].ConditionNumber;
    in->Timestep = GET_PARTICLE_INTEGERTIME(i);
    for(j=0;j<3;j++) {for(k=0;k<3;k++) {in->NV_T[j][k] = SphP[i].NV_T[j][k];}}
#if defined(KERNEL_CRK_FACES)
    for(k=0;k<16;k++) {in->Tensor_CRK_Face_Corrections[k] = SphP[i].Tensor_CRK_Face_Corrections[k];}
#endif
#if defined(HYDRO_TENSOR_FACE_CORRECTIONS)
    for(k=0;k<9;k++) {in->Tensor_MFM_Face_Corrections[k] = SphP[i].Tensor_MFM_Face_Corrections[k];}
#endif
    for(j=0;j<N_RT_FREQ_BINS;j++)
    {
        for(k=0;k<3;k++) {in->Gradients.Rad_E_density[j][k] = SphP[i].Gradients.Rad_E_density[j][k]; in->Gradients.Rad_FN[j][k] = SphP[i].Gradients.Rad_FN[j][k];}
        /* the predicted variables are used on both sides of every face (the neighbor values are read from SphP[j].*_Pred) */
        in->Rad_E_gamma[j] = SphP[i].Rad_E_gamma_Pred[j];
        for(k=0;k<6;k++) {in->ET[j][k] = SphP[i].ET[j][k];}
        for(k=0;k<3;k++) {in->Rad_Flux[j][k] = SphP[i].Rad_Flux_Pred[j][k];}
        in->Rad_FN[j] = SphP[i].Rad_FN_Pred[j];
        in->TauCell[j] = m1rt_cell_optical_depth(i,j);
    }
}


static inline void out2particle_rt_subcycle(struct OUTPUT_STRUCT_NAME *out, int i, int mode, int loop_iteration)
{
    int k, kf; /* the rates are zeroed before each walk (do_local_rt_subcycling), so they are always accumulated */
    for(kf = 0; kf < N_RT_FREQ_BINS; kf++)
    {
        SphP[i].Dt_Rad_E_gamma[kf] += out->Dt_Rad_E_gamma[kf];
        for(k = 0; k < 3; k++) {SphP[i].Dt_Rad_Flux[kf][k] += out->Dt_Rad_Flux[kf][k];}
    }
}


/*! radiation-only neighbor loop: for target particle i, sum the M1 face fluxes over all neighbors j (within the
    kernel of i or of j), using the same MFM faces as the hydro loop. */
int rt_subcycle_force_evaluate(int target, int mode, int *exportflag, int *exportnodecount, int *exportindex, int *ngblist, int loop_iteration)
{
    int j, k, n, startnode, numngb, listindex = 0;
    double hinv_i, hinv3_i, hinv4_i, hinv_j, hinv3_j, hinv4_j, V_i, V_j, dt_hydrostep, dt_hydrostep_i, dt_hydrostep_j, r2, rinv, u;
    double Face_Area_Norm, Face_Area_Vec[3];
    struct kernel_hydra kernel;
    struct INPUT_STRUCT_NAME local;
    struct OUTPUT_STRUCT_NAME out;
    memset(&out, 0, sizeof(struct OUTPUT_STRUCT_NAME));
    memset(&kernel, 0, sizeof(struct kernel_hydra));
    if(mode == 0) {particle2in_rt_subcycle(&local, target, loop_iteration);} else {local = DATAGET_NAME[target];}
    if(local.Mass <= 0 || local.Hsml <= 0) {if(mode==0) {out2particle_rt_subcycle(&out,target,0,loop_iteration);} else {DATARESULT_NAME[target]=out;} return 0;}

    kernel.h_i = local.Hsml;
    kernel_hinv(kernel.h_i, &hinv_i, &hinv3_i, &hinv4_i);
    V_i = local.Mass / local.Density;
    double Particle_Size_i = pow(V_i, 1.0/NUMDIMS) * All.cf_atime; /* in physical units */
    dt_hydrostep_i = local.Timestep * UNIT_INTEGERTIME_IN_PHYSICAL;
    double cnumcrit2 = ((double)CONDITION_NUMBER_DANGER)*((double)CONDITION_NUMBER_DANGER) - local.ConditionNumber*local.ConditionNumber; /* as in the hydro loop */

    if(mode == 0) {startnode = All.MaxPart;} /* root node */
    else
    {
#ifndef DONOTUSENODELIST
        startnode = DATAGET_NAME[target].NodeList[0]; startnode = Nodes[startnode].u.d.nextnode; /* open it */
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
                kernel.dp[0] = local.Pos[0] - P[j].Pos[0];
                kernel.dp[1] = local.Pos[1] - P[j].Pos[1];
                kernel.dp[2] = local.Pos[2] - P[j].Pos[2];
                NEAREST_XYZ(kernel.dp[0], kernel.dp[1], kernel.dp[2], 1); /* find the closest image in the given box size */
                r2 = kernel.dp[0]*kernel.dp[0] + kernel.dp[1]*kernel.dp[1] + kernel.dp[2]*kernel.dp[2];
                kernel.h_j = PPP[j].Hsml;
                if((r2 >= kernel.h_i*kernel.h_i) && (r2 >= kernel.h_j*kernel.h_j)) {continue;}
                if(r2 <= 0) {continue;}
                kernel.r = sqrt(r2);
                rinv = 1.0 / kernel.r;

                /* update interval for the capacity limiters of rt_riemann.h: the substep dt/N_sub. The limiters bound the
                   change of a cell in one update, and the rates are re-evaluated before every substep (with the full
                   gas step they would be N_sub times too restrictive and, for N_sub*CFL >~ 1, cut the radiation-pressure
                   flux). */
                dt_hydrostep_j = GET_PARTICLE_INTEGERTIME(j) * UNIT_INTEGERTIME_IN_PHYSICAL;
                dt_hydrostep = DMAX(dt_hydrostep_i, dt_hydrostep_j) / DMAX(1, All.N_RT_Subcycles);
                int j_is_active_for_fluxes = 0; /* every active cell evaluates all of its faces itself (fluxes are antisymmetric) */

                V_j = P[j].Mass / SphP[j].Density;
                double Particle_Size_j = Get_Particle_Size(j) * All.cf_atime; /* in physical units */
                MyDouble VelPred_j[3]; for(k=0;k<3;k++) {VelPred_j[k] = SphP[j].VelPred[k];}
                NGB_SHEARBOX_BOUNDARY_VELCORR_(local.Pos,P[j].Pos,VelPred_j,-1); /* wrap velocities for shearing boxes if needed */

                /* kernel values on both sides, as in the hydro loop */
                if(kernel.r < kernel.h_i) {u = kernel.r * hinv_i; kernel_main(u, hinv3_i, hinv4_i, &kernel.wk_i, &kernel.dwk_i, 0);} else {kernel.dwk_i = kernel.wk_i = 0;}
                if(kernel.r < kernel.h_j) {kernel_hinv(kernel.h_j, &hinv_j, &hinv3_j, &hinv4_j); u = kernel.r * hinv_j; kernel_main(u, hinv3_j, hinv4_j, &kernel.wk_j, &kernel.dwk_j, 0);} else {kernel.dwk_j = kernel.wk_j = 0;}

                /* MFM face (identical to the hydro loop) */
#include "../hydro/compute_finitevol_faces.h"
                if(Face_Area_Norm <= 0) {continue;}

                /* M1 face flux */
#include "../radiation/rt_riemann.h"
            } /* neighbor loop */
        }
#ifndef DONOTUSENODELIST
        if(mode == 1)
        {
            listindex++;
            if(listindex < NODELISTLENGTH)
            {
                startnode = DATAGET_NAME[target].NodeList[listindex];
                if(startnode >= 0) {startnode = Nodes[startnode].u.d.nextnode;} /* open it */
            }
        }
#endif
    }

    if(mode == 0) {out2particle_rt_subcycle(&out, target, 0, loop_iteration);} else {DATARESULT_NAME[target] = out;}
    return 0;
}


/*! one radiation-only walk: zero the transport rates of the active cells, then evaluate all faces */
static void rt_subcycle_transport_rates(void)
{
    int i, k, kf;
    for(i = FirstActiveParticle; i >= 0; i = NextActiveParticle[i])
    {
        if(P[i].Type != 0) {continue;}
        for(kf = 0; kf < N_RT_FREQ_BINS; kf++) {SphP[i].Dt_Rad_E_gamma[kf] = 0; for(k = 0; k < 3; k++) {SphP[i].Dt_Rad_Flux[kf][k] = 0;}}
    }
    #include "../system/code_block_xchange_perform_ops_malloc.h" /* this calls the large block of code which contains the memory allocations for the MPI/OPENMP/Pthreads parallelization block which must appear below */
    #include "../system/code_block_xchange_perform_ops.h" /* this calls the large block of code which actually contains all the loops, MPI/OPENMP/Pthreads parallelization */
    #include "../system/code_block_xchange_perform_ops_demalloc.h" /* this de-allocates the memory for the MPI/OPENMP/Pthreads parallelization block which must appear above */
}


/*! radiation subcycling, called from run.c after the hydro loop (see the description at the top of this file) */
void do_local_rt_subcycling(void)
{
    int rts, i, k, kf, N_sub = All.N_RT_Subcycles;
    if(N_sub < 1) {N_sub = 1;}
    PRINT_STATUS("Radiation transport (RT_SUBCYCLING, N_sub=%d)", N_sub);

    for(rts = 0; rts < N_sub; rts++)
    {
        rt_subcycle_transport_rates(); /* W: transport rates from the current (predicted) radiation field */
        if(rts == N_sub-1) {break;} /* the rates of the last walk are used by the second half-kick (kicks.c) */

        for(i = FirstActiveParticle; i >= 0; i = NextActiveParticle[i])
        {
            if((P[i].Type != 0) || (P[i].Mass <= 0)) {continue;}
            double dt_sub = GET_PARTICLE_TIMESTEP_IN_PHYSICAL(i) / N_sub;
            rt_update_driftkick(i, dt_sub, 0); /* K: intermediate kick (transport + implicit coupling) of the conserved variables */
            /* the next walk sees the updated radiation field (hydro quantities stay frozen) */
            for(kf = 0; kf < N_RT_FREQ_BINS; kf++)
            {
                SphP[i].Rad_E_gamma_Pred[kf] = SphP[i].Rad_E_gamma[kf];
                for(k = 0; k < 3; k++) {SphP[i].Rad_Flux_Pred[kf][k] = SphP[i].Rad_Flux[kf][k];}
                SphP[i].Rad_FN_Pred[kf] = SphP[i].Rad_FN[kf];
            }
            rt_eddington_update_calculation(i);
        }
    }
    CPU_Step[CPU_RTNONFLUXOPS] += measure_time();
}

#include "../system/code_block_xchange_finalize.h" /* de-define the relevant variables and macros to avoid compilation errors and memory leaks */

#endif /* RT_SUBCYCLING */
