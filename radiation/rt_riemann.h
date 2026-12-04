/* --------------------------------------------------------------------------------- */
/* ... explicit M1 radiation transport across one MFM face (M1RT_ORDER2 module) ...
 *
 *  This block is #included inside the pairwise neighbor loops (the hydro loop in hydro/hydro_evaluate.h, or the
 *  radiation-only loop of radiation/rt_subcycling.c). It computes the time-derivatives of the radiation energy
 *  (E_r*V) and flux (F_r*V) of particle i due to the face shared with neighbor j, and adds them to
 *  out.Dt_Rad_E_gamma / out.Dt_Rad_Flux (and, if j_is_active_for_fluxes, subtracts them from j).
 *
 *  Method (Ni, Deng & Bai 2025, ApJ 995, 96, Sec. 2.3):
 *   - piecewise-linear reconstruction of the energy density E_r and of the reduced flux f=|F_r|/(c~ E_r) to the face
 *     (slope-limited gradients from hydro/gradients.c, plus a pairwise face limiter); the flux direction is kept from
 *     the cell centre: F_face = f_face c~ E_face n_F. With M1RT_PIECEWISE_CONSTANT the cell values are used (first order).
 *   - HLL Riemann solver in the frame of the moving MFM face (M1RT_USE_HLL_RIEMANNSOLVER), with the M1 eigenvalues of
 *     Skinner & Ostriker (2013, eq. 41a); otherwise the global Lax-Friedrichs (GLF) flux with signal speeds +-c~.
 *   - the dissipative term of the energy flux is multiplied by 1/(1+1.5 tau_ap), tau_ap = (1 - f_face) x the smaller
 *     optical depth of the two cells, so that the scheme recovers the diffusion limit in optically thick, unresolved
 *     regions while free-streaming radiation keeps the upwind flux.
 *   - capacity limiters: a single face may not remove more than half of the radiation energy of a cell in one update
 *     (dt_hydrostep: the gas step, or the radiation substep with RT_SUBCYCLING). They are skipped while dt = 0 (the
 *     initial force evaluation), where the fluxes are still computed so that the first kick uses the correct rates.
 *
 *  Conventions: E_r is the c~-normalized moment (E_r = (c/c~) E_phys); F_r is the physical flux. The advective terms
 *  use the face velocity multiplied by RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS (=c~/c), as GIZMO's M1 module does.
 *
 * This file was originally written by Phil Hopkins (phopkins@caltech.edu) for GIZMO (radiation/rt_diffusion_explicit.h)
 * and substantially modified by Yang Ni (ny22@mails.tsinghua.edu.cn) and Hongping Deng for higher accuracy.
 */
/* --------------------------------------------------------------------------------- */
{
    int k_freq;
    double Fluxes_Rad_E_gamma[N_RT_FREQ_BINS], Fluxes_Rad_Flux[N_RT_FREQ_BINS][3];
    double V_i_phys = V_i / All.cf_a3inv, V_j_phys = V_j / All.cf_a3inv;
    double c_light_eff = C_LIGHT_CODE_REDUCED, rsol_corr = RSOL_CORRECTION_FACTOR_FOR_VELOCITY_TERMS;
#ifdef M1RT_PIECEWISE_CONSTANT
    int m1rt_recon_mode = 0; /* first-order (piecewise-constant) face states */
#else
    int m1rt_recon_mode = 1; /* second-order (piecewise-linear) face states */
#endif

    /* vectors from the particles to the face (at the pair mid-point), used for the reconstruction */
    double distance_from_i[3], distance_from_j[3], s_i = -0.5 * kernel.r, s_j = 0.5 * kernel.r;
    for(k = 0; k < 3; k++)
    {
        distance_from_i[k] = kernel.dp[k] * rinv * s_i;
        distance_from_j[k] = kernel.dp[k] * rinv * s_j;
    }
    /* velocity of the MFM face (mean of the two particle velocities, as in GIZMO), times the RSOL factor of the advective terms */
    double v_frame[3] = {0};
    for(k = 0; k < 3; k++) {v_frame[k] = rinv * (-s_i * VelPred_j[k] + s_j * local.Vel[k]) * rsol_corr / All.cf_atime;}

    for(k_freq = 0; k_freq < N_RT_FREQ_BINS; k_freq++)
    {
        Fluxes_Rad_E_gamma[k_freq] = 0;
        Fluxes_Rad_Flux[k_freq][0] = Fluxes_Rad_Flux[k_freq][1] = Fluxes_Rad_Flux[k_freq][2] = 0;

        /* reconstructed energy densities on the two sides of the face (both use the predicted values) */
        double scalar_i = 0, scalar_j = 0;
        double scalar_i0 = local.Rad_E_gamma[k_freq] / V_i_phys, scalar_j0 = SphP[j].Rad_E_gamma_Pred[k_freq] / V_j_phys;
        rt_reconstruct_face_states(scalar_i0, local.Gradients.Rad_E_density[k_freq], scalar_j0, SphP[j].Gradients.Rad_E_density[k_freq], distance_from_i, distance_from_j, &scalar_j, &scalar_i, m1rt_recon_mode);

        /* note: no 'dt_hydrostep > 0' requirement here (unlike GIZMO's other RT solvers): at the initial force evaluation all
           timesteps are still zero, and skipping the fluxes there would make the first kick+drift use Dt=0, i.e. lag the whole
           solution by dt/2 (a global first-order error in time). The capacity limiters below need dt and are skipped then. */
        if((scalar_i + scalar_j > 0) && (local.Mass > 0) && (P[j].Mass > 0) && (Face_Area_Norm > 0))
        {
            double cmag = 0, cmag_flux[3] = {0}, lambda_plus = 0, lambda_minus = 0, v_frame_facenorm = 0, v_frame_dot_face = 0;
            double n_faceunit[3] = {0}, flux_i[3] = {0}, flux_j[3] = {0}, ET_dot_Face_i[3] = {0}, ET_dot_Face_j[3] = {0};

            eddington_tensor_dot_vector(local.ET[k_freq], Face_Area_Vec, ET_dot_Face_i);
            eddington_tensor_dot_vector(SphP[j].ET[k_freq], Face_Area_Vec, ET_dot_Face_j);
            for(k = 0; k < 3; k++)
            {
                n_faceunit[k] = Face_Area_Vec[k] / Face_Area_Norm;
                v_frame_facenorm += v_frame[k] * n_faceunit[k];
                v_frame_dot_face += v_frame[k] * Face_Area_Vec[k];
            }

            /* reconstructed reduced flux f on the two sides; the flux direction is that of the cell centre */
            double flux_i0[3] = {0}, flux_j0[3] = {0}, fn_i = 0, fn_j = 0, fnorm_i = 0, fnorm_j = 0;
            double fn_i0 = local.Rad_FN[k_freq], fn_j0 = SphP[j].Rad_FN_Pred[k_freq];
            rt_reconstruct_face_states(fn_i0, local.Gradients.Rad_FN[k_freq], fn_j0, SphP[j].Gradients.Rad_FN[k_freq], distance_from_i, distance_from_j, &fn_j, &fn_i, m1rt_recon_mode);
            fn_i = DMIN(DMAX(fn_i, 0), 1);
            fn_j = DMIN(DMAX(fn_j, 0), 1);
            for(k = 0; k < 3; k++)
            {
                flux_i0[k] = local.Rad_Flux[k_freq][k] / V_i_phys;
                flux_j0[k] = SphP[j].Rad_Flux_Pred[k_freq][k] / V_j_phys;
                fnorm_i += flux_i0[k] * flux_i0[k];
                fnorm_j += flux_j0[k] * flux_j0[k];
            }
            if(fnorm_i > 0) {fnorm_i = sqrt(fnorm_i) / (c_light_eff * DMAX(MIN_REAL_NUMBER, scalar_i));}
            if(fnorm_j > 0) {fnorm_j = sqrt(fnorm_j) / (c_light_eff * DMAX(MIN_REAL_NUMBER, scalar_j));}
            for(k = 0; k < 3; k++)
            {
                flux_i[k] = fn_i / DMAX(MIN_REAL_NUMBER, fnorm_i) * flux_i0[k];
                flux_j[k] = fn_j / DMAX(MIN_REAL_NUMBER, fnorm_j) * flux_j0[k];
            }
            double f_mag_i = 0, f_mag_j = 0;
            for(k = 0; k < 3; k++) {f_mag_i += flux_i[k] * flux_i[k]; f_mag_j += flux_j[k] * flux_j[k];}
            f_mag_i = sqrt(f_mag_i); f_mag_j = sqrt(f_mag_j);
            if(f_mag_i > (c_light_eff * scalar_i)) {for(k = 0; k < 3; k++) {flux_i[k] *= (c_light_eff * scalar_i / f_mag_i);}}
            if(f_mag_j > (c_light_eff * scalar_j)) {for(k = 0; k < 3; k++) {flux_j[k] *= (c_light_eff * scalar_j / f_mag_j);}}

            /* face-averaged reduced flux (used for the M1 eigenvalues and the asymptotic-preserving correction) */
            double f_face = 0;
            {
                double fs[3]; for(k = 0; k < 3; k++) {fs[k] = 0.5 * (flux_i[k] + flux_j[k]);}
                f_face = DMIN(1.0, DMAX(0.0, sqrt(fs[0]*fs[0] + fs[1]*fs[1] + fs[2]*fs[2]) / (MIN_REAL_NUMBER + c_light_eff * 0.5 * (scalar_i + scalar_j))));
            }

            /* signal speeds */
#ifdef M1RT_USE_HLL_RIEMANNSOLVER
            /* M1 eigenvalues (Skinner & Ostriker 2013, eq. 41a) for the face-averaged reduced flux and its angle to the face normal */
            double grad_norm = 0., face_dot_flux = 0.;
            for(k = 0; k < 3; k++)
            {
                double grad = 0.5 * (flux_i[k] + flux_j[k]);
                grad_norm += grad * grad;
                face_dot_flux += Face_Area_Vec[k] * grad;
            }
            grad_norm = sqrt(grad_norm) + MIN_REAL_NUMBER;
            double cos_theta_face_flux = DMIN(1.0, DMAX(-1.0, face_dot_flux / (Face_Area_Norm * grad_norm)));
            double reduced_flux = f_face;
            double lambdamin = -1., lambdamax = 1.;
            double temp_var = sqrt(4. - 3. * reduced_flux * reduced_flux);
            double l11 = cos_theta_face_flux * reduced_flux;
            double l22 = 2. / 3. * (4. - 3. * reduced_flux * reduced_flux - temp_var) + 2. * cos_theta_face_flux * cos_theta_face_flux * (2. - reduced_flux * reduced_flux - temp_var);
            if(l22 <= 0.) {lambdamax = l11 / temp_var; lambdamin = l11 / temp_var;}
            else {lambdamax = (l11 + sqrt(l22)) / temp_var; lambdamin = (l11 - sqrt(l22)) / temp_var;}
            if(lambdamax > 1.) {lambdamax = c_light_eff;} else {lambdamax *= c_light_eff;}
            if(lambdamin < -1.) {lambdamin = -c_light_eff;} else {lambdamin *= c_light_eff;}
            lambda_plus = lambdamax - v_frame_facenorm;
            lambda_minus = lambdamin - v_frame_facenorm;
#else
            /* global Lax-Friedrichs */
            lambda_plus = c_light_eff - v_frame_facenorm;
            lambda_minus = -c_light_eff - v_frame_facenorm;
#endif

            /* asymptotic-preserving reduction of the numerical diffusion of the energy flux in the diffusion regime:
               without it the HLL dissipation (~c dx grad E) exceeds the physical diffusion flux c grad E/(3 kappa rho) by
               ~tau_cell in optically thick cells. The effective optical depth of the face is that of the thinner of the
               two cells, times (1 - f_face): radiation that streams freely across the face (f_face -> 1), e.g. a beam
               hitting an opaque cloud, keeps the full upwind flux (reducing only its energy flux, not its momentum
               flux, would lower f in front of the obstacle and fill the shadow behind it). */
            double tau_ap = DMIN(local.TauCell[k_freq], m1rt_cell_optical_depth(j, k_freq)) * (1.0 - f_face);
            double renormerFAC = 1.0 / (1.0 + 1.5 * tau_ap);

            if(lambda_minus >= 0) /* upwind: the whole Riemann fan moves into i -> flux from the j state */
            {
                for(k = 0; k < 3; k++)
                {
                    cmag += flux_j[k] * Face_Area_Vec[k] - scalar_j * v_frame[k] * Face_Area_Vec[k];
                    cmag_flux[k] += c_light_eff * c_light_eff * scalar_j * ET_dot_Face_j[k] - flux_j[k] * v_frame_dot_face;
                }
            }
            else if(lambda_plus <= 0) /* upwind: flux from the i state */
            {
                for(k = 0; k < 3; k++)
                {
                    cmag += flux_i[k] * Face_Area_Vec[k] - scalar_i * v_frame[k] * Face_Area_Vec[k];
                    cmag_flux[k] += c_light_eff * c_light_eff * scalar_i * ET_dot_Face_i[k] - flux_i[k] * v_frame_dot_face;
                }
            }
            else /* HLL (or GLF) star-state flux */
            {
                double w_1 = lambda_plus / (lambda_plus - lambda_minus);
                double w_2 = -lambda_minus / (lambda_plus - lambda_minus);
                double w_3 = lambda_plus * lambda_minus / (lambda_plus - lambda_minus);
                double w_3_E = w_3 * renormerFAC; /* the energy equation gets the asymptotic-preserving reduction */
                cmag += w_3_E * (scalar_i - scalar_j) * Face_Area_Norm;
                for(k = 0; k < 3; k++)
                {
                    cmag += w_1 * (flux_j[k] - scalar_j * v_frame[k]) * Face_Area_Vec[k] +
                            w_2 * (flux_i[k] - scalar_i * v_frame[k]) * Face_Area_Vec[k];
                    /* the flux equation keeps the full dissipation (stabilizes the radiation pressure gradient) */
                    cmag_flux[k] += w_1 * (c_light_eff * c_light_eff * scalar_j * ET_dot_Face_j[k] - flux_j[k] * v_frame_dot_face) +
                                    w_2 * (c_light_eff * c_light_eff * scalar_i * ET_dot_Face_i[k] - flux_i[k] * v_frame_dot_face) +
                                    w_3 * (flux_i[k] - flux_j[k]) * Face_Area_Norm;
                }
            }

            /* capacity limiters (applied to the change over the pair timestep; only once timesteps are assigned) */
            if(dt_hydrostep > 0)
            {
                double sVi = scalar_i * V_i_phys, sVj = scalar_j * V_j_phys;
                double thold_e = 0.5 * DMAX(fabs(sVi - sVj), DMAX(fabs(sVi), fabs(sVj)));
                if((thold_e > 0) && (fabs(cmag) * dt_hydrostep > thold_e)) {cmag *= thold_e / (fabs(cmag) * dt_hydrostep);}
                double thold_f_cap = 0.5 * c_light_eff * DMAX(fabs(sVi), fabs(sVj));
                for(k = 0; k < 3; k++) {if((thold_f_cap > 0) && (fabs(cmag_flux[k]) * dt_hydrostep > thold_f_cap)) {cmag_flux[k] *= thold_f_cap / (fabs(cmag_flux[k]) * dt_hydrostep);}}
            }
            Fluxes_Rad_E_gamma[k_freq] += cmag;
            for(k = 0; k < 3; k++) {Fluxes_Rad_Flux[k_freq][k] += cmag_flux[k];}
        }
    }

    /* assign the actual fluxes */
    for(k = 0; k < N_RT_FREQ_BINS; k++) {out.Dt_Rad_E_gamma[k] += Fluxes_Rad_E_gamma[k];}
    if(j_is_active_for_fluxes) {for(k = 0; k < N_RT_FREQ_BINS; k++) {SphP[j].Dt_Rad_E_gamma[k] -= Fluxes_Rad_E_gamma[k];}}
    for(k = 0; k < N_RT_FREQ_BINS; k++) {int k_dir; for(k_dir = 0; k_dir < 3; k_dir++) {out.Dt_Rad_Flux[k][k_dir] += Fluxes_Rad_Flux[k][k_dir];}}
    if(j_is_active_for_fluxes) {for(k = 0; k < N_RT_FREQ_BINS; k++) {int k_dir; for(k_dir = 0; k_dir < 3; k_dir++) {SphP[j].Dt_Rad_Flux[k][k_dir] -= Fluxes_Rad_Flux[k][k_dir];}}}
}
