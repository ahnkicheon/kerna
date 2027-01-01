/* Kerna runtime (kerna_treewy_avx.inl) - v1.25.0
 *
 * AVX-512 f32 TreeWY verify + commit kernel template, included twice by
 * runtime/kerna_treewy.h with KERNA_TWY_AVX_TAIL set:
 *
 *   KERNA_TWY_AVX_TAIL 0, KERNA_TWY_AVX_SUF = _avx512
 *       dh % 8 == 0 (8,16,...,64): plain 8-lane loads/stores, the v1.24.0
 *       verify/commit loop structure unchanged.  The per-lane f64
 *       accumulation order is unchanged.
 *   KERNA_TWY_AVX_TAIL 1, KERNA_TWY_AVX_SUF = _avx512_tail
 *       any dh 8..64: the tail chunk (dh % 8 lanes) uses AVX-512VL masked
 *       256-bit loads/stores (maskz -> 0 lanes), so every head dim runs the
 *       vector verify kernel.  A runtime mask in the full-chunk hot loops
 *       cost 13-20% on dh % 8 == 0, hence the two specializations.
 *       Verify only: the masked-AVX commit for tail dh measured 2.3-3.2x
 *       SLOWER than the scalar commit template (masked acc load/store per
 *       row-chunk), so dh % 8 != 0 keeps the scalar commit (v1.24.0 too).
 *
 * Same node math, state layout (U, khat, g), f64 accumulation and per-lane
 * summation order as the f32 scalar template in kerna_treewy.h:
 *   - normalise q,k; S0 pass computes both matvecs S0 k^_t / S0 q^_t in one
 *     sweep over the dh state rows;
 *   - fused ancestor walk: forward substitution U_t and output read O_t share
 *     one parent -> root walk (khat_i / U_i loaded once per ancestor);
 *   - ratio-1 self term added with the f32-rounded U_t / khat_t;
 *   - RMSNorm output row.
 * The per-lane order over i (state rows) and over ancestors is the scalar
 * order, so the f32 outputs are bit-identical to the scalar template on the
 * tested grid (see tests/test_v124_treewy_dispatch.c, test_v125_treewy_cutoff.c).
 */

#ifndef KERNA_TWY_AVX_TAIL
#error "kerna_treewy_avx.inl requires KERNA_TWY_AVX_TAIL and KERNA_TWY_AVX_SUF"
#endif

#define KERNA_TWY_AVX_CAT_(a, b) a##b
#define KERNA_TWY_AVX_CAT(a, b) KERNA_TWY_AVX_CAT_(a, b)

#if KERNA_TWY_AVX_TAIL
/* tail chunk lanes: (1 << rem) - 1 (rem = dh - 8*c, 1..8) */
#define KERNA_TWY_CKMASK(dh, c) \
    (((dh) - 8 * (c) >= 8) ? (__mmask8)0xFF : (__mmask8)((1u << ((dh) - 8 * (c))) - 1u))
#define KERNA_TWY_LD8(m, p)     _mm256_maskz_loadu_ps((m), (p))
#define KERNA_TWY_ST8(p, m, v)  _mm256_mask_storeu_ps((p), (m), (v))
#define KERNA_TWY_LD8D(m, p)    _mm512_maskz_loadu_pd((m), (p))
#define KERNA_TWY_ST8D(p, m, v) _mm512_mask_storeu_pd((p), (m), (v))
#else
/* full 8-lane chunks only: masks are compile-time 0xFF and vanish */
#define KERNA_TWY_CKMASK(dh, c) ((void)(dh), (void)(c), (__mmask8)0xFF)
#define KERNA_TWY_LD8(m, p)     ((void)(m), _mm256_loadu_ps(p))
#define KERNA_TWY_ST8(p, m, v)  ((void)(m), _mm256_storeu_ps((p), (v)))
#define KERNA_TWY_LD8D(m, p)    ((void)(m), _mm512_loadu_pd(p))
#define KERNA_TWY_ST8D(p, m, v) ((void)(m), _mm512_storeu_pd((p), (v)))
#endif

static void KERNA_TWY_AVX_CAT(kerna_treewy_f32_verify, KERNA_TWY_AVX_SUF)(
        float *out, float *U, float *khat, double *g,
        const KernaTensor *q, const KernaTensor *k, const KernaTensor *v,
        const KernaTensor *wb, const KernaTensor *wa, const KernaTensor *parents,
        const KernaTensor *state0) {
    kerna_treewy_f32_validate(q, k, v, wb, wa, parents, state0);
    const int N = parents->size;
    const int H = wb->cols;
    const int D = q->cols;
    const int dh = D / H;
    const int nn = dh * dh;
    const int nc = (dh + 7) / 8;                 /* 1..8 zmm chunks */
    const double inv_sqrt_dh = 1.0 / sqrt((double)dh);

    int s0_zero = 1;
    if (state0 != NULL) {
        for (int i = 0; i < H * nn; ++i)
            if (state0->d[i] != 0.0f) { s0_zero = 0; break; }
    }

    for (int t = 0; t < N; ++t) {
        const int p = (int)parents->d[t];
        for (int h = 0; h < H; ++h) {
            const float *qr = q->d + (size_t)t * D + (size_t)h * dh;
            const float *kr = k->d + (size_t)t * D + (size_t)h * dh;
            const float *vr = v->d + (size_t)t * D + (size_t)h * dh;
            const size_t hs = ((size_t)t * H + (size_t)h) * (size_t)dh;
            double qa[KERNA_TREEWY_MAX_DH], ka[KERNA_TREEWY_MAX_DH];
            double ut[KERNA_TREEWY_MAX_DH], ot[KERNA_TREEWY_MAX_DH];

            /* ---- normalise q, k (per head L2 norm, q / sqrt(dh)) ---- */
            __m512d aq = _mm512_setzero_pd(), ak = _mm512_setzero_pd();
            for (int c = 0; c < nc; ++c) {
                const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                __m512d qc = _mm512_cvtps_pd(KERNA_TWY_LD8(m, qr + 8 * c));
                __m512d kc = _mm512_cvtps_pd(KERNA_TWY_LD8(m, kr + 8 * c));
                aq = _mm512_fmadd_pd(qc, qc, aq);
                ak = _mm512_fmadd_pd(kc, kc, ak);
            }
            double nq = sqrt(_mm512_reduce_add_pd(aq));
            double nk = sqrt(_mm512_reduce_add_pd(ak));
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            const __m512d vqs = _mm512_set1_pd(inv_sqrt_dh / nq);
            const __m512d vks = _mm512_set1_pd(1.0 / nk);
            for (int c = 0; c < nc; ++c) {
                const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                __m512d qc = _mm512_mul_pd(_mm512_cvtps_pd(KERNA_TWY_LD8(m, qr + 8 * c)), vqs);
                __m512d kc = _mm512_mul_pd(_mm512_cvtps_pd(KERNA_TWY_LD8(m, kr + 8 * c)), vks);
                _mm512_storeu_pd(qa + 8 * c, qc);
                _mm512_storeu_pd(ka + 8 * c, kc);
                KERNA_TWY_ST8(khat + hs + (size_t)(8 * c), m, _mm512_cvtpd_ps(kc));
            }
            const double alpha = (double)kerna_sigmoidf(wa->d[(size_t)t * H + h]);
            const double beta = (double)kerna_sigmoidf(wb->d[(size_t)t * H + h]);
            const double gp = (p < 0) ? 1.0 : g[(size_t)p * H + h];
            const double gt = gp * alpha;
            g[(size_t)t * H + h] = gt;

            /* ---- S0 pass: R0 = S0 k^, O0 = S0 q^ (chunk outer) ---- */
            if (s0_zero) {
                const __m512d vbeta = _mm512_set1_pd(beta);
                for (int c = 0; c < nc; ++c) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                    __m512d vv = _mm512_cvtps_pd(KERNA_TWY_LD8(m, vr + 8 * c));
                    _mm512_storeu_pd(ut + 8 * c, _mm512_mul_pd(vbeta, vv));
                    _mm512_storeu_pd(ot + 8 * c, _mm512_setzero_pd());
                }
            } else {
                const float *Sh = state0->d + (size_t)h * nn;
                const __m512d vbeta = _mm512_set1_pd(beta);
                const __m512d vgt = _mm512_set1_pd(gt);
                int c = 0;
                for (; c + 1 < nc; c += 2) {      /* two chunks share ka[i]/qa[i] */
                    const __mmask8 ma = KERNA_TWY_CKMASK(dh, c + 0);
                    const __mmask8 mb = KERNA_TWY_CKMASK(dh, c + 1);
                    __m512d r0a = _mm512_setzero_pd(), o0a = _mm512_setzero_pd();
                    __m512d r0b = _mm512_setzero_pd(), o0b = _mm512_setzero_pd();
                    const float *Sc = Sh + 8 * c;
                    for (int i = 0; i < dh; ++i) {
                        const float *row = Sc + (size_t)i * dh;
                        __m512d sva = _mm512_cvtps_pd(KERNA_TWY_LD8(ma, row));
                        __m512d svb = _mm512_cvtps_pd(KERNA_TWY_LD8(mb, row + 8));
                        __m512d kvi = _mm512_set1_pd(ka[i]);
                        __m512d qvi = _mm512_set1_pd(qa[i]);
                        r0a = _mm512_fmadd_pd(sva, kvi, r0a);
                        o0a = _mm512_fmadd_pd(sva, qvi, o0a);
                        r0b = _mm512_fmadd_pd(svb, kvi, r0b);
                        o0b = _mm512_fmadd_pd(svb, qvi, o0b);
                    }
                    __m512d vva = _mm512_cvtps_pd(KERNA_TWY_LD8(ma, vr + 8 * c));
                    __m512d vvb = _mm512_cvtps_pd(KERNA_TWY_LD8(mb, vr + 8 * c + 8));
                    _mm512_storeu_pd(ut + 8 * c, _mm512_mul_pd(vbeta, _mm512_fnmadd_pd(vgt, r0a, vva)));
                    _mm512_storeu_pd(ot + 8 * c, _mm512_mul_pd(vgt, o0a));
                    _mm512_storeu_pd(ut + 8 * c + 8, _mm512_mul_pd(vbeta, _mm512_fnmadd_pd(vgt, r0b, vvb)));
                    _mm512_storeu_pd(ot + 8 * c + 8, _mm512_mul_pd(vgt, o0b));
                }
                for (; c < nc; ++c) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                    __m512d r0 = _mm512_setzero_pd(), o0 = _mm512_setzero_pd();
                    const float *Sc = Sh + 8 * c;
                    for (int i = 0; i < dh; ++i) {
                        __m512d sv = _mm512_cvtps_pd(KERNA_TWY_LD8(m, Sc + (size_t)i * dh));
                        r0 = _mm512_fmadd_pd(sv, _mm512_set1_pd(ka[i]), r0);
                        o0 = _mm512_fmadd_pd(sv, _mm512_set1_pd(qa[i]), o0);
                    }
                    __m512d vv = _mm512_cvtps_pd(KERNA_TWY_LD8(m, vr + 8 * c));
                    _mm512_storeu_pd(ut + 8 * c, _mm512_mul_pd(vbeta, _mm512_fnmadd_pd(vgt, r0, vv)));
                    _mm512_storeu_pd(ot + 8 * c, _mm512_mul_pd(vgt, o0));
                }
            }

            /* ---- fused ancestor walk: U_t (forward-sub) + O_t (readout) ---- */
            for (int i = p; i >= 0; i = (int)parents->d[i]) {
                const double gi = g[(size_t)i * H + h];
                const double ratio = (gi > 1.0e-300) ? (gt / gi) : 0.0;
                const float *ki = khat + ((size_t)i * H + (size_t)h) * (size_t)dh;
                const float *Ui = U + ((size_t)i * H + (size_t)h) * (size_t)dh;
                __m512d dkv = _mm512_setzero_pd(), dqv = _mm512_setzero_pd();
                for (int c = 0; c < nc; ++c) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                    __m512d kic = _mm512_cvtps_pd(KERNA_TWY_LD8(m, ki + 8 * c));
                    dkv = _mm512_fmadd_pd(kic, _mm512_loadu_pd(ka + 8 * c), dkv);
                    dqv = _mm512_fmadd_pd(kic, _mm512_loadu_pd(qa + 8 * c), dqv);
                }
                const __m512d ck = _mm512_set1_pd(beta * ratio * _mm512_reduce_add_pd(dkv));
                const __m512d cq = _mm512_set1_pd(ratio * _mm512_reduce_add_pd(dqv));
                for (int c = 0; c < nc; ++c) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                    __m512d ui = _mm512_cvtps_pd(KERNA_TWY_LD8(m, Ui + 8 * c));
                    _mm512_storeu_pd(ut + 8 * c, _mm512_fnmadd_pd(ck, ui, _mm512_loadu_pd(ut + 8 * c)));
                    _mm512_storeu_pd(ot + 8 * c, _mm512_fmadd_pd(cq, ui, _mm512_loadu_pd(ot + 8 * c)));
                }
            }

            /* ---- store U_t (f32) and add node t's ratio-1 self term ---- */
            for (int c = 0; c < nc; ++c) {
                const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                KERNA_TWY_ST8(U + hs + (size_t)(8 * c), m, _mm512_cvtpd_ps(_mm512_loadu_pd(ut + 8 * c)));
            }
            {
                __m512d dqt = _mm512_setzero_pd();
                for (int c = 0; c < nc; ++c) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                    __m512d ktf = _mm512_cvtps_pd(KERNA_TWY_LD8(m, khat + hs + (size_t)(8 * c)));
                    dqt = _mm512_fmadd_pd(ktf, _mm512_loadu_pd(qa + 8 * c), dqt);
                }
                const __m512d cs = _mm512_set1_pd(_mm512_reduce_add_pd(dqt));
                for (int c = 0; c < nc; ++c) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                    __m512d us = _mm512_cvtps_pd(KERNA_TWY_LD8(m, U + hs + (size_t)(8 * c)));
                    _mm512_storeu_pd(ot + 8 * c, _mm512_fmadd_pd(cs, us, _mm512_loadu_pd(ot + 8 * c)));
                }
            }

            /* ---- RMSNorm output row ---- */
            __m512d msv = _mm512_setzero_pd();
            for (int c = 0; c < nc; ++c) {
                __m512d ov = _mm512_loadu_pd(ot + 8 * c);
                msv = _mm512_fmadd_pd(ov, ov, msv);
            }
            double ms = _mm512_reduce_add_pd(msv) / (double)dh + (double)KERNA_RMS_EPS;
            const __m512d v_inv = _mm512_set1_pd(1.0 / sqrt(ms));
            float *orow = out + (size_t)t * D + (size_t)h * dh;
            for (int c = 0; c < nc; ++c) {
                const __mmask8 m = KERNA_TWY_CKMASK(dh, c);
                KERNA_TWY_ST8(orow + 8 * c, m,
                              _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_loadu_pd(ot + 8 * c), v_inv)));
            }
        }
    }
}

#if !KERNA_TWY_AVX_TAIL
/* Commit: same S_a = g_a S0 + sum (g_a/g_i) k^_i U_i^T as the scalar commit
 * template.  Row-major outer-product update (the v1.24.0 loop order) with
 * zmm double accumulators (dh % 8 == 0 only; dh % 8 != 0 keeps the scalar
 * commit template, measured 2.3-3.2x faster than a masked-AVX commit). */
static void KERNA_TWY_AVX_CAT(kerna_treewy_f32_commit, KERNA_TWY_AVX_SUF)(
        float *S_out, const float *U, const float *khat, const double *g,
        const KernaTensor *parents, const KernaTensor *state0, int accepted_node,
        int N, int H, int dh) {
    if (N < 1 || H < 1 || dh < 1 || dh > KERNA_TREEWY_MAX_DH)
        kerna_fatal("treewy_commit: bad shape");
    if (accepted_node < 0 || accepted_node >= N)
        kerna_fatal("treewy_commit: accepted node out of range");
    const int nn = dh * dh;
    const int nc = (dh + 7) / 8;
    int s0_zero = 1;
    if (state0 != NULL) {
        if (state0->rows != H || state0->cols != nn)
            kerna_fatal("treewy_commit: state0 must be [H, dh*dh]");
        for (int i = 0; i < H * nn; ++i)
            if (state0->d[i] != 0.0f) { s0_zero = 0; break; }
    }
    for (int h = 0; h < H; ++h) {
        float *Sh_out = S_out + (size_t)h * nn;
        const double ga = g[(size_t)accepted_node * H + h];
        const float *Sh0 = s0_zero ? NULL : state0->d + (size_t)h * nn;
        double acc[KERNA_TREEWY_MAX_DH * KERNA_TREEWY_MAX_DH];
        for (int i = 0; i < nn; ++i)
            acc[i] = s0_zero ? 0.0 : (ga * (double)Sh0[i]);
        for (int i = accepted_node; i >= 0; i = (int)parents->d[i]) {
            const double gi = g[(size_t)i * H + h];
            const double ratio = (i == accepted_node) ? 1.0 : ((gi > 1.0e-300) ? (ga / gi) : 0.0);
            if (ratio == 0.0) continue;
            const float *ki = khat + ((size_t)i * H + (size_t)h) * (size_t)dh;
            const float *Ui = U + ((size_t)i * H + (size_t)h) * (size_t)dh;
            for (int r = 0; r < dh; ++r) {
                const double c = ratio * (double)ki[r];
                if (c == 0.0) continue;
                const __m512d vc = _mm512_set1_pd(c);
                double *Srow = acc + (size_t)r * dh;
                for (int j = 0; j < nc; ++j) {
                    const __mmask8 m = KERNA_TWY_CKMASK(dh, j);
                    __m512d uv = _mm512_cvtps_pd(KERNA_TWY_LD8(m, Ui + 8 * j));
                    KERNA_TWY_ST8D(Srow + 8 * j, m,
                                   _mm512_fmadd_pd(vc, uv, KERNA_TWY_LD8D(m, Srow + 8 * j)));
                }
            }
        }
        for (int r = 0; r < dh; ++r) {
            const double *src = acc + (size_t)r * dh;
            float *dst = Sh_out + (size_t)r * dh;
            for (int j = 0; j < nc; ++j) {
                const __mmask8 m = KERNA_TWY_CKMASK(dh, j);
                KERNA_TWY_ST8(dst + 8 * j, m,
                              _mm512_cvtpd_ps(KERNA_TWY_LD8D(m, src + 8 * j)));
            }
        }
    }
}
#endif /* !KERNA_TWY_AVX_TAIL */

#undef KERNA_TWY_CKMASK
#undef KERNA_TWY_LD8
#undef KERNA_TWY_ST8
#undef KERNA_TWY_LD8D
#undef KERNA_TWY_ST8D
#undef KERNA_TWY_AVX_CAT
#undef KERNA_TWY_AVX_CAT_
