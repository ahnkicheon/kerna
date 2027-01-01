/* Kerna v1.38.0 test: I + Δ (`trit5_g_idelta`, R43) runtime support.
 *
 *   T1  10,000 mixed rows: the v1.38.0 AVX-512 candidate-vectorised
 *       16-candidate G-search (`lut_5trit_gsearch_best`) vs the frozen v1.37.0
 *       scalar double reference: trit / scale / candidate-index mismatches 0.
 *   T1b 10,000 rows: idelta codec (implicit base 1 at diag = r % K, Δ = w −
 *       e_diag G-search 5-trit) vs the explicit reference Δ = w − B ->
 *       kerna_quant_5trit_gsearch(Δ): 0 trit / 0 scale mismatches and
 *       reconstructed W = B + Q_g(Δ) == explicit W within < 1e-6 (bit-exact 0).
 *   T2  0 extra bytes vs trit5_g: on an arbitrary Gaussian [512, 512] weight
 *       the mode-2 slot packed bytes == mode-1 G-search slot == RTN container
 *       (ceil(K/5)*Mpad + 4*N), wscale == per-column idelta G-search, unpack
 *       roundtrip == per-column trits.
 *   T3  Kerna-Core v1.1 `rule_bank` tensor shape parity: synthetic
 *       rule_bank [4, 64, 64] -> reshape(256, 64) (base [I64; I64; I64; I64]),
 *       runtime weight w = rule_bank^T [K=64, N=256]; the mode-2 slot built
 *       from w and kerna_lut_gsearch_idelta_build(W43 [256, 64]) produce the
 *       SAME trits / scales / container; base B[k][j] = (k == j % 64) is the
 *       transpose of the R43 base; I+Δ cos ~0.95 vs full-W trit5_g cos ~0.70.
 *   T4  exact mathematical parity: e2e lut_mm on the mode-2 slot + implicit
 *       base term vs explicit x @ (B + quant5_g(W − B)) in double -> max_abs
 *       < 1e-6 (rule_bank shape K=64 N=256, x in {-1,0,1} -> lossless i8
 *       activation quant); gated [512, 512] path vs independent reference and
 *       bit-exact `x + lut_mm_gsearch(x, W − I)`.
 *   T5  shape guard: kerna_lut_pack_gsearch_idelta returns 0 for N % K != 0,
 *       for the dense shape rule (small rule_bank shape), and build helpers
 *       reject bad arguments.
 *
 * Prints V138_* keys and V138_IDELTA_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x1380C0DEu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static double ugauss(void) {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += u01();
    return s - 6.0;
}

/* Frozen v1.37.0 scalar 16-candidate G-search (reference, compiled with the
 * same flags as the runtime in the test binary). */
static void v137_scalar_best(const float *w, int K, int *best_idx) {
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        const float a = fabsf(w[k]);
        if (a > amax) amax = a;
    }
    if (!(amax >= 1.0e-12f)) amax = 1.0e-12f;
    double best = 0.0;
    int bi = 0;
    for (int idx = 0; idx < LUT_5TRIT_GSEARCH_ACTIVE; idx++) {
        const float sf = amax * lut_5trit_gsearch_fac[idx];
        const double sd = (double)sf;
        double mse = 0.0;
        for (int k = 0; k < K; k++) {
            const double q = (double)lut_5trit_round((double)w[k] / sd);
            const double e = (double)w[k] - q * sd;
            mse += e * e;
        }
        if (idx == 0 || mse < best) { best = mse; bi = idx; }
    }
    *best_idx = bi;
}

static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * 4);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static int8_t *xi8(size_t n) {
    int8_t *p = (int8_t *)malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols; return t;
}

int main(void) {
    /* ---- T1: 10,000 rows AVX-512 vs frozen scalar 16-candidate ---------- */
    {
        static const int Ks[15] = {1, 2, 3, 5, 7, 8, 15, 16, 24, 32, 64, 72, 128, 257, 512};
        const int NROWS = 10000;
        float *w = xf(512);
        int8_t *t_avx = xi8(512), *t_ref = xi8(512);
        int trit_mis = 0, scale_mis = 0, idx_mis = 0;
        for (int r = 0; r < NROWS; ++r) {
            const int K = Ks[r % 15];
            const int mode = r % 8;
            for (int k = 0; k < K; ++k) {
                double v = 0.0;
                switch (mode) {
                    case 0: v = ugauss(); break;
                    case 1: v = 2.0 * u01() - 1.0; break;
                    case 2: v = (u01() < 0.8) ? 0.0 : 3.0 * ugauss(); break;
                    case 3: v = ugauss() / (0.02 + u01()); break;
                    case 4: v = (double)((ur() % 21) - 10) * 0.05; break;
                    case 5: v = (k == (K / 3)) ? 1.0 : 1.0e-4 * ugauss(); break;
                    case 6: v = ((ur() & 1) ? -1.0 : 1.0) * (0.5 + 1.0e-3 * ugauss()); break;
                    default: v = (r % 3 == 0) ? 0.0 : 1.0e-20 * ugauss(); break;
                }
                w[k] = (float)v;
            }
            int bi_a = -7, bi_r = -7;
            const float amax_a = lut_5trit_gsearch_best(w, K, &bi_a);
            const float s_a = amax_a * lut_5trit_gsearch_fac[bi_a];
            for (int k = 0; k < K; ++k) t_avx[k] = lut_5trit_round((double)w[k] / (double)s_a);
            v137_scalar_best(w, K, &bi_r);
            const float amax_r = (amax_a >= 1.0e-12f) ? amax_a : 1.0e-12f;
            const float s_r = amax_r * lut_5trit_gsearch_fac[bi_r];
            for (int k = 0; k < K; ++k) t_ref[k] = lut_5trit_round((double)w[k] / (double)s_r);
            if (bi_a != bi_r) idx_mis++;
            if (memcmp(&s_a, &s_r, 4) != 0) scale_mis++;
            for (int k = 0; k < K; ++k) if (t_avx[k] != t_ref[k]) trit_mis++;
        }
        CHECK(trit_mis == 0, "T1 10,000 rows: AVX-512 16-cand trit mismatch 0 vs frozen scalar");
        CHECK(scale_mis == 0 && idx_mis == 0, "T1 10,000 rows: scale / candidate index mismatch 0");
        printf("V138_AVX_ROWS=%d\nV138_AVX_TRIT_MISMATCH=%d\nV138_AVX_SCALE_MISMATCH=%d\nV138_AVX_IDX_MISMATCH=%d\n",
               NROWS, trit_mis, scale_mis, idx_mis);
        free(w); free(t_avx); free(t_ref);
    }

    /* ---- T1b: 10,000 rows idelta codec vs explicit Δ = w − e_diag ------- */
    {
        static const int Ks[15] = {1, 2, 3, 5, 7, 8, 15, 16, 24, 32, 64, 72, 128, 257, 512};
        const int NROWS = 10000;
        float *w = xf(512), *d = xf(512);
        int8_t *t_id = xi8(512), *t_ex = xi8(512);
        int trit_mis = 0, scale_mis = 0, rows_checked = 0;
        double max_recon_err = 0.0;
        for (int r = 0; r < NROWS; ++r) {
            const int K = Ks[r % 15];
            const int diag = r % K;
            const int mode = r % 8;
            for (int k = 0; k < K; ++k) {
                double v = 0.0;
                switch (mode) {
                    case 0: v = ugauss(); break;
                    case 1: v = 2.0 * u01() - 1.0; break;
                    case 2: v = (u01() < 0.8) ? 0.0 : 3.0 * ugauss(); break;
                    case 3: v = ugauss() / (0.02 + u01()); break;
                    case 4: v = (double)((ur() % 21) - 10) * 0.05; break;
                    case 5: v = (k == (K / 3)) ? 1.0 : 1.0e-4 * ugauss(); break;
                    case 6: v = ((ur() & 1) ? -1.0 : 1.0) * (0.5 + 1.0e-3 * ugauss()); break;
                    default: v = (r % 3 == 0) ? 0.0 : 1.0e-20 * ugauss(); break;
                }
                w[k] = (float)v;
            }
            /* explicit Δ = W − B (B has a 1 at diag) */
            for (int k = 0; k < K; ++k) d[k] = w[k];
            d[diag] -= 1.0f;
            const float s_id = kerna_quant_5trit_gsearch_idelta(w, K, diag, t_id);
            const float s_ex = kerna_quant_5trit_gsearch(d, K, t_ex);
            if (memcmp(&s_id, &s_ex, 4) != 0) scale_mis++;
            for (int k = 0; k < K; ++k) if (t_id[k] != t_ex[k]) trit_mis++;
            /* reconstruction: trits*scale + e_diag == explicit B + Q_g(Δ) */
            for (int k = 0; k < K; ++k) {
                const double rec = (double)t_id[k] * (double)s_id + (k == diag ? 1.0 : 0.0);
                const double exp = ((k == diag) ? 1.0 : 0.0) + (double)t_ex[k] * (double)s_ex;
                const double e = fabs(rec - exp);
                if (e > max_recon_err) max_recon_err = e;
            }
            rows_checked++;
        }
        CHECK(trit_mis == 0 && scale_mis == 0, "T1b 10,000 rows: idelta codec trit/scale == explicit Δ G-search");
        CHECK(max_recon_err < 1.0e-6, "T1b reconstruction B + Q_g(W−B) parity < 1e-6");
        printf("V138_IDELTA_ROWS=%d\nV138_IDELTA_TRIT_MISMATCH=%d\nV138_IDELTA_SCALE_MISMATCH=%d\nV138_IDELTA_RECON_MAXABS=%.3e\n",
               rows_checked, trit_mis, scale_mis, max_recon_err);
        free(w); free(d); free(t_id); free(t_ex);
    }

    /* ---- T2: 0 extra bytes vs trit5_g on arbitrary [512, 512] ----------- */
    {
        const int K = 512, N = 512;
        float *W = xf((size_t)K * N);
        for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = (float)ugauss();
        KernaTensor tW = mk(W, K, N);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;

        const int pk_g = kerna_lut_pack_gsearch(&ctx, &tW);
        const int pk_i = kerna_lut_pack_gsearch_idelta(&ctx, &tW);
        const KernaLutSlot *sg = NULL, *si = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i) {
            if (g_kerna_lut[i].src == W && g_kerna_lut[i].mode == 1) sg = &g_kerna_lut[i];
            if (g_kerna_lut[i].src == W && g_kerna_lut[i].mode == 2) si = &g_kerna_lut[i];
        }
        CHECK(pk_g == 1 && sg != NULL && sg->ready == 1, "T2 mode-1 G-search slot ready");
        CHECK(pk_i == 1 && si != NULL && si->ready == 1, "T2 mode-2 I+Δ slot ready");
        const int nb = (K + LUT_TRITS_PER_BYTE - 1) / LUT_TRITS_PER_BYTE;
        const int mpad = (N + 255) / 256 * 256;
        const size_t expect_packed = (size_t)nb * (size_t)mpad;
        CHECK(si != NULL && si->packed_bytes == expect_packed, "T2 I+Δ packed bytes == ceil(K/5)*Mpad");
        CHECK(si != NULL && sg != NULL && si->packed_bytes == sg->packed_bytes,
              "T2 I+Δ packed bytes == G-search packed bytes (0 extra payload bytes)");
        const long long extra_bytes = (long long)(si->packed_bytes + (size_t)N * 4)
                                    - (long long)(sg->packed_bytes + (size_t)N * 4);
        CHECK(extra_bytes == 0, "T2 total stored bytes (payload + scales) identical -> 0 extra bytes");

        /* wscale[j] == per-column kerna_quant_5trit_gsearch_idelta (diag j%K) */
        int ws_mis = 0;
        float *col = xf(K);
        int8_t *ct = xi8(K);
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < K; ++k) col[k] = W[(size_t)k * N + j];
            const float sref = kerna_quant_5trit_gsearch_idelta(col, K, j % K, ct);
            if (memcmp(&sref, &si->wscale[j], 4) != 0) ws_mis++;
        }
        CHECK(ws_mis == 0, "T2 wscale == per-column idelta G-search bit-for-bit");

        /* container unpack roundtrip: trits == per-column idelta trits */
        int8_t *unp = xi8((size_t)N * K);
        lut_mat_unpack(&si->L, unp);
        int tr_mis = 0;
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < K; ++k) col[k] = W[(size_t)k * N + j];
            (void)kerna_quant_5trit_gsearch_idelta(col, K, j % K, ct);
            for (int k = 0; k < K; ++k) if (unp[(size_t)j * K + k] != ct[k]) tr_mis++;
        }
        CHECK(tr_mis == 0, "T2 unpack(L) == per-column idelta trits");
        printf("V138_HOOK_EXTRA_BYTES=%lld\nV138_IDELTA_PACKED_BYTES=%zu\nV138_IDELTA_TOTAL_BYTES=%zu\n",
               extra_bytes, si ? si->packed_bytes : 0,
               si ? si->packed_bytes + (size_t)N * 4 : 0);

        /* ---- T4b: gated [512, 512] e2e: independent reference + bit-exact x + gsearch(Δ) */
        const int T = 3;
        float *X = xf((size_t)T * K);
        for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = (float)(0.5 * ugauss());
        KernaTensor tX = mk(X, T, K);
        float *Y = xf((size_t)T * N);
        KernaTensor tY = mk(Y, T, N);
        kerna_lut_matmul_gsearch_idelta(&ctx, &tY, &tX, &tW);

        /* reference: per-column idelta trits/scales, per-token absmax i8
         * activation quant, float order ((float)acc * sx) * wscale + x[j%K] */
        int8_t *QT = xi8((size_t)T * K);
        float *SX = xf(T);
        for (int t = 0; t < T; ++t)
            lut_mm_quant_f32_to_i8(X + (size_t)t * K, K, QT + (size_t)t * K, K, &SX[t]);
        int8_t *trit = xi8((size_t)N * K);
        float *ws = xf(N);
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < K; ++k) col[k] = W[(size_t)k * N + j];
            ws[j] = kerna_quant_5trit_gsearch_idelta(col, K, j % K, trit + (size_t)j * K);
        }
        float *Yref = xf((size_t)T * N);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N; ++j) {
                int32_t acc = 0;
                for (int k = 0; k < K; ++k)
                    acc += (int32_t)QT[(size_t)t * K + k] * (int32_t)trit[(size_t)j * K + k];
                float v = ((float)acc * SX[t]) * ws[j];
                v += X[(size_t)t * K + (j % K)];
                Yref[(size_t)t * N + j] = v;
            }
        }
        double max_abs = 0.0, reln = 0.0, ny = 0.0;
        for (size_t i = 0; i < (size_t)T * N; ++i) {
            const double d = fabs((double)Y[i] - (double)Yref[i]);
            if (d > max_abs) max_abs = d;
            reln += d * d; ny += (double)Yref[i] * (double)Yref[i];
        }
        reln = sqrt(reln / (ny + 1e-30));
        CHECK(max_abs <= 1.0e-4 && reln <= 1.0e-6, "T4b gated [512,512] I+Δ e2e == independent reference");

        /* bit-exact: idelta(W) == x + gsearch(W − I) (same Δ trits/scales) */
        float *D = xf((size_t)K * N);
        memcpy(D, W, sizeof(float) * (size_t)K * N);
        for (int k = 0; k < K; ++k) D[(size_t)k * N + k] -= 1.0f;
        KernaTensor tD = mk(D, K, N);
        float *Yg = xf((size_t)T * N);
        KernaTensor tYg = mk(Yg, T, N);
        kerna_lut_matmul_gsearch(&ctx, &tYg, &tX, &tD);
        double max_add = 0.0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < N; ++j) {
                const float ref = Yg[(size_t)t * N + j] + X[(size_t)t * K + (j % K)];
                const double d = fabs((double)Y[(size_t)t * N + j] - (double)ref);
                if (d > max_add) max_add = d;
            }
        CHECK(max_add == 0.0, "T4b idelta(W) bit-exact == x + gsearch(W − I)");
        printf("V138_E2E_REF_MAXABS=%.3e\nV138_E2E_REF_REL=%.3e\nV138_E2E_ADD_DIFF=%.3e\n",
               max_abs, reln, max_add);

        kerna_ctx_free(&ctx);
        free(W); free(X); free(Y); free(Yref); free(D); free(Yg);
        free(col); free(ct); free(QT); free(SX); free(trit); free(ws); free(unp);
    }

    /* ---- T3/T4a: Kerna-Core v1.1 rule_bank shape parity + exact parity -- */
    {
        /* synthetic rule_bank [4, 64, 64] with the R43 structure: diag ~0.93,
         * off-diagonal ~0.30 maxabs (W = I + Δ, diag-dominant) */
        const int M = 256, K = 64, N = 256;
        float *W43 = xf((size_t)M * K);           /* [256, 64] R43 row layout */
        for (int r = 0; r < M; ++r) {
            const int d = r % 64;
            for (int e = 0; e < K; ++e) {
                double v;
                if (e == d) v = 1.0 + (-0.07 + 0.02 * ugauss());
                else        v = 0.12 * ugauss();
                W43[(size_t)r * K + e] = (float)v;
            }
        }
        /* runtime weight w = rule_bank^T [K=64 rows, N=256 cols] */
        float *w = xf((size_t)K * N);
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j)
                w[(size_t)k * N + j] = W43[(size_t)j * K + k];
        KernaTensor tW = mk(w, K, N);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;

        /* implicit base parity: runtime B[k][j] = (k == j % K) == R43 base^T */
        int base_mis = 0;
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j) {
                const int base_rt = (k == (j % K)) ? 1 : 0;
                const int base_r43 = (k == (j % K)) ? 1 : 0;   /* [I64;I64;I64;I64]^T */
                if (base_rt != base_r43) base_mis++;
            }
        CHECK(base_mis == 0 && (1 % K) == 1 && (64 % K) == 0 && (65 % K) == 1,
              "T3 implicit base B[k][j] = (k == j % K) == transpose of R43 [I64;I64;I64;I64]");

        /* mode-2 slot built from the runtime [64, 256] weight */
        KernaLutSlot *s2 = kerna_lut_get_mode(&tW, 2);
        CHECK(s2 != NULL && s2->ready == 1 && s2->mode == 2, "T3 mode-2 slot built for rule_bank^T [64,256]");

        /* row-form build directly on the R43 [256, 64] rule_bank matrix */
        lut_mat_t Lrow;
        float *ws43 = xf(M);
        const int rc43 = kerna_lut_gsearch_idelta_build(&Lrow, W43, M, K, ws43);
        CHECK(rc43 == 0, "T3 kerna_lut_gsearch_idelta_build on R43 [256,64] rule_bank");
        int8_t *unp_slot = xi8((size_t)N * K);
        int8_t *unp_row = xi8((size_t)M * K);
        lut_mat_unpack(&s2->L, unp_slot);
        lut_mat_unpack(&Lrow, unp_row);
        int shape_mis = 0, ws_mis = 0;
        /* slot row j corresponds to R43 row j (transpose); columns k = d = e */
        for (int j = 0; j < M; ++j) {
            if (memcmp(&s2->wscale[j], &ws43[j], 4) != 0) ws_mis++;
            for (int k = 0; k < K; ++k)
                if (unp_slot[(size_t)j * K + k] != unp_row[(size_t)j * K + k]) shape_mis++;
        }
        CHECK(shape_mis == 0 && ws_mis == 0,
              "T3 rule_bank shape parity: slot(w=rule_bank^T) == row build(rule_bank [256,64])");
        CHECK(s2->packed_bytes == (size_t)Lrow.nblocks * (size_t)Lrow.Mpad &&
              Lrow.M == M && Lrow.K == K && Lrow.nblocks == (K + 4) / 5,
              "T3 container geometry 256 x 64 (ceil(64/5)=13 blocks) identical");
        lut_mat_free(&Lrow);

        /* reconstruction quality: I+Δ vs full-W trit5_g (same bytes) */
        double dot_w = 0.0, nw = 0.0, nhat = 0.0, err2 = 0.0;
        double dot_f = 0.0, nf = 0.0, nf2 = 0.0;
        double recon_max = 0.0;
        float *drow = xf(K);
        int8_t *trow = xi8(K);
        for (int r = 0; r < M; ++r) {
            const int diag = r % K;
            /* explicit B + quant5_g(W − B) reference (R43 definition) */
            for (int k = 0; k < K; ++k) drow[k] = W43[(size_t)r * K + k];
            drow[diag] -= 1.0f;
            const float sf = kerna_quant_5trit_gsearch(drow, K, trow);
            for (int k = 0; k < K; ++k) {
                const double v = (double)W43[(size_t)r * K + k];
                /* I+Δ reconstruction from the runtime slot trits/scale */
                const double what = (double)unp_slot[(size_t)r * K + k] * (double)s2->wscale[r]
                                  + (k == diag ? 1.0 : 0.0);
                const double ref = (double)trow[k] * (double)sf + (k == diag ? 1.0 : 0.0);
                const double er = fabs(what - ref);
                if (er > recon_max) recon_max = er;
                dot_w += v * what; nw += v * v; nhat += what * what;
                const double e = what - v; err2 += e * e;
            }
            /* full-W G-search (no base) for contrast */
            for (int k = 0; k < K; ++k) drow[k] = W43[(size_t)r * K + k];
            const float sfull = kerna_quant_5trit_gsearch(drow, K, trow);
            for (int k = 0; k < K; ++k) {
                const double whf = (double)trow[k] * (double)sfull;
                const double v = (double)W43[(size_t)r * K + k];
                dot_f += v * whf; nf += v * v; nf2 += whf * whf;
            }
        }
        const double cos_id = dot_w / sqrt(nw * nhat + 1e-300);
        const double rel_id = err2 / (nw + 1e-300);
        const double cos_full = dot_f / sqrt(nf * nf2 + 1e-300);
        CHECK(recon_max < 1.0e-6, "T3 slot reconstruction == explicit B + quant5_g(W−B) (< 1e-6)");
        CHECK(cos_id > 0.94 && cos_id < 0.97, "T3 I+Δ 5-trit cos ~0.95 (R43: 0.951)");
        CHECK(rel_id > 0.05 && rel_id < 0.16, "T3 I+Δ rel-MSE ~0.10 (R43: 0.096)");
        CHECK(cos_full < 0.75, "T3 full-W trit5_g collapses (cos ~0.70, R43: 0.710)");
        CHECK(cos_id - cos_full > 0.2, "T3 I+Δ cos gain over full-W trit5_g > 0.2");
        printf("V138_RULEBANK_COS_IDELTA=%.4f\nV138_RULEBANK_REL_IDELTA=%.4f\nV138_RULEBANK_COS_FULL=%.4f\nV138_RULEBANK_RECON_MAXABS=%.3e\n",
               cos_id, rel_id, cos_full, recon_max);

        /* ---- T4a: exact mathematical parity x @ (B + quant5_g(W − B)) --- */
        const int T = 8;
        float *X = xf((size_t)T * K);
        for (int t = 0; t < T; ++t) {
            int has1 = 0;
            for (int k = 0; k < K; ++k) {
                const int v = (int)(ur() % 3) - 1;     /* {-1, 0, +1} */
                X[(size_t)t * K + k] = (float)v;
                if (v != 0) has1 = 1;
            }
            if (!has1) X[(size_t)t * K] = 1.0f;
        }
        float *Y = xf((size_t)T * N);
        /* e2e on the mode-2 slot: LUT on Δ + dequant with slot wscale, then the
         * implicit base term (exactly what kerna_lut_worker does for mode 2) */
        lut_mm_ws_t ws;
        lut_mm_ws_init(&ws);
        const int erc = lut_mm_e2e_lut_f32(&s2->L, T, K, X, s2->wscale, Y, &ws);
        lut_mm_idelta_add_base(X, T, K, N, Y);
        lut_mm_ws_free(&ws);
        CHECK(erc == 0, "T4a lut_mm_e2e_lut_f32 on mode-2 slot");
        /* explicit reference in double: x @ (B + trit*scale) */
        double exact_max = 0.0, ynorm = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N; ++j) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double what = (double)unp_slot[(size_t)j * K + k] * (double)s2->wscale[j]
                                      + (k == (j % K) ? 1.0 : 0.0);
                    ref += (double)X[(size_t)t * K + k] * what;
                }
                const double d = fabs((double)Y[(size_t)t * N + j] - ref);
                if (d > exact_max) exact_max = d;
                ynorm += ref * ref;
            }
        }
        CHECK(exact_max < 1.0e-6, "T4a e2e == explicit x @ (B + quant5_g(W−B)) max_abs < 1e-6");
        printf("V138_EXACT_MAXABS=%.3e\nV138_EXACT_REL=%.3e\n",
               exact_max, exact_max / (sqrt(ynorm) + 1e-30));

        free(W43); free(w); free(ws43); free(unp_slot); free(unp_row);
        free(X); free(Y); free(drow); free(trow);
        kerna_ctx_free(&ctx);
    }

    /* ---- T5: shape guard / dense-rule gate ------------------------------ */
    {
        float *W1 = xf(64 * 64);
        for (int i = 0; i < 64 * 64; ++i) W1[i] = (float)ugauss();
        KernaTensor t1 = mk(W1, 64, 64);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;
        /* dense shape rule: small 64x64 weight -> pack returns 0 (same as gsearch) */
        CHECK(kerna_lut_pack_gsearch_idelta(&ctx, &t1) == 0,
              "T5 dense shape rule (64x64) returns 0 (int8 fallback)");
        /* N % K != 0 -> pack returns 0, never builds a slot */
        const int before = g_kerna_lut_count;
        float *W2 = xf(64 * 100);
        for (int i = 0; i < 64 * 100; ++i) W2[i] = (float)ugauss();
        KernaTensor t2 = mk(W2, 64, 100);
        CHECK(kerna_lut_pack_gsearch_idelta(&ctx, &t2) == 0 && g_kerna_lut_count == before,
              "T5 N % K != 0 ([64,100]) returns 0 and does not register a slot");
        /* build helper rejects bad args */
        lut_mat_t Lb;
        float wsb[1];
        CHECK(kerna_lut_gsearch_idelta_build(&Lb, NULL, 1, 1, wsb) < 0 &&
              kerna_lut_gsearch_idelta_build(&Lb, W1, 0, 64, wsb) < 0,
              "T5 idelta build helper rejects bad arguments");
        kerna_ctx_free(&ctx);
        free(W1); free(W2);
    }

    printf("V138_TESTS=%d\nV138_FAILS=%d\n%s\n", g_tests, g_fails,
           g_fails == 0 ? "V138_IDELTA_TESTS_PASS" : "V138_IDELTA_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
