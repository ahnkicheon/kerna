/* Kerna v1.37.0 test: 0-bit G-search 5-trit packer exposed to .krn / runtime.
 *
 *   T1  mathematically dominated g > 0 skip: 10,000 rows of mixed
 *       distributions / K values compared against the v1.36.0 full
 *       31-candidate search (lut table + double SSE): trit / scale / candidate
 *       index mismatches must be 0; also verify SSE(g=0) <= SSE(g>0) per row.
 *   T2  pack speed: fast 16-candidate search vs the v1.36.0 31-candidate
 *       reference on 512-wide Gaussian rows (median of 7 runs).
 *   T3  runtime loader hook `kerna_lut_pack_gsearch` on an ARBITRARY f32
 *       weight [512, 512] (Gaussian, not exact ternary): returns 1, builds a
 *       mode-1 slot (ready), packed bytes + scales == the exact-ternary / RTN
 *       container size (0 extra bytes), wscale equals per-column
 *       kerna_quant_5trit_gsearch bit-for-bit; the exact-ternary mode-0 slot
 *       for the same weight is ready = 0 (non-ternary) -> G-search is the
 *       only path that can serve arbitrary f32 weights.
 *   T4  end-to-end lut_mm inference `kerna_lut_matmul_gsearch` on that
 *       weight (T=3): output vs an independent reference (per-column G-search
 *       trits/scale + per-token absmax i8 activation quantizer) <= 1e-6 rel;
 *       and G-search e2e quantization error vs the f32 weight is lower than
 *       maxabs RTN's (same bytes).
 *
 * Prints V137_* keys and V137_GS_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static volatile float g_sink = 0.0f;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; ++i) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static uint32_t rs = 0x1370C0DEu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static double ugauss(void) {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += u01();
    return s - 6.0;
}

/* v1.36.0 full 31-candidate search (frozen reference: exact copy of the
 * v1.36.0 lut_5trit_gsearch_best loop over idx 0..30). */
static void v136_full_gsearch(const float *w, int K, float *amax_out,
                              int *best_idx, float *scale_out, int8_t *trits) {
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float a = fabsf(w[k]);
        if (a > amax) amax = a;
    }
    if (!(amax >= 1.0e-12f)) amax = 1.0e-12f;
    double best = 0.0;
    int bi = 0;
    for (int idx = 0; idx < LUT_5TRIT_GSEARCH_CANDS; ++idx) {
        const float sf = amax * lut_5trit_gsearch_fac[idx];
        const double sd = (double)sf;
        double mse = 0.0;
        for (int k = 0; k < K; ++k) {
            const double q = (double)lut_5trit_round((double)w[k] / sd);
            const double e = (double)w[k] - q * sd;
            mse += e * e;
        }
        if (idx == 0 || mse < best) { best = mse; bi = idx; }
    }
    const float s = amax * lut_5trit_gsearch_fac[bi];
    for (int k = 0; k < K; ++k) trits[k] = lut_5trit_round((double)w[k] / (double)s);
    *amax_out = amax; *best_idx = bi; *scale_out = s;
}

static double sse_of(const float *w, int K, const int8_t *t, float s) {
    double e = 0.0;
    for (int k = 0; k < K; ++k) {
        const double d = (double)w[k] - (double)t[k] * (double)s;
        e += d * d;
    }
    return e;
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
    /* ---- T1: 10,000 rows vs v1.36.0 full 31-candidate search ------------ */
    {
        static const int Ks[15] = {1, 2, 3, 5, 7, 8, 15, 16, 24, 32, 64, 72, 128, 257, 512};
        const int NROWS = 10000;
        float *w = xf(512), s_ref = 0.0f;
        int8_t *t_fast = xi8(512), *t_ref = xi8(512);
        int trit_mis = 0, scale_mis = 0, idx_mis = 0, theorem_bad = 0;
        int dist_count[8] = {0};
        for (int r = 0; r < NROWS; ++r) {
            const int K = Ks[r % 15];
            const int mode = r % 8;
            dist_count[mode]++;
            for (int k = 0; k < K; ++k) {
                double v = 0.0;
                switch (mode) {
                    case 0: v = ugauss(); break;                             /* Gaussian */
                    case 1: v = 2.0 * u01() - 1.0; break;                   /* uniform */
                    case 2: v = (u01() < 0.8) ? 0.0 : 3.0 * ugauss(); break; /* sparse */
                    case 3: v = ugauss() / (0.02 + u01()); break;           /* heavy tail */
                    case 4: v = (double)((ur() % 21) - 10) * 0.05; break;   /* grid */
                    case 5: v = (k == (K / 3)) ? 1.0 : 1.0e-4 * ugauss(); break; /* spike */
                    case 6: v = ((ur() & 1) ? -1.0 : 1.0) * (0.5 + 1.0e-3 * ugauss()); break; /* ~0.5 tie */
                    default: v = (r % 3 == 0) ? 0.0 : 1.0e-20 * ugauss(); break; /* zeros/tiny */
                }
                w[k] = (float)v;
            }
            int bi_fast = -7; float amax_fast = 0.0f;
            amax_fast = lut_5trit_gsearch_best(w, K, &bi_fast);
            const float s_fast = amax_fast * lut_5trit_gsearch_fac[bi_fast];
            for (int k = 0; k < K; ++k) t_fast[k] = lut_5trit_round((double)w[k] / (double)s_fast);
            int bi_ref = -7; float amax_ref = 0.0f;
            v136_full_gsearch(w, K, &amax_ref, &bi_ref, &s_ref, t_ref);
            if (amax_fast != amax_ref) scale_mis++;
            if (bi_fast != bi_ref) idx_mis++;
            if (memcmp(&s_fast, &s_ref, 4) != 0) scale_mis++;
            for (int k = 0; k < K; ++k) if (t_fast[k] != t_ref[k]) trit_mis++;
            /* theorem sanity: the g=0 candidate (idx 15, s = amax) is never
             * beaten by any g>0 candidate (rewrites round-up grid points). */
            const int g0 = LUT_5TRIT_GSEARCH_GMAX;
            const float s_g0 = amax_ref * lut_5trit_gsearch_fac[g0];
            for (int k = 0; k < K; ++k) t_ref[k] = lut_5trit_round((double)w[k] / (double)s_g0);
            const double sse_g0 = sse_of(w, K, t_ref, s_g0);
            for (int idx = g0 + 1; idx < LUT_5TRIT_GSEARCH_CANDS; ++idx) {
                const float sg = amax_ref * lut_5trit_gsearch_fac[idx];
                double mse = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double q = (double)lut_5trit_round((double)w[k] / (double)sg);
                    const double e = (double)w[k] - q * (double)sg;
                    mse += e * e;
                }
                if (mse < sse_g0 * (1.0 - 1.0e-12) - 1.0e-40) theorem_bad++;
            }
        }
        CHECK(trit_mis == 0, "T1 10,000 rows: trit mismatch 0 vs v1.36 full 31-candidate search");
        CHECK(scale_mis == 0 && idx_mis == 0, "T1 10,000 rows: scale/candidate index mismatch 0");
        CHECK(theorem_bad == 0, "T1 theorem: SSE(g=0) <= SSE(g>0) for every row");
        printf("V137_GS_ROWS=%d\nV137_GS_TRIT_MISMATCH=%d\nV137_GS_SCALE_MISMATCH=%d\nV137_GS_IDX_MISMATCH=%d\nV137_GS_THEOREM_BAD=%d\n",
               NROWS, trit_mis, scale_mis, idx_mis, theorem_bad);
        printf("V137_GS_DIST=%d,%d,%d,%d,%d,%d,%d,%d\n",
               dist_count[0], dist_count[1], dist_count[2], dist_count[3],
               dist_count[4], dist_count[5], dist_count[6], dist_count[7]);
        free(w); free(t_fast); free(t_ref);
    }

    /* ---- T2: search speed (fast 16 vs v1.36 full 31) -------------------- */
    {
        const int K = 512, NR = 768;
        float *W = xf((size_t)K * NR);
        for (size_t i = 0; i < (size_t)K * NR; ++i) W[i] = (float)ugauss();
        int8_t *tt = xi8(K);
        double tf[7], tr[7];
        for (int rep = 0; rep < 7; ++rep) {
            double t0 = now_us();
            float acc = 0.0f;
            for (int r = 0; r < NR; ++r) {
                acc += kerna_quant_5trit_gsearch(W + (size_t)r * K, K, tt);
                acc += tt[0] + tt[K - 1];
            }
            tf[rep] = now_us() - t0;
            t0 = now_us();
            float acc2 = 0.0f;
            for (int r = 0; r < NR; ++r) {
                float am, sc; int bi;
                v136_full_gsearch(W + (size_t)r * K, K, &am, &bi, &sc, tt);
                acc2 += sc + tt[0] + tt[K - 1];
            }
            g_sink = acc + acc2;
            tr[rep] = now_us() - t0;
        }
        const double mf = median_d(tf, 7), mr = median_d(tr, 7);
        CHECK(mr / mf > 1.4, "T2 skipping g>0 is >= 1.4x faster than full 31 search");
        printf("V137_GS_FULL_US=%.2f\nV137_GS_FAST_US=%.2f\nV137_GS_SPEEDUP=%.3f\n",
               mr, mf, mr / mf);
        free(W); free(tt);
    }

    /* ---- T3/T4: runtime hook + end-to-end G-search lut_mm inference ---- */
    {
        const int K = 512, N = 512, T = 3;
        float *W = xf((size_t)K * N), *X = xf((size_t)T * K);
        for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = (float)ugauss();
        for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = (float)(0.5 * ugauss());
        KernaTensor tW = mk(W, K, N), tX = mk(X, T, K);

        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;

        /* exact-ternary mode-0 slot refuses this Gaussian weight (ready=0) */
        kerna_lut_bind(&ctx, &tW);
        const KernaLutSlot *s0 = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i)
            if (g_kerna_lut[i].src == W && g_kerna_lut[i].mode == 0) s0 = &g_kerna_lut[i];
        CHECK(s0 != NULL && s0->ready == 0, "T3 exact-ternary slot ready=0 on arbitrary f32 weight");

        const int pk = kerna_lut_pack_gsearch(&ctx, &tW);
        const KernaLutSlot *sg = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i)
            if (g_kerna_lut[i].src == W && g_kerna_lut[i].mode == 1) sg = &g_kerna_lut[i];
        CHECK(pk == 1 && sg != NULL && sg->ready == 1, "T3 kerna_lut_pack_gsearch builds mode-1 slot");
        const int nb = (K + LUT_TRITS_PER_BYTE - 1) / LUT_TRITS_PER_BYTE;
        const int mpad = (N + 255) / 256 * 256;
        const size_t expect_packed = (size_t)nb * (size_t)mpad;
        CHECK(sg != NULL && sg->packed_bytes == expect_packed, "T3 packed bytes == ceil(K/5)*Mpad");
        CHECK(sg != NULL && sg->L.M == N && sg->L.K == K && sg->L.nblocks == nb,
              "T3 container geometry N x K");
        /* 0 extra bytes vs RTN container: same packed bytes + N f32 scales */
        lut_mat_t Lr; float *wsr = xf(N);
        int8_t *wr = xi8((size_t)K * N), *col = xi8(K);
        for (int j = 0; j < N; ++j) {
            float *colf = xf(K);
            for (int k = 0; k < K; ++k) colf[k] = W[(size_t)k * N + j];
            wsr[j] = kerna_quant_5trit_rtn(colf, K, wr + (size_t)j * K);
            free(colf);
        }
        const int rc_r = lut_mat_build_tiled(&Lr, wr, N, K);
        CHECK(rc_r == 0 && (size_t)Lr.nblocks * (size_t)Lr.Mpad == sg->packed_bytes,
              "T3 G-search payload bytes == RTN payload bytes (0 extra bits)");
        printf("V137_HOOK_EXTRA_BYTES=%d\n",
               (int)((sg->packed_bytes + (size_t)N * 4) - ((size_t)Lr.nblocks * (size_t)Lr.Mpad + (size_t)N * 4)));
        lut_mat_free(&Lr);

        /* wscale[j] == per-column kerna_quant_5trit_gsearch bit-for-bit */
        int ws_mis = 0;
        for (int j = 0; j < N; ++j) {
            float *colf = xf(K); int8_t *ct = xi8(K);
            for (int k = 0; k < K; ++k) colf[k] = W[(size_t)k * N + j];
            const float sref = kerna_quant_5trit_gsearch(colf, K, ct);
            if (memcmp(&sref, &sg->wscale[j], 4) != 0) ws_mis++;
            free(colf); free(ct);
        }
        CHECK(ws_mis == 0, "T3 wscale equals per-column kerna_quant_5trit_gsearch");

        /* T4: kerna_lut_matmul_gsearch vs independent reference */
        float *Y = xf((size_t)T * N), *Yref = xf((size_t)T * N);
        KernaTensor tY = mk(Y, T, N);
        kerna_lut_matmul_gsearch(&ctx, &tY, &tX, &tW);
        /* reference: per-column trits via kerna_quant_5trit_gsearch, per-token
         * absmax i8 activation quantization via lut_mm_quant_f32_to_i8 */
        int8_t *QT = xi8((size_t)T * K); float *SX = xf(T);
        for (int t = 0; t < T; ++t) lut_mm_quant_f32_to_i8(X + (size_t)t * K, K, QT + (size_t)t * K, K, &SX[t]);
        int8_t *trit = xi8((size_t)N * K);
        for (int j = 0; j < N; ++j) {
            float *colf = xf(K);
            for (int k = 0; k < K; ++k) colf[k] = W[(size_t)k * N + j];
            const float s = kerna_quant_5trit_gsearch(colf, K, trit + (size_t)j * K);
            (void)s;
            free(colf);
        }
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N; ++j) {
                int32_t acc = 0;
                for (int k = 0; k < K; ++k) acc += (int32_t)QT[(size_t)t * K + k] * (int32_t)trit[(size_t)j * K + k];
                Yref[(size_t)t * N + j] = ((float)acc * SX[t]) * sg->wscale[j];
            }
        }
        double max_abs = 0.0, rel = 0.0, ny = 0.0;
        for (size_t i = 0; i < (size_t)T * N; ++i) {
            const double d = fabs((double)Y[i] - (double)Yref[i]);
            if (d > max_abs) max_abs = d;
            rel += d * d; ny += (double)Yref[i] * (double)Yref[i];
        }
        rel = sqrt(rel / (ny + 1e-30));
        CHECK(max_abs <= 1.0e-4 && rel <= 1.0e-6, "T4 kerna_lut_matmul_gsearch == independent reference");

        /* e2e quantization error: G-search vs maxabs RTN (same bytes) */
        double eg = 0.0, er = 0.0, nyw = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < N; ++j) {
                double yt = 0.0, yg = 0.0, yr = 0.0;
                float *colf = xf(K);
                for (int k = 0; k < K; ++k) colf[k] = W[(size_t)k * N + j];
                float amax = 0.0f;
                for (int k = 0; k < K; ++k) { float a = fabsf(colf[k]); if (a > amax) amax = a; }
                for (int k = 0; k < K; ++k) {
                    const double xt = (double)X[(size_t)t * K + k];
                    yt += xt * (double)colf[k];
                    yg += xt * ((double)trit[(size_t)j * K + k] * (double)sg->wscale[j]);
                    const int8_t tr = lut_5trit_round((double)colf[k] / (double)amax);
                    yr += xt * ((double)tr * (double)amax);
                }
                free(colf);
                eg += (yg - yt) * (yg - yt);
                er += (yr - yt) * (yr - yt);
                nyw += yt * yt;
            }
        }
        const double rel_g = sqrt(eg / (nyw + 1e-30)), rel_r = sqrt(er / (nyw + 1e-30));
        CHECK(rel_g < rel_r, "T4 G-search e2e weight error < maxabs RTN at identical bytes");
        printf("V137_E2E_MAXABS=%.3e\nV137_E2E_REL=%.3e\nV137_E2E_GS_REL=%.4f\nV137_E2E_RTN_REL=%.4f\nV137_E2E_GAIN_PCT=%.1f\n",
               max_abs, rel, rel_g, rel_r, 100.0 * (rel_r - rel_g) / rel_r);

        /* repeated pack returns the same slot (no duplicate registry entry) */
        const int before = g_kerna_lut_count;
        CHECK(kerna_lut_pack_gsearch(&ctx, &tW) == 1 && g_kerna_lut_count == before,
              "T3 repeated pack reuses the cached G-search slot");
        /* dense / tiny shape rule returns 0 (int8 path) */
        float *Ws = xf(64 * 64); for (int i = 0; i < 64 * 64; ++i) Ws[i] = (float)ugauss();
        KernaTensor tWs = mk(Ws, 64, 64);
        CHECK(kerna_lut_pack_gsearch(&ctx, &tWs) == 0, "T3 dense shape rule returns 0 (int8 fallback)");

        kerna_ctx_free(&ctx);
        free(W); free(X); free(Y); free(Yref); free(wr); free(col); free(QT); free(SX); free(trit); free(wsr); free(Ws);
    }

    printf("V137_TESTS=%d\nV137_FAILS=%d\n%s\n", g_tests, g_fails,
           g_fails == 0 ? "V137_GS_TESTS_PASS" : "V137_GS_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
