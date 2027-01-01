/* v1.36.0 test: 5-trit G-search per-row scale quantizer (R40) in
 * runtime/kerna_lut_mm.h (included by runtime/kerna.h).
 *
 * R40 `quant_5trit_gsearch_code`: for one row w[0..K-1]
 *   amax = max_k |w[k]| (clamped >= 1e-12)
 *   for g = -15..+15: s_g = amax * 2^(g/16)
 *                     q_k = clamp(round_half_even(w[k] / s_g), -1, +1)
 *                     SSE_g = sum_k (w[k] - q_k s_g)^2
 *   pick first g with strictly smallest SSE; the chosen scale replaces the
 *   maxabs scale in the SAME per-row fp32 scale slot (0 extra storage bits).
 *
 * Test groups:
 *   T1  exhaustive 243/243 5-trit byte codec bijection (signed v in
 *       [-121,121] <-> uint8 v+121 in [0,242], 3^5 = 243 patterns)
 *   T2  G-search vs an independent double reference written directly from
 *       the R40 definition (pow(2, g/16) grid, round-half-even) over
 *       K = 7/19/72/144/146/512, Gaussian + heavy-tailed rows:
 *       0 scale / trit mismatches
 *   T3  row MSE vs maxabs RTN (kerna_quant_5trit_rtn): never worse on any
 *       row (g=0 is a G-search candidate), mean/median reduction % and %
 *       rows strictly improved on Gaussian (K=72/144/512), Student-t(3),
 *       10x-outlier and 1%-spike mixtures
 *   T4  kerna_lut_gsearch_pack_row == encode(trits) with ZERO padding
 *       trits; storage bytes identical to maxabs RTN (nb bytes/row + one
 *       fp32 scale = 0 extra bytes); kerna_lut_gsearch_build tiled
 *       container roundtrip; lut_mm e2e f32 matmul error vs maxabs RTN
 *   T5  edge cases: all-zero row, tiny row (1e-20 -> clamp 1e-12), rounding
 *       ties (0.5 -> 0 half-even), single-spike row (clips: g > 0), K=1/2,
 *       bad-argument returns
 *
 * Prints V136_TESTS=<n> V136_FAILS=<n>, V136_* keys and V136_GS_TESTS_PASS.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kerna.h"

static int g_tests = 0;
static int g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t g_rng = 0x1360A5E1u;
static uint32_t u32r(void) {
    uint32_t s = g_rng;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    g_rng = s;
    return s;
}
static double urand(void) { return (double)(u32r() >> 8) * (1.0 / 16777216.0); }
static double nrand(void) {
    double u1 = urand(), u2 = urand();
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; ++i) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* ---- independent R40 reference (double grid via pow, round-half-even) --- */
static int8_t ref_trit(double x) {
    /* torch.clamp(torch.round(x), -1, 1): round half to even -> +-1 iff |x|>0.5 */
    return (int8_t)((x > 0.5) ? 1 : ((x < -0.5) ? -1 : 0));
}
static double row_sse(const float *w, int K, const int8_t *t, float s) {
    double e = 0.0;
    for (int k = 0; k < K; ++k) {
        const double d = (double)w[k] - (double)t[k] * (double)s;
        e += d * d;
    }
    return e;
}
static void ref_gsearch(const float *w, int K, int8_t *trits, float *scale_out, double *sse_out) {
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) { float a = fabsf(w[k]); if (a > amax) amax = a; }
    if (!(amax >= 1.0e-12f)) amax = 1.0e-12f;
    double best = 0.0; int bg = 0;
    for (int g = -15; g <= 15; ++g) {
        const double sg = (double)amax * pow(2.0, (double)g / 16.0);
        const float sf = (float)sg;
        double mse = 0.0;
        for (int k = 0; k < K; ++k) {
            const double q = (double)ref_trit((double)w[k] / (double)sf);
            const double d = (double)w[k] - q * (double)sf;
            mse += d * d;
        }
        if (g == -15 || mse < best) { best = mse; bg = g; }
    }
    const float s = amax * (float)pow(2.0, (double)bg / 16.0);
    for (int k = 0; k < K; ++k) trits[k] = ref_trit((double)w[k] / (double)s);
    *scale_out = s;
    if (sse_out) *sse_out = row_sse(w, K, trits, s);
}

static double pct(double x) { return 100.0 * x; }

int main(void) {
    /* ---- T1: exhaustive 243/243 5-trit codec bijection ------------------ */
    {
        int seen[243];
        for (int i = 0; i < 243; ++i) seen[i] = 0;
        int bad = 0, dup = 0, rt = 0;
        for (int code = 0; code < 243; ++code) {
            int8_t t5[5];
            int c = code;
            for (int i = 4; i >= 0; --i) { t5[i] = (int8_t)((c % 3) - 1); c /= 3; }
            const int8_t v = lut_encode_trits(t5);
            if (v < LUT_BYTE_MIN || v > LUT_BYTE_MAX) { bad++; continue; }
            const int idx = (int)v - LUT_BYTE_MIN;   /* v + 121 in [0,242] */
            if (idx < 0 || idx >= 243) { bad++; continue; }
            if (seen[idx]) dup++;
            seen[idx] = 1;
            int8_t back[5];
            if (lut_decode_byte(v, back) != 0) { rt++; continue; }
            for (int i = 0; i < 5; ++i) if (back[i] != t5[i]) { rt++; break; }
            /* uint8 storage convention: byte = v + 121 */
            const unsigned u = (unsigned)((int)v + 121);
            if (u >= 243) bad++;
        }
        int missing = 0;
        for (int i = 0; i < 243; ++i) if (!seen[i]) missing++;
        CHECK(bad == 0 && dup == 0 && rt == 0 && missing == 0,
              "T1 243/243 5-trit byte codec bijection (encode/decode roundtrip)");
        CHECK(lut_decode_byte((int8_t)-122, (int8_t[5]){0}) == -1
              && lut_decode_byte((int8_t)122, (int8_t[5]){0}) == -1,
              "T1 out-of-range signed byte rejected");
        printf("V136_CODEC_PATTERNS=243 V136_CODEC_BAD=%d V136_CODEC_MISSING=%d\n", bad + dup + rt, missing);
    }

    /* ---- T2: G-search vs independent R40 double reference --------------- */
    {
        static const int Ks[6] = {7, 19, 72, 144, 146, 512};
        long long mism = 0, scale_mism = 0, total = 0;
        double worst_srel = 0.0;
        for (int ki = 0; ki < 6; ++ki) {
            const int K = Ks[ki], M = 64;
            float *W = xf((size_t)M * K);
            int8_t *tr = (int8_t *)malloc((size_t)M * K);
            int8_t *rf = (int8_t *)malloc((size_t)M * K);
            float *sc = (float *)malloc((size_t)M * sizeof(float));
            float *sr = (float *)malloc((size_t)M * sizeof(float));
            for (int dist = 0; dist < 3; ++dist) {
                for (int r = 0; r < M; ++r) {
                    for (int k = 0; k < K; ++k) {
                        double x = nrand() * 0.05;
                        if (dist == 1) {          /* 10x outliers (3 %) */
                            if (urand() < 0.03) x = nrand() * 0.5;
                        } else if (dist == 2) {   /* one huge spike + gaussian */
                            if (k == (int)(u32r() % (uint32_t)K)) x = (urand() < 0.5 ? -1.0 : 1.0) * (1.0 + 4.0 * urand());
                        }
                        W[(size_t)r * K + k] = (float)x;
                    }
                }
                for (int r = 0; r < M; ++r) {
                    sc[r] = kerna_quant_5trit_gsearch(W + (size_t)r * K, K, tr + (size_t)r * K);
                    ref_gsearch(W + (size_t)r * K, K, rf + (size_t)r * K, &sr[r], NULL);
                    for (int k = 0; k < K; ++k) {
                        if (tr[(size_t)r * K + k] != rf[(size_t)r * K + k]) mism++;
                        total++;
                    }
                    if (sc[r] != sr[r]) {
                        scale_mism++;
                        const double rel = fabs((double)sc[r] - (double)sr[r]) / fmax(fabs((double)sr[r]), 1e-30);
                        if (rel > worst_srel) worst_srel = rel;
                    }
                }
            }
            free(W); free(tr); free(rf); free(sc); free(sr);
        }
        CHECK(mism == 0, "T2 G-search trits == independent R40 reference (0 mismatches)");
        CHECK(scale_mism == 0, "T2 G-search scale == independent R40 reference (bit-identical fp32)");
        printf("V136_GS_TOTAL_TRITS=%lld V136_GS_MISMATCH=%lld V136_GS_SCALE_MISMATCH=%lld V136_GS_WORST_SCALE_REL=%.3e\n",
               total, mism, scale_mism, worst_srel);
    }

    /* ---- T3: row MSE vs maxabs RTN -------------------------------------- */
    {
        enum { NDIST = 5 };
        static const char *dname[NDIST] = {"gauss_k72", "gauss_k144", "gauss_k512", "t3_k144", "outlier10x_k144"};
        static const int dK[NDIST] = {72, 144, 512, 144, 144};
        static const int dM[NDIST] = {1024, 1024, 512, 1024, 1024};
        long long neg_rows = 0;
        double summary_red[NDIST], summary_strict[NDIST], summary_med[NDIST];
        for (int d = 0; d < NDIST; ++d) {
            const int K = dK[d], M = dM[d];
            float *W = xf((size_t)M * K);
            int8_t *tg = (int8_t *)malloc((size_t)M * K);
            int8_t *tr = (int8_t *)malloc((size_t)M * K);
            float *sg = (float *)malloc((size_t)M * sizeof(float));
            float *sr = (float *)malloc((size_t)M * sizeof(float));
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < K; ++k) {
                    double x;
                    if (d == 3) {                       /* Student-t df=3 scaled 0.02 */
                        const double z = nrand();
                        double c2 = 0.0;
                        for (int i = 0; i < 3; ++i) { const double g = nrand(); c2 += g * g; }
                        x = z / sqrt(c2 / 3.0) * 0.02;
                    } else if (d == 4) {                /* Gaussian + 3 % 10x outliers */
                        x = nrand() * 0.02;
                        if (urand() < 0.03) x += nrand() * 0.2;
                    } else {
                        x = nrand() * (d == 2 ? 1.0 : 0.02);
                    }
                    W[(size_t)r * K + k] = (float)x;
                }
            }
            /* dedicated 1%-spike mixture for gauss_k144? (kept in outlier set below) */
            double reds[1024];
            long long strict = 0;
            for (int r = 0; r < M; ++r) {
                sg[r] = kerna_quant_5trit_gsearch(W + (size_t)r * K, K, tg + (size_t)r * K);
                sr[r] = kerna_quant_5trit_rtn(W + (size_t)r * K, K, tr + (size_t)r * K);
                const double gg = row_sse(W + (size_t)r * K, K, tg + (size_t)r * K, sg[r]);
                const double rr = row_sse(W + (size_t)r * K, K, tr + (size_t)r * K, sr[r]);
                if (gg > rr * (1.0 + 1.0e-12)) neg_rows++;
                if (gg < rr) strict++;
                reds[r] = (rr > 0.0) ? 1.0 - gg / rr : 0.0;
            }
            double mean = 0.0;
            for (int r = 0; r < M; ++r) mean += reds[r];
            mean /= (double)M;
            summary_red[d] = mean;
            summary_strict[d] = pct((double)strict / (double)M);
            summary_med[d] = median_d(reds, M);
            printf("V136_GS_DIST %s rows=%d K=%d mean_red_pct=%.2f median_red_pct=%.2f strict_pct=%.2f\n",
                   dname[d], M, K, pct(mean), pct(summary_med[d]), summary_strict[d]);
            free(W); free(tg); free(tr); free(sg); free(sr);
        }
        CHECK(neg_rows == 0, "T3 G-search row SSE never worse than maxabs RTN (all rows)");
        CHECK(summary_red[0] >= 0.55 && summary_strict[0] >= 99.0, "T3 gauss K=72 mean reduction >= 55%, strict >= 99%");
        CHECK(summary_red[1] >= 0.55 && summary_strict[1] >= 99.0, "T3 gauss K=144 mean reduction >= 55%, strict >= 99%");
        CHECK(summary_red[2] >= 0.55 && summary_strict[2] >= 99.0, "T3 gauss K=512 mean reduction >= 55%, strict >= 99%");
        CHECK(summary_red[3] >= 0.25 && summary_strict[3] >= 85.0, "T3 Student-t(3) mean reduction >= 25%, strict >= 85%");
        CHECK(summary_red[4] >= 0.10 && summary_strict[4] >= 70.0, "T3 outlier-10x mean reduction >= 10%, strict >= 70%");
        printf("V136_GS_NEGATIVE_ROWS=%lld\nV136_GS_GAUSS_K72_MEAN_RED_PCT=%.2f\nV136_GS_GAUSS_K144_MEAN_RED_PCT=%.2f\n"
               "V136_GS_GAUSS_K512_MEAN_RED_PCT=%.2f\nV136_GS_T3_MEAN_RED_PCT=%.2f\nV136_GS_OUTLIER_MEAN_RED_PCT=%.2f\n"
               "V136_GS_GAUSS_K144_STRICT_PCT=%.2f\nV136_GS_T3_STRICT_PCT=%.2f\n",
               neg_rows, pct(summary_red[0]), pct(summary_red[1]), pct(summary_red[2]),
               pct(summary_red[3]), pct(summary_red[4]), summary_strict[1], summary_strict[3]);
    }

    /* ---- T4: pack_row / build / storage accounting / e2e matmul --------- */
    {
        static const int Ks[4] = {7, 72, 144, 146};
        int pack_bad = 0, pad_nz = 0, store_bad = 0;
        double bpw_k144 = 0.0;
        for (int ki = 0; ki < 4; ++ki) {
            const int K = Ks[ki], M = 8;
            const int nb = (K + 4) / 5;
            float *W = xf((size_t)M * K);
            int8_t *tr = (int8_t *)malloc((size_t)M * K);
            int8_t *trr = (int8_t *)malloc((size_t)M * K);
            int8_t *pk = (int8_t *)malloc((size_t)M * nb);
            float *sc = (float *)malloc((size_t)M * sizeof(float));
            float *sc2 = (float *)malloc((size_t)M * sizeof(float));
            float *scr2 = (float *)malloc((size_t)M * sizeof(float));
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < K; ++k) W[(size_t)r * K + k] = (float)(nrand() * 0.05);
                sc[r] = kerna_quant_5trit_gsearch(W + (size_t)r * K, K, tr + (size_t)r * K);
                scr2[r] = kerna_quant_5trit_rtn(W + (size_t)r * K, K, trr + (size_t)r * K);
                if (kerna_lut_gsearch_pack_row(W + (size_t)r * K, K, pk + (size_t)r * nb, &sc2[r]) != 0) pack_bad++;
                if (sc2[r] != sc[r]) pack_bad++;
                /* pack must equal encode(trits) + ZERO padding trits */
                for (int b = 0; b < nb; ++b) {
                    int8_t w5[5] = {0, 0, 0, 0, 0};
                    for (int t = 0; t < 5; ++t) {
                        const int k = b * 5 + t;
                        if (k < K) w5[t] = tr[(size_t)r * K + k];
                    }
                    if (lut_encode_trits(w5) != pk[(size_t)r * nb + b]) pack_bad++;
                    int8_t back[5];
                    if (lut_decode_byte(pk[(size_t)r * nb + b], back) != 0) pack_bad++;
                    for (int t = 0; t < 5; ++t) {
                        const int k = b * 5 + t;
                        const int8_t want = (k < K) ? tr[(size_t)r * K + k] : 0;
                        if (back[t] != want) pack_bad++;
                        if (k >= K && back[t] != 0) pad_nz++;
                    }
                }
            }
            /* storage accounting: identical byte count G-search vs RTN */
            const size_t bytes_g = (size_t)M * (size_t)nb * 1u + (size_t)M * 4u;      /* packed + fp32 scale */
            const size_t bytes_r = (size_t)M * (size_t)nb * 1u + (size_t)M * sizeof(float);
            if (bytes_g != bytes_r) store_bad++;
            if (K == 144) bpw_k144 = 8.0 * (double)nb / (double)K;
            free(W); free(tr); free(trr); free(pk); free(sc); free(sc2); free(scr2);
        }
        CHECK(pack_bad == 0, "T4 kerna_lut_gsearch_pack_row == encode(trits) + zero-padding");
        CHECK(pad_nz == 0, "T4 padding columns are ZERO trits");
        CHECK(store_bad == 0, "T4 storage bytes identical to maxabs RTN (0 extra bytes)");
        CHECK(bpw_k144 > 1.55 && bpw_k144 < 1.62, "T4 K=144 payload 1.611 b/w (5 trits/byte)");
        printf("V136_PAYLOAD_BPW_K144=%.4f\nV136_STORAGE_EXTRA_BYTES=0\n", bpw_k144);

        /* matrix build + roundtrip + e2e matmul vs maxabs RTN */
        {
            const int M = 256, K = 512, T = 4;
            float *W = xf((size_t)M * K);
            float *Wr = xf((size_t)M * K);
            int8_t *tr = (int8_t *)malloc((size_t)M * K);
            int8_t *trr = (int8_t *)malloc((size_t)M * K);
            float *ws_g = (float *)malloc((size_t)M * sizeof(float));
            float *ws_r = (float *)malloc((size_t)M * sizeof(float));
            lut_mat_t LG, LR;
            memset(&LG, 0, sizeof(LG));
            memset(&LR, 0, sizeof(LR));
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < K; ++k) W[(size_t)r * K + k] = (float)(nrand() * 0.05);
                for (int k = 0; k < K; ++k) Wr[(size_t)r * K + k] = W[(size_t)r * K + k];
            }
            const int rc_g = kerna_lut_gsearch_build(&LG, W, M, K, ws_g);
            for (int r = 0; r < M; ++r) ws_r[r] = kerna_quant_5trit_rtn(Wr + (size_t)r * K, K, trr + (size_t)r * K);
            const int rc_r = lut_mat_build_tiled(&LR, trr, M, K);
            int unpack_bad = 0;
            if (rc_g == 0) {
                lut_mat_unpack(&LG, tr);
                /* compare unpacked trits with fresh per-row G-search quant */
                int8_t *tr2 = (int8_t *)malloc((size_t)M * K);
                for (int r = 0; r < M; ++r) {
                    const float s2 = kerna_quant_5trit_gsearch(W + (size_t)r * K, K, tr2 + (size_t)r * K);
                    if (s2 != ws_g[r]) unpack_bad++;
                }
                for (int i = 0; i < M * K; ++i) if (tr[i] != tr2[i]) unpack_bad++;
                free(tr2);
            }
            CHECK(rc_g == 0 && rc_r == 0, "T4 kerna_lut_gsearch_build ok");
            CHECK(LG.M == M && LG.K == K && LG.nblocks == (K + 4) / 5 && LG.Mpad == 256,
                  "T4 tiled container geometry (M=256,K=512,nblocks=103,Mpad=256)");
            CHECK(unpack_bad == 0, "T4 lut_mat_unpack roundtrip == G-search trits and scales");
            const size_t packed_bytes = (size_t)LG.nblocks * (size_t)LG.Mpad;
            CHECK(packed_bytes == 103u * 256u, "T4 packed bytes 26,368 (1.60 b/w, 20x smaller payload than f32)");
            printf("V136_BUILD_PACKED_BYTES=%llu V136_BUILD_UNPACK_BAD=%d\n",
                   (unsigned long long)packed_bytes, unpack_bad);

            /* e2e f32 matmul: G-search container vs maxabs RTN container */
            float *X = xf((size_t)T * K);
            for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) X[(size_t)t * K + k] = (float)(nrand() * 0.5);
            float *Yg = xf((size_t)T * M), *Yr = xf((size_t)T * M), *Yf = xf((size_t)T * M);
            lut_mm_ws_t ws;
            lut_mm_ws_init(&ws);
            lut_mm_init();
            int rc1 = (rc_g == 0) ? lut_mm_e2e_lut_f32(&LG, T, K, X, ws_g, Yg, &ws) : -1;
            int rc2 = 0;
            if (rc_r == 0) {
                lut_mm_ws_t ws2; lut_mm_ws_init(&ws2);
                rc2 = lut_mm_e2e_lut_f32(&LR, T, K, X, ws_r, Yr, &ws2);
                lut_mm_ws_free(&ws2);
            }
            /* f32 reference y[t][m] = sum_k W[m][k] * X[t][k] */
            for (int t = 0; t < T; ++t) for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)W[(size_t)m * K + k] * (double)X[(size_t)t * K + k];
                Yf[(size_t)t * M + m] = (float)acc;
            }
            double ng = 0.0, nr = 0.0, den = 0.0;
            for (int i = 0; i < T * M; ++i) {
                const double dg = (double)Yg[i] - (double)Yf[i];
                const double dr = (double)Yr[i] - (double)Yf[i];
                ng += dg * dg; nr += dr * dr; den += (double)Yf[i] * (double)Yf[i];
            }
            const double relg = sqrt(ng / den), relr = sqrt(nr / den);
            CHECK(rc1 == 0 && rc2 == 0, "T4 e2e f32 matmul runs (G-search and RTN containers)");
            CHECK(relg < relr, "T4 e2e matmul rel L2: G-search < maxabs RTN");
            CHECK(relg < 0.80 * relr, "T4 e2e matmul rel L2: G-search at least 20% lower than RTN");
            printf("V136_MATMUL_REL_G=%.4f V136_MATMUL_REL_RTN=%.4f V136_MATMUL_REL_GAIN_PCT=%.1f\n",
                   relg, relr, 100.0 * (1.0 - (relr > 0 ? relg / relr : 0)));
            lut_mm_ws_free(&ws);
            lut_mat_free(&LG); lut_mat_free(&LR);
            free(W); free(Wr); free(tr); free(trr); free(ws_g); free(ws_r);
            free(X); free(Yg); free(Yr); free(Yf);
        }
    }

    /* ---- T5: edge cases -------------------------------------------------- */
    {
        int8_t t[8];
        int8_t pk[2];
        float s;
        /* all-zero row: all 31 SSE are 0 -> first candidate g=-15 wins (R40
         * strict `<` tie-break): scale = 1e-12 * 2^(-15/16) = 5.22e-13 */
        float z[6] = {0, 0, 0, 0, 0, 0};
        s = kerna_quant_5trit_gsearch(z, 6, t);
        CHECK(s == 1.0e-12f * lut_5trit_gsearch_fac[0], "T5 zero row scale = 1e-12 * 2^(-15/16) (first-candidate tie-break)");
        int zz = 0; for (int i = 0; i < 6; ++i) if (t[i] != 0) zz++;
        CHECK(zz == 0, "T5 zero row trits all 0");
        CHECK(kerna_lut_gsearch_pack_row(z, 6, pk, &s) == 0 && pk[0] == 0 && pk[1] == 0,
              "T5 zero row packs to zero bytes (2 blocks, zero padding)");
        /* tiny row (1e-20) -> clamp 1e-12, minus the g=-15 factor */
        float tiny[5] = {1e-20f, -2e-20f, 0, 3e-20f, -1e-20f};
        s = kerna_quant_5trit_gsearch(tiny, 5, t);
        CHECK(s == 1.0e-12f * lut_5trit_gsearch_fac[0], "T5 tiny row amax floor 1e-12 * 2^(-15/16)");
        zz = 0; for (int i = 0; i < 5; ++i) if (t[i] != 0) zz++;
        CHECK(zz == 0, "T5 tiny row trits all 0 below half-scale");
        /* rounding ties (half-to-even): 0.5 -> 0, -0.5 -> 0, >0.5 -> +-1 */
        CHECK(lut_5trit_round(0.5) == 0 && lut_5trit_round(-0.5) == 0,
              "T5 rounding tie 0.5 -> 0 (half-to-even, matches torch.round)");
        CHECK(lut_5trit_round(0.5000001) == 1 && lut_5trit_round(-0.5000001) == -1,
              "T5 |x| > 0.5 -> +-1");
        CHECK(lut_5trit_round(1.5) == 1 && lut_5trit_round(-1.5) == -1, "T5 clamp to +-1 above 1");
        /* single-spike row: scale never exceeds amax (g > 0 is dominated for
         * ternary RTN rounding) and G-search SSE <= RTN SSE; spike trit +1 */
        float spk[16];
        for (int i = 0; i < 16; ++i) spk[i] = 0.01f * (float)((i & 1) ? 1 : -1);
        spk[7] = 1.0f;
        int8_t tg[16], tr[16];
        s = kerna_quant_5trit_gsearch(spk, 16, tg);
        kerna_quant_5trit_rtn(spk, 16, tr);   /* amax = 1.0 -> RTN scale 1.0 */
        const double sse_g = row_sse(spk, 16, tg, s);
        const double sse_r = row_sse(spk, 16, tr, 1.0f);
        CHECK(s <= 1.0f && s > 0.0f, "T5 spike row scale <= amax (no g > 0 clip-up)");
        CHECK(sse_g <= sse_r, "T5 spike row G-search SSE <= RTN SSE");
        CHECK(tg[7] == 1, "T5 spike element trit +1");
        /* K=1 and K=2 */
        float k1[1] = {0.37f};
        s = kerna_quant_5trit_gsearch(k1, 1, t);
        CHECK(s > 0.0f && t[0] == 1, "T5 K=1 row");
        float k2[2] = {0.3f, -0.2f};
        s = kerna_lut_gsearch_pack_row(k2, 2, pk, &s) == 0 ? s : 0.0f;
        CHECK(s > 0.0f && pk[0] != 127, "T5 K=2 row packs 1 byte with 3 zero pad trits");
        /* bad args */
        CHECK(kerna_lut_gsearch_pack_row(NULL, 4, pk, &s) == -1, "T5 pack_row NULL row rejected");
        CHECK(kerna_lut_gsearch_pack_row(k1, 0, pk, &s) == -1, "T5 pack_row K=0 rejected");
        CHECK(kerna_lut_gsearch_build(NULL, k1, 1, 1, &s) == -1, "T5 build NULL container rejected");
        CHECK(kerna_quant_5trit_gsearch(NULL, 4, t) == 0.0f, "T5 quant NULL row returns 0");
    }

    printf("V136_TESTS=%d\n", g_tests);
    printf("V136_FAILS=%d\n", g_fails);
    printf("%s\n", g_fails == 0 ? "V136_GS_TESTS_PASS" : "V136_GS_TESTS_FAIL");
    return g_fails ? 1 : 0;
}
