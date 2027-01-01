/* harness/bench_v129_wide_step.c — v1.29.0 bonus experiment (honest rejection)
 *
 * Question from the v1.28.0 report: can a partial unroll x2 of the wide-head
 * (dh=32/48/64) GDN 2-pass state step (KERNA_GDN_V128_WIDE_STEP) cut the L1
 * round trips of pass 1 (row-pair loads/FMAs) and pass 2 (load/mul/fma/store)?
 *
 * Method: same TU, in-process interleaved A/B, 1 thread, target 300 us/sample,
 * 41 alternating samples per arm; V0 = exact KERNA_GDN_V128_WIDE_STEP (row-pair
 * pass 1, 1-row pass 2), V1 = pass 1 with 4 rows per iteration (i += 4, four
 * accumulator sets) and pass 2 unrolled by 2 rows (i += 2). Outputs compared
 * to V0 (rel L2 ~1e-7 from the reassociated 4-row reduction tree).
 *
 * Result (T=128/256/512, H=4, D=H*dh, KERNA_THREADS=1, shared 4-vCPU host):
 *   dh=32: ratio v0/v1 1.002 / 1.003 / 1.011  (neutral)
 *   dh=48:              0.986 / 0.981 / 0.960  (slower)
 *   dh=64:              0.934 / 0.940 / 0.928  (6-7 % slower)
 * -> REJECTED: 8 accumulator zmm sets x W (up to 32 live zmm at dh=64) spill;
 *    the current v1.28.0 macro stays. No runtime change in v1.29.0.
 *
 * Build: zig cc -std=c11 -O3 -funroll-loops -march=native -ffast-math -pthread -w \
 *          -I runtime harness/bench_v129_wide_step.c -o build/bench_v129_wide_step -lm
 * Run:   KERNA_THREADS=1 build/bench_v129_wide_step <T> <reps>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

#define STEP_V0(DH, W)                                                                    \
    do {                                                                                  \
        __m512 pA[W], pB[W], rA[W], rB[W];                                                \
        for (int w = 0; w < W; ++w) {                                                     \
            pA[w] = _mm512_setzero_ps(); pB[w] = _mm512_setzero_ps();                     \
            rA[w] = _mm512_setzero_ps(); rB[w] = _mm512_setzero_ps();                     \
        }                                                                                 \
        for (int i = 0; i < DH; i += 2) {                                                 \
            __m512 b0 = _mm512_set1_ps(BK[(size_t)b * DH + i]);                           \
            __m512 q0 = _mm512_set1_ps(QA[(size_t)b * DH + i]);                           \
            __m512 b1 = _mm512_set1_ps(BK[(size_t)b * DH + i + 1]);                       \
            __m512 q1 = _mm512_set1_ps(QA[(size_t)b * DH + i + 1]);                       \
            const float *s0p = S + (size_t)i * DH;                                        \
            const float *s1p = S + (size_t)(i + 1) * DH;                                  \
            for (int w = 0; w < W; ++w) {                                                 \
                __m512 v0 = _mm512_loadu_ps(s0p + w * 16);                                \
                __m512 v1 = _mm512_loadu_ps(s1p + w * 16);                                \
                pA[w] = _mm512_fmadd_ps(b0, v0, pA[w]);                                   \
                rA[w] = _mm512_fmadd_ps(q0, v0, rA[w]);                                   \
                pB[w] = _mm512_fmadd_ps(b1, v1, pB[w]);                                   \
                rB[w] = _mm512_fmadd_ps(q1, v1, rB[w]);                                   \
            }                                                                             \
        }                                                                                 \
        __m512 qkv = _mm512_set1_ps(QK[b]);                                               \
        float ms = 0.0f;                                                                  \
        for (int w = 0; w < W; ++w) {                                                     \
            pA[w] = _mm512_add_ps(pA[w], pB[w]);                                          \
            rA[w] = _mm512_add_ps(rA[w], rB[w]);                                          \
            rB[w] = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * DH + w * 16), pA[w]);  \
            pB[w] = _mm512_fmadd_ps(qkv, rB[w], rA[w]);                                   \
            ms += _mm512_reduce_add_ps(_mm512_mul_ps(pB[w], pB[w]));                      \
        }                                                                                 \
        ms = ms / (float)DH + KERNA_RMS_EPS;                                              \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                              \
        for (int w = 0; w < W; ++w)                                                       \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * DH + w * 16,        \
                             _mm512_mul_ps(pB[w], rv));                                   \
        for (int i = 0; i < DH; ++i) {                                                    \
            __m512 ai = _mm512_set1_ps(AA[(size_t)b * DH + i]);                           \
            __m512 ki = _mm512_set1_ps(KH[(size_t)b * DH + i]);                           \
            float *srow = S + (size_t)i * DH;                                             \
            for (int w = 0; w < W; ++w)                                                   \
                _mm512_storeu_ps(srow + w * 16,                                           \
                    _mm512_fmadd_ps(ki, rB[w], _mm512_mul_ps(_mm512_loadu_ps(srow + w * 16), ai))); \
        }                                                                                 \
    } while (0)

/* V1: pass1 4-row unroll (i += 4), pass2 2-row unroll (i += 2). Same math; the
 * row-pair sums are combined as ((p0+p1)+(p2+p3)) to keep the reduction tree
 * close to V0's ((A even)+(B odd)). */
#define STEP_V1(DH, W)                                                                    \
    do {                                                                                  \
        __m512 p0[W], p1[W], p2[W], p3[W], r0[W], r1[W], r2[W], r3[W];                    \
        for (int w = 0; w < W; ++w) {                                                     \
            p0[w] = _mm512_setzero_ps(); p1[w] = _mm512_setzero_ps();                     \
            p2[w] = _mm512_setzero_ps(); p3[w] = _mm512_setzero_ps();                     \
            r0[w] = _mm512_setzero_ps(); r1[w] = _mm512_setzero_ps();                     \
            r2[w] = _mm512_setzero_ps(); r3[w] = _mm512_setzero_ps();                     \
        }                                                                                 \
        for (int i = 0; i < DH; i += 4) {                                                 \
            __m512 b0 = _mm512_set1_ps(BK[(size_t)b * DH + i]);                           \
            __m512 q0 = _mm512_set1_ps(QA[(size_t)b * DH + i]);                           \
            __m512 b1 = _mm512_set1_ps(BK[(size_t)b * DH + i + 1]);                       \
            __m512 q1 = _mm512_set1_ps(QA[(size_t)b * DH + i + 1]);                       \
            __m512 b2 = _mm512_set1_ps(BK[(size_t)b * DH + i + 2]);                       \
            __m512 q2 = _mm512_set1_ps(QA[(size_t)b * DH + i + 2]);                       \
            __m512 b3 = _mm512_set1_ps(BK[(size_t)b * DH + i + 3]);                       \
            __m512 q3 = _mm512_set1_ps(QA[(size_t)b * DH + i + 3]);                       \
            const float *s0p = S + (size_t)i * DH;                                        \
            const float *s1p = S + (size_t)(i + 1) * DH;                                  \
            const float *s2p = S + (size_t)(i + 2) * DH;                                  \
            const float *s3p = S + (size_t)(i + 3) * DH;                                  \
            for (int w = 0; w < W; ++w) {                                                 \
                __m512 v0 = _mm512_loadu_ps(s0p + w * 16);                                \
                __m512 v1 = _mm512_loadu_ps(s1p + w * 16);                                \
                __m512 v2 = _mm512_loadu_ps(s2p + w * 16);                                \
                __m512 v3 = _mm512_loadu_ps(s3p + w * 16);                                \
                p0[w] = _mm512_fmadd_ps(b0, v0, p0[w]);                                   \
                r0[w] = _mm512_fmadd_ps(q0, v0, r0[w]);                                   \
                p1[w] = _mm512_fmadd_ps(b1, v1, p1[w]);                                   \
                r1[w] = _mm512_fmadd_ps(q1, v1, r1[w]);                                   \
                p2[w] = _mm512_fmadd_ps(b2, v2, p2[w]);                                   \
                r2[w] = _mm512_fmadd_ps(q2, v2, r2[w]);                                   \
                p3[w] = _mm512_fmadd_ps(b3, v3, p3[w]);                                   \
                r3[w] = _mm512_fmadd_ps(q3, v3, r3[w]);                                   \
            }                                                                             \
        }                                                                                 \
        __m512 qkv = _mm512_set1_ps(QK[b]);                                               \
        float ms = 0.0f;                                                                  \
        for (int w = 0; w < W; ++w) {                                                     \
            __m512 pA = _mm512_add_ps(_mm512_add_ps(p0[w], p1[w]), _mm512_add_ps(p2[w], p3[w])); \
            __m512 rA = _mm512_add_ps(_mm512_add_ps(r0[w], r1[w]), _mm512_add_ps(r2[w], r3[w])); \
            __m512 rr = _mm512_sub_ps(_mm512_loadu_ps(WV + (size_t)b * DH + w * 16), pA); \
            __m512 pp = _mm512_fmadd_ps(qkv, rr, rA);                                     \
            r0[w] = rr; p0[w] = pp;                                                       \
            ms += _mm512_reduce_add_ps(_mm512_mul_ps(pp, pp));                            \
        }                                                                                 \
        ms = ms / (float)DH + KERNA_RMS_EPS;                                              \
        __m512 rv = kerna_gdn2_rsqrt512(_mm512_set1_ps(ms));                              \
        for (int w = 0; w < W; ++w)                                                       \
            _mm512_storeu_ps(out + (size_t)(t0 + b) * D + (size_t)h * DH + w * 16,        \
                             _mm512_mul_ps(p0[w], rv));                                   \
        for (int i = 0; i < DH; i += 2) {                                                 \
            __m512 a0 = _mm512_set1_ps(AA[(size_t)b * DH + i]);                           \
            __m512 k0 = _mm512_set1_ps(KH[(size_t)b * DH + i]);                           \
            __m512 a1 = _mm512_set1_ps(AA[(size_t)b * DH + i + 1]);                       \
            __m512 k1 = _mm512_set1_ps(KH[(size_t)b * DH + i + 1]);                       \
            float *sr0 = S + (size_t)i * DH;                                              \
            float *sr1 = S + (size_t)(i + 1) * DH;                                        \
            for (int w = 0; w < W; ++w) {                                                 \
                _mm512_storeu_ps(sr0 + w * 16,                                            \
                    _mm512_fmadd_ps(k0, r0[w], _mm512_mul_ps(_mm512_loadu_ps(sr0 + w * 16), a0))); \
                _mm512_storeu_ps(sr1 + w * 16,                                            \
                    _mm512_fmadd_ps(k1, r0[w], _mm512_mul_ps(_mm512_loadu_ps(sr1 + w * 16), a1))); \
            }                                                                             \
        }                                                                                 \
    } while (0)

#define MK_KERNEL(NAME, DH, W, STEP)                                                      \
static void NAME(const float *q, const float *k, const float *v,                          \
                 const float *eb, const float *ww, const float *wd,                       \
                 float *out, int T, int D, int H, int h, int chunk) {                     \
    float S[DH * DH];                                                                     \
    float QA[KERNA_GDN2_MAX_CHUNK * DH], KH[KERNA_GDN2_MAX_CHUNK * DH];                   \
    float BK[KERNA_GDN2_MAX_CHUNK * DH], AA[KERNA_GDN2_MAX_CHUNK * DH];                   \
    float WV[KERNA_GDN2_MAX_CHUNK * DH], QK[KERNA_GDN2_MAX_CHUNK];                        \
    memset(S, 0, sizeof(S));                                                              \
    const float scale = 1.0f / sqrtf((float)DH);                                          \
    for (int t0 = 0; t0 < T; t0 += chunk) {                                               \
        int nb = T - t0 < chunk ? T - t0 : chunk;                                         \
        kerna_gdn_v128_pre2_##DH(q, k, v, eb, ww, wd, QA, KH, BK, AA, WV, QK, t0, nb, D, h, scale); \
        for (int b = 0; b < nb; ++b) {                                                    \
            STEP(DH, W);                                                                  \
        }                                                                                 \
    }                                                                                     \
}

MK_KERNEL(k32_v0, 32, 2, STEP_V0)
MK_KERNEL(k32_v1, 32, 2, STEP_V1)
MK_KERNEL(k48_v0, 48, 3, STEP_V0)
MK_KERNEL(k48_v1, 48, 3, STEP_V1)
MK_KERNEL(k64_v0, 64, 4, STEP_V0)
MK_KERNEL(k64_v1, 64, 4, STEP_V1)

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    int T = argc > 1 ? atoi(argv[1]) : 128;
    int reps = argc > 2 ? atoi(argv[2]) : 41;
    KernaCtx ctx; kerna_ctx_init(&ctx, (size_t)(64u << 20));
    const int H = 4, D = 64;
    const int dhs[3] = {32, 48, 64}; /* D = H*dh handled below via Dloc */
    const int chunks[3] = {0, 0, 0};
    (void)chunks;
    for (int ai = 0; ai < 3; ++ai) {
        int dh = dhs[ai];
        int Dl = H * dh;
        float *q = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *k = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *v = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *eb = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *ww = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *wd = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *o0 = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        float *o1 = (float *)malloc(sizeof(float) * (size_t)T * Dl);
        uint32_t s = 12345u + (uint32_t)dh;
        for (size_t i = 0; i < (size_t)T * Dl; ++i) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            float u = (float)(s >> 8) * (1.0f / 16777216.0f);
            q[i] = (u * 2.0f - 1.0f) * 0.5f;
            s ^= s << 13; s ^= s >> 17; s ^= s << 5; u = (float)(s >> 8) * (1.0f / 16777216.0f);
            k[i] = (u * 2.0f - 1.0f) * 0.5f;
            s ^= s << 13; s ^= s >> 17; s ^= s << 5; u = (float)(s >> 8) * (1.0f / 16777216.0f);
            v[i] = (u * 2.0f - 1.0f) * 0.5f;
            s ^= s << 13; s ^= s >> 17; s ^= s << 5; u = (float)(s >> 8) * (1.0f / 16777216.0f);
            eb[i] = (u * 2.0f - 1.0f) * 0.5f;
            s ^= s << 13; s ^= s >> 17; s ^= s << 5; u = (float)(s >> 8) * (1.0f / 16777216.0f);
            ww[i] = (u * 2.0f - 1.0f) * 0.5f;
            s ^= s << 13; s ^= s >> 17; s ^= s << 5; u = (float)(s >> 8) * (1.0f / 16777216.0f);
            wd[i] = (u * 2.0f - 1.0f) * 0.5f;
        }
        void (*f0[3])(const float *, const float *, const float *, const float *, const float *, const float *, float *, int, int, int, int, int) = {k32_v0, k48_v0, k64_v0};
        void (*f1[3])(const float *, const float *, const float *, const float *, const float *, const float *, float *, int, int, int, int, int) = {k32_v1, k48_v1, k64_v1};
        /* warm + checksum */
        for (int h = 0; h < H; ++h) { f0[ai](q, k, v, eb, ww, wd, o0, T, Dl, H, h, KERNA_GDN2_MAX_CHUNK); f1[ai](q, k, v, eb, ww, wd, o1, T, Dl, H, h, KERNA_GDN2_MAX_CHUNK); }
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < (size_t)T * Dl; ++i) {
            double d = (double)o1[i] - (double)o0[i];
            num += d * d; den += (double)o0[i] * (double)o0[i];
            if (fabs(d) > mx) mx = fabs(d);
        }
        double rel = sqrt(num / (den + 1e-30));
        double t0s[64], t1s[64];
        int n = reps > 64 ? 64 : reps;
        double target = 300.0; /* us per sample */
        for (int r = 0; r < n; ++r) {
            double a = now_us(); int it = 0;
            do { for (int h = 0; h < H; ++h) f0[ai](q, k, v, eb, ww, wd, o0, T, Dl, H, h, KERNA_GDN2_MAX_CHUNK); ++it; } while (now_us() - a < target && it < 100000);
            double b = now_us(); int it1 = 0;
            do { for (int h = 0; h < H; ++h) f1[ai](q, k, v, eb, ww, wd, o1, T, Dl, H, h, KERNA_GDN2_MAX_CHUNK); ++it1; } while (now_us() - b < target && it1 < 100000);
            t0s[r] = (b - a) / it; t1s[r] = (now_us() - b) / it1;
        }
        qsort(t0s, n, sizeof(double), cmpd); qsort(t1s, n, sizeof(double), cmpd);
        printf("dh=%d T=%d  v0=%.1f us  v1=%.1f us  ratio(v0/v1)=%.3f  rel_l2=%.3e max_abs=%.3e\n",
               dh, T, t0s[n/2], t1s[n/2], t0s[n/2]/t1s[n/2], rel, mx);
        free(q); free(k); free(v); free(eb); free(ww); free(wd); free(o0); free(o1);
    }
    kerna_ctx_free(&ctx);
    return 0;
}
