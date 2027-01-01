/* Kerna v1.37.0 release benchmark: one forward cfdn_scan vs gdn2_scan arm.
 *
 * Compiled twice by harness/bench_v137_cfdn.py: against the v1.36.0 runtime
 * headers (git show v1.36.0:runtime/...) and against the current (v1.37.0)
 * runtime.  Each invocation measures, in the same process and 1 thread, the
 * paired interleaved median of kerna_cfdn_scan and kerna_gdn2_scan on the
 * same random inputs/gates (15 inner reps, alternating order).  The driver
 * then alternates the two binaries for 15 outer paired rounds per arm.
 *
 * Usage: bench_v137_cfdn T H dh inner_reps
 * Prints: V137B arm=.. T=.. H=.. dh=.. cfdn_us=.. gdn2_us=.. ratio=.. checksum=..
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static uint32_t rs = 20270101u;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static float frand(double a, double b) { return (float)(a + (b - a) * u01()); }
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols; return t;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; ++i) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s T H dh inner_reps\n", argv[0]); return 2; }
    const int T = atoi(argv[1]), H = atoi(argv[2]), dh = atoi(argv[3]);
    const int reps = atoi(argv[4]);
    if (reps > 256 || reps < 1) return 2;
    const int D = H * dh;
    const size_t n = (size_t)T * D;
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;   /* 1 thread */
    float *q = malloc(n * 4), *k = malloc(n * 4), *v = malloc(n * 4);
    float *eb = malloc(n * 4), *ww = malloc(n * 4), *wd = malloc(n * 4);
    float *th = malloc(H * 4), *u = malloc(H * dh * 4);
    float *oc = calloc(n, 4), *og = calloc(n, 4);
    for (size_t i = 0; i < n; ++i) {
        q[i] = frand(-0.4, 0.4); k[i] = frand(-0.4, 0.4); v[i] = frand(-0.4, 0.4);
        eb[i] = frand(-1, 1); ww[i] = frand(-1, 1); wd[i] = frand(-1, 1);
    }
    for (int i = 0; i < H; ++i) {
        th[i] = frand(-3, 0);
        for (int j = 0; j < dh; ++j) u[i * dh + j] = frand(-1, 1);
    }
    KernaTensor tq = mk(q, T, D), tk = mk(k, T, D), tv = mk(v, T, D);
    KernaTensor te = mk(eb, T, D), tw = mk(ww, T, D), td = mk(wd, T, D);
    KernaTensor Tth = mk(th, H, 1), Tu = mk(u, H, dh);
    KernaTensor toc = mk(oc, T, D), tog = mk(og, T, D);
    for (int w = 0; w < 3; ++w) {
        kerna_cfdn_scan(&ctx, &toc, &tq, &tk, &tv, &te, &tw, &td, &Tth, &Tu, H);
        kerna_gdn2_scan(&ctx, &tog, &tq, &tk, &tv, &te, &tw, &td, H);
    }
    double tc[256], tg[256];
    for (int r = 0; r < reps; ++r) {
        double t0, t1, t2;
        if (r & 1) {
            t0 = now_us();
            kerna_gdn2_scan(&ctx, &tog, &tq, &tk, &tv, &te, &tw, &td, H);
            t1 = now_us();
            kerna_cfdn_scan(&ctx, &toc, &tq, &tk, &tv, &te, &tw, &td, &Tth, &Tu, H);
            t2 = now_us();
            tg[r] = t1 - t0; tc[r] = t2 - t1;
        } else {
            t0 = now_us();
            kerna_cfdn_scan(&ctx, &toc, &tq, &tk, &tv, &te, &tw, &td, &Tth, &Tu, H);
            t1 = now_us();
            kerna_gdn2_scan(&ctx, &tog, &tq, &tk, &tv, &te, &tw, &td, H);
            t2 = now_us();
            tc[r] = t1 - t0; tg[r] = t2 - t1;
        }
    }
    double sum = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += (double)oc[i] * (1.0 + 1e-3 * (double)(i & 7));
        sq += (double)oc[i] * (double)oc[i];
    }
    const double mc = median_d(tc, reps), mg = median_d(tg, reps);
    printf("V137B arm=dh%d_T%d_H%d T=%d H=%d dh=%d cfdn_us=%.3f gdn2_us=%.3f ratio=%.4f checksum=%.12g sumsq=%.12g\n",
           dh, T, H, T, H, dh, mc, mg, mc / mg, sum, sq);
    return 0;
}
