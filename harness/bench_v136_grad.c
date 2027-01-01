/* Kerna v1.36.0 release benchmark: one cfdn_scan @grad arm per invocation.
 *
 * Compiled twice by harness/bench_v136_grad.py: against the v1.35.1 runtime
 * header (old scalar-double backward) and against the v1.36.0 header (AVX-512
 * double hot loops + 8-lane double sigmoid + cached gates + double state log
 * + ping-pong carry).  The driver alternates the two binaries for 15 paired
 * rounds at 1 thread and reports medians + paired ratios.
 *
 * Usage: bench_v136_grad T H dh inner_reps
 * Prints: V136B arm=.. T=.. H=.. dh=.. median_us=.. min_us=.. checksum=..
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
    const int D = H * dh;
    const size_t n = (size_t)T * D;
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 24);
    kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;   /* 1 thread */
    float *q = malloc(n * 4), *k = malloc(n * 4), *v = malloc(n * 4);
    float *eb = malloc(n * 4), *ww = malloc(n * 4), *wd = malloc(n * 4), *dy = malloc(n * 4);
    float *dq = calloc(n, 4), *dk = calloc(n, 4), *dv = calloc(n, 4);
    float *deb = calloc(n, 4), *dww = calloc(n, 4), *dwd = calloc(n, 4);
    float *th = malloc(H * 4), *u = malloc(H * dh * 4), *dth = calloc(H, 4), *du = calloc(H * dh, 4);
    for (size_t i = 0; i < n; ++i) {
        q[i] = frand(-0.4, 0.4); k[i] = frand(-0.4, 0.4); v[i] = frand(-0.4, 0.4);
        eb[i] = frand(-1, 1); ww[i] = frand(-1, 1); wd[i] = frand(-1, 1);
        dy[i] = frand(-0.2, 0.2);
    }
    for (int i = 0; i < H; ++i) {
        th[i] = frand(-3, 0);
        for (int j = 0; j < dh; ++j) u[i * dh + j] = frand(-1, 1);
    }
    KernaTensor tq = mk(q, T, D), tk = mk(k, T, D), tv = mk(v, T, D);
    KernaTensor te = mk(eb, T, D), tw = mk(ww, T, D), td = mk(wd, T, D), tdy = mk(dy, T, D);
    KernaTensor Tdq = mk(dq, T, D), Tdk = mk(dk, T, D), Tdv = mk(dv, T, D);
    KernaTensor Tdeb = mk(deb, T, D), Tdww = mk(dww, T, D), Tdwd = mk(dwd, T, D);
    KernaTensor Tth = mk(th, H, 1), Tu = mk(u, H, dh), Tdth = mk(dth, H, 1), Tdu = mk(du, H, dh);
    for (int w = 0; w < 3; ++w)
        kerna_grad_cfdn_scan(&ctx, &Tdq, &Tdk, &Tdv, &Tdeb, &Tdww, &Tdwd, &Tdth, &Tdu,
                             &tdy, &tq, &tk, &tv, &te, &tw, &td, &Tth, &Tu, H);
    double us[256];
    if (reps > 256) return 2;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_us();
        kerna_grad_cfdn_scan(&ctx, &Tdq, &Tdk, &Tdv, &Tdeb, &Tdww, &Tdwd, &Tdth, &Tdu,
                             &tdy, &tq, &tk, &tv, &te, &tw, &td, &Tth, &Tu, H);
        us[r] = now_us() - t0;
    }
    /* checksum over all 8 gradient outputs (detects a wrong/empty kernel) */
    double sum = 0.0;
    double *chk = (double *)0; (void)chk;
    for (size_t i = 0; i < n; ++i)
        sum += (double)dq[i] * (1.0 + 1e-3 * (double)(i & 7)) + (double)dk[i] + (double)dv[i] + (double)deb[i] + (double)dww[i] + (double)dwd[i];
    for (int i = 0; i < H; ++i) sum += (double)dth[i] * 1e3;
    for (int i = 0; i < H * dh; ++i) sum += (double)du[i] * 1e3;
    printf("V136B arm=dh%d_T%d_H%d T=%d H=%d dh=%d median_us=%.3f min_us=%.3f checksum=%.12g\n",
           dh, T, H, T, H, dh, median_d(us, reps), us[0], sum);
    return 0;
}
