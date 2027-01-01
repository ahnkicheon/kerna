/* v1.27.0 benchmark raw program: decay-folded 2-pass GDN scan kernels
 * (runtime/kerna.h, v1.27.0 default) against the frozen v1.26.0 kernels
 * (KERNA_GDN_V126=1) of the SAME binary, for BOTH gdn2_scan and gdn_scan.
 * Emits one JSON object on stdout; the runner (harness/bench_v127_gdn_fold.py)
 * alternates the two modes per round and pairs the medians.
 *
 * Arms: op {gdn2, gdn1} x dh {16,32,48,64} x T {16,64,128,256} = 32 arms.
 *   dh=16 H=4 (D=64), dh=32 H=2 (D=64), dh=48 H=2 (D=96), dh=64 H=1 (D=64).
 *
 * Per arm (timeit: 3 warmup + trials samples, target us/sample):
 *   <op>_<dh>_<T>_us         median us per kerna_gdn2_scan / kerna_gdn_scan call
 *   <op>_<dh>_<T>_chk        checksum (sum of 3 output elements) for cross-mode parity
 *
 * argv: [trials] [target_us] [order_flip]
 *   order_flip is recorded only (the driver flips the process order each round).
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static int g_trials = 7;
static double g_target_us = 300.0;

static uint32_t rng_state = 0x1270C0DEu;
static uint32_t u32rand(void) {
    uint32_t s = rng_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    rng_state = s;
    return s;
}
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}
static double loadavg_1m(void) {
    FILE *f = fopen("/proc/loadavg", "r");
    double a = -1.0;
    if (f) { if (fscanf(f, "%lf", &a) != 1) a = -1.0; fclose(f); }
    return a;
}
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef struct { KernaCtx *ctx; int T, H, dh, D; float *q, *k, *v, *eb, *ww, *wd, *out, *gb, *ga; KernaTensor tq, tk, tv, teb, tww, twd, to, tgb, tga; } Arm;

static void run_gdn2(void *p) {
    Arm *a = (Arm *)p;
    kerna_gdn2_scan(a->ctx, &a->to, &a->tq, &a->tk, &a->tv, &a->teb, &a->tww, &a->twd, a->H);
}
static void run_gdn1(void *p) {
    Arm *a = (Arm *)p;
    kerna_gdn_scan(a->ctx, &a->to, &a->tq, &a->tk, &a->tv, &a->tgb, &a->tga);
}

static double timeit(void (*fn)(void *), void *arg) {
    /* steady-state warmup: run for ~half the sample window (also ramps the CPU) */
    double tw = now_us();
    int wn = 0;
    while (now_us() - tw < g_target_us * 0.5 && wn < 1000000) { fn(arg); ++wn; }
    double t0 = now_us();
    fn(arg);
    double once = now_us() - t0;
    if (once < 0.05) once = 0.05;
    int inner = (int)ceil(g_target_us / once);
    if (inner < 1) inner = 1;
    if (inner > 200000) inner = 200000;
    double samples[64];
    int T = g_trials;
    if (T < 2) T = 2;
    if (T > 64) T = 64;
    for (int t = 0; t < T; ++t) {
        double s = now_us();
        for (int r = 0; r < inner; ++r) fn(arg);
        samples[t] = (now_us() - s) / (double)inner;
    }
    qsort(samples, (size_t)T, sizeof(double), cmp_d);
    return samples[T / 2];
}

static float *xalloc(size_t n) {
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (!p) { fprintf(stderr, "OOM\n"); exit(2); }
    return p;
}
static void arm_init(Arm *a, KernaCtx *ctx, int dh, int T, uint32_t seed) {
    memset(a, 0, sizeof(*a));
    a->ctx = ctx; a->dh = dh; a->T = T;
    a->H = (dh == 16) ? 4 : (dh == 32) ? 2 : (dh == 48) ? 2 : 1;
    a->D = a->H * dh;
    const int D = a->D, H = a->H;
    rng_state = seed | 1u;
    a->q = xalloc((size_t)T * D); a->k = xalloc((size_t)T * D); a->v = xalloc((size_t)T * D);
    a->eb = xalloc((size_t)T * D); a->ww = xalloc((size_t)T * D); a->wd = xalloc((size_t)T * D);
    a->out = xalloc((size_t)T * D);
    a->gb = xalloc((size_t)T * H); a->ga = xalloc((size_t)T * H);
    for (int i = 0; i < T * D; ++i) {
        a->q[i] = (float)(urand() * 0.8 - 0.4);
        a->k[i] = (float)(urand() * 0.8 - 0.4);
        a->v[i] = (float)(urand() * 0.8 - 0.4);
        a->eb[i] = (float)(urand() - 0.5);
        a->ww[i] = (float)(urand() - 0.5);
        a->wd[i] = (float)(urand() - 0.5);
    }
    for (int i = 0; i < T * H; ++i) {
        a->gb[i] = (float)(urand() - 0.5);
        a->ga[i] = (float)(urand() - 0.5);
    }
    a->tq = (KernaTensor){a->q, T, D, T * D}; a->tk = a->tq; a->tv = a->tq;
    a->teb = a->tq; a->tww = a->tq; a->twd = a->tq; a->to = a->tq;
    a->tq.d = a->q; a->tk.d = a->k; a->tv.d = a->v;
    a->teb.d = a->eb; a->tww.d = a->ww; a->twd.d = a->wd; a->to.d = a->out;
    a->tgb = (KernaTensor){a->gb, T, H, T * H}; a->tga = a->tgb;
    a->tgb.d = a->gb; a->tga.d = a->ga;
}
static void arm_free(Arm *a) {
    free(a->q); free(a->k); free(a->v); free(a->eb); free(a->ww); free(a->wd);
    free(a->out); free(a->gb); free(a->ga);
}

int main(int argc, char **argv) {
    if (argc > 1) g_trials = atoi(argv[1]);
    if (argc > 2) g_target_us = atof(argv[2]);
    int order_flip = (argc > 3) ? atoi(argv[3]) : 0;
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 20);
    const int dhs[4] = {16, 32, 48, 64};
    const int ts[4] = {16, 64, 128, 256};
    const char *cpu = "unknown";
    {
        FILE *f = fopen("/proc/cpuinfo", "r");
        if (f) {
            char line[512];
            static char model[256];
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, "model name", 10) == 0) {
                    char *c = strchr(line, ':');
                    if (c) { c += 1; while (*c == ' ') ++c; strncpy(model, c, sizeof(model) - 1); model[sizeof(model) - 1] = 0; char *nl = strchr(model, '\n'); if (nl) *nl = 0; cpu = model; }
                    break;
                }
            }
            fclose(f);
        }
    }
    double la0 = loadavg_1m();
    printf("{\"order_flip\":%d,\"trials\":%d,\"target_us\":%.1f,\"loadavg_start\":%.2f,\"cpu\":\"%s\",\"arms\":[",
           order_flip, g_trials, g_target_us, la0, cpu);
    int first = 1;
    for (int op = 0; op < 2; ++op) {
        for (int di = 0; di < 4; ++di) {
            for (int ti = 0; ti < 4; ++ti) {
                Arm a;
                const int dh = dhs[di], T = ts[ti];
                arm_init(&a, &ctx, dh, T, (uint32_t)(0x1000 + op * 4096 + di * 256 + ti * 17));
                double u2 = 0.0, u1 = 0.0;
                if (op == 0) u2 = timeit(run_gdn2, &a);
                else u1 = timeit(run_gdn1, &a);
                double chk = (double)a.out[0] + (double)a.out[T * a.D / 2] + (double)a.out[T * a.D - 1];
                if (!first) printf(",");
                first = 0;
                if (op == 0)
                    printf("{\"op\":\"gdn2\",\"dh\":%d,\"T\":%d,\"H\":%d,\"us\":%.4f,\"chk\":%.7g}",
                           dh, T, a.H, u2, chk);
                else
                    printf("{\"op\":\"gdn1\",\"dh\":%d,\"T\":%d,\"H\":%d,\"us\":%.4f,\"chk\":%.7g}",
                           dh, T, a.H, u1, chk);
                (void)u1; (void)u2;
                arm_free(&a);
            }
        }
    }
    double la1 = loadavg_1m();
    printf("],\"loadavg_end\":%.2f}\n", la1);
    return 0;
}
