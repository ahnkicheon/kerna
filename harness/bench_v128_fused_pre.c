/* v1.28.0 release benchmark (Part 1): fused batch precompute for the
 * decay-folded GDN scan kernels.
 *
 * Interleaved in-process paired benchmark of the SAME binary:
 *   old = frozen v1.27.0 kernels   (kerna_gdn_v127_force(1))
 *   new = v1.28.0 fused precompute (kerna_gdn_v127_force(0))
 * alternating per pair inside one process (same core, same stack layout) so
 * host drift and process-level noise hit both arms equally.
 *
 * Arms: op {gdn2, gdn1} x dh {16,32,48,64} x T {16,64,128,256} = 32 arms
 * (dh=16 H=4 D=64; dh=32 H=2 D=64; dh=48 H=2 D=96; dh=64 H=1 D=64), 1 thread.
 * Emits one JSON object on stdout.
 *
 * argv: [pairs] [target_us] [sub_samples]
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

static double g_target_us = 200.0;
static int g_sub = 3;

static uint32_t rng_state = 0x1280C0DEu;
static uint32_t u32rand(void) { uint32_t s = rng_state; s ^= s << 13; s ^= s >> 17; s ^= s << 5; rng_state = s; return s; }
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }
static double now_us(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3; }
static double loadavg_1m(void) { FILE *f = fopen("/proc/loadavg", "r"); double a = -1.0; if (f) { if (fscanf(f, "%lf", &a) != 1) a = -1.0; fclose(f); } return a; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

typedef struct { KernaCtx *ctx; int T, H, dh, D; float *q, *k, *v, *eb, *ww, *wd, *out, *gb, *ga; KernaTensor tq, tk, tv, teb, tww, twd, to, tgb, tga; } Arm;

static void run_gdn2(void *p) { Arm *a = (Arm *)p; kerna_gdn2_scan(a->ctx, &a->to, &a->tq, &a->tk, &a->tv, &a->teb, &a->tww, &a->twd, a->H); }
static void run_gdn1(void *p) { Arm *a = (Arm *)p; kerna_gdn_scan(a->ctx, &a->to, &a->tq, &a->tk, &a->tv, &a->tgb, &a->tga); }

static double timeit(void (*fn)(void *), void *arg) {
    double tw = now_us(); int wn = 0;
    while (now_us() - tw < g_target_us * 0.5 && wn < 1000000) { fn(arg); ++wn; }
    double t0 = now_us(); fn(arg); double once = now_us() - t0;
    if (once < 0.05) once = 0.05;
    int inner = (int)ceil(g_target_us / once);
    if (inner < 1) inner = 1;
    if (inner > 200000) inner = 200000;
    double s[8];
    for (int t = 0; t < g_sub; ++t) { double a = now_us(); for (int r = 0; r < inner; ++r) fn(arg); s[t] = (now_us() - a) / (double)inner; }
    qsort(s, (size_t)g_sub, sizeof(double), cmp_d);
    return s[g_sub / 2];
}

static float *xalloc(size_t n) { float *p = (float *)malloc(sizeof(float) * (n ? n : 1)); if (!p) { fprintf(stderr, "OOM\n"); exit(2); } return p; }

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
        a->q[i] = (float)(urand() * 0.8 - 0.4); a->k[i] = (float)(urand() * 0.8 - 0.4);
        a->v[i] = (float)(urand() * 0.8 - 0.4); a->eb[i] = (float)(urand() - 0.5);
        a->ww[i] = (float)(urand() - 0.5); a->wd[i] = (float)(urand() - 0.5);
    }
    for (int i = 0; i < T * H; ++i) { a->gb[i] = (float)(urand() - 0.5); a->ga[i] = (float)(urand() - 0.5); }
    a->tq = (KernaTensor){a->q, T, D, T * D}; a->tk = a->tq; a->tv = a->tq;
    a->teb = a->tq; a->tww = a->tq; a->twd = a->tq; a->to = a->tq;
    a->tk.d = a->k; a->tv.d = a->v; a->teb.d = a->eb; a->tww.d = a->ww; a->twd.d = a->wd; a->to.d = a->out;
    a->tgb = (KernaTensor){a->gb, T, H, T * H}; a->tga = a->tgb; a->tga.d = a->ga;
}
static void arm_free(Arm *a) {
    free(a->q); free(a->k); free(a->v); free(a->eb); free(a->ww); free(a->wd);
    free(a->out); free(a->gb); free(a->ga);
}

int main(int argc, char **argv) {
    int pairs = (argc > 1) ? atoi(argv[1]) : 15;
    if (argc > 2) g_target_us = atof(argv[2]);
    if (argc > 3) g_sub = atoi(argv[3]);
    if (pairs < 3) pairs = 3;
    if (pairs > 63) pairs = 63;
    if (g_sub < 1) g_sub = 1;
    KernaCtx ctx;
    kerna_ctx_init(&ctx, (size_t)1 << 20);
    const int dhs[4] = {16, 32, 48, 64};
    const int ts[4] = {16, 64, 128, 256};
    double la0 = loadavg_1m();
    printf("{\"pairs\":%d,\"sub\":%d,\"target_us\":%.1f,\"loadavg_start\":%.2f,\"arms\":[", pairs, g_sub, g_target_us, la0);
    int first = 1;
    for (int op = 0; op < 2; ++op) {
        for (int di = 0; di < 4; ++di) {
            for (int ti = 0; ti < 4; ++ti) {
                Arm a;
                const int dh = dhs[di], T = ts[ti];
                arm_init(&a, &ctx, dh, T, (uint32_t)(0x2000 + op * 4096 + di * 256 + ti * 17));
                void (*fn)(void *) = (op == 0) ? run_gdn2 : run_gdn1;
                kerna_gdn_v127_force(1); timeit(fn, &a);
                kerna_gdn_v127_force(0); timeit(fn, &a);
                double oldu[64], newu[64], ratios[64], chk_old = 0, chk_new = 0;
                for (int r = 0; r < pairs; ++r) {
                    int order = r & 1;
                    double t_old, t_new;
                    if (order == 0) {
                        kerna_gdn_v127_force(1); t_old = timeit(fn, &a);
                        kerna_gdn_v127_force(0); t_new = timeit(fn, &a);
                    } else {
                        kerna_gdn_v127_force(0); t_new = timeit(fn, &a);
                        kerna_gdn_v127_force(1); t_old = timeit(fn, &a);
                    }
                    oldu[r] = t_old; newu[r] = t_new; ratios[r] = t_old / t_new;
                }
                kerna_gdn_v127_force(1); fn(&a); chk_old = (double)a.out[0] + (double)a.out[T * a.D / 2] + (double)a.out[T * a.D - 1];
                kerna_gdn_v127_force(0); fn(&a); chk_new = (double)a.out[0] + (double)a.out[T * a.D / 2] + (double)a.out[T * a.D - 1];
                double ro[64], rn[64];
                memcpy(ro, oldu, sizeof(double) * (size_t)pairs); memcpy(rn, newu, sizeof(double) * (size_t)pairs);
                qsort(ro, (size_t)pairs, sizeof(double), cmp_d);
                qsort(rn, (size_t)pairs, sizeof(double), cmp_d);
                qsort(ratios, (size_t)pairs, sizeof(double), cmp_d);
                if (!first) printf(",");
                first = 0;
                printf("{\"op\":\"%s\",\"dh\":%d,\"T\":%d,\"H\":%d,\"old_us\":%.4f,\"new_us\":%.4f,"
                       "\"ratio_median\":%.5f,\"ratio_min\":%.5f,\"ratio_max\":%.5f,"
                       "\"chk_old\":%.8g,\"chk_new\":%.8g,\"chk_diff\":%.3g}",
                       op == 0 ? "gdn2" : "gdn1", dh, T, a.H, ro[pairs / 2], rn[pairs / 2],
                       ratios[pairs / 2], ratios[0], ratios[pairs - 1], chk_old, chk_new, fabs(chk_old - chk_new));
                fflush(stdout);
                arm_free(&a);
            }
        }
    }
    printf("],\"loadavg_end\":%.2f}\n", loadavg_1m());
    return 0;
}
