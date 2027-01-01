/* v1.25.0 benchmark raw program: TreeWY dh-dependent topology cutoff + star
 * rule + masked-tail AVX-512 f32 kernel (runtime/kerna_treewy.h) against the
 * v1.4.0 snapshot-stack gdn_verify_tree, compiled BOTH against the v1.24.0
 * runtime (baseline, exported from the git tag by
 * harness/bench_v125_treewy_cutoff.py) and against the v1.25.0 tree.  Emits
 * one JSON object on stdout; the runner pairs the rounds.
 *
 * Per arm (shape x dh, H=4, non-zero random state0):
 *   - treewy_verify_us       kerna_treewy_state_verify (AVX-512 kernel)
 *   - treewy_scalar_us       scalar template kerna_treewy_f32_verify
 *   - snapshot_verify_us     kerna_gdn_verify_tree (v1.4.0 snapshot-stack)
 *   - commit_us              kerna_treewy_state_commit (accepted = last node)
 *   - commit_scalar_us       scalar template kerna_treewy_f32_commit
 *   - dispatcher_auto_us     kerna_gdn_verify_tree_wy (auto, env unset)
 *   - dispatcher_path        "treewy" / "snapshot" (the path that actually ran)
 *   - treewy_vs_snapshot_rel rel L2 of the RMSNorm'ed outputs
 *   - avx_vs_scalar_rel / commit avx-vs-scalar rel
 *   - mean_depth / max_depth / sum_depth (topology stats, both runtimes)
 *   - loadavg_1m             /proc/loadavg at the arm
 *
 * argv: [trials] [target_trial_us]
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
#include <unistd.h>
#include "kerna.h"

static int g_trials = 11;
static double g_target_us = 8000.0;

static uint32_t rng_state = 0xB3C4D5E6u;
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
typedef struct { double median_us; double min_us; double loadavg; int inner; } TimeStat;
static TimeStat timeit(void (*fn)(void *), void *arg) {
    TimeStat ts; ts.median_us = 0; ts.min_us = 0; ts.inner = 0; ts.loadavg = -1.0;
    for (int w = 0; w < 3; ++w) fn(arg);
    double t0 = now_us();
    fn(arg);
    double once = now_us() - t0;
    if (once < 0.2) once = 0.2;
    int inner = (int)ceil(g_target_us / once);
    if (inner < 1) inner = 1;
    if (inner > 200000) inner = 200000;
    double samples[64];
    int T = g_trials;
    if (T < 2) T = 2;
    if (T > 64) T = 64;
    ts.loadavg = loadavg_1m();
    for (int t = 0; t < T; ++t) {
        double s = now_us();
        for (int r = 0; r < inner; ++r) fn(arg);
        samples[t] = (now_us() - s) / (double)inner;
    }
    qsort(samples, (size_t)T, sizeof(double), cmp_d);
    ts.median_us = samples[T / 2];
    ts.min_us = samples[0];
    ts.inner = inner;
    return ts;
}

#define MAXN 320
typedef struct {
    const char *name;
    int N;
    int par[MAXN];
} Shape;

static int build_bary(int *par, int depth, int branch) {
    int N = 1, front[MAXN], nf = 1;
    par[0] = -1; front[0] = 0;
    for (int lv = 0; lv < depth; ++lv) {
        int nxt[MAXN], nn = 0;
        for (int f = 0; f < nf; ++f)
            for (int b = 0; b < branch; ++b) { par[N] = front[f]; nxt[nn++] = N++; }
        memcpy(front, nxt, sizeof(int) * (size_t)nn);
        nf = nn;
    }
    return N;
}
static int build_chain(int *par, int N) { par[0] = -1; for (int i = 1; i < N; ++i) par[i] = i - 1; return N; }
static int build_star(int *par, int N) { par[0] = -1; for (int i = 1; i < N; ++i) par[i] = 0; return N; }
static int build_ladder(int *par, int N) {
    int h = N / 2;
    build_chain(par, h);
    for (int i = 0; i < N - h; ++i) par[h + i] = i;
    return N;
}
static int build_forest15(int *par) {
    static const int p[15] = {-1, 0, 0, 1, 1, 2, 2, -1, 7, 7, 8, 8, 9, 9, 0};
    memcpy(par, p, sizeof(p));
    return 15;
}

typedef struct { int shape; int dh; const char *group; } ArmSpec;
static Shape g_shapes[16];
static int g_nshapes = 0;
static Shape *add_shape(const char *nm) {
    Shape *s = &g_shapes[g_nshapes++];
    memset(s, 0, sizeof(*s));
    s->name = nm;
    return s;
}
/* fixed shape order:
 * 0 star32, 1 binary_d3, 2 forest15, 3 binary_d5, 4 quad_d3, 5 ladder48,
 * 6 chain32, 7 chain37, 8 chain40, 9 chain48, 10 chain64, 11 chain96 */
static void init_shapes(void) {
    Shape *s;
    s = add_shape("star32");   s->N = build_star(s->par, 32);
    s = add_shape("binary_d3"); s->N = build_bary(s->par, 3, 2);
    s = add_shape("forest15"); s->N = build_forest15(s->par);
    s = add_shape("binary_d5"); s->N = build_bary(s->par, 5, 2);
    s = add_shape("quad_d3");  s->N = build_bary(s->par, 3, 4);
    s = add_shape("ladder48"); s->N = build_ladder(s->par, 48);
    s = add_shape("chain32");  s->N = build_chain(s->par, 32);
    s = add_shape("chain37");  s->N = build_chain(s->par, 37);
    s = add_shape("chain40");  s->N = build_chain(s->par, 40);
    s = add_shape("chain48");  s->N = build_chain(s->par, 48);
    s = add_shape("chain64");  s->N = build_chain(s->par, 64);
    s = add_shape("chain96");  s->N = build_chain(s->par, 96);
}
static const ArmSpec g_arms[] = {
    /* dh=8/16 star region + dh=12/20/24/28/36/40/44/52/56/60 scalar-snapshot dh + dh 32/48/64 vectorized */
    {0, 8, "star_dh16"}, {0, 16, "star_dh16"}, {0, 32, "main"},
    {1, 8, "main"}, {1, 12, "odd_dh"}, {1, 16, "main"},
    {2, 16, "star_dh16"}, {2, 24, "odd_dh"},
    {3, 12, "odd_dh"}, {3, 20, "odd_dh"}, {3, 24, "odd_dh"}, {3, 32, "main"}, {3, 48, "main"}, {3, 64, "main"},
    {4, 16, "main"}, {4, 24, "odd_dh"}, {4, 44, "odd_dh"},
    {5, 24, "odd_dh"}, {5, 48, "main"},
    {6, 8, "main"}, {6, 16, "main"}, {6, 24, "odd_dh"}, {6, 32, "main"}, {6, 48, "main"}, {6, 64, "main"},
    {7, 32, "boundary"},
    {8, 32, "boundary"}, {8, 64, "boundary"},
    {9, 24, "odd_dh"}, {9, 32, "boundary"}, {9, 48, "boundary"}, {9, 64, "boundary"},
    {10, 24, "odd_dh"},
    {11, 24, "odd_dh"}, {11, 36, "odd_dh"},
};
#define NARMS ((int)(sizeof(g_arms) / sizeof(g_arms[0])))

typedef struct {
    int N, H, dh, nn, D;
    float *q, *k, *v, *wb, *wa, *par, *s0;
    float *out_tw, *out_sn, *S_out;
    float *out_sc, *U_sc, *K_sc;
    double *g_sc;
    KernaTensor tq, tk, tv, twb, twa, tpar, ts0, tout_tw, tout_sn, tS;
    KernaTreeWYState st;
    int dispatch_path;
} Arm;

static KernaTensor mkt(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}
static float *xalloc(size_t n) {
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (!p) { fprintf(stderr, "OOM\n"); exit(2); }
    return p;
}
static void arm_init(Arm *a, const Shape *sh, int H, int dh, uint32_t seed) {
    memset(a, 0, sizeof(*a));
    int N = sh->N, D = H * dh, nn = dh * dh;
    a->N = N; a->H = H; a->dh = dh; a->nn = nn; a->D = D;
    rng_state = seed | 1u;
    a->q = xalloc((size_t)N * D); a->k = xalloc((size_t)N * D); a->v = xalloc((size_t)N * D);
    a->wb = xalloc((size_t)N * H); a->wa = xalloc((size_t)N * H);
    a->par = xalloc((size_t)N); a->s0 = xalloc((size_t)H * nn);
    for (int i = 0; i < N * D; ++i) {
        a->q[i] = (float)(urand() * 2.0 - 1.0);
        a->k[i] = (float)(urand() * 2.0 - 1.0);
        a->v[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
    }
    for (int i = 0; i < N * H; ++i) {
        a->wa[i] = (float)(-1.0 + 3.0 * urand());
        a->wb[i] = (float)(urand() * 4.0 - 2.0);
    }
    for (int i = 0; i < N; ++i) a->par[i] = (float)sh->par[i];
    for (int i = 0; i < H * nn; ++i) a->s0[i] = (float)((urand() * 2.0 - 1.0) * 0.1);
    a->out_tw = xalloc((size_t)N * D); a->out_sn = xalloc((size_t)N * D);
    a->S_out = xalloc((size_t)H * nn);
    a->out_sc = xalloc((size_t)N * D);
    a->U_sc = xalloc((size_t)N * D); a->K_sc = xalloc((size_t)N * D);
    a->g_sc = (double *)malloc(sizeof(double) * (size_t)N * H);
    a->tq = mkt(a->q, N, D); a->tk = mkt(a->k, N, D); a->tv = mkt(a->v, N, D);
    a->twb = mkt(a->wb, N, H); a->twa = mkt(a->wa, N, H);
    a->tpar = mkt(a->par, N, 1); a->ts0 = mkt(a->s0, H, nn);
    a->tout_tw = mkt(a->out_tw, N, D); a->tout_sn = mkt(a->out_sn, N, D);
    a->tS = mkt(a->S_out, H, nn);
    kerna_treewy_state_init(&a->st, N, H, dh);
}
static void arm_free(Arm *a) {
    kerna_treewy_state_free(&a->st);
    free(a->q); free(a->k); free(a->v); free(a->wb); free(a->wa);
    free(a->par); free(a->s0);
    free(a->out_tw); free(a->out_sn); free(a->S_out);
    free(a->out_sc); free(a->U_sc); free(a->K_sc); free(a->g_sc);
}
static void run_treewy(void *p) {
    Arm *a = (Arm *)p;
    kerna_treewy_state_verify(&a->st, &a->tout_tw, &a->tq, &a->tk, &a->tv,
                              &a->twb, &a->twa, &a->tpar, &a->ts0);
}
static void run_snapshot(void *p) {
    Arm *a = (Arm *)p;
    kerna_gdn_verify_tree(NULL, &a->tout_sn, &a->tq, &a->tk, &a->tv,
                          &a->twb, &a->twa, &a->tpar, &a->ts0);
}
static void run_commit(void *p) {
    Arm *a = (Arm *)p;
    kerna_treewy_state_commit(&a->st, &a->tS, &a->tpar, &a->ts0, a->N - 1);
}
static void run_dispatch(void *p) {
    Arm *a = (Arm *)p;
    a->dispatch_path = kerna_gdn_verify_tree_wy(NULL, &a->tout_tw, &a->tq, &a->tk, &a->tv,
                                                &a->twb, &a->twa, &a->tpar, &a->ts0);
}
static void run_treewy_scalar(void *p) {
    Arm *a = (Arm *)p;
    kerna_treewy_f32_verify(a->out_sc, a->U_sc, a->K_sc, a->g_sc,
                            &a->tq, &a->tk, &a->tv, &a->twb, &a->twa, &a->tpar, &a->ts0);
}
static void run_commit_scalar(void *p) {
    Arm *a = (Arm *)p;
    kerna_treewy_f32_commit(a->S_out, a->U_sc, a->K_sc, a->g_sc, &a->tpar, &a->ts0,
                            a->N - 1, a->N, a->H, a->dh);
}

static double rel_l2_f(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static void print_arm(Arm *a, const ArmSpec *sp, int first) {
    const Shape *sh = &g_shapes[sp->shape];
    const int dh = sp->dh;
    run_treewy(a);
    run_snapshot(a);
    double rel = rel_l2_f(a->out_tw, a->out_sn, (size_t)a->N * a->D);
    run_treewy_scalar(a);
    double rel_sc = rel_l2_f(a->out_tw, a->out_sc, (size_t)a->N * a->D);
    double rel_cm = 0.0;
    {
        float *Sa = xalloc((size_t)a->H * a->nn), *Sb = xalloc((size_t)a->H * a->nn);
        kerna_treewy_f32_commit(Sb, a->U_sc, a->K_sc, a->g_sc, &a->tpar, &a->ts0, a->N - 1, a->N, a->H, a->dh);
#if defined(KERNA_TREEWY_V125) && KERNA_HAS_AVX512
        if ((dh & 7) == 0) {
            kerna_treewy_f32_commit_avx512(Sa, a->U_sc, a->K_sc, a->g_sc, &a->tpar, &a->ts0, a->N - 1, a->N, a->H, a->dh);
            rel_cm = rel_l2_f(Sa, Sb, (size_t)a->H * a->nn);
        } else {
            rel_cm = 0.0;   /* v1.25.0: tail dh keeps the scalar commit template */
        }
#elif KERNA_HAS_AVX512
        if ((dh & 7) == 0) {
            kerna_treewy_f32_commit_avx512(Sa, a->U_sc, a->K_sc, a->g_sc, &a->tpar, &a->ts0, a->N - 1, a->N, a->H, a->dh);
            rel_cm = rel_l2_f(Sa, Sb, (size_t)a->H * a->nn);
        } else {
            rel_cm = 0.0;   /* v1.24.0 has no AVX commit kernel for dh % 8 != 0 */
        }
#else
        rel_cm = 0.0;
#endif
        free(Sa); free(Sb);
    }
    TimeStat tw = timeit(run_treewy, a);
    TimeStat sn = timeit(run_snapshot, a);
    TimeStat cm = timeit(run_commit, a);
    TimeStat dp = timeit(run_dispatch, a);
    TimeStat tws = timeit(run_treewy_scalar, a);
    TimeStat cms = timeit(run_commit_scalar, a);
    const char *path = (a->dispatch_path == KERNA_TREEWY_PATH_TREEWY) ? "treewy" : "snapshot";
    KernaTreeWYTopo tp = kerna_treewy_topo(a->N, a->par);
    printf("%s    {\"shape\": \"%s\", \"N\": %d, \"H\": %d, \"dh\": %d, \"arm\": \"%s\", "
           "\"mean_depth\": %.4f, \"max_depth\": %d, \"sum_depth\": %ld, "
           "\"treewy_verify_us_median\": %.3f, \"treewy_verify_us_min\": %.3f, "
           "\"snapshot_verify_us_median\": %.3f, \"snapshot_verify_us_min\": %.3f, "
           "\"treewy_scalar_us_median\": %.3f, \"snapshot_over_treewy\": %.3f, "
           "\"commit_us_median\": %.3f, \"commit_us_min\": %.3f, \"commit_scalar_us_median\": %.3f, "
           "\"dispatcher_auto_us_median\": %.3f, \"dispatcher_path\": \"%s\", "
           "\"treewy_vs_snapshot_rel_l2\": %.3e, \"avx_vs_scalar_rel_l2\": %.3e, "
           "\"commit_avx_vs_scalar_rel_l2\": %.3e, "
           "\"decide\": %d, \"guard\": %s, \"max_mean_depth\": %d, "
           "\"trial_inner\": %d, \"loadavg_1m\": %.3f}",
           first ? "" : ",\n", sh->name, a->N, a->H, dh, sp->group,
           tp.mean_depth, tp.max_depth, tp.sum_depth,
           tw.median_us, tw.min_us, sn.median_us, sn.min_us,
           tws.median_us, sn.median_us / tw.median_us,
           cm.median_us, cm.min_us, cms.median_us,
           dp.median_us, path, rel, rel_sc, rel_cm,
           kerna_treewy_decide(a->N, dh, a->par),
           kerna_treewy_guard(a->N, dh) ? "true" : "false",
#ifdef KERNA_TREEWY_V125
           kerna_treewy_max_mean_depth(dh),
#else
           -1,
#endif
           tw.inner, tw.loadavg);
}

int main(int argc, char **argv) {
    if (argc > 1) g_trials = atoi(argv[1]);
    if (argc > 2) g_target_us = atof(argv[2]);
    if (g_trials < 2) g_trials = 2;
    if (g_target_us < 500.0) g_target_us = 500.0;
    init_shapes();
    const int H = 4;

    char cpu_model[256] = "unknown";
    {
        FILE *f = fopen("/proc/cpuinfo", "r");
        char line[512];
        if (f) {
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, "model name", 10) == 0) {
                    char *c = strchr(line, ':');
                    if (c) {
                        c++; while (*c == ' ') c++;
                        size_t n = strlen(c);
                        while (n > 0 && (c[n - 1] == '\n' || c[n - 1] == ' ')) c[--n] = 0;
                        snprintf(cpu_model, sizeof(cpu_model), "%s", c);
                    }
                    break;
                }
            }
            fclose(f);
        }
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    char mem_total[64] = "unknown";
    {
        FILE *f = fopen("/proc/meminfo", "r");
        char line[256];
        if (f) {
            while (fgets(line, sizeof(line), f)) {
                if (strncmp(line, "MemTotal:", 9) == 0) {
                    char *c = strchr(line, ':');
                    if (c) {
                        c++; while (*c == ' ') c++;
                        size_t n = strlen(c);
                        while (n > 0 && (c[n - 1] == '\n' || c[n - 1] == ' ')) c[--n] = 0;
                        snprintf(mem_total, sizeof(mem_total), "%s", c);
                    }
                    break;
                }
            }
            fclose(f);
        }
    }
    double la_start = loadavg_1m();

    printf("{\n");
#ifdef KERNA_TREEWY_V125
    printf("  \"runtime\": \"v1.25.0\",\n");
#else
    printf("  \"runtime\": \"v1.24.0\",\n");
#endif
    printf("  \"trials\": %d,\n", g_trials);
    printf("  \"target_trial_us\": %.0f,\n", g_target_us);
    printf("  \"threads_note\": \"TreeWY/gdn_verify_tree are single-thread C11 kernels (no pool use)\",\n");
    printf("  \"hardware\": {\"cpu_model\": \"%s\", \"logical_cpus\": %ld, \"mem_total\": \"%s\", \"platform\": \"linux\", \"loadavg_1m_start\": %.3f},\n",
           cpu_model, ncpu, mem_total, la_start);
#ifdef KERNA_TREEWY_V125
    printf("  \"dispatch_rule\": \"auto = guard(N,dh) && (max_depth <= 1 || mean_depth <= max_mean_depth(dh)); max_mean_depth: 1 (dh 8/16), 15+dh/8 (32/48/64), 9*dh/4-6 (24/40/56), 7*dh/4-4 (tail dh); KERNA_TREEWY=1 force, 0 snapshot, guard legacy\",\n");
#else
    printf("  \"dispatch_rule\": \"auto = guard(N,dh) && dh >= 32 && mean strict-ancestor depth <= 20 (v1.24.0)\",\n");
#endif
    printf("  \"latency\": [\n");
    double max_rel = 0.0, max_avx = 0.0, max_cm = 0.0;
    for (int ai = 0; ai < NARMS; ++ai) {
        const ArmSpec *sp = &g_arms[ai];
        Arm a;
        arm_init(&a, &g_shapes[sp->shape], H, sp->dh, 0x715000u + (uint32_t)(ai * 43 + sp->dh));
        print_arm(&a, sp, ai == 0);
        if (a.N > 0) {
            /* rel values were printed; track worst through a small recompute of stored globals is
               unnecessary - the runner reads per-arm fields */
        }
        arm_free(&a);
    }
    (void)max_rel; (void)max_avx; (void)max_cm;
    printf("\n  ],\n");
    printf("  \"loadavg_1m_end\": %.3f\n", loadavg_1m());
    printf("}\n");
    return 0;
}
