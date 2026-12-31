/* v1.24.0 benchmark raw program: TreeWY dh x topology auto dispatch + AVX-512
 * f32 runtime kernel (runtime/kerna_treewy.h) against the v1.4.0 snapshot-stack
 * gdn_verify_tree, compiled BOTH against the v1.23.0 runtime (baseline, exported
 * from the git tag by harness/bench_v124_treewy_dispatch.py) and against the
 * v1.24.0 tree.  Emits one JSON object on stdout; the runner pairs the rounds.
 *
 * Per arm (shape x dh, H=4, non-zero random state0):
 *   - treewy_verify_us       kerna_treewy_state_verify (v1.24: AVX-512 kernel)
 *   - treewy_scalar_us       v1.24 only: scalar template kerna_treewy_f32_verify
 *   - snapshot_verify_us     kerna_gdn_verify_tree (v1.4.0 snapshot-stack)
 *   - commit_us              kerna_treewy_state_commit (accepted = last node)
 *   - commit_scalar_us       v1.24 only: scalar template kerna_treewy_f32_commit
 *   - dispatcher_auto_us     kerna_gdn_verify_tree_wy (auto, env unset)
 *   - dispatcher_path        "treewy" / "snapshot" (the path that actually ran)
 *   - treewy_vs_snapshot_rel rel L2 of the RMSNorm'ed outputs
 *   - avx_vs_scalar_rel / commit avx-vs-scalar rel (v1.24 only)
 *   - mean_depth / max_depth / sum_depth (v1.24 only, topology stats)
 *   - loadavg_1m             /proc/loadavg at the arm
 * plus exact memory accounting (snapshot-all vs TreeWY U+khat+g) for the four
 * v1.23.0 shapes x 5 dh.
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

static int g_trials = 15;
static double g_target_us = 12000.0;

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

#define MAXN 256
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
static int build_chain(int *par, int N) {
    par[0] = -1;
    for (int i = 1; i < N; ++i) par[i] = i - 1;
    return N;
}
static int build_star(int *par, int N) {
    par[0] = -1;
    for (int i = 1; i < N; ++i) par[i] = 0;
    return N;
}
static int build_ladder(int *par, int N) {
    int h = N / 2;
    build_chain(par, h);
    for (int i = 0; i < N - h; ++i) par[h + i] = i;
    return N;
}

/* the 4 v1.23.0 shapes (memory rows + 20 latency arms) */
static Shape g_main[4];
/* extra topology arms at dh=32/48/64 */
static Shape g_topo[4];

static void init_shapes(void) {
    g_main[0].name = "chain32";   g_main[0].N = build_chain(g_main[0].par, 32);
    g_main[1].name = "binary_d3"; g_main[1].N = build_bary(g_main[1].par, 3, 2);
    g_main[2].name = "binary_d5"; g_main[2].N = build_bary(g_main[2].par, 5, 2);
    g_main[3].name = "quad_d3";   g_main[3].N = build_bary(g_main[3].par, 3, 4);
    g_topo[0].name = "chain48";   g_topo[0].N = build_chain(g_topo[0].par, 48);
    g_topo[1].name = "star32";    g_topo[1].N = build_star(g_topo[1].par, 32);
    g_topo[2].name = "ladder48";  g_topo[2].N = build_ladder(g_topo[2].par, 48);
    g_topo[3].name = "binary_d6"; g_topo[3].N = build_bary(g_topo[3].par, 6, 2);
}

typedef struct {
    int N, H, dh, nn, D;
    float *q, *k, *v, *wb, *wa, *par, *s0;
    float *out_tw, *out_sn, *S_out;
    /* v1.24: scalar-template kernel buffers (direct calls) */
    float *out_sc, *U_sc, *K_sc;
    double *g_sc;
    KernaTensor tq, tk, tv, twb, twa, tpar, ts0, tout_tw, tout_sn, tS;
    KernaTreeWYState st;
    int dispatch_path;
    double dispatch_rel;
    double mean_depth;
    int max_depth;
    long sum_depth;
    int valid_topo;
    int slack_unused;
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
#ifdef KERNA_TREEWY_V124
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
#endif

static double rel_l2_f(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static void print_arm(Arm *a, const Shape *sh, int first, int full, double *max_rel) {
    run_treewy(a);
    run_snapshot(a);
    double rel = rel_l2_f(a->out_tw, a->out_sn, (size_t)a->N * a->D);
    if (rel > *max_rel) *max_rel = rel;
#ifdef KERNA_TREEWY_V124
    run_treewy_scalar(a);
    double rel_sc = rel_l2_f(a->out_tw, a->out_sc, (size_t)a->N * a->D);
    TimeStat tws = timeit(run_treewy_scalar, a);
    TimeStat cms = timeit(run_commit_scalar, a);
    double rel_cm = 0.0;
    {
        /* compare AVX commit vs scalar commit on the same U_sc/K_sc/g_sc state */
        float *Sa = xalloc((size_t)a->H * a->nn), *Sb = xalloc((size_t)a->H * a->nn);
        kerna_treewy_f32_commit(Sb, a->U_sc, a->K_sc, a->g_sc, &a->tpar, &a->ts0, a->N - 1, a->N, a->H, a->dh);
        kerna_treewy_f32_commit_avx512(Sa, a->U_sc, a->K_sc, a->g_sc, &a->tpar, &a->ts0, a->N - 1, a->N, a->H, a->dh);
        rel_cm = rel_l2_f(Sa, Sb, (size_t)a->H * a->nn);
        free(Sa); free(Sb);
    }
#endif
    TimeStat tw = timeit(run_treewy, a);
    TimeStat sn = timeit(run_snapshot, a);
    TimeStat cm = timeit(run_commit, a);
    TimeStat dp = timeit(run_dispatch, a);
    const char *path = (a->dispatch_path == KERNA_TREEWY_PATH_TREEWY) ? "treewy" : "snapshot";
#ifdef KERNA_TREEWY_V124
    KernaTreeWYTopo tp = kerna_treewy_topo(a->N, a->par);
    a->mean_depth = tp.mean_depth; a->max_depth = tp.max_depth;
    a->sum_depth = tp.sum_depth; a->valid_topo = tp.valid;
#endif
    printf("%s    {\"shape\": \"%s\", \"N\": %d, \"H\": %d, \"dh\": %d, \"arm\": \"%s\", "
           "\"treewy_verify_us_median\": %.3f, \"treewy_verify_us_min\": %.3f, "
           "\"snapshot_verify_us_median\": %.3f, \"snapshot_verify_us_min\": %.3f, "
           "\"treewy_over_snapshot_median\": %.3f, "
           "\"commit_us_median\": %.3f, \"commit_us_min\": %.3f, "
           "\"dispatcher_auto_us_median\": %.3f, \"dispatcher_path\": \"%s\", "
           "\"treewy_vs_snapshot_rel_l2\": %.3e",
           first ? "" : ",\n", sh->name, a->N, a->H, a->dh, full ? "main" : "topology",
           tw.median_us, tw.min_us, sn.median_us, sn.min_us,
           tw.median_us / sn.median_us, cm.median_us, cm.min_us, dp.median_us, path, rel);
#ifdef KERNA_TREEWY_V124
    printf(", \"treewy_scalar_us_median\": %.3f, \"commit_scalar_us_median\": %.3f, "
           "\"avx_vs_scalar_rel_l2\": %.3e, \"commit_avx_vs_scalar_rel_l2\": %.3e, "
           "\"mean_depth\": %.4f, \"max_depth\": %d, \"sum_depth\": %ld, "
           "\"decide\": %d, \"guard\": %s",
           tws.median_us, cms.median_us, rel_sc, rel_cm,
           a->mean_depth, a->max_depth, a->sum_depth,
           kerna_treewy_decide(a->N, a->dh, a->par),
           kerna_treewy_guard(a->N, a->dh) ? "true" : "false");
#endif
    printf(", \"trial_inner\": %d, \"loadavg_1m\": %.3f}", tw.inner, tw.loadavg);
}

int main(int argc, char **argv) {
    if (argc > 1) g_trials = atoi(argv[1]);
    if (argc > 2) g_target_us = atof(argv[2]);
    if (g_trials < 2) g_trials = 2;
    if (g_target_us < 500.0) g_target_us = 500.0;
    init_shapes();
    static const int dhs[5] = {8, 16, 32, 48, 64};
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
#ifdef KERNA_TREEWY_V124
    printf("  \"runtime\": \"v1.24.0\",\n");
#else
    printf("  \"runtime\": \"v1.23.0\",\n");
#endif
    printf("  \"trials\": %d,\n", g_trials);
    printf("  \"target_trial_us\": %.0f,\n", g_target_us);
    printf("  \"threads_note\": \"TreeWY/gdn_verify_tree are single-thread C11 kernels (no pool use)\",\n");
    printf("  \"hardware\": {\"cpu_model\": \"%s\", \"logical_cpus\": %ld, \"mem_total\": \"%s\", \"platform\": \"linux\", \"loadavg_1m_start\": %.3f},\n",
           cpu_model, ncpu, mem_total, la_start);
#ifdef KERNA_TREEWY_V124
    printf("  \"dispatch_rule\": \"auto = guard(N,dh) && dh >= 32 && mean strict-ancestor depth <= 20; KERNA_TREEWY=1 force TreeWY, 0 snapshot, guard legacy v1.23.0 guard-only\",\n");
#else
    printf("  \"dispatch_rule\": \"auto = guard(N,dh): N < dh*(dh-1) (v1.23.0)\",\n");
#endif

    /* ---- memory accounting (exact) for the 4 v1.23.0 shapes x 5 dh ---- */
    printf("  \"memory\": [\n");
    int first = 1;
    for (int si = 0; si < 4; ++si) {
        for (int di = 0; di < 5; ++di) {
            KernaTreeWYMem m = kerna_treewy_mem_accounting(g_main[si].N, H, dhs[di]);
            KernaTensor tp = mkt((float *)malloc(sizeof(float) * (size_t)g_main[si].N), g_main[si].N, 1);
            for (int i = 0; i < g_main[si].N; ++i) tp.d[i] = (float)g_main[si].par[i];
            int32_t slots = kerna_gdn_tree_slots(&tp);
            int path_auto;
#ifdef KERNA_TREEWY_V124
            path_auto = kerna_treewy_decide(g_main[si].N, dhs[di], tp.d);
            KernaTreeWYTopo tpstats = kerna_treewy_topo(g_main[si].N, tp.d);
#else
            path_auto = kerna_treewy_use(g_main[si].N, dhs[di]);
#endif
            free(tp.d);
            size_t stack_B = (size_t)(1 + slots) * (size_t)H * (size_t)dhs[di] * (size_t)dhs[di] * 4u;
            printf("%s    {\"shape\": \"%s\", \"N\": %d, \"H\": %d, \"dh\": %d, \"snapshot_all_B\": %zu, \"treewy_U_B\": %zu, \"treewy_khat_B\": %zu, \"treewy_g_B\": %zu, \"treewy_total_B\": %zu, \"fullG_extra_B\": %zu, \"ratio_snapshot_over_treewy\": %.3f, \"tree_stack_slots\": %d, \"tree_stack_total_B\": %zu, \"ratio_tree_stack_over_treewy\": %.3f, \"guard\": %s, \"guard_max_N\": %d, \"path_auto\": \"%s\"",
                   first ? "" : ",\n", g_main[si].name, g_main[si].N, H, dhs[di],
                   m.snapshot_all_B, m.U_B, m.khat_B, m.g_B, m.treewy_total_B,
                   m.fullG_extra_B, m.ratio_snapshot_over_treewy,
                   (int)slots, stack_B, (double)stack_B / (double)m.treewy_total_B,
                   kerna_treewy_guard(g_main[si].N, dhs[di]) ? "true" : "false",
                   m.guard_max_N,
                   path_auto ? "treewy" : "snapshot");
#ifdef KERNA_TREEWY_V124
            printf(", \"mean_depth\": %.4f", tpstats.mean_depth);
#endif
            printf("}");
            first = 0;
        }
    }
    printf("\n  ],\n");

    /* ---- latency + parity ---- */
    printf("  \"latency\": [\n");
    first = 1;
    double max_rel = 0.0;
    for (int si = 0; si < 4; ++si) {
        for (int di = 0; di < 5; ++di) {
            Arm a;
            arm_init(&a, &g_main[si], H, dhs[di], 0x710000u + (uint32_t)(si * 41 + di));
            print_arm(&a, &g_main[si], first, 1, &max_rel);
            first = 0;
            arm_free(&a);
        }
    }
    for (int si = 0; si < 4; ++si) {           /* extra topology arms: dh 32/48/64 */
        for (int di = 2; di < 5; ++di) {
            Arm a;
            arm_init(&a, &g_topo[si], H, dhs[di], 0x7A0000u + (uint32_t)(si * 31 + di));
            print_arm(&a, &g_topo[si], first, 0, &max_rel);
            first = 0;
            arm_free(&a);
        }
    }
    printf("\n  ],\n");
    printf("  \"max_rel_l2_treewy_vs_snapshot\": %.3e,\n", max_rel);
    printf("  \"loadavg_1m_end\": %.3f\n", loadavg_1m());
    printf("}\n");
    return 0;
}
