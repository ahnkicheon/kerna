/* v1.23.0 benchmark raw program: TreeWY snapshot-free GDN tree verification
 * (runtime/kerna_treewy.h) vs the v1.4.0 snapshot-stack gdn_verify_tree.
 *
 * Emits one JSON object on stdout (harness/bench_v123_treewy.py wraps it with
 * date/version metadata into benchmarks/v1230_release_results.json).
 *
 * Per arm (shape x dh, H=4, non-zero random state0):
 *   - treewy_verify_us       kerna_treewy_state_verify (persistent state)
 *   - snapshot_verify_us     kerna_gdn_verify_tree (v1.4.0 snapshot-stack)
 *   - commit_us              kerna_treewy_state_commit (accepted = last node)
 *   - dispatcher_auto_us     kerna_gdn_verify_tree_wy (guard + alloc/call/free)
 *   - treewy_vs_snapshot_rel rel L2 of the RMSNorm'ed outputs
 *   - loadavg_1m             /proc/loadavg at the arm
 * plus exact memory accounting (snapshot-all vs TreeWY U+khat+g).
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

#define TRIALS 15
#define TARGET_TRIAL_US 12000.0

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

/* median + min µs/call: trials x inner reps, inner auto-sized from a probe */
typedef struct { double median_us; double min_us; double loadavg; int inner; } TimeStat;

static TimeStat timeit(void (*fn)(void *), void *arg) {
    TimeStat ts; ts.median_us = 0; ts.min_us = 0; ts.inner = 0; ts.loadavg = -1.0;
    for (int w = 0; w < 3; ++w) fn(arg);
    double t0 = now_us();
    fn(arg);
    double once = now_us() - t0;
    if (once < 0.2) once = 0.2;
    int inner = (int)ceil(TARGET_TRIAL_US / once);
    if (inner < 1) inner = 1;
    if (inner > 200000) inner = 200000;
    double samples[TRIALS];
    ts.loadavg = loadavg_1m();
    for (int t = 0; t < TRIALS; ++t) {
        double s = now_us();
        for (int r = 0; r < inner; ++r) fn(arg);
        samples[t] = (now_us() - s) / (double)inner;
    }
    qsort(samples, TRIALS, sizeof(double), cmp_d);
    ts.median_us = samples[TRIALS / 2];
    ts.min_us = samples[0];
    ts.inner = inner;
    return ts;
}

typedef struct {
    const char *name;
    int N;
    int par[128];
} Shape;

static int build_bary(int *par, int depth, int branch) {
    int N = 1, front[128], nf = 1;
    par[0] = -1; front[0] = 0;
    for (int lv = 0; lv < depth; ++lv) {
        int nxt[128], nn = 0;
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

typedef struct {
    int N, H, dh, nn, D;
    float *q, *k, *v, *wb, *wa, *par, *s0;
    float *out_tw, *out_snap, *S_out;
    KernaTensor tq, tk, tv, twb, twa, tpar, ts0, tout_tw, tout_snap, tS;
    KernaTreeWYState st;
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
    a->out_tw = xalloc((size_t)N * D); a->out_snap = xalloc((size_t)N * D);
    a->S_out = xalloc((size_t)H * nn);
    a->tq = mkt(a->q, N, D); a->tk = mkt(a->k, N, D); a->tv = mkt(a->v, N, D);
    a->twb = mkt(a->wb, N, H); a->twa = mkt(a->wa, N, H);
    a->tpar = mkt(a->par, N, 1); a->ts0 = mkt(a->s0, H, nn);
    a->tout_tw = mkt(a->out_tw, N, D); a->tout_snap = mkt(a->out_snap, N, D);
    a->tS = mkt(a->S_out, H, nn);
    kerna_treewy_state_init(&a->st, N, H, dh);
}

static void arm_free(Arm *a) {
    kerna_treewy_state_free(&a->st);
    free(a->q); free(a->k); free(a->v); free(a->wb); free(a->wa);
    free(a->par); free(a->s0);
    free(a->out_tw); free(a->out_snap); free(a->S_out);
}

static void run_treewy(void *p) {
    Arm *a = (Arm *)p;
    kerna_treewy_state_verify(&a->st, &a->tout_tw, &a->tq, &a->tk, &a->tv,
                              &a->twb, &a->twa, &a->tpar, &a->ts0);
}
static void run_snapshot(void *p) {
    Arm *a = (Arm *)p;
    kerna_gdn_verify_tree(NULL, &a->tout_snap, &a->tq, &a->tk, &a->tv,
                          &a->twb, &a->twa, &a->tpar, &a->ts0);
}
static void run_commit(void *p) {
    Arm *a = (Arm *)p;
    kerna_treewy_state_commit(&a->st, &a->tS, &a->tpar, &a->ts0, a->N - 1);
}
static void run_dispatch(void *p) {
    Arm *a = (Arm *)p;
    kerna_gdn_verify_tree_wy(NULL, &a->tout_tw, &a->tq, &a->tk, &a->tv,
                             &a->twb, &a->twa, &a->tpar, &a->ts0);
}

static double rel_l2_f(const float *a, const float *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

int main(void) {
    Shape shapes[4];
    shapes[0].name = "chain32";   shapes[0].N = build_chain(shapes[0].par, 32);
    shapes[1].name = "binary_d3"; shapes[1].N = build_bary(shapes[1].par, 3, 2);
    shapes[2].name = "binary_d5"; shapes[2].N = build_bary(shapes[2].par, 5, 2);
    shapes[3].name = "quad_d3";   shapes[3].N = build_bary(shapes[3].par, 3, 4);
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
    printf("  \"kerna_version\": \"1.23.0\",\n");
    printf("  \"trials\": %d,\n", TRIALS);
    printf("  \"target_trial_us\": %.0f,\n", TARGET_TRIAL_US);
    printf("  \"threads_note\": \"TreeWY/gdn_verify_tree are single-thread scalar C11 kernels (no pool use)\",\n");
    printf("  \"hardware\": {\"cpu_model\": \"%s\", \"logical_cpus\": %ld, \"mem_total\": \"%s\", \"platform\": \"linux\", \"loadavg_1m_start\": %.3f},\n",
           cpu_model, ncpu, mem_total, la_start);
    printf("  \"guard_bound\": \"N < dh*(dh-1) (R16 crossover); KERNA_TREEWY=0|off forces snapshot, 1|on forces TreeWY\",\n");
    printf("  \"memory_note\": \"TreeWY stored state = U (N*H*dh f32) + khat (N*H*dh f32) + g (N*H f64); the O(N^2) G matrix of the R16 accounting is folded on the fly along parent[] chains (full-G bytes reported separately); tree_stack_total_B = the v1.4.0 gdn_verify_tree Ershov-Last snapshot slots (1+slots)*H*dh*dh*4 = the actual runtime baseline\",\n");

    /* ---- memory accounting (exact) ---- */
    printf("  \"memory\": [\n");
    int first = 1;
    for (int si = 0; si < 4; ++si) {
        for (int di = 0; di < 5; ++di) {
            KernaTreeWYMem m = kerna_treewy_mem_accounting(shapes[si].N, H, dhs[di]);
            KernaTensor tp = mkt((float *)malloc(sizeof(float) * (size_t)shapes[si].N), shapes[si].N, 1);
            for (int i = 0; i < shapes[si].N; ++i) tp.d[i] = (float)shapes[si].par[i];
            int32_t slots = kerna_gdn_tree_slots(&tp);
            free(tp.d);
            size_t stack_B = (size_t)(1 + slots) * (size_t)H * (size_t)dhs[di] * (size_t)dhs[di] * 4u;
            printf("%s    {\"shape\": \"%s\", \"N\": %d, \"H\": %d, \"dh\": %d, \"snapshot_all_B\": %zu, \"treewy_U_B\": %zu, \"treewy_khat_B\": %zu, \"treewy_g_B\": %zu, \"treewy_total_B\": %zu, \"fullG_extra_B\": %zu, \"ratio_snapshot_over_treewy\": %.3f, \"tree_stack_slots\": %d, \"tree_stack_total_B\": %zu, \"ratio_tree_stack_over_treewy\": %.3f, \"guard\": %s, \"guard_max_N\": %d, \"path_auto\": \"%s\"}",
                   first ? "" : ",\n", shapes[si].name, shapes[si].N, H, dhs[di],
                   m.snapshot_all_B, m.U_B, m.khat_B, m.g_B, m.treewy_total_B,
                   m.fullG_extra_B, m.ratio_snapshot_over_treewy,
                   (int)slots, stack_B, (double)stack_B / (double)m.treewy_total_B,
                   kerna_treewy_guard(shapes[si].N, dhs[di]) ? "true" : "false",
                   m.guard_max_N,
                   kerna_treewy_use(shapes[si].N, dhs[di]) ? "treewy" : "snapshot");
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
            arm_init(&a, &shapes[si], H, dhs[di], 0x710000u + (uint32_t)(si * 41 + di));
            run_treewy(&a);
            run_snapshot(&a);
            double rel = rel_l2_f(a.out_tw, a.out_snap, (size_t)a.N * a.D);
            if (rel > max_rel) max_rel = rel;
            TimeStat tw = timeit(run_treewy, &a);
            TimeStat sn = timeit(run_snapshot, &a);
            TimeStat cm = timeit(run_commit, &a);
            TimeStat dp = timeit(run_dispatch, &a);
            printf("%s    {\"shape\": \"%s\", \"N\": %d, \"H\": %d, \"dh\": %d, \"guard\": %s, \"treewy_verify_us_median\": %.3f, \"treewy_verify_us_min\": %.3f, \"snapshot_verify_us_median\": %.3f, \"snapshot_verify_us_min\": %.3f, \"treewy_over_snapshot_median\": %.3f, \"commit_us_median\": %.3f, \"commit_us_min\": %.3f, \"dispatcher_auto_us_median\": %.3f, \"dispatcher_path\": \"%s\", \"treewy_vs_snapshot_rel_l2\": %.3e, \"trial_inner\": %d, \"loadavg_1m\": %.3f}",
                   first ? "" : ",\n", shapes[si].name, a.N, H, dhs[di],
                   kerna_treewy_guard(a.N, dhs[di]) ? "true" : "false",
                   tw.median_us, tw.min_us, sn.median_us, sn.min_us,
                   tw.median_us / sn.median_us, cm.median_us, cm.min_us,
                   dp.median_us,
                   (kerna_treewy_use(a.N, dhs[di])) ? "treewy" : "snapshot",
                   rel, tw.inner, tw.loadavg);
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
