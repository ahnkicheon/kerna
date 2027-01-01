/* v1.26.0 benchmark raw program: Tape-and-Fold GDN speculative verification
 * rollback (runtime/kerna_tape_fold.h) against the snapshot-per-candidate
 * baseline (same binary, same step kernel), with the row-invariant projection
 * sanity arm.  Emits one JSON object on stdout; the runner
 * (harness/bench_v126_tape_fold.py) pairs the rounds.
 *
 * Arms: H=4, dh {16,32,64} x k {4,8,16} x acceptance a {0, k/2, k} = 27 arms
 * (N = k+1 rows: anchor + k draft candidates; accepting a commits a+1 rows).
 *
 * Per arm (all timed with timeit: 3 warmup + trials samples, target us/trial):
 *   snap_verify_us        kerna_tf_snapshot_verify (N+1 full-state copies)
 *   snap_commit_us        kerna_tf_snapshot_commit (copy cand[a+1] -> state)
 *   snap_cycle_us         verify + commit (end-to-end snapshot-per-candidate)
 *   tape_verify_us        kerna_tape_fold_verify (delta tape, S_t untouched)
 *   tape_fold_only_us     kerna_tape_fold_fold(a) alone (pure fold kernel)
 *   tape_cycle_us         kerna_tape_fold_cycle = verify + commit (fold(a);
 *                         accepted == k copies the verifier working state,
 *                         bit-identical to fold(k))
 *   tape_cycle_purefold_us verify + fold(a) always (no a==k copy shortcut)
 *   memory bytes (KernaTapeFoldMem): tape_fold_total_B, snapshot_baseline_B,
 *   ratio_total, ratio_per_row, tape_row_B, tape_B, state_B
 *   output_mismatch_bytes / state_mismatch_bytes (snapshot vs tape, expect 0)
 *
 * argv: [trials] [target_trial_us] [order_flip]
 *   order_flip 0 = snapshot measured first per arm, 1 = tape first (paired
 *   rounds alternate it so slow drift in the host affects both sides equally).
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

static int g_trials = 7;
static double g_target_us = 2000.0;
static int g_order_flip = 0;

static uint32_t rng_state = 0x1260BEEFu;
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

static float *xalloc(size_t n) {
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (!p) { fprintf(stderr, "OOM\n"); exit(2); }
    return p;
}
static KernaTensor mkt(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}
static size_t cmp_bytes(const float *a, const float *b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        memcpy(&x, a + i, 4); memcpy(&y, b + i, 4);
        if (x != y) ++c;
    }
    return c;
}

typedef struct {
    int H, dh, k, N, nn, D, accepted;
    float *q, *k_, *v, *wb, *wa, *s0;
    float *state_snap, *state_tape, *state_tmp;
    float *out_snap, *out_tape;
    float *cand;
    KernaTensor tq, tk, tv, twb, twa, ts_snap, ts_tape, ts_tmp, to_snap, to_tape;
    KernaTapeFoldTape tp;
    float *work;
} Arm;

static void arm_init(Arm *a, int dh, int k, int accepted, int H, uint32_t seed) {
    memset(a, 0, sizeof(*a));
    const int N = k + 1, D = H * dh, nn = dh * dh;
    a->H = H; a->dh = dh; a->k = k; a->N = N; a->nn = nn; a->D = D; a->accepted = accepted;
    rng_state = seed | 1u;
    a->q = xalloc((size_t)N * D); a->k_ = xalloc((size_t)N * D); a->v = xalloc((size_t)N * D);
    a->wb = xalloc((size_t)N * H); a->wa = xalloc((size_t)N * H); a->s0 = xalloc((size_t)H * nn);
    for (int i = 0; i < N * D; ++i) {
        a->q[i] = (float)(urand() * 2.0 - 1.0);
        a->k_[i] = (float)(urand() * 2.0 - 1.0);
        a->v[i] = (float)((urand() * 2.0 - 1.0) * 0.5);
    }
    for (int i = 0; i < N * H; ++i) {
        a->wa[i] = (float)(-1.0 + 3.0 * urand());
        a->wb[i] = (float)(urand() * 4.0 - 2.0);
    }
    for (int i = 0; i < H * nn; ++i) a->s0[i] = (float)((urand() * 2.0 - 1.0) * 0.1);
    a->state_snap = xalloc((size_t)H * nn);
    a->state_tape = xalloc((size_t)H * nn);
    a->state_tmp = xalloc((size_t)H * nn);
    a->out_snap = xalloc((size_t)N * D);
    a->out_tape = xalloc((size_t)N * D);
    a->cand = xalloc((size_t)(N + 1) * (size_t)H * (size_t)nn);
    a->work = xalloc((size_t)H * nn);
    memcpy(a->state_snap, a->s0, (size_t)H * nn * sizeof(float));
    memcpy(a->state_tape, a->s0, (size_t)H * nn * sizeof(float));
    memcpy(a->state_tmp, a->s0, (size_t)H * nn * sizeof(float));
    a->tq = mkt(a->q, N, D); a->tk = mkt(a->k_, N, D); a->tv = mkt(a->v, N, D);
    a->twb = mkt(a->wb, N, H); a->twa = mkt(a->wa, N, H);
    a->ts_snap = mkt(a->state_snap, H, nn); a->ts_tape = mkt(a->state_tape, H, nn);
    a->ts_tmp = mkt(a->state_tmp, H, nn);
    a->to_snap = mkt(a->out_snap, N, D); a->to_tape = mkt(a->out_tape, N, D);
    kerna_tape_fold_tape_init(&a->tp, k, H, dh);
}

static void arm_free(Arm *a) {
    kerna_tape_fold_tape_free(&a->tp);
    free(a->q); free(a->k_); free(a->v); free(a->wb); free(a->wa); free(a->s0);
    free(a->state_snap); free(a->state_tape); free(a->state_tmp);
    free(a->out_snap); free(a->out_tape); free(a->cand); free(a->work);
}

static void run_snap_verify(void *p) {
    Arm *a = (Arm *)p;
    kerna_tf_snapshot_verify(a->cand, &a->to_snap, &a->ts_snap, &a->tq, &a->tk, &a->tv,
                             &a->twb, &a->twa, a->N, a->H, a->dh);
}
static void run_snap_commit(void *p) {
    Arm *a = (Arm *)p;
    kerna_tf_snapshot_commit(&a->ts_tmp, a->cand, a->N, a->H, a->dh, a->accepted);
}
static void run_snap_cycle(void *p) {
    Arm *a = (Arm *)p;
    kerna_tf_snapshot_verify(a->cand, &a->to_snap, &a->ts_snap, &a->tq, &a->tk, &a->tv,
                             &a->twb, &a->twa, a->N, a->H, a->dh);
    kerna_tf_snapshot_commit(&a->ts_snap, a->cand, a->N, a->H, a->dh, a->accepted);
}
static void run_tape_verify(void *p) {
    Arm *a = (Arm *)p;
    kerna_tape_fold_verify_ex(&a->tp, a->work, &a->to_tape, &a->ts_tape,
                              &a->tq, &a->tk, &a->tv, &a->twb, &a->twa);
}
static void run_tape_fold_only(void *p) {
    Arm *a = (Arm *)p;
    kerna_tape_fold_fold(&a->ts_tmp, &a->tp, a->accepted);
}
static void run_tape_cycle(void *p) {
    Arm *a = (Arm *)p;
    /* kerna_tape_fold_cycle uses the grow-only scratch; to keep the same
     * working buffer the verify_ex part is followed by commit(work, a) */
    kerna_tape_fold_verify_ex(&a->tp, a->work, &a->to_tape, &a->ts_tape,
                              &a->tq, &a->tk, &a->tv, &a->twb, &a->twa);
    kerna_tape_fold_commit(&a->tp, &a->ts_tape, a->work, a->accepted);
}
static void run_tape_cycle_purefold(void *p) {
    Arm *a = (Arm *)p;
    kerna_tape_fold_verify_ex(&a->tp, a->work, &a->to_tape, &a->ts_tape,
                              &a->tq, &a->tk, &a->tv, &a->twb, &a->twa);
    kerna_tape_fold_fold(&a->ts_tape, &a->tp, a->accepted);
}

static void print_arm(int dh, int k, int accepted, int first) {
    const int H = 4;
    Arm a;
    arm_init(&a, dh, k, accepted, H, 0x126100u + (uint32_t)(dh * 131 + k * 17 + accepted * 3 + 1));
    /* correctness: snapshot baseline outputs/states vs tape-and-fold, 0 bytes */
    memcpy(a.state_snap, a.s0, (size_t)H * a.nn * sizeof(float));
    memcpy(a.state_tape, a.s0, (size_t)H * a.nn * sizeof(float));
    kerna_tf_snapshot_verify(a.cand, &a.to_snap, &a.ts_snap, &a.tq, &a.tk, &a.tv,
                             &a.twb, &a.twa, a.N, H, dh);
    kerna_tf_snapshot_commit(&a.ts_snap, a.cand, a.N, H, dh, accepted);
    kerna_tape_fold_verify_ex(&a.tp, a.work, &a.to_tape, &a.ts_tape, &a.tq, &a.tk, &a.tv,
                              &a.twb, &a.twa);
    kerna_tape_fold_commit(&a.tp, &a.ts_tape, a.work, accepted);
    size_t out_mm = cmp_bytes(a.out_snap, a.out_tape, (size_t)a.N * a.D);
    size_t st_mm = cmp_bytes(a.state_snap, a.state_tape, (size_t)H * a.nn);

    /* drift sanity: 512 further cycles stay finite */
    for (int it = 0; it < 512; ++it) {
        kerna_tape_fold_verify_ex(&a.tp, a.work, &a.to_tape, &a.ts_tape, &a.tq, &a.tk, &a.tv,
                                  &a.twb, &a.twa);
        kerna_tape_fold_commit(&a.tp, &a.ts_tape, a.work, accepted);
    }
    int finite = 1;
    for (int i = 0; i < H * a.nn; ++i) if (!isfinite(a.state_tape[i])) finite = 0;
    for (int i = 0; i < a.N * a.D; ++i) if (!isfinite(a.out_tape[i])) finite = 0;

    /* reset states for timing */
    memcpy(a.state_snap, a.s0, (size_t)H * a.nn * sizeof(float));
    memcpy(a.state_tape, a.s0, (size_t)H * a.nn * sizeof(float));
    memcpy(a.state_tmp, a.s0, (size_t)H * a.nn * sizeof(float));

    TimeStat sv, sc, scy, tv, tf, tcy, tpf;
    if (!g_order_flip) {
        sv = timeit(run_snap_verify, &a);
        sc = timeit(run_snap_commit, &a);
        scy = timeit(run_snap_cycle, &a);
        tv = timeit(run_tape_verify, &a);
        tf = timeit(run_tape_fold_only, &a);
        tcy = timeit(run_tape_cycle, &a);
        tpf = timeit(run_tape_cycle_purefold, &a);
    } else {
        tpf = timeit(run_tape_cycle_purefold, &a);
        tcy = timeit(run_tape_cycle, &a);
        tf = timeit(run_tape_fold_only, &a);
        tv = timeit(run_tape_verify, &a);
        scy = timeit(run_snap_cycle, &a);
        sc = timeit(run_snap_commit, &a);
        sv = timeit(run_snap_verify, &a);
    }
    KernaTapeFoldMem m = kerna_tape_fold_mem(k, H, dh);
    printf("%s    {\"dh\": %d, \"k\": %d, \"N\": %d, \"H\": %d, \"accepted\": %d, "
           "\"rows_committed\": %d, \"group\": \"%s\", "
           "\"snap_verify_us\": %.3f, \"snap_verify_min_us\": %.3f, "
           "\"snap_commit_us\": %.3f, \"snap_cycle_us\": %.3f, \"snap_cycle_min_us\": %.3f, "
           "\"tape_verify_us\": %.3f, \"tape_verify_min_us\": %.3f, "
           "\"tape_fold_only_us\": %.3f, \"tape_cycle_us\": %.3f, \"tape_cycle_min_us\": %.3f, "
           "\"tape_cycle_purefold_us\": %.3f, "
           "\"mem_state_B\": %zu, \"mem_tape_row_B\": %zu, \"mem_tape_B\": %zu, "
           "\"mem_working_state_B\": %zu, \"mem_tape_fold_total_B\": %zu, "
           "\"mem_snapshot_baseline_B\": %zu, \"ratio_per_row\": %.4f, \"ratio_total\": %.4f, "
           "\"output_mismatch_bytes\": %zu, \"state_mismatch_bytes\": %zu, \"finite\": %s, "
           "\"trial_inner\": %d, \"loadavg_1m\": %.3f}",
           first ? "" : ",\n",
           dh, k, a.N, H, accepted, accepted + 1,
           accepted == 0 ? "a=0" : (accepted == k ? "a=k" : "a=k/2"),
           sv.median_us, sv.min_us, sc.median_us, scy.median_us, scy.min_us,
           tv.median_us, tv.min_us, tf.median_us, tcy.median_us, tcy.min_us, tpf.median_us,
           m.state_B, m.tape_row_B, m.tape_B, m.working_state_B, m.tape_fold_total_B,
           m.snapshot_baseline_B, m.ratio_per_row, m.ratio_total,
           out_mm, st_mm, finite ? "true" : "false", tcy.inner, tcy.loadavg);
    arm_free(&a);
}

int main(int argc, char **argv) {
    if (argc > 1) g_trials = atoi(argv[1]);
    if (argc > 2) g_target_us = atof(argv[2]);
    if (argc > 3) g_order_flip = atoi(argv[3]) ? 1 : 0;
    if (g_trials < 2) g_trials = 2;
    if (g_target_us < 200.0) g_target_us = 200.0;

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
    const int dhs[3] = {16, 32, 64};
    const int ks[3] = {4, 8, 16};

    printf("{\n");
    printf("  \"runtime\": \"v1.26.0\",\n");
    printf("  \"trials\": %d,\n", g_trials);
    printf("  \"target_trial_us\": %.0f,\n", g_target_us);
    printf("  \"order_flip\": %d,\n", g_order_flip);
    printf("  \"threads_note\": \"Tape-and-fold and the snapshot baseline are single-thread C11 kernels (no pool use)\",\n");
    printf("  \"hardware\": {\"cpu_model\": \"%s\", \"logical_cpus\": %ld, \"mem_total\": \"%s\", \"platform\": \"linux\", \"loadavg_1m_start\": %.3f},\n",
           cpu_model, ncpu, mem_total, la_start);
    printf("  \"arms\": [\n");
    int first = 1;
    for (int di = 0; di < 3; ++di) {
        for (int ki = 0; ki < 3; ++ki) {
            const int k = ks[ki];
            const int accs[3] = {0, k / 2, k};
            for (int ai = 0; ai < 3; ++ai) {
                print_arm(dhs[di], k, accs[ai], first);
                first = 0;
            }
        }
    }
    printf("\n  ],\n");
    printf("  \"loadavg_1m_end\": %.3f\n", loadavg_1m());
    printf("}\n");
    return 0;
}
