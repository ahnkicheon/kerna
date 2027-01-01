/* v1.26.0 regression test: GDN Tape-and-Fold lossless speculative verification
 * rollback + row-invariant fixed-K-split reductions + position-keyed sampling
 * (runtime/kerna_tape_fold.h, included by runtime/kerna.h).
 *
 * Clean-room C11 of the GGUFlash (arXiv:2612.48743) principles only.
 *
 *   T1  verify parity: for dh {8,12,16,32,48,64} x k {0,1,4,8,16} (H=4) the
 *       tape-and-fold verify outputs vs a float64 sequential GDN reference
 *       (rel L2 <= 1e-6); fold(a) state vs the reference state after a+1 rows
 *       for a in {0, k/2, k}; fold(a) bit-identical to the verifier working
 *       state at row a; committed state untouched by verify (0 bytes).
 *   T2  rollback pollution 0.0 (bit-identical): committed state memcmp-equal
 *       after verify (every k), accept -1 no-op, re-verify determinism, reject
 *       block A then verify block B == verify block B alone, fold(a) does not
 *       depend on rows > a (garbage suffix), accept a=0 commits only anchor.
 *   T3  row invariance: batch verify of N=k+1 rows (k=1..16, dh 12/16/32/64)
 *       vs sequential 1-row decode (verify k=0 + fold(0) per row): outputs and
 *       final state byte-identical (0 ULP).
 *   T4  fixed-K-split reduction: kerna_tf_dot_fixed == independent volatile
 *       reference for K=1..80; rowinv projection R=1..16 vs single-row calls
 *       and batched vs row-major path byte-identical; row permutation exact.
 *   T5  position-keyed RNG: pure (seed, position, salt) hash vs independent
 *       splitmix64 reference; uniform in [0,1); draws invariant across block
 *       sizes / rejection histories; categorical deterministic + distribution.
 *   T6  exact byte accounting snapshot-per-candidate vs tape-and-fold pinned at
 *       (k=4,dh=16), (k=8,dh=32), (k=16,dh=64).
 *   T7  snapshot-per-candidate baseline: verify outputs and commit state
 *       byte-identical to tape-and-fold; snapshot bytes exact.
 *   T8  edge cases: k=0, dh=8 H=1, dh=12 H=3, zero q/k clamp, extreme gate
 *       logits, accept -1, commit(work) copy path == fold path bit-identical.
 *   T9  cross-block: block1 (k=8, accept 3 -> 4 rows) then block2 (k=8,
 *       accept 8 -> 9 rows) == one 13-row block (outputs 4..12 + state) 0 ULP.
 *
 * Prints V126_TESTS=<n> V126_FAILS=<n> and V126_TESTS_PASS.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "kerna.h"

static int g_tests = 0;
static int g_fails = 0;

static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) {
        g_fails++;
        printf("FAIL %s (line %d)\n", name, line);
    }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rng_state = 0x5EED1260u;
static uint32_t u32rand(void) {
    uint32_t s = rng_state;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    rng_state = s;
    return s;
}
static double urand(void) { return (double)(u32rand() >> 8) * (1.0 / 16777216.0); }
static float frand(double lo, double hi) { return (float)(lo + (hi - lo) * urand()); }

static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t;
    t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols;
    return t;
}
static size_t cmp_bytes(const float *a, const float *b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        memcpy(&x, a + i, 4);
        memcpy(&y, b + i, 4);
        if (x != y) ++c;
    }
    return c;
}
static double rel_l2(const double *a, const double *b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

/* ---- float64 sequential GDN reference (same convention as gdn_scan) ------ */
static void ref_seq_f64(double *out, double *state_out,
                        const float *state0, const float *q, const float *k, const float *v,
                        const float *wb, const float *wa, int N, int H, int dh) {
    const int D = H * dh, nn = dh * dh;
    double *S = (double *)malloc((size_t)H * (size_t)nn * sizeof(double));
    if (!S) exit(2);
    if (state0) {
        for (int i = 0; i < H * nn; ++i) S[i] = (double)state0[i];
    } else {
        memset(S, 0, (size_t)H * (size_t)nn * sizeof(double));
    }
    const double inv_sqrt = 1.0 / sqrt((double)dh);
    for (int t = 0; t < N; ++t) {
        for (int h = 0; h < H; ++h) {
            const float *qr = q + (size_t)t * D + (size_t)h * dh;
            const float *kr = k + (size_t)t * D + (size_t)h * dh;
            const float *vr = v + (size_t)t * D + (size_t)h * dh;
            double qh[KERNA_TAPEFOLD_MAX_DH], kh[KERNA_TAPEFOLD_MAX_DH];
            double nq2 = 0.0, nk2 = 0.0;
            for (int i = 0; i < dh; ++i) {
                nq2 += (double)qr[i] * (double)qr[i];
                nk2 += (double)kr[i] * (double)kr[i];
            }
            double nq = sqrt(nq2), nk = sqrt(nk2);
            if (nq < (double)KERNA_GDN_L2_EPS) nq = (double)KERNA_GDN_L2_EPS;
            if (nk < (double)KERNA_GDN_L2_EPS) nk = (double)KERNA_GDN_L2_EPS;
            for (int i = 0; i < dh; ++i) {
                qh[i] = (double)qr[i] * (inv_sqrt / nq);
                kh[i] = (double)kr[i] * (1.0 / nk);
            }
            double alpha = 1.0 / (1.0 + exp(-(double)wa[(size_t)t * H + h]));
            double beta  = 1.0 / (1.0 + exp(-(double)wb[(size_t)t * H + h]));
            double *Sh = S + (size_t)h * (size_t)nn;
            for (int e = 0; e < nn; ++e) Sh[e] *= alpha;
            double err[KERNA_TAPEFOLD_MAX_DH], o[KERNA_TAPEFOLD_MAX_DH];
            for (int j = 0; j < dh; ++j) {
                double pj = 0.0;
                for (int i = 0; i < dh; ++i) pj += kh[i] * Sh[i * dh + j];
                err[j] = (double)vr[j] - pj;
            }
            for (int i = 0; i < dh; ++i) {
                double c = beta * kh[i];
                for (int j = 0; j < dh; ++j) Sh[i * dh + j] += c * err[j];
            }
            double ms = 0.0;
            for (int j = 0; j < dh; ++j) {
                double vj = 0.0;
                for (int i = 0; i < dh; ++i) vj += qh[i] * Sh[i * dh + j];
                o[j] = vj;
                ms += vj * vj;
            }
            ms = ms / (double)dh + (double)KERNA_RMS_EPS;
            double ir = 1.0 / sqrt(ms);
            for (int j = 0; j < dh; ++j)
                out[(size_t)t * D + (size_t)h * dh + j] = o[j] * ir;
        }
    }
    if (state_out) {
        for (int i = 0; i < H * nn; ++i) state_out[i] = S[i];
    }
    free(S);
}

/* ---- fixtures ------------------------------------------------------------ */
typedef struct {
    int H, dh, nk, N, D, nn;
    float *q, *k, *v, *wb, *wa, *s0;
} Fix;

static void fix_alloc(Fix *f, int H, int dh, int k) {
    memset(f, 0, sizeof(*f));
    f->H = H; f->dh = dh; f->nk = k; f->N = k + 1;
    f->D = H * dh; f->nn = dh * dh;
    f->q = xf((size_t)f->N * f->D);
    f->k = xf((size_t)f->N * f->D);
    f->v = xf((size_t)f->N * f->D);
    f->wb = xf((size_t)f->N * H);
    f->wa = xf((size_t)f->N * H);
    f->s0 = xf((size_t)H * f->nn);
}
static void fix_fill(Fix *f, int seed_inc) {
    (void)seed_inc;
    for (int i = 0; i < f->N * f->D; ++i) {
        f->q[i] = frand(-1.0, 1.0);
        f->k[i] = frand(-1.0, 1.0);
        f->v[i] = frand(-0.5, 0.5);
    }
    for (int i = 0; i < f->N * f->H; ++i) {
        f->wa[i] = frand(-1.0, 2.0);
        f->wb[i] = frand(-2.0, 2.0);
    }
    for (int i = 0; i < f->H * f->nn; ++i) f->s0[i] = frand(-0.1, 0.1);
}
static void fix_free(Fix *f) {
    free(f->q); free(f->k); free(f->v); free(f->wb); free(f->wa); free(f->s0);
    memset(f, 0, sizeof(*f));
}
static KernaTensor tq(Fix *f) { return mk(f->q, f->N, f->D); }
static KernaTensor tk(Fix *f) { return mk(f->k, f->N, f->D); }
static KernaTensor tv(Fix *f) { return mk(f->v, f->N, f->D); }
static KernaTensor twb(Fix *f) { return mk(f->wb, f->N, f->H); }
static KernaTensor twa(Fix *f) { return mk(f->wa, f->N, f->H); }
static KernaTensor ts0(Fix *f) { return mk(f->s0, f->H, f->nn); }

/* metrics recorded across all tests */
static double g_max_rel_out = 0.0, g_max_rel_fold = 0.0;
static size_t g_rollback_bytes = 0, g_fold_work_bytes = 0, g_rowinv_bytes = 0;
static size_t g_snapshot_vs_tape_bytes = 0, g_dot_bytes = 0, g_rng_mismatch = 0;
static size_t g_reject_indep_bytes = 0, g_crossblock_bytes = 0;

/* ---- T1 + T2-part: parity grid ------------------------------------------- */
static void t1_case(int dh, int k, int H) {
    Fix f;
    fix_alloc(&f, H, dh, k);
    fix_fill(&f, 0);
    const int N = f.N, D = f.D, nn = f.nn;
    float *out = xf((size_t)N * D);
    float *st = xf((size_t)H * nn);
    float *st_fold = xf((size_t)H * nn);
    float *work = xf((size_t)H * nn);
    memcpy(st, f.s0, (size_t)H * nn * sizeof(float));
    KernaTensor tstate = mk(st, H, nn);
    KernaTensor tout = mk(out, N, D);
    KernaTapeFoldTape tp;
    kerna_tape_fold_tape_init(&tp, k, H, dh);
    KernaTensor tq_ = tq(&f), tk_ = tk(&f), tv_ = tv(&f), twb_ = twb(&f), twa_ = twa(&f);
    kerna_tape_fold_verify_ex(&tp, work, &tout, &tstate, &tq_, &tk_, &tv_, &twb_, &twa_);

    /* T1a: verify outputs vs f64 sequential reference */
    double *ref_out = (double *)malloc((size_t)N * D * sizeof(double));
    ref_seq_f64(ref_out, NULL, f.s0, f.q, f.k, f.v, f.wb, f.wa, N, H, dh);
    double *outd = (double *)malloc((size_t)N * D * sizeof(double));
    for (int i = 0; i < N * D; ++i) outd[i] = (double)out[i];
    double rl = rel_l2(outd, ref_out, (size_t)N * D);
    if (rl > g_max_rel_out) g_max_rel_out = rl;
    CHECK(rl <= 1.0e-6, "T1 verify out rel L2 vs f64 ref <= 1e-6");
    free(ref_out); free(outd);

    /* T2a: committed state untouched by verify (0 bytes differ) */
    size_t diff = cmp_bytes(st, f.s0, (size_t)H * nn);
    if (diff > g_rollback_bytes) g_rollback_bytes = diff;
    CHECK(diff == 0, "T2 committed state bit-identical after verify");

    /* T1b/T1c: fold(a) vs reference state after a+1 rows and vs work at row a */
    const int acc_list[3] = {0, k / 2, k};
    for (int ai = 0; ai < 3; ++ai) {
        const int a = acc_list[ai];
        memcpy(st, f.s0, (size_t)H * nn * sizeof(float));
        kerna_tape_fold_fold(&tstate, &tp, a);
        double *ref_st = (double *)malloc((size_t)H * nn * sizeof(double));
        double *ref_tmp = (double *)malloc((size_t)(a + 1) * D * sizeof(double));
        ref_seq_f64(ref_tmp, ref_st, f.s0, f.q, f.k, f.v, f.wb, f.wa, a + 1, H, dh);
        double *foldd = (double *)malloc((size_t)H * nn * sizeof(double));
        for (int i = 0; i < H * nn; ++i) foldd[i] = (double)st[i];
        double rl2 = rel_l2(foldd, ref_st, (size_t)H * nn);
        if (rl2 > g_max_rel_fold) g_max_rel_fold = rl2;
        CHECK(rl2 <= 1.0e-6, "T1 fold state rel L2 vs f64 ref <= 1e-6");
        free(ref_st); free(ref_tmp); free(foldd);

        /* verifier working state after row a: verify the first a+1 rows alone */
        KernaTapeFoldTape tpa;
        kerna_tape_fold_tape_init(&tpa, a, H, dh);
        float *work_a = xf((size_t)H * nn);
        float *out_a = xf((size_t)(a + 1) * D);
        memcpy(st_fold, f.s0, (size_t)H * nn * sizeof(float));
        KernaTensor tsa = mk(st_fold, H, nn);
        KernaTensor toa = mk(out_a, a + 1, D);
        KernaTensor tqa = mk(f.q, a + 1, D), tka = mk(f.k, a + 1, D), tva = mk(f.v, a + 1, D);
        KernaTensor twba = mk(f.wb, a + 1, H), twaa = mk(f.wa, a + 1, H);
        kerna_tape_fold_verify_ex(&tpa, work_a, &toa, &tsa, &tqa, &tka, &tva, &twba, &twaa);
        size_t dw = cmp_bytes(st, work_a, (size_t)H * nn);
        if (dw > g_fold_work_bytes) g_fold_work_bytes = dw;
        CHECK(dw == 0, "T1 fold(a) bit-identical to verifier work state at row a");
        kerna_tape_fold_tape_free(&tpa);
        free(work_a); free(out_a);
    }

    kerna_tape_fold_tape_free(&tp);
    free(out); free(st); free(st_fold); free(work);
    fix_free(&f);
}

/* ---- T2: rollback pollution / reject independence ------------------------- */
static void t2_rollback(int dh, int k, int H) {
    Fix f;
    fix_alloc(&f, H, dh, k);
    fix_fill(&f, 0);
    const int N = f.N, D = f.D, nn = f.nn;
    float *out1 = xf((size_t)N * D), *out2 = xf((size_t)N * D);
    float *st = xf((size_t)H * nn), *st2 = xf((size_t)H * nn);
    memcpy(st, f.s0, (size_t)H * nn * sizeof(float));
    memcpy(st2, f.s0, (size_t)H * nn * sizeof(float));
    KernaTapeFoldTape tp;
    kerna_tape_fold_tape_init(&tp, k, H, dh);
    KernaTensor tstate = mk(st, H, nn);
    KernaTensor tout1 = mk(out1, N, D), tout2 = mk(out2, N, D);
    KernaTensor tq_ = tq(&f), tk_ = tk(&f), tv_ = tv(&f), twb_ = twb(&f), twa_ = twa(&f);

    /* reject whole block: fold(-1) touches nothing */
    kerna_tape_fold_verify(&tp, &tout1, &tstate, &tq_, &tk_, &tv_, &twb_, &twa_);
    kerna_tape_fold_fold(&tstate, &tp, -1);
    CHECK(cmp_bytes(st, f.s0, (size_t)H * nn) == 0, "T2 reject(-1) state bit-identical");
    CHECK(cmp_bytes(st, st2, (size_t)H * nn) == 0, "T2 state memcmp S0");

    /* verify determinism: re-verify the same block gives bit-identical outputs */
    kerna_tape_fold_verify(&tp, &tout2, &tstate, &tq_, &tk_, &tv_, &twb_, &twa_);
    CHECK(cmp_bytes(out1, out2, (size_t)N * D) == 0, "T2 re-verify outputs bit-identical");
    CHECK(cmp_bytes(st, st2, (size_t)H * nn) == 0, "T2 state still bit-identical after 2 verifies");

    /* accept a=0: only the anchor is committed; mutating rejected draft rows
     * 1..k to garbage must not change the committed state */
    float *state_a0 = xf((size_t)H * nn);
    memcpy(state_a0, f.s0, (size_t)H * nn * sizeof(float));
    KernaTensor tsa0 = mk(state_a0, H, nn);
    kerna_tape_fold_fold(&tsa0, &tp, 0);
    Fix g;
    fix_alloc(&g, H, dh, k);
    memcpy(g.q, f.q, (size_t)N * D * sizeof(float));
    memcpy(g.k, f.k, (size_t)N * D * sizeof(float));
    memcpy(g.v, f.v, (size_t)N * D * sizeof(float));
    memcpy(g.wb, f.wb, (size_t)N * H * sizeof(float));
    memcpy(g.wa, f.wa, (size_t)N * H * sizeof(float));
    memcpy(g.s0, f.s0, (size_t)H * nn * sizeof(float));
    for (int i = D; i < N * D; ++i) { g.q[i] = frand(-1, 1); g.k[i] = frand(-1, 1); g.v[i] = frand(-1, 1); }
    for (int i = H; i < N * H; ++i) { g.wa[i] = frand(-3, 3); g.wb[i] = frand(-3, 3); }
    KernaTapeFoldTape tg;
    kerna_tape_fold_tape_init(&tg, k, H, dh);
    float *outg = xf((size_t)N * D);
    float *stg = xf((size_t)H * nn);
    memcpy(stg, g.s0, (size_t)H * nn * sizeof(float));
    KernaTensor tsg = mk(stg, H, nn);
    KernaTensor tog = mk(outg, N, D);
    KernaTensor gq = tq(&g), gk = tk(&g), gv = tv(&g), gwb = twb(&g), gwa = twa(&g);
    kerna_tape_fold_verify(&tg, &tog, &tsg, &gq, &gk, &gv, &gwb, &gwa);
    kerna_tape_fold_fold(&tsg, &tg, 0);
    size_t d0 = cmp_bytes(state_a0, stg, (size_t)H * nn);
    if (d0 > g_reject_indep_bytes) g_reject_indep_bytes = d0;
    CHECK(d0 == 0, "T2 accept a=0 independent of rejected draft rows (0 bytes)");

    /* fold(a) independent of rows > a for a = k/2: restore g's rows 0..a to f
     * (keep rows a+1..k garbage) and compare fold(a) on f's tape vs g's tape */
    const int a = k / 2;
    for (int i = 0; i <= a; ++i) {
        memcpy(g.q + (size_t)i * D, f.q + (size_t)i * D, (size_t)D * sizeof(float));
        memcpy(g.k + (size_t)i * D, f.k + (size_t)i * D, (size_t)D * sizeof(float));
        memcpy(g.v + (size_t)i * D, f.v + (size_t)i * D, (size_t)D * sizeof(float));
        memcpy(g.wb + (size_t)i * H, f.wb + (size_t)i * H, (size_t)H * sizeof(float));
        memcpy(g.wa + (size_t)i * H, f.wa + (size_t)i * H, (size_t)H * sizeof(float));
    }
    float *st_orig = xf((size_t)H * nn), *st_mut = xf((size_t)H * nn);
    memcpy(st_orig, f.s0, (size_t)H * nn * sizeof(float));
    memcpy(st_mut, g.s0, (size_t)H * nn * sizeof(float));
    KernaTensor tso = mk(st_orig, H, nn), tsm = mk(st_mut, H, nn);
    kerna_tape_fold_fold(&tso, &tp, a);
    /* g has rows 0..a identical to f and rows a+1..k garbage */
    KernaTapeFoldTape tp_g;
    kerna_tape_fold_tape_init(&tp_g, a, H, dh);
    /* build tape by verifying g's first a+1 rows only (k=a views) */
    float *out_m = xf((size_t)(a + 1) * D);
    KernaTensor tom = mk(out_m, a + 1, D);
    KernaTensor gqa = mk(g.q, a + 1, D), gka = mk(g.k, a + 1, D), gva = mk(g.v, a + 1, D);
    KernaTensor gwba = mk(g.wb, a + 1, H), gwaa = mk(g.wa, a + 1, H);
    memcpy(st_mut, g.s0, (size_t)H * nn * sizeof(float));
    kerna_tape_fold_verify(&tp_g, &tom, &tsm, &gqa, &gka, &gva, &gwba, &gwaa);
    kerna_tape_fold_fold(&tsm, &tp_g, a);
    size_t dm = cmp_bytes(st_orig, st_mut, (size_t)H * nn);
    if (dm > g_reject_indep_bytes) g_reject_indep_bytes = dm;
    CHECK(dm == 0, "T2 fold(a) independent of rows > a (0 bytes)");

    kerna_tape_fold_tape_free(&tp);
    kerna_tape_fold_tape_free(&tg);
    kerna_tape_fold_tape_free(&tp_g);
    free(out1); free(out2); free(st); free(st2); free(state_a0);
    free(outg); free(stg); free(st_orig); free(st_mut); free(out_m);
    fix_free(&f); fix_free(&g);
}

/* ---- T3: row-invariant batch verify vs sequential 1-row decode ----------- */
static void t3_row_invariance(int dh, int H) {
    for (int k = 1; k <= KERNA_TAPEFOLD_MAX_K; ++k) {
        Fix f;
        fix_alloc(&f, H, dh, k);
        fix_fill(&f, 0);
        const int N = f.N, D = f.D, nn = f.nn;
        float *outB = xf((size_t)N * D);
        float *stB = xf((size_t)H * nn);
        memcpy(stB, f.s0, (size_t)H * nn * sizeof(float));
        KernaTapeFoldTape tp;
        kerna_tape_fold_tape_init(&tp, k, H, dh);
        KernaTensor tsB = mk(stB, H, nn), toB = mk(outB, N, D);
        KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
        kerna_tape_fold_verify(&tp, &toB, &tsB, &fq, &fk, &fv, &fwb, &fwa);
        kerna_tape_fold_fold(&tsB, &tp, k);

        /* sequential single-row decode: verify(k=0) + fold(0) per row */
        float *outS = xf((size_t)N * D);
        float *stS = xf((size_t)H * nn);
        memcpy(stS, f.s0, (size_t)H * nn * sizeof(float));
        KernaTapeFoldTape t1;
        kerna_tape_fold_tape_init(&t1, 0, H, dh);
        for (int r = 0; r < N; ++r) {
            KernaTensor tsS = mk(stS, H, nn);
            KernaTensor toS = mk(outS + (size_t)r * D, 1, D);
            KernaTensor rq = mk(f.q + (size_t)r * D, 1, D);
            KernaTensor rk = mk(f.k + (size_t)r * D, 1, D);
            KernaTensor rv = mk(f.v + (size_t)r * D, 1, D);
            KernaTensor rwb = mk(f.wb + (size_t)r * H, 1, H);
            KernaTensor rwa = mk(f.wa + (size_t)r * H, 1, H);
            kerna_tape_fold_verify(&t1, &toS, &tsS, &rq, &rk, &rv, &rwb, &rwa);
            kerna_tape_fold_fold(&tsS, &t1, 0);
        }
        size_t dout = cmp_bytes(outB, outS, (size_t)N * D);
        size_t dst = cmp_bytes(stB, stS, (size_t)H * nn);
        if (dout > g_rowinv_bytes) g_rowinv_bytes = dout;
        if (dst > g_rowinv_bytes) g_rowinv_bytes = dst;
        CHECK(dout == 0, "T3 batch verify outputs == sequential decode (bit-identical)");
        CHECK(dst == 0, "T3 batch commit state == sequential decode state (bit-identical)");

        kerna_tape_fold_tape_free(&tp);
        kerna_tape_fold_tape_free(&t1);
        free(outB); free(stB); free(outS); free(stS);
        fix_free(&f);
    }
}

/* ---- T4: fixed-K-split reduction ----------------------------------------- */
static float ref_dot_fixed(const float *x, const float *w, int K, int wstride) {
    float lane[16];
    for (int l = 0; l < 16; ++l) lane[l] = 0.0f;
    for (int j = 0; j < K; ++j) {
        volatile float p = x[j] * w[(size_t)j * (size_t)wstride];
        volatile float s = lane[j % 16] + (float)p;
        lane[j % 16] = (float)s;
    }
    for (int wd = 8; wd >= 1; wd >>= 1)
        for (int i = 0; i < wd; ++i) {
            volatile float s = lane[2 * i] + lane[2 * i + 1];
            lane[i] = (float)s;
        }
    return lane[0];
}

static void t4_fixed_reduction(void) {
    /* dot_fixed vs independent volatile reference, K = 1..80 */
    float x[128], w[128 * 5];
    for (int i = 0; i < 128; ++i) x[i] = frand(-1, 1);
    for (int i = 0; i < 128 * 5; ++i) w[i] = frand(-1, 1);
    size_t mismatch = 0;
    for (int K = 1; K <= 80; ++K) {
        for (int wstride = 1; wstride <= 5; wstride += 2) {
            float a = kerna_tf_dot_fixed(x, w, K, wstride);
            float b = ref_dot_fixed(x, w, K, wstride);
            uint32_t ab, bb;
            memcpy(&ab, &a, 4); memcpy(&bb, &b, 4);
            if (ab != bb) ++mismatch;
        }
    }
    if (mismatch > g_dot_bytes) g_dot_bytes = mismatch;
    CHECK(mismatch == 0, "T4 dot_fixed == independent reference K=1..80");

    /* row-invariant projection: R=1..16 vs single-row calls, batched vs rowinv */
    const int Ks[5] = {7, 16, 17, 33, 64};
    const int M = 9;
    size_t proj_bad = 0;
    for (int ki = 0; ki < 5; ++ki) {
        const int K = Ks[ki];
        float *X = xf((size_t)16 * K);
        float *W = xf((size_t)K * M);
        float *Y1 = xf((size_t)16 * M);
        float *Y2 = xf((size_t)16 * M);
        float *Yp = xf((size_t)16 * M);
        float *Yperm = xf((size_t)16 * M);
        float *Xp = xf((size_t)16 * K);
        for (int i = 0; i < 16 * K; ++i) X[i] = frand(-1, 1);
        for (int i = 0; i < K * M; ++i) W[i] = frand(-1, 1);
        for (int R = 1; R <= 16; ++R) {
            kerna_tf_proj_rowinv(Y1, X, R, W, K, M);
            kerna_tf_proj_rowinv_batched(Y2, X, R, W, K, M);
            if (cmp_bytes(Y1, Y2, (size_t)R * M) != 0) ++proj_bad;
            /* single-row calls (R=1 on each row slice) */
            for (int r = 0; r < R; ++r) {
                kerna_tf_proj_rowinv(Yp, X + (size_t)r * K, 1, W, K, M);
                if (cmp_bytes(Y1 + (size_t)r * M, Yp, (size_t)M) != 0) ++proj_bad;
            }
        }
        /* row permutation: reverse the 16 rows, outputs reverse exactly */
        for (int r = 0; r < 16; ++r)
            memcpy(Xp + (size_t)r * K, X + (size_t)(15 - r) * K, (size_t)K * sizeof(float));
        kerna_tf_proj_rowinv(Y1, X, 16, W, K, M);
        kerna_tf_proj_rowinv(Yperm, Xp, 16, W, K, M);
        for (int r = 0; r < 16; ++r)
            if (cmp_bytes(Yperm + (size_t)r * M, Y1 + (size_t)(15 - r) * M, (size_t)M) != 0) ++proj_bad;
        free(X); free(W); free(Y1); free(Y2); free(Yp); free(Yperm); free(Xp);
    }
    CHECK(proj_bad == 0, "T4 rowinv projection R=1..16 / batched / single-row / perm byte-identical");
}

/* ---- T5: position-keyed sampling RNG -------------------------------------- */
static uint64_t ref_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static uint64_t ref_pos_key_hash(uint64_t seed, int64_t position, uint32_t salt) {
    uint64_t h = seed ^ 0x243F6A8885A308D3ULL;
    h = ref_splitmix64(h ^ ((uint64_t)position * 0x9E3779B97F4A7C15ULL));
    h = ref_splitmix64(h ^ (((uint64_t)salt << 32) ^ 0xD1B54A32D192ED03ULL));
    return ref_splitmix64(h);
}

static void t5_position_rng(void) {
    size_t mm = 0;
    const uint64_t seeds[4] = {0ULL, 1ULL, 0xDEADBEEFCAFEBABEULL, 0x0123456789ABCDEFULL};
    for (int si = 0; si < 4; ++si) {
        for (int64_t pos = -2; pos <= 70; ++pos) {
            for (uint32_t salt = 0; salt < 3; ++salt) {
                uint64_t h = kerna_tf_pos_key_hash(seeds[si], pos, salt);
                if (h != ref_pos_key_hash(seeds[si], pos, salt)) ++mm;
                uint32_t u = kerna_tf_pos_key_u32(seeds[si], pos, salt);
                if (u != (uint32_t)(ref_pos_key_hash(seeds[si], pos, salt) >> 32)) ++mm;
            }
        }
    }
    if (mm > g_rng_mismatch) g_rng_mismatch = mm;
    CHECK(mm == 0, "T5 pos-key hash == independent splitmix64 reference");
    CHECK(kerna_tf_pos_key_hash(11, 5, 0) != kerna_tf_pos_key_hash(12, 5, 0), "T5 seed changes draw");
    CHECK(kerna_tf_pos_key_hash(11, 5, 0) != kerna_tf_pos_key_hash(11, 6, 0), "T5 position changes draw");
    CHECK(kerna_tf_pos_key_hash(11, 5, 0) != kerna_tf_pos_key_hash(11, 5, 1), "T5 salt changes draw");
    CHECK(kerna_tf_pos_key_hash(11, -1, 0) != kerna_tf_pos_key_hash(11, 0, 0), "T5 negative position distinct");

    /* uniform in [0,1), mean ~ 0.5 */
    double sum = 0.0; int range_bad = 0;
    for (int64_t p = 0; p < 20000; ++p) {
        float u = kerna_tf_pos_key_uniform(7, p, 0);
        if (!(u >= 0.0f && u < 1.0f)) ++range_bad;
        sum += (double)u;
    }
    double mean = sum / 20000.0;
    CHECK(range_bad == 0, "T5 uniform in [0,1)");
    CHECK(mean > 0.49 && mean < 0.51, "T5 uniform mean ~ 0.5");

    /* purity under speculation history: the draw at position p is the same
     * whether positions were consumed in blocks of 1, in blocks of 8 with
     * rejections, or re-derived after a rewind */
    float base[64];
    for (int p = 0; p < 64; ++p) base[p] = kerna_tf_pos_key_uniform(0xC0FFEEULL, p, 3);
    size_t pure_bad = 0;
    for (int scenario = 0; scenario < 3; ++scenario) {
        int p = 0;
        while (p < 64) {
            int k = (scenario == 0) ? 1 : (scenario == 1 ? 8 : 16);
            int a = (scenario == 0) ? 0 : ((p * 7 + scenario) % (k + 1));
            /* emitted count = a + 1; rejected draft draws are never consumed
             * from a stateful counter because the draw is keyed by position */
            for (int e = 0; e < a + 1 && p < 64; ++e, ++p) {
                if (kerna_tf_pos_key_uniform(0xC0FFEEULL, p, 3) != base[p]) ++pure_bad;
            }
            /* rewind to p after rejection of the rest: no shift observed */
        }
    }
    if (pure_bad > g_rng_mismatch) g_rng_mismatch = pure_bad;
    CHECK(pure_bad == 0, "T5 draws invariant across block sizes / rejection history");

    /* categorical: deterministic, valid, distribution matches probs */
    const float probs[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    int cnt[4] = {0, 0, 0, 0};
    int bad = 0;
    const int NT = 20000;
    for (int64_t p = 0; p < NT; ++p) {
        int idx = kerna_tf_pos_key_categorical(99, p, 1, probs, 4);
        if (idx < 0 || idx >= 4) { ++bad; continue; }
        cnt[idx]++;
        if (idx != kerna_tf_pos_key_categorical(99, p, 1, probs, 4)) ++bad;
    }
    CHECK(bad == 0, "T5 categorical deterministic + in range");
    /* 20000 draws: 4-sigma of p=0.4 is ~0.0044; use +-0.02 windows */
    CHECK(fabs(cnt[0] / (double)NT - 0.1) < 0.02 && fabs(cnt[1] / (double)NT - 0.2) < 0.02 &&
          fabs(cnt[2] / (double)NT - 0.3) < 0.02 && fabs(cnt[3] / (double)NT - 0.4) < 0.02,
          "T5 categorical distribution matches probs");
    /* boundary: u < acc walk — with probs[0] = 1.0 always returns 0 */
    const float one[2] = {1.0f, 0.0f};
    int always0 = 1;
    for (int64_t p = 0; p < 200; ++p)
        if (kerna_tf_pos_key_categorical(5, p, 0, one, 2) != 0) always0 = 0;
    CHECK(always0 == 1, "T5 categorical degenerate prob 1.0 -> index 0");
}

/* ---- T6: exact byte accounting -------------------------------------------- */
static void t6_memory(void) {
    KernaTapeFoldMem m = kerna_tape_fold_mem(4, 4, 16);
    CHECK(m.N == 5 && m.state_B == 4096u && m.tape_row_B == 528u && m.tape_B == 2640u &&
          m.working_state_B == 4096u && m.tape_fold_total_B == 10832u &&
          m.snapshot_per_candidate_B == 20480u && m.snapshot_baseline_B == 24576u,
          "T6 mem (k=4,H=4,dh=16) exact bytes");
    CHECK(fabs(m.ratio_per_row - 4096.0 / 528.0) < 1e-9 &&
          fabs(m.ratio_total - 24576.0 / 10832.0) < 1e-9, "T6 mem ratios (k=4,dh=16)");

    m = kerna_tape_fold_mem(8, 4, 32);
    CHECK(m.N == 9 && m.state_B == 16384u && m.tape_row_B == 1040u && m.tape_B == 9360u &&
          m.tape_fold_total_B == 42128u && m.snapshot_baseline_B == 163840u,
          "T6 mem (k=8,H=4,dh=32) exact bytes");
    CHECK(fabs(m.ratio_per_row - 16384.0 / 1040.0) < 1e-9 &&
          fabs(m.ratio_total - 163840.0 / 42128.0) < 1e-9, "T6 mem ratios (k=8,dh=32)");

    m = kerna_tape_fold_mem(16, 4, 64);
    CHECK(m.N == 17 && m.state_B == 65536u && m.tape_row_B == 2064u && m.tape_B == 35088u &&
          m.tape_fold_total_B == 166160u && m.snapshot_baseline_B == 1179648u &&
          m.snapshot_per_candidate_B == 1114112u,
          "T6 mem (k=16,H=4,dh=64) exact bytes");
    CHECK(fabs(m.ratio_per_row - 65536.0 / 2064.0) < 1e-9 &&
          fabs(m.ratio_total - 1179648.0 / 166160.0) < 1e-9, "T6 mem ratios (k=16,dh=64)");
    CHECK(m.ratio_per_row > 31.75 && m.ratio_per_row < 31.76, "T6 dh=64 per-row tape 31.75x smaller");
}

/* ---- T7: snapshot-per-candidate baseline equivalence ---------------------- */
static void t7_snapshot_baseline(int dh, int k, int H) {
    Fix f;
    fix_alloc(&f, H, dh, k);
    fix_fill(&f, 0);
    const int N = f.N, D = f.D, nn = f.nn;
    KernaTapeFoldTape tp;
    kerna_tape_fold_tape_init(&tp, k, H, dh);
    float *outT = xf((size_t)N * D), *outS = xf((size_t)N * D);
    float *stT = xf((size_t)H * nn), *stS = xf((size_t)H * nn);
    memcpy(stT, f.s0, (size_t)H * nn * sizeof(float));
    memcpy(stS, f.s0, (size_t)H * nn * sizeof(float));
    KernaTensor tsT = mk(stT, H, nn), tsS = mk(stS, H, nn);
    KernaTensor toT = mk(outT, N, D), toS = mk(outS, N, D);
    KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
    kerna_tape_fold_verify(&tp, &toT, &tsT, &fq, &fk, &fv, &fwb, &fwa);
    CHECK(kerna_tf_snapshot_bytes(N, H, dh) == (size_t)(N + 1) * (size_t)H * (size_t)nn * sizeof(float),
          "T7 snapshot bytes exact");
    float *cand = xf((size_t)(N + 1) * (size_t)H * (size_t)nn);
    kerna_tf_snapshot_verify(cand, &toS, &tsS, &fq, &fk, &fv, &fwb, &fwa, N, H, dh);
    size_t dout = cmp_bytes(outT, outS, (size_t)N * D);
    if (dout > g_snapshot_vs_tape_bytes) g_snapshot_vs_tape_bytes = dout;
    CHECK(dout == 0, "T7 snapshot verify outputs == tape verify outputs (0 bytes)");

    const int acc_list[3] = {0, k / 2, k};
    for (int ai = 0; ai < 3; ++ai) {
        const int a = acc_list[ai];
        memcpy(stT, f.s0, (size_t)H * nn * sizeof(float));
        memcpy(stS, f.s0, (size_t)H * nn * sizeof(float));
        kerna_tape_fold_fold(&tsT, &tp, a);
        kerna_tf_snapshot_commit(&tsS, cand, N, H, dh, a);
        size_t ds = cmp_bytes(stT, stS, (size_t)H * nn);
        if (ds > g_snapshot_vs_tape_bytes) g_snapshot_vs_tape_bytes = ds;
        CHECK(ds == 0, "T7 snapshot commit state == fold state (0 bytes)");
    }
    kerna_tape_fold_tape_free(&tp);
    free(outT); free(outS); free(stT); free(stS); free(cand);
    fix_free(&f);
}

/* ---- T8: edge cases + commit(work) copy path ------------------------------ */
static void t8_edges(void) {
    /* k=0 single row: verify + fold(0) == cycle(0) == reference */
    {
        Fix f;
        fix_alloc(&f, 4, 16, 0);
        fix_fill(&f, 0);
        const int N = 1, D = f.D, nn = f.nn;
        float *out = xf((size_t)D), *st = xf((size_t)4 * nn), *st2 = xf((size_t)4 * nn);
        memcpy(st, f.s0, (size_t)4 * nn * sizeof(float));
        memcpy(st2, f.s0, (size_t)4 * nn * sizeof(float));
        KernaTapeFoldTape tp;
        kerna_tape_fold_tape_init(&tp, 0, 4, 16);
        KernaTensor ts = mk(st, 4, nn), tout = mk(out, N, D);
        KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
        kerna_tape_fold_verify(&tp, &tout, &ts, &fq, &fk, &fv, &fwb, &fwa);
        kerna_tape_fold_fold(&ts, &tp, 0);
        KernaTensor ts2 = mk(st2, 4, nn);
        kerna_tape_fold_cycle(&tp, &ts2, &tout, &fq, &fk, &fv, &fwb, &fwa, 0);
        CHECK(cmp_bytes(st, st2, (size_t)4 * nn) == 0, "T8 k=0 fold == cycle(0) bit-identical");
        double *ref_out = (double *)malloc((size_t)D * sizeof(double));
        double *ref_st = (double *)malloc((size_t)4 * nn * sizeof(double));
        ref_seq_f64(ref_out, ref_st, f.s0, f.q, f.k, f.v, f.wb, f.wa, 1, 4, 16);
        double *od = (double *)malloc((size_t)D * sizeof(double));
        for (int i = 0; i < D; ++i) od[i] = (double)out[i];
        CHECK(rel_l2(od, ref_out, (size_t)D) <= 1.0e-6, "T8 k=0 output vs f64 ref");
        free(ref_out); free(ref_st); free(od);
        kerna_tape_fold_tape_free(&tp);
        free(out); free(st); free(st2);
        fix_free(&f);
    }
    /* dh=8 H=1 and dh=12 H=3 parity */
    {
        const int dhs[2] = {8, 12};
        const int Hs[2] = {1, 3};
        for (int c = 0; c < 2; ++c) {
            Fix f;
            fix_alloc(&f, Hs[c], dhs[c], 5);
            fix_fill(&f, 0);
            const int N = f.N, D = f.D, nn = f.nn;
            float *out = xf((size_t)N * D), *st = xf((size_t)f.H * nn);
            memcpy(st, f.s0, (size_t)f.H * nn * sizeof(float));
            KernaTapeFoldTape tp;
            kerna_tape_fold_tape_init(&tp, 5, f.H, dhs[c]);
            KernaTensor ts = mk(st, f.H, nn), tout = mk(out, N, D);
            KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
            kerna_tape_fold_verify(&tp, &tout, &ts, &fq, &fk, &fv, &fwb, &fwa);
            kerna_tape_fold_fold(&ts, &tp, 5);
            double *ref_out = (double *)malloc((size_t)N * D * sizeof(double));
            ref_seq_f64(ref_out, NULL, f.s0, f.q, f.k, f.v, f.wb, f.wa, N, f.H, dhs[c]);
            double *od = (double *)malloc((size_t)N * D * sizeof(double));
            for (int i = 0; i < N * D; ++i) od[i] = (double)out[i];
            CHECK(rel_l2(od, ref_out, (size_t)N * D) <= 1.0e-6, "T8 dh 8/12 H=1/3 output parity");
            free(ref_out); free(od);
            kerna_tape_fold_tape_free(&tp);
            free(out); free(st);
            fix_free(&f);
        }
    }
    /* zero q/k (L2 clamp) and extreme gate logits: finite outputs, 0 pollution */
    {
        Fix f;
        fix_alloc(&f, 4, 16, 8);
        fix_fill(&f, 0);
        for (int i = 0; i < 2 * f.D; ++i) { f.q[i] = 0.0f; f.k[i] = 0.0f; }
        for (int i = 0; i < f.N * f.H; ++i) {
            f.wa[i] = (i & 1) ? 20.0f : -20.0f;
            f.wb[i] = (i & 2) ? 12.0f : -12.0f;
        }
        const int N = f.N, D = f.D, nn = f.nn;
        float *out = xf((size_t)N * D), *st = xf((size_t)4 * nn);
        memcpy(st, f.s0, (size_t)4 * nn * sizeof(float));
        KernaTapeFoldTape tp;
        kerna_tape_fold_tape_init(&tp, 8, 4, 16);
        KernaTensor ts = mk(st, 4, nn), tout = mk(out, N, D);
        KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
        kerna_tape_fold_verify(&tp, &tout, &ts, &fq, &fk, &fv, &fwb, &fwa);
        int fin = 1;
        for (int i = 0; i < N * D; ++i) if (!isfinite(out[i])) fin = 0;
        CHECK(fin == 1, "T8 zero q/k + extreme gates finite outputs");
        CHECK(cmp_bytes(st, f.s0, (size_t)4 * nn) == 0, "T8 edge case state untouched by verify");
        kerna_tape_fold_tape_free(&tp);
        free(out); free(st);
        fix_free(&f);
    }
    /* commit(work) copy path (accepted == k) == fold path byte-identical */
    {
        Fix f;
        fix_alloc(&f, 4, 32, 8);
        fix_fill(&f, 0);
        const int N = f.N, D = f.D, nn = f.nn;
        float *out = xf((size_t)N * D), *work = xf((size_t)4 * nn);
        float *st_fold = xf((size_t)4 * nn), *st_copy = xf((size_t)4 * nn);
        memcpy(st_fold, f.s0, (size_t)4 * nn * sizeof(float));
        memcpy(st_copy, f.s0, (size_t)4 * nn * sizeof(float));
        KernaTapeFoldTape tp;
        kerna_tape_fold_tape_init(&tp, 8, 4, 32);
        KernaTensor tsf = mk(st_fold, 4, nn), tsc = mk(st_copy, 4, nn), tout = mk(out, N, D);
        KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
        kerna_tape_fold_verify_ex(&tp, work, &tout, &tsf, &fq, &fk, &fv, &fwb, &fwa);
        kerna_tape_fold_fold(&tsf, &tp, 8);
        kerna_tape_fold_tape_free(&tp);
        /* fresh copy-path cycle: verify_ex then commit(work, accepted=k) */
        kerna_tape_fold_tape_init(&tp, 8, 4, 32);
        kerna_tape_fold_verify_ex(&tp, work, &tout, &tsc, &fq, &fk, &fv, &fwb, &fwa);
        kerna_tape_fold_commit(&tp, &tsc, work, 8);
        CHECK(cmp_bytes(st_fold, st_copy, (size_t)4 * nn) == 0,
              "T8 commit(work, k) copy path == fold(k) (0 bytes)");
        /* commit(work=NULL) forces fold path */
        float *st_fold2 = xf((size_t)4 * nn);
        memcpy(st_fold2, f.s0, (size_t)4 * nn * sizeof(float));
        KernaTensor tsf2 = mk(st_fold2, 4, nn);
        kerna_tape_fold_verify_ex(&tp, work, &tout, &tsf2, &fq, &fk, &fv, &fwb, &fwa);
        kerna_tape_fold_commit(&tp, &tsf2, NULL, 8);
        CHECK(cmp_bytes(st_fold, st_fold2, (size_t)4 * nn) == 0,
              "T8 commit(work=NULL) fold path identical");
        kerna_tape_fold_tape_free(&tp);
        free(out); free(work); free(st_fold); free(st_copy); free(st_fold2);
        fix_free(&f);
    }
}

/* ---- T9: cross-block concatenation == one block --------------------------- */
static void t9_cross_block(int dh, int H) {
    const int k = 8, N1 = k + 1;           /* block 1: 9 rows, accept 3 -> 4 rows committed */
    const int acc1 = 3, nxt = N1 - (acc1 + 1); /* leftover rows 4..8 = 5 rows, then block 2 */
    const int total = 13;                  /* 4 committed + 9 new rows */
    Fix f;
    fix_alloc(&f, H, dh, total - 1);       /* 13 rows in one block (k=12) */
    fix_fill(&f, 0);
    const int D = f.D, nn = f.nn;
    float *out_one = xf((size_t)total * D);
    float *st_one = xf((size_t)H * nn);
    memcpy(st_one, f.s0, (size_t)H * nn * sizeof(float));
    KernaTapeFoldTape tp1;
    kerna_tape_fold_tape_init(&tp1, total - 1, H, dh);
    KernaTensor ts1 = mk(st_one, H, nn), to1 = mk(out_one, total, D);
    KernaTensor fq = tq(&f), fk = tk(&f), fv = tv(&f), fwb = twb(&f), fwa = twa(&f);
    kerna_tape_fold_verify(&tp1, &to1, &ts1, &fq, &fk, &fv, &fwb, &fwa);
    kerna_tape_fold_fold(&ts1, &tp1, total - 1);

    /* block path: block 1 = rows 0..8 (k=8), accept 3; block 2 = rows 9..17? no:
     * block 2 starts at row 4 (anchor = row 4) and uses rows 4..12 (9 rows, k=8) */
    float *st_blk = xf((size_t)H * nn);
    memcpy(st_blk, f.s0, (size_t)H * nn * sizeof(float));
    KernaTensor tsb = mk(st_blk, H, nn);
    float *out_b1 = xf((size_t)N1 * D);
    KernaTapeFoldTape tb1;
    kerna_tape_fold_tape_init(&tb1, k, H, dh);
    KernaTensor tob1 = mk(out_b1, N1, D);
    KernaTensor q1 = mk(f.q, N1, D), k1 = mk(f.k, N1, D), v1 = mk(f.v, N1, D);
    KernaTensor wb1 = mk(f.wb, N1, H), wa1 = mk(f.wa, N1, H);
    kerna_tape_fold_cycle(&tb1, &tsb, &tob1, &q1, &k1, &v1, &wb1, &wa1, acc1);

    float *out_b2 = xf((size_t)N1 * D);
    KernaTapeFoldTape tb2;
    kerna_tape_fold_tape_init(&tb2, k, H, dh);
    KernaTensor tob2 = mk(out_b2, N1, D);
    KernaTensor q2 = mk(f.q + (size_t)4 * D, N1, D), k2 = mk(f.k + (size_t)4 * D, N1, D),
               v2 = mk(f.v + (size_t)4 * D, N1, D);
    KernaTensor wb2 = mk(f.wb + (size_t)4 * H, N1, H), wa2 = mk(f.wa + (size_t)4 * H, N1, H);
    kerna_tape_fold_cycle(&tb2, &tsb, &tob2, &q2, &k2, &v2, &wb2, &wa2, k);

    size_t dbo = cmp_bytes(out_b2, out_one + (size_t)4 * D, (size_t)N1 * D);
    size_t dbs = cmp_bytes(st_blk, st_one, (size_t)H * nn);
    if (dbo > g_crossblock_bytes) g_crossblock_bytes = dbo;
    if (dbs > g_crossblock_bytes) g_crossblock_bytes = dbs;
    CHECK(dbo == 0, "T9 cross-block outputs == single 13-row block (0 bytes)");
    CHECK(dbs == 0, "T9 cross-block final state == single 13-row block (0 bytes)");

    /* block 1 outputs 0..3 also equal rows 0..3 of the single block */
    CHECK(cmp_bytes(out_b1, out_one, (size_t)(acc1 + 1) * D) == 0,
          "T9 block1 committed rows == single block rows 0..3 (0 bytes)");

    kerna_tape_fold_tape_free(&tp1);
    kerna_tape_fold_tape_free(&tb1);
    kerna_tape_fold_tape_free(&tb2);
    free(out_one); free(st_one); free(out_b1); free(out_b2); free(st_blk);
    fix_free(&f);
}

int main(void) {
    /* T1 + T2 over dh {8,12,16,32,48,64} x k {0,1,4,8,16}, H=4 */
    const int dhs[6] = {8, 12, 16, 32, 48, 64};
    const int ks[5] = {0, 1, 4, 8, 16};
    for (int di = 0; di < 6; ++di)
        for (int ki = 0; ki < 5; ++ki)
            t1_case(dhs[di], ks[ki], 4);

    /* T2 rollback/reject independence on the three benchmark dh */
    t2_rollback(16, 16, 4);
    t2_rollback(32, 8, 4);
    t2_rollback(64, 16, 4);

    /* T3 row-invariance, k=1..16 */
    t3_row_invariance(12, 4);
    t3_row_invariance(16, 4);
    t3_row_invariance(32, 4);
    t3_row_invariance(64, 4);

    /* T4 fixed-K-split reduction */
    t4_fixed_reduction();

    /* T5 position-keyed RNG */
    t5_position_rng();

    /* T6 memory accounting */
    t6_memory();

    /* T7 snapshot-per-candidate baseline equivalence */
    t7_snapshot_baseline(16, 4, 4);
    t7_snapshot_baseline(32, 8, 4);
    t7_snapshot_baseline(64, 16, 4);

    /* T8 edges */
    t8_edges();

    /* T9 cross-block */
    t9_cross_block(16, 4);
    t9_cross_block(32, 4);
    t9_cross_block(64, 4);

    printf("V126_MAX_REL_OUT=%.3e\n", g_max_rel_out);
    printf("V126_MAX_REL_FOLD=%.3e\n", g_max_rel_fold);
    printf("V126_ROLLBACK_BYTES=%zu\n", g_rollback_bytes);
    printf("V126_FOLD_VS_WORK_BYTES=%zu\n", g_fold_work_bytes);
    printf("V126_ROWINV_BYTES=%zu\n", g_rowinv_bytes);
    printf("V126_SNAPSHOT_VS_TAPE_BYTES=%zu\n", g_snapshot_vs_tape_bytes);
    printf("V126_DOT_MISMATCH=%zu\n", g_dot_bytes);
    printf("V126_RNG_MISMATCH=%zu\n", g_rng_mismatch);
    printf("V126_REJECT_INDEP_BYTES=%zu\n", g_reject_indep_bytes);
    printf("V126_CROSSBLOCK_BYTES=%zu\n", g_crossblock_bytes);
    printf("V126_TESTS=%d\n", g_tests);
    printf("V126_FAILS=%d\n", g_fails);
    if (g_fails == 0) printf("V126_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
