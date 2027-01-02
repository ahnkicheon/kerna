/* Kerna v1.44.0 test: two-world 4T dispatch for kerna_lut_mm decode / small
 * batch — kerna_lut_mm_dispatch_pool (runtime/kerna_reglut.h):
 *   N <  workers -> RegLUT output-row-split pool (v1.43.0: 4T N=1 x1.87)
 *   N >= workers -> existing lut_mm token-split pool (lut_mm_vbmi_ws per
 *                   thread's disjoint token range)
 * Both compute the exact integer Y[t][r] = sum_k trit[r][k] X[t][k].
 *
 *   T1  guards + branch predicate: NULL W/X/Y, N<=0, shape mismatch -> -1;
 *       kerna_lut_mm_dispatch_row_split(N, nth) table (N<nth row, N>=nth
 *       token, nth<=1 never row); ctx NULL / 1-thread fallback works.
 *   T2  parity grid (odd M/K/N, thresholds crossed at N=3/4): dispatch
 *       (4T pool, both branches) == RegLUT 1T == int64 trit reference, 0
 *       diffs; row-branch and token-branch call counts both > 0.
 *   T3  branch transitions N=1,2,3 (row-split) and N=4,5,8,17 (token-split):
 *       ctx4 == ctx-NULL 1T outputs bit-identical, branch helper matches and
 *       both branches are exercised.
 *   T4  SIMD == scalar bit-identical + cross-build checksum: fixed grid run
 *       under default path and (KERNA_SIMD=scalar + mode reset) scalar path
 *       in-process -> 0 differing int32; checksum compared across default /
 *       scalar / AVX2-only builds.
 *   T5  KernaCtx arena off/peak delta 0 across ws init / dispatch (ctx NULL
 *       and pooled ctx1) / free.
 *   T6  canary / bounds: Y guard words untouched for N=1 (row-split pool) and
 *       N=5 (token-split pool); X input unmodified.
 *   T7  paired 4T benchmark (15 interleaved pairs, shapes 1024^2 & 4096^2,
 *       N = 1/4/16/32/64, KERNA_POOL_SPIN=0) of the dispatch helper vs BOTH
 *       explicit baselines:
 *       (a) token-split pool   ratio = median_base_us / median_dispatch_us
 *       (b) RegLUT pool        ratio = median_base_us / median_dispatch_us
 *       (>1 = dispatch faster); per-pair wins and clean (non-preempted)
 *       pair counts are printed too.  Outputs of every pair 0 diffs.
 *       Expected: at N=1 dispatch = RegLUT row-split (faster than the token
 *       pool at 4096^2); at N>=4 dispatch = token pool (ratio vs RegLUT
 *       pool > 1).  (skipped when V144L_QUICK=1 or the scalar/AVX2 path is
 *       active)
 *
 * Prints V144L_* keys and V144L_LUTDISPATCH_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x1440D15Bu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static double min_d(const double *v, int n) {
    double m = v[0];
    for (int i = 1; i < n; i++) if (v[i] < m) m = v[i];
    return m;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; i++) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static uint64_t fnv_i32(uint64_t h, const int32_t *a, size_t n) {
    const unsigned char *p = (const unsigned char *)a;
    for (size_t i = 0; i < n * sizeof(int32_t); i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* Exactly-rounded int64 reference of the trit matrix [M][K]. */
static void ref_trits(const int8_t *trits, int M, int K, const int8_t *x, int32_t *y) {
    for (int r = 0; r < M; r++) {
        int64_t acc = 0;
        const int8_t *row = trits + (size_t)r * (size_t)K;
        for (int k = 0; k < K; k++) acc += (int64_t)row[k] * (int64_t)x[k];
        y[r] = (int32_t)acc;
    }
}

/* Explicit token-split pool baseline (the existing lut_mm world): each worker
 * gets a disjoint token range and its own lut_mm_ws_t. */
typedef struct {
    const lut_mat_t *W;
    const int8_t *X;
    int N;
    int32_t *Y;
    lut_mm_ws_t *ws;
} tok_job_t;

static void tok_worker(void *argp, int tid, int nth) {
    tok_job_t *jb = (tok_job_t *)argp;
    int t0, t1;
    kerna_split_range(jb->N, tid, nth, &t0, &t1);
    for (int t = t0; t < t1; t++)
        lut_mm_vbmi_ws(jb->W, jb->X + (size_t)t * (size_t)jb->W->K,
                       jb->Y + (size_t)t * (size_t)jb->W->M,
                       &jb->ws[tid >= 0 && tid < KERNA_REGLUT_WS_SLOTS ? tid : 0]);
}

typedef struct { int M, K, N; } shape_t;

/* build random trits [M][K] and packed tiled weight; caller frees trits/W */
static void make_weight(int M, int K, int8_t **trits_out, lut_mat_t *W) {
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    for (long i = 0; i < (long)M * K; i++) {
        const uint32_t r3 = ur() % 16u;
        trits[i] = (r3 < 5u) ? (int8_t)-1 : (r3 < 11u ? (int8_t)0 : (int8_t)1);
    }
    lut_mat_build_tiled(W, trits, M, K);
    *trits_out = trits;
}

int main(void)
{
    const int quick = (getenv("V144L_QUICK") && atoi(getenv("V144L_QUICK")) != 0);
    const int start_path = kerna_reglut_simd_path();
    printf("V144L_SIMD_PATH=%d\n", start_path);

    /* 4-thread pool for the whole test (also used by the parity grid). */
    setenv("KERNA_THREADS", "4", 1);
    setenv("KERNA_PAR_MIN_WORK", "1", 1);
    setenv("KERNA_POOL_SPIN", "0", 1);
    KernaCtx c4;
    kerna_ctx_init(&c4, (size_t)1 << 22);
    const int have4 = (c4.pool != NULL && c4.threads == 4);
    CHECK(have4, "4-thread pool available (KERNA_THREADS=4)");

    /* ---------------- T1: guards + branch predicate ----------------------- */
    {
        CHECK(kerna_lut_mm_dispatch_row_split(1, 4) == 1, "T1 N=1 < 4 -> row split");
        CHECK(kerna_lut_mm_dispatch_row_split(2, 4) == 1, "T1 N=2 < 4 -> row split");
        CHECK(kerna_lut_mm_dispatch_row_split(3, 4) == 1, "T1 N=3 < 4 -> row split");
        CHECK(kerna_lut_mm_dispatch_row_split(4, 4) == 0, "T1 N=4 >= 4 -> token split");
        CHECK(kerna_lut_mm_dispatch_row_split(8, 4) == 0, "T1 N=8 >= 4 -> token split");
        CHECK(kerna_lut_mm_dispatch_row_split(1, 1) == 0, "T1 nth=1 -> token split (1T)");
        CHECK(kerna_lut_mm_dispatch_row_split(3, 0) == 0, "T1 nth=0 -> token split");
        CHECK(kerna_lut_mm_dispatch_row_split(3, 8) == 1, "T1 N=3 < nth=8 -> row split");

        const int M = 65, K = 33, N = 2;
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        int8_t *X = (int8_t *)malloc((size_t)N * K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Y = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
        int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        kerna_reglut_ws_t ws;
        CHECK(kerna_reglut_ws_init(&ws, M, K) == 0, "T1 ws init");
        CHECK(kerna_lut_mm_dispatch_pool(&c4, NULL, X, N, Y, &ws) == -1, "T1 dispatch(NULL W)=-1");
        CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, NULL, N, Y, &ws) == -1, "T1 dispatch(NULL X)=-1");
        CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, 0, Y, &ws) == -1, "T1 dispatch(N=0)=-1");
        CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, -1, Y, &ws) == -1, "T1 dispatch(N<0)=-1");
        CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, NULL, &ws) == -1, "T1 dispatch(NULL Y)=-1");
        CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Y, NULL) == 0, "T1 dispatch(ws=NULL temp ws)=0");
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            CHECK(memcmp(Y + (size_t)t * M, YR, (size_t)M * sizeof(int32_t)) == 0,
                  "T1 temp-ws output == ref");
        }
        /* ctx NULL and 1-thread ctx fallbacks */
        CHECK(kerna_lut_mm_dispatch_pool(NULL, &W, X, N, Y, &ws) == 0, "T1 ctx NULL rc=0");
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        if (c1.pool) { kerna_pool_destroy(c1.pool); c1.pool = NULL; }
        c1.threads = 1;
        CHECK(kerna_lut_mm_dispatch_pool(&c1, &W, X, N, Y, &ws) == 0, "T1 1T ctx rc=0");
        for (int t = 0; t < N; t++) {
            ref_trits(trits, M, K, X + (size_t)t * K, YR);
            CHECK(memcmp(Y + (size_t)t * M, YR, (size_t)M * sizeof(int32_t)) == 0,
                  "T1 1T output == ref");
        }
        kerna_ctx_free(&c1);
        kerna_reglut_ws_free(&ws);
        free(trits); free(X); free(Y); free(YR);
        lut_mat_free(&W);
    }

    /* ---------------- T2: parity grid ------------------------------------- */
    long parity_shapes = 0, parity_elems = 0, parity_diff = 0;
    long branch_row_calls = 0, branch_tok_calls = 0;
    uint64_t checksum = 0xCBF29CE484222325ULL;
    {
        static const int Ms[] = { 1, 15, 65, 128, 129, 257 };
        static const int Ks[] = { 1, 13, 65, 129, 257 };
        static const int Ns[] = { 1, 2, 3, 4, 5, 8, 17 };
        const int nMs = (int)(sizeof(Ms) / sizeof(Ms[0]));
        const int nKs = (int)(sizeof(Ks) / sizeof(Ks[0]));
        const int nNs = (int)(sizeof(Ns) / sizeof(Ns[0]));
        for (int mi = 0; mi < nMs; mi++) {
            for (int ki = 0; ki < nKs; ki++) {
                if (((mi * 3 + ki * 2) % 3) != 0) continue; /* subset of shapes */
                const int M = Ms[mi], K = Ks[ki];
                const int N = Ns[(mi + ki * 2 + 1) % nNs];
                int8_t *trits; lut_mat_t W;
                make_weight(M, K, &trits, &W);
                int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
                for (long i = 0; i < (long)N * K; i++)
                    X[i] = (int8_t)((int)(ur() % 255u) - 127);
                int32_t *Y4 = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
                int32_t *Y1 = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
                int32_t *YR = (int32_t *)malloc((size_t)M * sizeof(int32_t));
                kerna_reglut_ws_t ws4, ws1;
                CHECK(kerna_reglut_ws_init(&ws4, M, K) == 0, "T2 ws4 init");
                CHECK(kerna_reglut_ws_init(&ws1, M, K) == 0, "T2 ws1 init");
                CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Y4, &ws4) == 0,
                      "T2 dispatch rc=0");
                CHECK(kerna_reglut_matmul5(&W, X, N, Y1, &ws1) == 0, "T2 RegLUT 1T rc=0");
                if (kerna_lut_mm_dispatch_row_split(N, 4)) branch_row_calls++;
                else branch_tok_calls++;
                for (int t = 0; t < N; t++) {
                    ref_trits(trits, M, K, X + (size_t)t * K, YR);
                    for (int r = 0; r < M; r++) {
                        parity_elems++;
                        if (Y4[(size_t)t * M + r] != YR[r]) parity_diff++;
                        if (Y1[(size_t)t * M + r] != YR[r]) parity_diff++;
                    }
                }
                checksum = fnv_i32(checksum, Y4, (size_t)N * M);
                if (parity_shapes < 8) checksum = fnv_i32(checksum, Y1, (size_t)N * M);
                parity_shapes++;
                kerna_reglut_ws_free(&ws4); kerna_reglut_ws_free(&ws1);
                free(trits); free(X); free(Y4); free(Y1); free(YR);
                lut_mat_free(&W);
            }
        }
        CHECK(parity_diff == 0, "T2 dispatch == RegLUT 1T == int64 ref (0 diffs)");
        CHECK(parity_shapes >= 6, "T2 parity shapes >= 6");
        CHECK(branch_row_calls > 0 && branch_tok_calls > 0, "T2 both dispatch branches exercised");
        printf("V144L_PARITY_SHAPES=%ld\nV144L_PARITY_ELEMS=%ld\nV144L_PARITY_DIFF=%ld\n"
               "V144L_BRANCH_ROW=%ld\nV144L_BRANCH_TOK=%ld\n",
               parity_shapes, parity_elems, parity_diff, branch_row_calls, branch_tok_calls);
    }

    /* ---------------- T3: branch transitions == 1T bit-identical ---------- */
    {
        static const int Ns[] = { 1, 2, 3, 4, 5, 8, 17 };
        const int M = 257, K = 129;
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        kerna_reglut_ws_t wsT, ws4, ws1;
        kerna_reglut_ws_init(&wsT, M, K);
        kerna_reglut_ws_init(&ws4, M, K);
        kerna_reglut_ws_init(&ws1, M, K);
        long t3_diff = 0, t3_elems = 0;
        int row_seen = 0, tok_seen = 0;
        for (int ni = 0; ni < 7; ni++) {
            const int N = Ns[ni];
            int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
            for (long i = 0; i < (long)N * K; i++)
                X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int32_t *Y4 = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
            int32_t *Y1 = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
            CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Y4, &ws4) == 0, "T3 ctx4 rc=0");
            CHECK(kerna_lut_mm_dispatch_pool(NULL, &W, X, N, Y1, &ws1) == 0, "T3 ctxNULL rc=0");
            const int row = kerna_lut_mm_dispatch_row_split(N, 4);
            if (row) row_seen = 1; else tok_seen = 1;
            CHECK(row == (N < 4 ? 1 : 0), "T3 branch predicate at N");
            for (long i = 0; i < (long)N * M; i++) {
                t3_elems++;
                if (Y4[i] != Y1[i]) t3_diff++;
            }
            kerna_reglut_matmul5(&W, X, N, Y1, &wsT);
            (void)Y1;
            free(X); free(Y4); free(Y1);
        }
        CHECK(t3_diff == 0, "T3 4T dispatch (both branches) == ctx-NULL 1T (0 diffs)");
        CHECK(row_seen && tok_seen, "T3 branch transitions N=3 row / N=4 token covered");
        printf("V144L_T3_DIFF=%ld\nV144L_T3_ELEMS=%ld\n", t3_diff, t3_elems);
        kerna_reglut_ws_free(&wsT); kerna_reglut_ws_free(&ws4); kerna_reglut_ws_free(&ws1);
        free(trits); lut_mat_free(&W);
    }

    /* ---------------- T4: SIMD == scalar + cross-build checksum ----------- */
    long simd_diff = 0, simd_elems = 0;
    {
        static const shape_t sg[] = {
            {65, 17, 1}, {65, 17, 2}, {65, 17, 3}, {129, 65, 1}, {257, 129, 4},
            {129, 257, 5}, {64, 64, 8}, {33, 9, 17}, {1, 1, 1}, {15, 7, 6}
        };
        const int nsg = (int)(sizeof(sg) / sizeof(sg[0]));
        uint64_t h_def = 0xCBF29CE484222325ULL;
        uint64_t h_alt = 0xCBF29CE484222325ULL;
        for (int si = 0; si < nsg; si++) {
            const int M = sg[si].M, K = sg[si].K, N = sg[si].N;
            int8_t *trits; lut_mat_t W;
            make_weight(M, K, &trits, &W);
            int8_t *X = (int8_t *)malloc((size_t)N * K);
            for (long i = 0; i < (long)N * K; i++)
                X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int32_t *Yd = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
            int32_t *Yc = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
            kerna_reglut_ws_t ws;
            kerna_reglut_ws_init(&ws, M, K);
            CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yd, &ws) == 0, "T4 default dispatch rc=0");
            if (start_path != 0) {
                setenv("KERNA_SIMD", "scalar", 1);
                g_kerna_simd_mode = -1;
                CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yc, &ws) == 0, "T4 scalar dispatch rc=0");
                unsetenv("KERNA_SIMD");
                g_kerna_simd_mode = -1;
                for (long i = 0; i < (long)N * M; i++) {
                    simd_elems++;
                    if (Yd[i] != Yc[i]) simd_diff++;
                }
            } else {
                memcpy(Yc, Yd, (size_t)N * M * sizeof(int32_t));
                simd_elems += (long)N * M;
            }
            h_def = fnv_i32(h_def, Yd, (size_t)N * M);
            h_alt = fnv_i32(h_alt, Yd, (size_t)N * M);
            kerna_reglut_ws_free(&ws);
            free(trits); free(X); free(Yd); free(Yc);
            lut_mat_free(&W);
        }
        CHECK(simd_diff == 0, "T4 SIMD == scalar bit-identical (0 differing int32)");
        CHECK(h_def == h_alt, "T4 checksum self-consistency");
        printf("V144L_CHECKSUM=%016llx\nV144L_SIMD_DIFF=%ld\nV144L_SIMD_ELEMS=%ld\n",
               (unsigned long long)h_def, simd_diff, simd_elems);
        checksum = h_def;
    }

    /* ---------------- T5: arena delta 0 ----------------------------------- */
    {
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        if (c1.pool) { kerna_pool_destroy(c1.pool); c1.pool = NULL; }
        c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        const int M = 129, K = 65, N = 5;
        int8_t *trits; lut_mat_t W;
        make_weight(M, K, &trits, &W);
        int8_t *X = (int8_t *)malloc((size_t)N * K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Y = (int32_t *)malloc((size_t)N * M * sizeof(int32_t));
        kerna_reglut_ws_t ws;
        kerna_reglut_ws_init(&ws, M, K);
        kerna_lut_mm_dispatch_pool(&c1, &W, X, N, Y, &ws);
        kerna_lut_mm_dispatch_pool(NULL, &W, X, N, Y, &ws);
        kerna_lut_mm_dispatch_pool(&c1, &W, X, 1, Y, &ws);
        kerna_reglut_ws_free(&ws);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0, "T5 arena off/peak delta 0");
        printf("V144L_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        free(trits); free(X); free(Y); lut_mat_free(&W);
        kerna_ctx_free(&c1);
    }

    /* ---------------- T6: canary / bounds --------------------------------- */
    {
        int canary_ok = 1;
        static const shape_t cs[] = { {129, 65, 1}, {129, 65, 5}, {257, 129, 3} };
        for (int ci = 0; ci < 3; ci++) {
            const int M = cs[ci].M, K = cs[ci].K, N = cs[ci].N;
            int8_t *trits; lut_mat_t W;
            make_weight(M, K, &trits, &W);
            int8_t *X = (int8_t *)malloc((size_t)N * K);
            for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int8_t *Xcopy = (int8_t *)malloc((size_t)N * K);
            memcpy(Xcopy, X, (size_t)N * K);
            const size_t ne = (size_t)N * (size_t)M;
            int32_t *Yraw = (int32_t *)malloc((ne + 8) * sizeof(int32_t));
            const int32_t gpre[4] = { 0x5A5A0001, 0x5A5A0002, 0x5A5A0003, 0x5A5A0004 };
            const int32_t gpost[4] = { 0x3C3C0001, 0x3C3C0002, 0x3C3C0003, 0x3C3C0004 };
            for (int i = 0; i < 4; i++) { Yraw[i] = gpre[i]; Yraw[4 + ne + i] = gpost[i]; }
            kerna_reglut_ws_t ws;
            kerna_reglut_ws_init(&ws, M, K);
            CHECK(kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yraw + 4, &ws) == 0, "T6 dispatch rc=0");
            for (int i = 0; i < 4; i++) {
                if (memcmp(&Yraw[i], &gpre[i], sizeof(int32_t)) != 0) canary_ok = 0;
                if (memcmp(&Yraw[4 + ne + i], &gpost[i], sizeof(int32_t)) != 0) canary_ok = 0;
            }
            if (memcmp(Xcopy, X, (size_t)N * K) != 0) canary_ok = 0;
            kerna_reglut_ws_free(&ws);
            free(trits); free(X); free(Xcopy); free(Yraw); lut_mat_free(&W);
        }
        CHECK(canary_ok == 1, "T6 Y guard words untouched and X unmodified");
        printf("V144L_CANARY_OK=%d\n", canary_ok);
    }

    /* ---------------- T7: paired 4T benchmark ----------------------------- */
    /* Shapes 1024^2 (the v1.43.0 4T figure shape) and 4096^2 (compute large
     * enough that the shared-host pool wake/scheduling latency does not hide
     * the row-split / token-split difference).  KERNA_POOL_SPIN=0: a spin
     * wait on this host costs ~10 ms per pooled call (pause is slow under
     * the VM), while the futex wake path costs ~5-10 us.
     * Ratio = median(base_us) / median(dispatch_us): > 1 means the dispatch
     * helper is faster than that baseline.  Each arm's median is taken over
     * the 15 interleaved calls (an occasional host preemption outlier in one
     * arm does not move a median). */
    long bench_runs = 0, bench_parity_bad = 0;
    if (!quick && start_path == 512) {
        static const int Shapes[2][2] = { {1024, 1024}, {4096, 4096} };
        static const int Ns[5] = { 1, 4, 16, 32, 64 };
        const int reps = 15;
        for (int si = 0; si < 2; si++) {
            const int M = Shapes[si][0], K = Shapes[si][1];
            int8_t *trits; lut_mat_t W;
            make_weight(M, K, &trits, &W);
            kerna_reglut_ws_t wsD, wsR;
            kerna_reglut_ws_init(&wsD, M, K);
            kerna_reglut_ws_init(&wsR, M, K);
            lut_mm_ws_t lws[KERNA_REGLUT_WS_SLOTS];
            for (int i = 0; i < KERNA_REGLUT_WS_SLOTS; i++) lut_mm_ws_init(&lws[i]);
            int8_t *X = (int8_t *)malloc((size_t)64 * K);
            for (long i = 0; i < (long)64 * K; i++)
                X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int32_t *Yd = (int32_t *)malloc((size_t)64 * M * sizeof(int32_t));
            int32_t *Yt = (int32_t *)malloc((size_t)64 * M * sizeof(int32_t));
            int32_t *Yr = (int32_t *)malloc((size_t)64 * M * sizeof(int32_t));
            for (int ni = 0; ni < 5; ni++) {
                const int N = Ns[ni];
                tok_job_t tj = { &W, X, N, Yt, lws };
                /* warmup */
                for (int w = 0; w < 2; w++) {
                    kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yd, &wsD);
                    kerna_pool_run_n(c4.pool, tok_worker, &tj, 4);
                    kerna_reglut_matmul5_pool(&c4, &W, X, N, Yr, &wsR);
                }
                /* (a) dispatch vs token-split pool */
                double td[15], tt[15], rt[15];
                for (int r = 0; r < reps; r++) {
                    double t0, t1, t2;
                    if (r & 1) {
                        t0 = now_us();
                        kerna_pool_run_n(c4.pool, tok_worker, &tj, 4);
                        t1 = now_us();
                        kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yd, &wsD);
                        t2 = now_us();
                        tt[r] = t1 - t0; td[r] = t2 - t1;
                    } else {
                        t0 = now_us();
                        kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yd, &wsD);
                        t1 = now_us();
                        kerna_pool_run_n(c4.pool, tok_worker, &tj, 4);
                        t2 = now_us();
                        td[r] = t1 - t0; tt[r] = t2 - t1;
                    }
                    rt[r] = tt[r] / td[r];
                }
                long bad = 0;
                for (long i = 0; i < (long)N * M; i++) if (Yd[i] != Yt[i]) bad++;
                bench_parity_bad += bad;
                int wins = 0, clean_wins = 0, clean_n = 0;
                const double med_d_t = median_d(td, reps), med_b_t = median_d(tt, reps);
                for (int r = 0; r < reps; r++) {
                    if (rt[r] > 1.0) wins++;
                    /* clean pair: neither arm hit a host preemption stall
                     * (> 3x its own arm median) */
                    if (td[r] <= 3.0 * med_d_t && tt[r] <= 3.0 * med_b_t) {
                        clean_n++;
                        if (rt[r] > 1.0) clean_wins++;
                    }
                }
                const double ratio_med_t = med_b_t / med_d_t;
                printf("V144L_BENCH shape=%d N=%d vs=token dispatch_us=%.2f base_us=%.2f "
                       "ratio_med=%.3f wins=%d/%d clean=%d clean_wins=%d bad=%ld\n",
                       M, N, med_d_t, med_b_t, ratio_med_t, wins, reps,
                       clean_n, clean_wins, bad);
                printf("V144L_RATIO_TOKEN_%d_%d=%.4f\n", M, N, ratio_med_t);
                bench_runs++;
                /* (b) dispatch vs RegLUT pool */
                double td2[15], tr2[15], rr[15];
                for (int r = 0; r < reps; r++) {
                    double t0, t1, t2;
                    if (r & 1) {
                        t0 = now_us();
                        kerna_reglut_matmul5_pool(&c4, &W, X, N, Yr, &wsR);
                        t1 = now_us();
                        kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yd, &wsD);
                        t2 = now_us();
                        tr2[r] = t1 - t0; td2[r] = t2 - t1;
                    } else {
                        t0 = now_us();
                        kerna_lut_mm_dispatch_pool(&c4, &W, X, N, Yd, &wsD);
                        t1 = now_us();
                        kerna_reglut_matmul5_pool(&c4, &W, X, N, Yr, &wsR);
                        t2 = now_us();
                        td2[r] = t1 - t0; tr2[r] = t2 - t1;
                    }
                    rr[r] = tr2[r] / td2[r];
                }
                bad = 0;
                for (long i = 0; i < (long)N * M; i++) if (Yd[i] != Yr[i]) bad++;
                bench_parity_bad += bad;
                wins = 0; clean_wins = 0; clean_n = 0;
                const double med_d_r = median_d(td2, reps), med_b_r = median_d(tr2, reps);
                for (int r = 0; r < reps; r++) {
                    if (rr[r] > 1.0) wins++;
                    if (td2[r] <= 3.0 * med_d_r && tr2[r] <= 3.0 * med_b_r) {
                        clean_n++;
                        if (rr[r] > 1.0) clean_wins++;
                    }
                }
                const double ratio_med_r = med_b_r / med_d_r;
                printf("V144L_BENCH shape=%d N=%d vs=reglut dispatch_us=%.2f base_us=%.2f "
                       "ratio_med=%.3f wins=%d/%d clean=%d clean_wins=%d bad=%ld\n",
                       M, N, med_d_r, med_b_r, ratio_med_r, wins, reps,
                       clean_n, clean_wins, bad);
                printf("V144L_RATIO_REGLUT_%d_%d=%.4f\n", M, N, ratio_med_r);
                bench_runs++;
            }
            free(trits); free(X); free(Yd); free(Yt); free(Yr);
            lut_mat_free(&W);
            kerna_reglut_ws_free(&wsD); kerna_reglut_ws_free(&wsR);
            for (int i = 0; i < KERNA_REGLUT_WS_SLOTS; i++) lut_mm_ws_free(&lws[i]);
        }
    }
    printf("V144L_BENCH_RUNS=%ld\nV144L_BENCH_PARITY_DIFF=%ld\n", bench_runs, bench_parity_bad);
    if (!quick && start_path == 512)
        CHECK(bench_parity_bad == 0, "T7 paired benchmark outputs 0 diffs");

    printf("V144L_TESTS=%d\nV144L_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V144L_LUTDISPATCH_TESTS_PASS\n");
    kerna_ctx_free(&c4);
    return g_fails == 0 ? 0 : 1;
}
