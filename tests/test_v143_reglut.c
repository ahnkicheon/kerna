/* Kerna v1.43.0 test: RegLUT register-blocked, tile-shared 5-trit / 2-bit
 * ternary LUT batch (prefill) kernel (runtime/kerna_reglut.h, kerna_reglut_*).
 *
 *   T1  geometry + API guards: ws init / init_buf (size + alignment), NULL /
 *       shape mismatch / freed ws, ws==NULL temporary workspace, simd path.
 *   T2  5-trit parity grid (odd M/N/K, tails, chunk boundaries): RegLUT vs
 *       lut_mm_ref (int64) every shape; subset also vs lut_mm_lut_scalar,
 *       lut_mm_vbmi_ws and lut_mm_naive_trits -> 0 diffs; FNV-1a checksum.
 *   T3  2-bit parity grid: RegLUT 2-bit vs int64 trit reference and vs the
 *       5-trit RegLUT on the same trits (cross 0 diffs); crafted i2 bytes with
 *       code 3 (unused -> 0) vs g_i2_lut decode reference.
 *   T4  adversarial accumulators: all-+1 weights with x = -128/127/... over
 *       K = 1024 (max int8/int16 lane ranges exercised, exact int32 result),
 *       all-zero weights, extreme tokens.
 *   T5  4-thread pool == 1-thread bit-identical on odd shapes (row-split
 *       branch N < nth*width and token-tile parallel branch), both formats.
 *   T6  KernaCtx arena off/peak delta 0 across init_buf / heap ws / matmul5 /
 *       matmul2 / pool / free (all buffers heap or caller-owned).
 *   T7  canary / bounds: Y guard words before and after untouched for odd
 *       M/N/K; all-zero weight output exactly zero.
 *   T8  compile-time constant-LUT hygiene: g_reglut_i2_code[256],
 *       g_reglut_i2_code32[256], g_reglut_i2_digits[4][128] equal independently
 *       recomputed bit definitions and agree with g_i2_lut byte decode.
 *   T9  paired same-process benchmark (15 interleaved pairs, 1T & 4T):
 *       existing kerna_lut_mm (lut_mm_vbmi_ws; 4T = token-split pool) and the
 *       naive trit loop vs RegLUT, N = 1/4/16/32/64, shapes 512x512 and
 *       1024x1024; outputs of every pair verified 0 diffs.
 *       (skipped when V143_QUICK=1 or KERNA_SIMD=scalar)
 *
 * Prints V143_* keys and V143_REGLUT_TESTS_PASS.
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

static uint32_t rs = 0x1430A5C3u;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; i++) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* FNV-1a 64 over an int32 array (checksum compared across default / scalar /
 * AVX2-only builds by tests/run_tests.py section 56). */
static uint64_t fnv_i32(uint64_t h, const int32_t *a, size_t n) {
    const unsigned char *p = (const unsigned char *)a;
    for (size_t i = 0; i < n * sizeof(int32_t); i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* Exactly-rounded int64 reference of the original trit matrix [M][K]. */
static void ref_trits(const int8_t *trits, int M, int K, const int8_t *x, int32_t *y) {
    for (int r = 0; r < M; r++) {
        int64_t acc = 0;
        const int8_t *row = trits + (size_t)r * (size_t)K;
        for (int k = 0; k < K; k++) acc += (int64_t)row[k] * (int64_t)x[k];
        y[r] = (int32_t)acc;
    }
}

static uint64_t g_checksum = 0xCBF29CE484222325ULL;
static long g_parity_elems = 0, g_diff5 = 0, g_diff2 = 0, g_diffcross = 0, g_vdiff = 0;
static long g_parity_shapes = 0;

typedef struct { int M, K, N; } shape_t;

/* Benchmark baseline 4T worker: same token-split decomposition as
 * kerna_lut_worker (kerna.h), each thread its own lut_mm_ws_t. */
typedef struct {
    const lut_mat_t *W;
    const int8_t *X;
    int32_t *Y;
    int N;
    lut_mm_ws_t *ws;
} bench_base_job_t;
static void bench_base_worker(void *argp, int tid, int nth) {
    bench_base_job_t *jb = (bench_base_job_t *)argp;
    int t0, t1;
    kerna_split_range(jb->N, tid, nth, &t0, &t1);
    for (int t = t0; t < t1; t++)
        lut_mm_vbmi_ws(jb->W, jb->X + (size_t)t * jb->W->K,
                       jb->Y + (size_t)t * jb->W->M, &jb->ws[tid]);
}

int main(void)
{
    const int quick = (getenv("V143_QUICK") && atoi(getenv("V143_QUICK")) != 0);
    const int simd_path = kerna_reglut_simd_path();
    printf("V143_SIMD_PATH=%d\n", simd_path);

    /* ---------------- T1: geometry + guards ------------------------------- */
    {
        kerna_reglut_ws_t ws;
        CHECK(kerna_reglut_ws_init(NULL, 8, 8) == -1, "T1 ws_init(NULL)=-1");
        CHECK(kerna_reglut_ws_init(&ws, 0, 8) == -1, "T1 ws_init(M=0)=-1");
        CHECK(kerna_reglut_ws_init(&ws, 8, 0) == -1, "T1 ws_init(K=0)=-1");
        CHECK(kerna_reglut_ws_init(&ws, -3, 8) == -1, "T1 ws_init(M<0)=-1");
        CHECK(kerna_reglut_ws_init(&ws, 8, 8) == 0, "T1 ws_init(8,8)=0");
        CHECK(ws.magic == KERNA_REGLUT_MAGIC && ws.tables != NULL && ws.repack2 != NULL,
              "T1 ws live: magic + tables + repack2");
        int8_t x[8 * 3] = {0};
        int32_t y[8 * 3] = {0};
        int8_t trits[16 * 8];
        for (int i = 0; i < 16 * 8; i++) trits[i] = (int8_t)((i % 3) - 1);
        lut_mat_t W8, W16, W9;
        i2_mat_t W2_8;
        lut_mat_build_tiled(&W8, trits, 8, 8);
        lut_mat_build_tiled(&W16, trits, 16, 8);
        lut_mat_build_tiled(&W9, trits, 8, 9);
        i2_mat_build(&W2_8, trits, 8, 8);
        CHECK(kerna_reglut_matmul5(NULL, x, 3, y, &ws) == -1, "T1 matmul5(NULL W)=-1");
        CHECK(kerna_reglut_matmul5(&W8, NULL, 3, y, &ws) == -1, "T1 matmul5(NULL X)=-1");
        CHECK(kerna_reglut_matmul5(&W8, x, 0, y, &ws) == -1, "T1 matmul5(N=0)=-1");
        CHECK(kerna_reglut_matmul5(&W8, x, -2, y, &ws) == -1, "T1 matmul5(N<0)=-1");
        CHECK(kerna_reglut_matmul5(&W8, x, 3, NULL, &ws) == -1, "T1 matmul5(NULL Y)=-1");
        CHECK(kerna_reglut_matmul2(NULL, x, 3, y, &ws) == -1, "T1 matmul2(NULL W2)=-1");
        CHECK(kerna_reglut_matmul2(&W2_8, NULL, 3, y, &ws) == -1, "T1 matmul2(NULL X)=-1");
        CHECK(kerna_reglut_matmul2(&W2_8, x, 1, NULL, &ws) == -1, "T1 matmul2(NULL Y)=-1");
        CHECK(kerna_reglut_matmul5(&W16, x, 3, y, &ws) == -1, "T1 ws M mismatch -> -1");
        CHECK(kerna_reglut_matmul5(&W9, x, 3, y, &ws) == -1, "T1 ws K mismatch -> -1");
        CHECK(kerna_reglut_matmul2(&W16 == NULL ? NULL : &W2_8, x, 3, y, &ws) == 0,
              "T1 matmul2 valid (guard probe)");
        /* ws == NULL -> internal temporary workspace */
        int32_t yref[8], ytmp[8];
        ref_trits(trits, 8, 8, x, yref);
        CHECK(kerna_reglut_matmul5(&W8, x, 1, ytmp, NULL) == 0, "T1 matmul5 ws=NULL -> 0");
        CHECK(memcmp(ytmp, yref, sizeof(yref)) == 0, "T1 matmul5 ws=NULL == ref");
        /* freed ws rejects */
        kerna_reglut_ws_free(&ws);
        CHECK(ws.magic == 0, "T1 ws_free zeroes struct");
        CHECK(kerna_reglut_matmul5(&W8, x, 3, y, &ws) == -1, "T1 freed ws -> -1");
        kerna_reglut_ws_free(&ws);   /* double free safe */
        CHECK(1, "T1 double ws_free safe");

        /* caller-provided buffers */
        const size_t need_t = kerna_reglut_tables_bytes();
        const size_t need_r = kerna_reglut_repack2_bytes(8, 8);
        char *raw_t = (char *)malloc(need_t + 128);
        char *raw_r = (char *)malloc(need_r + 128);
        int8_t *tb = (int8_t *)(((uintptr_t)raw_t + 63u) & ~(uintptr_t)63u);
        uint8_t *rb = (uint8_t *)(((uintptr_t)raw_r + 63u) & ~(uintptr_t)63u);
        CHECK(kerna_reglut_ws_init_buf(&ws, 8, 8, tb, need_t - 1, rb, need_r) == -1,
              "T1 init_buf too-small tables -> -1");
        CHECK(kerna_reglut_ws_init_buf(&ws, 8, 8, tb, need_t, rb, need_r - 1) == -1,
              "T1 init_buf too-small repack -> -1");
        CHECK(kerna_reglut_ws_init_buf(&ws, 8, 8, tb + 1, need_t, rb, need_r) == -1,
              "T1 init_buf misaligned tables -> -1");
        CHECK(kerna_reglut_ws_init_buf(&ws, 8, 8, tb, need_t, NULL, need_r) == -1,
              "T1 init_buf NULL repack -> -1");
        CHECK(kerna_reglut_ws_init_buf(&ws, 8, 8, tb, need_t, rb, need_r) == 0,
              "T1 init_buf valid -> 0");
        CHECK(kerna_reglut_matmul5(&W8, x, 1, ytmp, &ws) == 0
              && memcmp(ytmp, yref, sizeof(yref)) == 0, "T1 init_buf matmul5 == ref");
        kerna_reglut_ws_free(&ws);
        CHECK(ws.owns == 0, "T1 init_buf ws owns=0 (buffers stay caller-owned)");
        free(raw_t); free(raw_r);
        CHECK(simd_path == 0 || simd_path == 2 || simd_path == 512, "T1 simd_path in {0,2,512}");
        lut_mat_free(&W8); lut_mat_free(&W16); lut_mat_free(&W9); i2_mat_free(&W2_8);
    }

    /* ---------------- T2/T3: parity grid (5-trit + 2-bit) ------------------ */
    {
        static const int Ms[] = {1, 2, 3, 7, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300};
        static const int Ks[] = {1, 2, 3, 4, 5, 6, 7, 13, 17, 31, 63, 64, 65, 127, 255, 256, 257, 511, 512, 513};
        static const int Ns[] = {1, 2, 3, 4, 5, 7, 8, 9, 17, 33};
        const int nMs = (int)(sizeof(Ms) / sizeof(Ms[0]));
        const int nKs = (int)(sizeof(Ks) / sizeof(Ks[0]));
        const int nNs = (int)(sizeof(Ns) / sizeof(Ns[0]));
        lut_mm_ws_t lws; lut_mm_ws_init(&lws);
        kerna_reglut_ws_t ws;
        kerna_reglut_tile_mode();
        for (int mi = 0; mi < nMs; mi++) {
            for (int ki = 0; ki < nKs; ki++) {
                if (((mi * 3 + ki * 5) % 4) != 0) continue;   /* ~75 shapes */
                const int M = Ms[mi], K = Ks[ki];
                const int N = Ns[(mi + ki * 2 + 1) % nNs];
                int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
                for (long i = 0; i < (long)M * K; i++) {
                    const uint32_t r3 = ur() % 16u;
                    trits[i] = (r3 < 5u) ? (int8_t)-1 : (r3 < 11u ? (int8_t)0 : (int8_t)1);
                }
                lut_mat_t W; i2_mat_t W2;
                if (lut_mat_build_tiled(&W, trits, M, K) != 0
                    || i2_mat_build(&W2, trits, M, K) != 0) {
                    CHECK(0, "T2 build failed");
                    free(trits); return 1;
                }
                int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
                for (long i = 0; i < (long)N * K; i++)
                    X[i] = (int8_t)((int)(ur() % 255u) - 127);
                int32_t *Y5 = (int32_t *)malloc((size_t)N * (size_t)M * 4);
                int32_t *Y2 = (int32_t *)malloc((size_t)N * (size_t)M * 4);
                int32_t *YR = (int32_t *)malloc((size_t)M * 4);
                CHECK(kerna_reglut_ws_init(&ws, M, K) == 0, "T2 ws_init");
                CHECK(kerna_reglut_matmul5(&W, X, N, Y5, &ws) == 0, "T2 matmul5 rc=0");
                CHECK(kerna_reglut_matmul2(&W2, X, N, Y2, &ws) == 0, "T2 matmul2 rc=0");
                const int do_extra = ((mi % 4) == 0 && (ki % 4) == 0);
                int32_t *YS = do_extra ? (int32_t *)malloc((size_t)M * 4) : NULL;
                int32_t *YV = do_extra ? (int32_t *)malloc((size_t)M * 4) : NULL;
                int32_t *YN = do_extra ? (int32_t *)malloc((size_t)M * 4) : NULL;
                for (int t = 0; t < N; t++) {
                    const int8_t *xt = X + (size_t)t * (size_t)K;
                    ref_trits(trits, M, K, xt, YR);
                    for (int r = 0; r < M; r++) {
                        g_parity_elems++;
                        if (Y5[(size_t)t * M + r] != YR[r]) g_diff5++;
                        if (Y2[(size_t)t * M + r] != YR[r]) g_diff2++;
                        if (Y5[(size_t)t * M + r] != Y2[(size_t)t * M + r]) g_diffcross++;
                    }
                    if (do_extra) {
                        lut_mm_lut_scalar(&W, xt, YS);
                        lut_mm_vbmi_ws(&W, xt, YV, &lws);
                        lut_mm_naive_trits(trits, M, K, xt, YN);
                        for (int r = 0; r < M; r++) {
                            if (YS[r] != YR[r]) g_vdiff++;
                            if (YV[r] != YR[r]) g_vdiff++;
                            if (YN[r] != YR[r]) g_vdiff++;
                        }
                    }
                }
                g_checksum = fnv_i32(g_checksum, Y5, (size_t)N * (size_t)M);
                g_checksum = fnv_i32(g_checksum, Y2, (size_t)N * (size_t)M);
                g_parity_shapes++;
                free(trits); free(X); free(Y5); free(Y2); free(YR);
                free(YS); free(YV); free(YN);
                lut_mat_free(&W); i2_mat_free(&W2);
                kerna_reglut_ws_free(&ws);
            }
        }
        lut_mm_ws_free(&lws);
        printf("V143_PARITY_SHAPES=%ld\nV143_PARITY_ELEMS=%ld\n", g_parity_shapes, g_parity_elems);
        printf("V143_PARITY_DIFF5=%ld\nV143_PARITY_DIFF2=%ld\nV143_PARITY_DIFFCROSS=%ld\n",
               g_diff5, g_diff2, g_diffcross);
        printf("V143_PARITY_VDIFF=%ld\n", g_vdiff);
        CHECK(g_parity_shapes >= 60, "T2/T3 grid shapes >= 60");
        CHECK(g_diff5 == 0 && g_diff2 == 0 && g_diffcross == 0 && g_vdiff == 0,
              "T2/T3 RegLUT 5-trit/2-bit == lut_mm_ref/lut_mm_vbmi/lut_mm_lut_scalar/naive (0 diffs)");

        /* Crafted 2-bit bytes with unused code 3 mixed in (all 256 byte
         * values): reference decodes with g_i2_lut (code 3 -> trit 0). */
        {
            const int M = 65, K = 128, nb = (K + 3) / 4, N = 3;
            i2_mat_t WC;
            WC.M = M; WC.K = K; WC.Kpad = nb * 4; WC.nblocks = nb;
            WC.w = (uint8_t *)malloc((size_t)M * (size_t)nb);
            for (int r = 0; r < M; r++)
                for (int b = 0; b < nb; b++)
                    WC.w[(size_t)r * nb + b] = (uint8_t)((r * 37 + b * 11 + 3) & 255);
            int8_t *X = (int8_t *)malloc((size_t)N * (size_t)K);
            for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int32_t *Y = (int32_t *)malloc((size_t)N * (size_t)M * 4);
            kerna_reglut_ws_t ws; kerna_reglut_ws_init(&ws, M, K);
            CHECK(kerna_reglut_matmul2(&WC, X, N, Y, &ws) == 0, "T3 crafted matmul2 rc=0");
            int bad = 0;
            for (int t = 0; t < N; t++) {
                for (int r = 0; r < M; r++) {
                    int64_t acc = 0;
                    for (int b = 0; b < nb; b++) {
                        const uint32_t v = g_i2_lut[WC.w[(size_t)r * nb + b]];
                        for (int j = 0; j < 4; j++) {
                            const int tr = (int)(int8_t)((v >> (8 * j)) & 0xFFu);
                            const int k = 4 * b + j;
                            if (k < K) acc += (int64_t)tr * (int64_t)X[(size_t)t * K + k];
                        }
                    }
                    if (Y[(size_t)t * M + r] != (int32_t)acc) bad++;
                }
            }
            CHECK(bad == 0, "T3 crafted 2-bit (all byte values, code 3) == g_i2_lut decode reference");
            printf("V143_CRAFTED2_DIFF=%d\n", bad);
            g_checksum = fnv_i32(g_checksum, Y, (size_t)N * (size_t)M);
            kerna_reglut_ws_free(&ws);
            free(WC.w); free(X); free(Y);
        }
    }

    /* ---------------- T4: adversarial accumulators ------------------------- */
    {
        /* all-+1 weights, x = +127 / -128 / mixed over K = 1024: max lane
         * ranges (int8 Q/R lanes over 6 blocks, int16 T over 32 blocks) with
         * exact int32 result. */
        const int M = 65, K = 1024, N = 3;
        int8_t *trits = (int8_t *)malloc((size_t)M * K);
        for (long i = 0; i < (long)M * K; i++) trits[i] = 1;
        lut_mat_t W; i2_mat_t W2;
        lut_mat_build_tiled(&W, trits, M, K);
        i2_mat_build(&W2, trits, M, K);
        int8_t *X = (int8_t *)malloc((size_t)N * K);
        for (int k = 0; k < K; k++) {
            X[0 * K + k] = 127;
            X[1 * K + k] = -128;
            X[2 * K + k] = (k & 1) ? (int8_t)127 : (int8_t)-128;
        }
        int32_t *Y5 = (int32_t *)malloc((size_t)N * (size_t)M * 4);
        int32_t *Y2 = (int32_t *)malloc((size_t)N * (size_t)M * 4);
        kerna_reglut_ws_t ws; kerna_reglut_ws_init(&ws, M, K);
        kerna_reglut_matmul5(&W, X, N, Y5, &ws);
        kerna_reglut_matmul2(&W2, X, N, Y2, &ws);
        int bad = 0;
        for (int t = 0; t < N; t++) {
            int64_t sum = 0;
            for (int k = 0; k < K; k++) sum += X[t * K + k];
            for (int r = 0; r < M; r++) {
                if (Y5[(size_t)t * M + r] != (int32_t)sum) bad++;
                if (Y2[(size_t)t * M + r] != (int32_t)sum) bad++;
            }
        }
        CHECK(bad == 0, "T4 all-+1 weights x=-128/127 K=1024 exact int32 (both formats)");
        /* all-zero weights -> exact zero regardless of x */
        int8_t *zt = (int8_t *)calloc((size_t)M * K, 1);
        lut_mat_t WZ; i2_mat_t W2Z;
        lut_mat_build_tiled(&WZ, zt, M, K);
        i2_mat_build(&W2Z, zt, M, K);
        kerna_reglut_matmul5(&WZ, X, N, Y5, &ws);
        kerna_reglut_matmul2(&W2Z, X, N, Y2, &ws);
        int zbad = 0;
        for (long i = 0; i < (long)N * M; i++) if (Y5[i] != 0 || Y2[i] != 0) zbad++;
        CHECK(zbad == 0, "T4 all-zero weights -> exact zero output");
        printf("V143_ADV_DIFF=%d\nV143_ZERO_DIFF=%d\n", bad, zbad);
        free(trits); free(X); free(Y5); free(Y2); free(zt);
        lut_mat_free(&W); lut_mat_free(&WZ); i2_mat_free(&W2); i2_mat_free(&W2Z);
        kerna_reglut_ws_free(&ws);
    }

    /* ---------------- T5: 4T pool == 1T bit-identical ---------------------- */
    {
        static const shape_t shp[] = {
            {300, 257, 17}, {129, 65, 1}, {65, 513, 2}, {512, 512, 4},
            {257, 129, 33}, {64, 17, 3}, {1, 1, 1}
        };
        const int nshp = (int)(sizeof(shp) / sizeof(shp[0]));
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1", 1);
        setenv("KERNA_POOL_SPIN", "200000", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        CHECK(have4, "T5 4-thread pool available (KERNA_THREADS=4)");
        long pool_diff = 0, pool_elems = 0, pool_calls = 0;
        for (int si = 0; si < nshp; si++) {
            const int M = shp[si].M, K = shp[si].K, N = shp[si].N;
            int8_t *trits = (int8_t *)malloc((size_t)M * K);
            for (long i = 0; i < (long)M * K; i++) trits[i] = (int8_t)((int)(ur() % 3u) - 1);
            lut_mat_t W; i2_mat_t W2;
            lut_mat_build_tiled(&W, trits, M, K);
            i2_mat_build(&W2, trits, M, K);
            int8_t *X = (int8_t *)malloc((size_t)N * K);
            for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int32_t *Y1 = (int32_t *)malloc((size_t)N * (size_t)M * 4);
            int32_t *Y4 = (int32_t *)malloc((size_t)N * (size_t)M * 4);
            kerna_reglut_ws_t ws1, ws4;
            kerna_reglut_ws_init(&ws1, M, K);
            kerna_reglut_ws_init(&ws4, M, K);
            kerna_reglut_matmul5(&W, X, N, Y1, &ws1);
            CHECK(kerna_reglut_matmul5_pool(&c4, &W, X, N, Y4, &ws4) == 0, "T5 pool5 rc=0");
            for (long i = 0; i < (long)N * M; i++) {
                pool_elems++;
                if (Y1[i] != Y4[i]) pool_diff++;
            }
            g_checksum = fnv_i32(g_checksum, Y4, (size_t)N * (size_t)M);
            pool_calls++;
            kerna_reglut_matmul2(&W2, X, N, Y1, &ws1);
            CHECK(kerna_reglut_matmul2_pool(&c4, &W2, X, N, Y4, &ws4) == 0, "T5 pool2 rc=0");
            for (long i = 0; i < (long)N * M; i++) {
                pool_elems++;
                if (Y1[i] != Y4[i]) pool_diff++;
            }
            g_checksum = fnv_i32(g_checksum, Y4, (size_t)N * (size_t)M);
            pool_calls++;
            kerna_reglut_ws_free(&ws1); kerna_reglut_ws_free(&ws4);
            free(trits); free(X); free(Y1); free(Y4);
            lut_mat_free(&W); i2_mat_free(&W2);
        }
        CHECK(pool_diff == 0, "T5 4T pool == 1T bit-identical (0 differing elements)");
        CHECK(pool_elems >= 30000, "T5 pool comparison element count");
        printf("V143_POOL_THREADS=%d\nV143_POOL_DIFF=%ld\nV143_POOL_ELEMS=%ld\nV143_POOL_CALLS=%ld\n",
               have4 ? c4.threads : 0, pool_diff, pool_elems, pool_calls);
        unsetenv("KERNA_POOL_SPIN");
        setenv("KERNA_THREADS", "1", 1);
        unsetenv("KERNA_PAR_MIN_WORK");
        kerna_ctx_free(&c4);
    }

    /* ---------------- T6: arena delta 0 ------------------------------------ */
    {
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        kerna_pool_destroy(c1.pool);
        c1.pool = NULL;
        c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        const int M = 129, K = 77, N = 5;
        int8_t *trits = (int8_t *)malloc((size_t)M * K);
        for (long i = 0; i < (long)M * K; i++) trits[i] = (int8_t)((int)(ur() % 3u) - 1);
        lut_mat_t W; i2_mat_t W2;
        lut_mat_build_tiled(&W, trits, M, K);
        i2_mat_build(&W2, trits, M, K);
        int8_t *X = (int8_t *)malloc((size_t)N * K);
        for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
        int32_t *Y = (int32_t *)malloc((size_t)N * (size_t)M * 4);
        const size_t need_t = kerna_reglut_tables_bytes();
        const size_t need_r = kerna_reglut_repack2_bytes(M, K);
        char *raw_t = (char *)malloc(need_t + 64), *raw_r = (char *)malloc(need_r + 64);
        int8_t *tb = (int8_t *)(((uintptr_t)raw_t + 63u) & ~(uintptr_t)63u);
        uint8_t *rb = (uint8_t *)(((uintptr_t)raw_r + 63u) & ~(uintptr_t)63u);
        kerna_reglut_ws_t wsb, wsh;
        kerna_reglut_ws_init_buf(&wsb, M, K, tb, need_t, rb, need_r);
        kerna_reglut_matmul5(&W, X, N, Y, &wsb);
        kerna_reglut_matmul2(&W2, X, N, Y, &wsb);
        kerna_reglut_matmul5_pool(&c1, &W, X, N, Y, &wsb);
        kerna_reglut_matmul2_pool(&c1, &W2, X, N, Y, &wsb);
        kerna_reglut_ws_free(&wsb);
        kerna_reglut_ws_init(&wsh, M, K);
        kerna_reglut_matmul5(&W, X, N, Y, &wsh);
        kerna_reglut_matmul2(&W2, X, N, Y, &wsh);
        kerna_reglut_matmul5_pool(&c1, &W, X, N, Y, &wsh);
        kerna_reglut_ws_free(&wsh);
        kerna_reglut_matmul5(&W, X, N, Y, NULL);   /* temporary ws */
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0,
              "T6 arena off/peak delta 0 across init_buf/heap/matmul5/matmul2/pool/free");
        printf("V143_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        free(raw_t); free(raw_r); free(trits); free(X); free(Y);
        lut_mat_free(&W); i2_mat_free(&W2);
        kerna_ctx_free(&c1);
    }

    /* ---------------- T7: canary / bounds --------------------------------- */
    {
        static const shape_t shp[] = { {1, 1, 1}, {65, 7, 5}, {129, 13, 3}, {300, 17, 7} };
        int canary_ok = 1;
        for (int si = 0; si < 4; si++) {
            const int M = shp[si].M, K = shp[si].K, N = shp[si].N;
            int8_t *trits = (int8_t *)malloc((size_t)M * K);
            for (long i = 0; i < (long)M * K; i++) trits[i] = (int8_t)((int)(ur() % 3u) - 1);
            lut_mat_t W; i2_mat_t W2;
            lut_mat_build_tiled(&W, trits, M, K);
            i2_mat_build(&W2, trits, M, K);
            int8_t *X = (int8_t *)malloc((size_t)N * K);
            for (long i = 0; i < (long)N * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
            const size_t ne = (size_t)N * (size_t)M;
            int32_t *Y = (int32_t *)malloc((ne + 8) * sizeof(int32_t));
            for (int i = 0; i < 4; i++) { Y[i] = (int32_t)0x5A5A0000 + i; Y[4 + ne + i] = (int32_t)0x3C3C0000 + i; }
            kerna_reglut_ws_t ws; kerna_reglut_ws_init(&ws, M, K);
            kerna_reglut_matmul5(&W, X, N, Y + 4, &ws);
            for (int i = 0; i < 4; i++) {
                if (Y[i] != (int32_t)0x5A5A0000 + i || Y[4 + ne + i] != (int32_t)0x3C3C0000 + i) canary_ok = 0;
            }
            for (long i = 0; i < (long)ne; i++) Y[4 + i] = 0;
            kerna_reglut_matmul2(&W2, X, N, Y + 4, &ws);
            for (int i = 0; i < 4; i++) {
                if (Y[i] != (int32_t)0x5A5A0000 + i || Y[4 + ne + i] != (int32_t)0x3C3C0000 + i) canary_ok = 0;
            }
            kerna_reglut_ws_free(&ws);
            free(trits); free(X); free(Y);
            lut_mat_free(&W); i2_mat_free(&W2);
        }
        CHECK(canary_ok == 1, "T7 Y guard words untouched (odd M/N/K, both formats)");
        printf("V143_CANARY_OK=%d\n", canary_ok);
    }

    /* ---------------- T8: constant-table hygiene --------------------------- */
    {
        int cdiff = 0;
        for (int b = 0; b < 256; b++) {
            int s3 = 0, pw = 1;
            for (int j = 0; j < 4; j++) {
                const int c = (b >> (2 * j)) & 3;
                const int d = (c == 1) ? 1 : (c == 2 ? -1 : 0);
                s3 += d * pw; pw *= 3;
            }
            if (g_reglut_i2_code[b] != (uint8_t)(40 + s3)) cdiff++;
            if (g_reglut_i2_code32[b] != (int32_t)(40 + s3)) cdiff++;
            /* g_i2_lut decode per byte must equal the digits at that code */
            const uint32_t v = g_i2_lut[b];
            const int cd = (int)g_reglut_i2_code[b];
            for (int j = 0; j < 4; j++) {
                const int tr = (int)(int8_t)((v >> (8 * j)) & 0xFFu);
                if ((int)g_reglut_i2_digits[j][cd] != tr) cdiff++;
            }
        }
        /* every offset i in 0..80 reconstructs code i-40 with 4 balanced trits */
        for (int i = 0; i < 81; i++) {
            int s3 = 0, pw = 1;
            for (int j = 0; j < 4; j++) {
                const int d = (int)g_reglut_i2_digits[j][i];
                if (d < -1 || d > 1) cdiff++;
                s3 += d * pw; pw *= 3;
            }
            if (s3 != i - 40) cdiff++;
        }
        for (int j = 0; j < 4; j++)
            for (int i = 81; i < 128; i++)
                if (g_reglut_i2_digits[j][i] != 0) cdiff++;
        CHECK(cdiff == 0, "T8 constant tables == bit definitions and g_i2_lut decode");
        printf("V143_CONST_DIFF=%d\n", cdiff);
    }

    /* ---------------- T9: paired benchmark (15 interleaved pairs) ---------- */
    long bench_runs = 0, bench_parity_bad = 0;
    if (!quick && simd_path != 0) {
        static const int shp[2][2] = { {512, 512}, {1024, 1024} };
        static const int Ns[5] = {1, 4, 16, 32, 64};
        const int reps = 15;
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1", 1);
        setenv("KERNA_POOL_SPIN", "200000", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        printf("V143_BENCH_THREADS=%d\n", have4 ? c4.threads : 0);
        for (int si = 0; si < 2; si++) {
            const int M = shp[si][0], K = shp[si][1];
            int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
            for (long i = 0; i < (long)M * K; i++) trits[i] = (int8_t)((int)(ur() % 3u) - 1);
            lut_mat_t W;
            lut_mat_build_tiled(&W, trits, M, K);
            kerna_reglut_ws_t ws, ws4;
            kerna_reglut_ws_init(&ws, M, K);
            kerna_reglut_ws_init(&ws4, M, K);
            lut_mm_ws_t lws[4];
            for (int i = 0; i < 4; i++) lut_mm_ws_init(&lws[i]);
            int8_t *X = (int8_t *)malloc((size_t)64 * (size_t)K);
            for (long i = 0; i < (long)64 * K; i++) X[i] = (int8_t)((int)(ur() % 255u) - 127);
            int32_t *Yb = (int32_t *)malloc((size_t)64 * (size_t)M * 4);
            int32_t *Yr = (int32_t *)malloc((size_t)64 * (size_t)M * 4);
            for (int ni = 0; ni < 5; ni++) {
                const int N = Ns[ni];
                /* ---- 1T paired: existing lut_mm_vbmi_ws vs RegLUT ---- */
                for (int r = 0; r < 2; r++) {
                    for (int t = 0; t < N; t++)
                        lut_mm_vbmi_ws(&W, X + (size_t)t * K, Yb + (size_t)t * M, &lws[0]);
                    kerna_reglut_matmul5(&W, X, N, Yr, &ws);
                }
                double tb[15], tr[15], ratio[15];
                for (int r = 0; r < reps; r++) {
                    double t0, t1, t2;
                    if (r & 1) {
                        t0 = now_us();
                        for (int t = 0; t < N; t++)
                            lut_mm_vbmi_ws(&W, X + (size_t)t * K, Yb + (size_t)t * M, &lws[0]);
                        t1 = now_us();
                        kerna_reglut_matmul5(&W, X, N, Yr, &ws);
                        t2 = now_us();
                        tb[r] = t1 - t0; tr[r] = t2 - t1;
                    } else {
                        t0 = now_us();
                        kerna_reglut_matmul5(&W, X, N, Yr, &ws);
                        t1 = now_us();
                        for (int t = 0; t < N; t++)
                            lut_mm_vbmi_ws(&W, X + (size_t)t * K, Yb + (size_t)t * M, &lws[0]);
                        t2 = now_us();
                        tr[r] = t1 - t0; tb[r] = t2 - t1;
                    }
                    ratio[r] = tb[r] / tr[r];
                }
                long bad = 0;
                for (long i = 0; i < (long)N * M; i++) if (Yb[i] != Yr[i]) bad++;
                bench_parity_bad += bad;
                int wins = 0;
                for (int r = 0; r < reps; r++) if (ratio[r] > 1.0) wins++;
                printf("V143_BENCH mode=1T shape=%dx%d N=%d reglut_us=%.2f base_us=%.2f "
                       "paired_ratio=%.3f wins=%d/%d bad=%ld\n",
                       M, K, N, median_d(tr, reps), median_d(tb, reps),
                       median_d(ratio, reps), wins, reps, bad);
                printf("V143_BENCH_KEY mode=1T M=%d K=%d N=%d RATIO=%.4f\n",
                       M, K, N, median_d(ratio, reps));
                printf("V143_RATIO_1T_%d_%d=%.4f\n", M, N, median_d(ratio, reps));
                bench_runs++;

                /* ---- 4T paired: token-split pool baseline vs RegLUT pool ---- */
                if (have4) {
                    bench_base_job_t bjob = { &W, X, Yb, N, lws };
                    for (int r = 0; r < 2; r++) {
                        kerna_pool_run(c4.pool, bench_base_worker, &bjob);
                        kerna_reglut_matmul5_pool(&c4, &W, X, N, Yr, &ws4);
                    }
                    double tb4[15], tr4[15], ratio4[15];
                    for (int r = 0; r < reps; r++) {
                        double t0, t1, t2;
                        if (r & 1) {
                            t0 = now_us();
                            kerna_pool_run(c4.pool, bench_base_worker, &bjob);
                            t1 = now_us();
                            kerna_reglut_matmul5_pool(&c4, &W, X, N, Yr, &ws4);
                            t2 = now_us();
                            tb4[r] = t1 - t0; tr4[r] = t2 - t1;
                        } else {
                            t0 = now_us();
                            kerna_reglut_matmul5_pool(&c4, &W, X, N, Yr, &ws4);
                            t1 = now_us();
                            kerna_pool_run(c4.pool, bench_base_worker, &bjob);
                            t2 = now_us();
                            tr4[r] = t1 - t0; tb4[r] = t2 - t1;
                        }
                        ratio4[r] = tb4[r] / tr4[r];
                    }
                    bad = 0;
                    for (long i = 0; i < (long)N * M; i++) if (Yb[i] != Yr[i]) bad++;
                    bench_parity_bad += bad;
                    wins = 0;
                    for (int r = 0; r < reps; r++) if (ratio4[r] > 1.0) wins++;
                    printf("V143_BENCH4T mode=4T shape=%dx%d N=%d reglut_us=%.2f base_us=%.2f "
                           "paired_ratio=%.3f wins=%d/%d bad=%ld\n",
                           M, K, N, median_d(tr4, reps), median_d(tb4, reps),
                           median_d(ratio4, reps), wins, reps, bad);
                    printf("V143_BENCH_KEY mode=4T M=%d K=%d N=%d RATIO=%.4f\n",
                           M, K, N, median_d(ratio4, reps));
                    printf("V143_RATIO_4T_%d_%d=%.4f\n", M, N, median_d(ratio4, reps));
                    bench_runs++;
                }

                /* ---- naive trit triple loop (1T, 512x512 only) ---- */
                if (si == 0) {
                    double tn[15], trn[15], ratn[15];
                    for (int r = 0; r < 2; r++) {
                        for (int t = 0; t < N; t++)
                            ref_trits(trits, M, K, X + (size_t)t * K, Yb + (size_t)t * M);
                        kerna_reglut_matmul5(&W, X, N, Yr, &ws);
                    }
                    for (int r = 0; r < reps; r++) {
                        double t0, t1, t2;
                        if (r & 1) {
                            t0 = now_us();
                            for (int t = 0; t < N; t++)
                                ref_trits(trits, M, K, X + (size_t)t * K, Yb + (size_t)t * M);
                            t1 = now_us();
                            kerna_reglut_matmul5(&W, X, N, Yr, &ws);
                            t2 = now_us();
                            tn[r] = t1 - t0; trn[r] = t2 - t1;
                        } else {
                            t0 = now_us();
                            kerna_reglut_matmul5(&W, X, N, Yr, &ws);
                            t1 = now_us();
                            for (int t = 0; t < N; t++)
                                ref_trits(trits, M, K, X + (size_t)t * K, Yb + (size_t)t * M);
                            t2 = now_us();
                            trn[r] = t1 - t0; tn[r] = t2 - t1;
                        }
                        ratn[r] = tn[r] / trn[r];
                    }
                    bad = 0;
                    for (long i = 0; i < (long)N * M; i++) if (Yb[i] != Yr[i]) bad++;
                    bench_parity_bad += bad;
                    printf("V143_NAIVE shape=%dx%d N=%d reglut_us=%.2f naive_us=%.2f "
                           "paired_ratio=%.2f bad=%ld\n",
                           M, K, N, median_d(trn, reps), median_d(tn, reps),
                           median_d(ratn, reps), bad);
                    printf("V143_NAIVE_KEY M=%d K=%d N=%d RATIO=%.3f\n",
                           M, K, N, median_d(ratn, reps));
                    printf("V143_RATIO_NAIVE_%d_%d=%.3f\n", M, N, median_d(ratn, reps));
                    bench_runs++;
                }
            }
            free(trits); free(X); free(Yb); free(Yr);
            lut_mat_free(&W);
            kerna_reglut_ws_free(&ws); kerna_reglut_ws_free(&ws4);
            for (int i = 0; i < 4; i++) lut_mm_ws_free(&lws[i]);
        }
        unsetenv("KERNA_POOL_SPIN");
        setenv("KERNA_THREADS", "1", 1);
        unsetenv("KERNA_PAR_MIN_WORK");
        kerna_ctx_free(&c4);
    }

    printf("V143_CHECKSUM=%016llx\n", (unsigned long long)g_checksum);
    printf("V143_BENCH_RUNS=%ld\nV143_BENCH_PARITY_DIFF=%ld\n", bench_runs, bench_parity_bad);
    printf("V143_TESTS=%d\nV143_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V143_REGLUT_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
