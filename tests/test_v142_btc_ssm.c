/* Kerna v1.42.0 test: BTc-SSM multiscale shift-add recurrence runtime helper
 * (`kerna_btc_ssm_*`, runtime/kerna_btc_ssm.h) + compile-time constant LUT
 * hygiene (runtime/kerna_lut_mm.h, Strata #12918 lesson).
 *
 * Static contract of the inner step (verified on the -S assembly of the
 * kerna_btc_kernel_* / kerna_btc_ssm_step* functions by tests/run_tests.py
 * section 55): ZERO multiply instructions, ZERO floating-point instructions,
 * and no data-dependent branch (the +-1 polarity step is a bitmask, the decay
 * is an immediate arithmetic shift). This test file itself uses doubles only
 * for the FP64 EMA reference / cosine audit.
 *
 *   T1  Geometry + guards: state_bytes(D)=4*D (0 for D<=0), channel_shift
 *       2+floor(5d/D) and contiguous group partition for every D in 1..300,
 *       NULL / uninitialised / freed / bad-shift / D=0 -> -1 (state unchanged),
 *       double free safe, free zeroes the magic.
 *   T2  Recurrence correctness: public API (step multiscale, step_shift 2..6,
 *       step_bits, step_shift_bits) vs an independent int64 floor-division
 *       reference over D in {1,7,16,17,37,64,100} x 257 steps -> 0 diffs.
 *   T3  SIMD == scalar bit-identical: direct kernel comparison for every
 *       shift 2..6 over odd offsets/lengths (0 diffs); plus a 512-step
 *       D=4096 trajectory hash printed for the two-binary run comparison
 *       (default vs KERNA_SIMD=scalar).
 *   T4  16,384-step Q12 DC-bias audit (D=4096, deterministic +-1 polarity
 *       stream): 1-op round-to-nearest (+half before >>) vs naive truncation
 *       (plain >>) error against an FP64 dyadic-EMA reference, plus final
 *       cosine similarity of both vs FP64.
 *   T5  D=4096 state size exactly 16 KiB (16,384 B) + canary words around a
 *       caller buffer untouched after steps (no out-of-bounds writes).
 *   T6  Throughput (us/step) for D=4096, median of 3 x 20,000-step trials;
 *       measurement environment printed with the result.
 *   T7  4-thread Kerna pool == 1-thread bit-identical (64 steps, D=4096,
 *       channels split over 4 threads, 0 differing elements).
 *   T8  KernaCtx arena.off / arena.peak delta 0 across init / step / bits /
 *       pool / reset / free (all buffers heap or caller-owned).
 *   T9  Constant-LUT hygiene: g_digits / g_u32 / g_w32 / g_idxu / g_idxw /
 *       g_i2_lut equal the old runtime builder bit-for-bit; lut_mm_init() is
 *       a no-op; LUT scalar matmul == ref oracle; i2 decode == reference.
 *
 * Prints V142_* keys and V142_BTC_SSM_TESTS_PASS.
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

static uint32_t rs = 0x1420B7C5u;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

/* ---- independent math reference (int64 floor division) ------------------- */
static int64_t floor_div_pow2(int64_t v, int sh) {
    const int64_t d = (int64_t)1 << sh;
    if (v >= 0) return v / d;
    return -(((-v) + d - 1) / d);
}

/* Reference step: uniform shift (shift != 0) or multiscale bank (shift == 0).
 * rne=1 uses round-to-nearest (+half), rne=0 plain truncation (floor). */
static void ref_step(int64_t *s, const int8_t *x, int D, int shift, int rne) {
    for (int d = 0; d < D; d++) {
        const int sh = shift ? shift : kerna_btc_channel_shift(d, D);
        const int64_t half = rne ? ((int64_t)1 << (sh - 1)) : 0;
        int64_t v = s[d];
        v -= floor_div_pow2(v + half, sh);
        v += (x[d] >= 0) ? (int64_t)KERNA_BTC_ONE : -(int64_t)KERNA_BTC_ONE;
        s[d] = v;
    }
}

static uint64_t fnv1a_i32(const int32_t *v, int n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < n; i++) {
        uint32_t u = (uint32_t)v[i];
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((u >> (8 * b)) & 0xFFu);
            h *= 0x100000001B3ULL;
        }
    }
    return h;
}

/* ---- T9 helper: reference builders (bit-identical to v1.20-v1.41) -------- */
static void ref_build_lut_tables(int16_t rd[5][128], int16_t ru[3][32], int16_t rw[2][32],
                                 int16_t riu[4][32], int16_t riw[4][32], uint32_t ri2[256]) {
    memset(rd, 0, sizeof(int16_t) * 5 * 128);
    for (int v = 0; v <= 121; v++) {
        int rem = v;
        for (int t = 4; t >= 0; t--) {
            const int r = rem % 3;
            const int dg = (r == 0) ? 0 : (r == 1 ? 1 : -1);
            rd[t][v] = (int16_t)dg;
            rem = (rem - dg) / 3;
        }
    }
    memset(ru, 0, sizeof(int16_t) * 3 * 32);
    memset(rw, 0, sizeof(int16_t) * 2 * 32);
    for (int c = 0; c < 27; c++) {
        ru[0][c] = (int16_t)(c / 9 - 1);
        ru[1][c] = (int16_t)((c % 9) / 3 - 1);
        ru[2][c] = (int16_t)(c % 3 - 1);
    }
    for (int c = 0; c < 9; c++) {
        rw[0][c] = (int16_t)(c / 3 - 1);
        rw[1][c] = (int16_t)(c % 3 - 1);
    }
    for (int v = 0; v < 128; v++) {
        const int u = ((int)rd[0][v] + 1) * 9 + ((int)rd[1][v] + 1) * 3 + ((int)rd[2][v] + 1);
        const int w = ((int)rd[3][v] + 1) * 3 + ((int)rd[4][v] + 1);
        riu[v >> 5][v & 31] = (int16_t)u;
        riw[v >> 5][v & 31] = (int16_t)w;
    }
    for (int byte = 0; byte < 256; byte++) {
        uint32_t val = 0;
        for (int j = 0; j < 4; j++) {
            const unsigned c = ((unsigned)byte >> (2 * j)) & 3u;
            const uint8_t t = (uint8_t)(c == 1u ? 1 : (c == 2u ? 0xFF : 0));
            val |= (uint32_t)t << (8 * j);
        }
        ri2[byte] = val;
    }
}

int main(void)
{
    /* ---------------- T1: geometry + guards ------------------------------- */
    {
        CHECK(kerna_btc_state_bytes(0) == 0, "T1 state_bytes(0)==0");
        CHECK(kerna_btc_state_bytes(-7) == 0, "T1 state_bytes(-7)==0");
        CHECK(kerna_btc_state_bytes(1) == 4, "T1 state_bytes(1)==4");
        CHECK(kerna_btc_state_bytes(4096) == 16384, "T1 state_bytes(4096)==16384 (16 KiB)");
        CHECK(kerna_btc_channel_shift(-1, 4096) == -1, "T1 channel_shift(-1)=-1");
        CHECK(kerna_btc_channel_shift(4096, 4096) == -1, "T1 channel_shift(D)=-1");
        CHECK(kerna_btc_channel_shift(0, 0) == -1, "T1 channel_shift(D=0)=-1");

        /* boundary channels of the D=4096 bank: 820/819/819/819/819 */
        const int bkeys[10] = { 0, 819, 820, 1638, 1639, 2457, 2458, 3276, 3277, 4095 };
        const int bvals[10] = { 2, 2, 3, 3, 4, 4, 5, 5, 6, 6 };
        int bok = 1;
        for (int i = 0; i < 10; i++)
            if (kerna_btc_channel_shift(bkeys[i], 4096) != bvals[i]) bok = 0;
        CHECK(bok, "T1 D=4096 multiscale boundaries (820/819/819/819/819 -> shifts 2..6)");
        int gb_ok = 1;
        for (int g = 0; g < 5; g++) {
            int lo, hi;
            kerna_btc_group_bounds(g, 4096, &lo, &hi);
            const int expl[5] = { 0, 820, 1639, 2458, 3277 };
            const int exph[5] = { 820, 1639, 2458, 3277, 4096 };
            if (lo != expl[g] || hi != exph[g]) gb_ok = 0;
        }
        CHECK(gb_ok, "T1 group bounds D=4096 exact");
        /* partition consistency for every D in 1..300 */
        int part_ok = 1;
        for (int D = 1; D <= 300; D++) {
            int prev_hi = 0;
            for (int g = 0; g < 5; g++) {
                int lo, hi;
                kerna_btc_group_bounds(g, D, &lo, &hi);
                if (lo != prev_hi || hi < lo || hi > D) part_ok = 0;
                for (int d = lo; d < hi; d++)
                    if (kerna_btc_channel_shift(d, D) != 2 + g) part_ok = 0;
                prev_hi = hi;
            }
            if (prev_hi != D) part_ok = 0;
        }
        CHECK(part_ok, "T1 channel_shift == contiguous group partition for D=1..300");

        /* guards */
        int8_t xs[8] = { 1, -1, 1, 1, -1, -1, 1, -1 };
        kerna_btc_ssm st;
        memset(&st, 0, sizeof(st));
        CHECK(kerna_btc_ssm_init(NULL, 8) == -1, "T1 init(NULL)=-1");
        CHECK(kerna_btc_ssm_init(&st, 0) == -1, "T1 init(D=0)=-1");
        CHECK(kerna_btc_ssm_init(&st, -4) == -1, "T1 init(D<0)=-1");
        CHECK(kerna_btc_ssm_step(&st, xs) == -1, "T1 step on uninitialised store=-1");
        CHECK(kerna_btc_ssm_reset(&st) == -1, "T1 reset on uninitialised store=-1");
        int32_t buf[8] = {0};
        CHECK(kerna_btc_ssm_init_buf(NULL, buf, 8) == -1, "T1 init_buf(NULL st)=-1");
        CHECK(kerna_btc_ssm_init_buf(&st, NULL, 8) == -1, "T1 init_buf(NULL buf)=-1");
        CHECK(kerna_btc_ssm_init_buf(&st, buf, 0) == -1, "T1 init_buf(D=0)=-1");
        CHECK(kerna_btc_ssm_init(&st, 8) == 0, "T1 init(D=8)=0");
        CHECK(kerna_btc_ssm_step(NULL, xs) == -1, "T1 step(NULL st)=-1");
        CHECK(kerna_btc_ssm_step(&st, NULL) == -1, "T1 step(NULL x)=-1");
        CHECK(kerna_btc_ssm_step_bits(&st, NULL) == -1, "T1 step_bits(NULL bits)=-1");
        CHECK(kerna_btc_ssm_step_bits(NULL, (const uint8_t *)xs) == -1, "T1 step_bits(NULL st)=-1");
        CHECK(kerna_btc_ssm_step_pool(NULL, NULL, xs) == -1, "T1 step_pool(NULL st)=-1");
        CHECK(kerna_btc_ssm_step_pool(NULL, &st, NULL) == -1, "T1 step_pool(NULL x)=-1");
        /* bad shifts leave the state untouched */
        CHECK(kerna_btc_ssm_step(&st, xs) == 0, "T1 initial valid step");
        const int32_t snap0 = st.s[0], snap7 = st.s[7];
        const int badsh[5] = { -1, 0, 1, 7, 99 };
        int bad_ok = 1;
        for (int i = 0; i < 5; i++) {
            if (kerna_btc_ssm_step_shift(&st, xs, badsh[i]) != -1) bad_ok = 0;
            if (kerna_btc_ssm_step_shift_bits(&st, (const uint8_t *)xs, badsh[i]) != -1) bad_ok = 0;
        }
        CHECK(bad_ok, "T1 out-of-range shift (<=1 or >=7) -> -1");
        CHECK(st.s[0] == snap0 && st.s[7] == snap7, "T1 bad-shift calls leave state unchanged");
        CHECK(kerna_btc_ssm_reset(&st) == 0, "T1 reset=0");
        int zero_ok = 1;
        for (int i = 0; i < 8; i++) if (st.s[i] != 0) zero_ok = 0;
        CHECK(zero_ok, "T1 reset zeroes all state");
        kerna_btc_ssm_free(&st);
        CHECK(st.magic == 0 && st.s == NULL && st.D == 0, "T1 free zeroes struct (UAF guard)");
        CHECK(kerna_btc_ssm_step(&st, xs) == -1, "T1 step after free=-1");
        CHECK(kerna_btc_ssm_step_bits(&st, (const uint8_t *)xs) == -1, "T1 step_bits after free=-1");
        kerna_btc_ssm_free(&st); /* double free must be safe */
        kerna_btc_ssm_free(NULL); /* NULL safe */
        CHECK(1, "T1 double free / free(NULL) safe");
        /* init_buf lifecycle: does not own, free must not touch caller buf */
        buf[0] = 12345;
        CHECK(kerna_btc_ssm_init_buf(&st, buf, 8) == 0, "T1 init_buf=0");
        CHECK(st.owns == 0 && st.s == buf && st.D == 8, "T1 init_buf fields");
        kerna_btc_ssm_free(&st);
        CHECK(buf[0] == 12345, "T1 free of borrowed buffer leaves caller data intact");
    }

    /* ---------------- T2: recurrence correctness vs int64 reference -------- */
    {
        const int Ds[7] = { 1, 7, 16, 17, 37, 64, 100 };
        const int T = 257;
        int rec_bad = 0, rec_checks = 0;
        for (int di = 0; di < 7; di++) {
            const int D = Ds[di];
            int8_t *x = (int8_t *)malloc((size_t)D);
            int32_t *s = (int32_t *)malloc(sizeof(int32_t) * (size_t)D);
            int64_t *r = (int64_t *)malloc(sizeof(int64_t) * (size_t)D);
            uint8_t *bits = (uint8_t *)malloc((size_t)((D + 7) / 8));
            /* uniform shifts 2..6 */
            for (int sh = 2; sh <= 6; sh++) {
                kerna_btc_ssm st;
                CHECK(kerna_btc_ssm_init_buf(&st, s, D) == 0, "T2 init_buf");
                for (int d = 0; d < D; d++) { s[d] = 0; r[d] = 0; }
                rs = 0x1420B7C5u ^ (uint32_t)(D * 131 + sh);
                for (int t = 0; t < T; t++) {
                    for (int d = 0; d < D; d++) x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
                    kerna_btc_ssm_step_shift(&st, x, sh);
                    ref_step(r, x, D, sh, 1);
                    for (int d = 0; d < D; d++) {
                        rec_checks++;
                        if ((int64_t)s[d] != r[d]) rec_bad++;
                    }
                }
                kerna_btc_ssm_free(&st);
            }
            /* multiscale bank */
            {
                kerna_btc_ssm st;
                CHECK(kerna_btc_ssm_init(&st, D) == 0, "T2 init heap");
                for (int d = 0; d < D; d++) r[d] = 0;
                rs = 0x1420B7C5u ^ (uint32_t)(D * 977);
                for (int t = 0; t < T; t++) {
                    for (int d = 0; d < D; d++) x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
                    kerna_btc_ssm_step(&st, x);
                    ref_step(r, x, D, 0, 1);
                    for (int d = 0; d < D; d++) {
                        rec_checks++;
                        if ((int64_t)st.s[d] != r[d]) rec_bad++;
                    }
                }
                kerna_btc_ssm_free(&st);
            }
            /* packed bits multiscale + uniform shift */
            {
                const int nb = (D + 7) / 8;
                kerna_btc_ssm st;
                CHECK(kerna_btc_ssm_init(&st, D) == 0, "T2 init bits");
                for (int d = 0; d < D; d++) r[d] = 0;
                rs = 0x1420B7C5u ^ (uint32_t)(D * 313);
                for (int t = 0; t < T; t++) {
                    memset(bits, 0, (size_t)nb);
                    for (int d = 0; d < D; d++) {
                        const int b = (int)(ur() & 1u);
                        if (b) bits[d >> 3] |= (uint8_t)(1u << (d & 7));
                        x[d] = b ? (int8_t)1 : (int8_t)-1;
                    }
                    kerna_btc_ssm_step_bits(&st, bits);
                    ref_step(r, x, D, 0, 1);
                    for (int d = 0; d < D; d++) {
                        rec_checks++;
                        if ((int64_t)st.s[d] != r[d]) rec_bad++;
                    }
                }
                kerna_btc_ssm_free(&st);
            }
            free(x); free(s); free(r); free(bits);
        }
        CHECK(rec_bad == 0, "T2 public API == independent int64 reference (0 mismatches)");
        CHECK(rec_checks > 50000, "T2 recurrence comparisons executed");
        printf("V142_RECUR_CHECKS=%d\nV142_RECUR_BAD=%d\n", rec_checks, rec_bad);
    }

    /* ---------------- T3: SIMD kernel == scalar kernel bit-identical ------- */
    {
        const int shs[5] = { 2, 3, 4, 5, 6 };
        const int segs[5][2] = { {0, 1}, {1, 17}, {3, 50}, {15, 32}, {0, 64} };
        int simd_bad = 0, simd_checks = 0, simd_avail = 0;
#if KERNA_HAS_AVX512
        simd_avail = 512;
#elif KERNA_HAS_AVX2
        simd_avail = 2;
#endif
        for (int si = 0; si < 5; si++) {
            const int sh = shs[si];
            for (int gi = 0; gi < 5; gi++) {
                const int a = segs[gi][0], b = segs[gi][1];
                int32_t s1[96], s2[96];
                int8_t x[96];
                rs = 0x5151B7C5u ^ (uint32_t)(sh * 97 + gi * 13);
                for (int d = 0; d < 96; d++) {
                    s1[d] = (int32_t)(ur() % 200001u) - 100000;
                    x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
                }
                memcpy(s2, s1, sizeof(s1));
                kerna_btc_kernel_x_scalar(s1, x, a, b, sh);
                int ran = 0;
#if KERNA_HAS_AVX512
                switch (sh) {
                case 2: kerna_btc_kernel_x_avx512_s2(s2, x, a, b); ran = 1; break;
                case 3: kerna_btc_kernel_x_avx512_s3(s2, x, a, b); ran = 1; break;
                case 4: kerna_btc_kernel_x_avx512_s4(s2, x, a, b); ran = 1; break;
                case 5: kerna_btc_kernel_x_avx512_s5(s2, x, a, b); ran = 1; break;
                case 6: kerna_btc_kernel_x_avx512_s6(s2, x, a, b); ran = 1; break;
                }
#elif KERNA_HAS_AVX2
                switch (sh) {
                case 2: kerna_btc_kernel_x_avx2_s2(s2, x, a, b); ran = 1; break;
                case 3: kerna_btc_kernel_x_avx2_s3(s2, x, a, b); ran = 1; break;
                case 4: kerna_btc_kernel_x_avx2_s4(s2, x, a, b); ran = 1; break;
                case 5: kerna_btc_kernel_x_avx2_s5(s2, x, a, b); ran = 1; break;
                case 6: kerna_btc_kernel_x_avx2_s6(s2, x, a, b); ran = 1; break;
                }
#endif
                if (ran) {
                    for (int d = 0; d < 96; d++) if (s1[d] != s2[d]) simd_bad++;
                    simd_checks++;
                } else {
                    if (memcmp(s1, s2, sizeof(s1)) != 0) simd_bad++;
                    simd_checks++;
                }
            }
        }
        /* full D=4096 multiscale 32-step comparison: scalar kernel loop vs the
         * active public step path */
        {
            const int D = 4096;
            int32_t *sa = (int32_t *)calloc((size_t)D, sizeof(int32_t));
            int8_t *x = (int8_t *)malloc((size_t)D);
            kerna_btc_ssm st;
            CHECK(kerna_btc_ssm_init(&st, D) == 0, "T3 init D=4096");
            rs = 0x1420C0DEu;
            for (int t = 0; t < 32; t++) {
                for (int d = 0; d < D; d++) x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
                kerna_btc_ssm_step(&st, x);
                for (int g = 0; g < 5; g++) {
                    int lo, hi;
                    kerna_btc_group_bounds(g, D, &lo, &hi);
                    kerna_btc_kernel_x_scalar(sa, x, lo, hi, 2 + g);
                }
                for (int d = 0; d < D; d++) if (st.s[d] != sa[d]) simd_bad++;
            }
            kerna_btc_ssm_free(&st);
            free(sa); free(x);
        }
        CHECK(simd_bad == 0, "T3 SIMD kernel == scalar kernel bit-identical (0 diffs)");
        printf("V142_SIMD_COMPILED=%d\nV142_SIMD_PATH=%d\nV142_SIMD_CLASSES=%d\nV142_SIMD_DIFF=%d\n",
               (KERNA_HAS_AVX512 ? 512 : (KERNA_HAS_AVX2 ? 2 : 0)),
               kerna_btc_simd_path(), simd_checks, simd_bad);

        /* 512-step D=4096 trajectory hash (compared across the default and
         * KERNA_SIMD=scalar binaries by run_tests section 55) */
        {
            const int D = 4096, T = 512;
            kerna_btc_ssm st;
            CHECK(kerna_btc_ssm_init(&st, D) == 0, "T3 traj init");
            int8_t *x = (int8_t *)malloc((size_t)D);
            rs = 0x1420FACEu;
            for (int t = 0; t < T; t++) {
                for (int d = 0; d < D; d++) x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
                kerna_btc_ssm_step(&st, x);
            }
            const uint64_t h = fnv1a_i32(st.s, D);
            printf("V142_TRAJ_HASH=%016llx\n", (unsigned long long)h);
            free(x);
            kerna_btc_ssm_free(&st);
        }
    }

    /* ---------------- T4: 16,384-step Q12 DC-bias audit -------------------- */
    {
        const int D = 4096, T = 16384;
        int32_t *sR = (int32_t *)calloc((size_t)D, sizeof(int32_t));  /* production rne */
        int32_t *sT = (int32_t *)calloc((size_t)D, sizeof(int32_t));  /* naive trunc   */
        double *y = (double *)calloc((size_t)D, sizeof(double));      /* FP64 EMA ref  */
        double *fac = (double *)malloc(sizeof(double) * (size_t)D);
        int8_t *x = (int8_t *)malloc((size_t)D);
        int shd[4096];
        for (int d = 0; d < D; d++) {
            shd[d] = kerna_btc_channel_shift(d, D);
            fac[d] = ldexp(1.0, -shd[d]);
        }
        kerna_btc_ssm st;
        CHECK(kerna_btc_ssm_init_buf(&st, sR, D) == 0, "T4 init_buf D=4096");
        double eR = 0.0, eT = 0.0, ysq = 0.0, rq = 0.0, tq = 0.0, ry = 0.0, ty = 0.0;
        double egR[5] = {0}, egT[5] = {0};
        int cntg[5] = {0};
        for (int g = 0; g < 5; g++) {
            int lo, hi;
            kerna_btc_group_bounds(g, D, &lo, &hi);
            cntg[g] = hi - lo;
        }
        long tail = 0;
        rs = 0x1420B1A5u;
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < D; d++) x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
            /* production path (AVX-512 or scalar; bit-identical) */
            kerna_btc_ssm_step(&st, x);
            /* naive truncation control + FP64 dyadic EMA reference */
            for (int d = 0; d < D; d++) {
                const int sh = shd[d];
                int32_t vt = sT[d];
                vt -= (vt >> sh);                    /* plain arithmetic shift   */
                vt += (x[d] >= 0) ? (int32_t)KERNA_BTC_ONE : -(int32_t)KERNA_BTC_ONE;
                sT[d] = vt;
                const double xd = (double)x[d];
                y[d] = y[d] - fac[d] * y[d] + xd;
            }
            if (t >= T / 2) {
                tail++;
                for (int d = 0; d < D; d++) {
                    const double qr = (double)sR[d] / (double)KERNA_BTC_ONE;
                    const double qt = (double)sT[d] / (double)KERNA_BTC_ONE;
                    const double dr = qr - y[d], dt = qt - y[d];
                    eR += dr; eT += dt;
                    const int g = (int)(((long long)d * 5) / D);
                    egR[g] += dr; egT[g] += dt;
                }
            }
        }
        for (int d = 0; d < D; d++) {
            const double qr = (double)sR[d] / (double)KERNA_BTC_ONE;
            const double qt = (double)sT[d] / (double)KERNA_BTC_ONE;
            ysq += y[d] * y[d];
            rq += qr * qr; tq += qt * qt;
            ry += qr * y[d]; ty += qt * y[d];
        }
        const double norm = (double)tail * (double)D;
        const double bias_r = eR / norm, bias_t = eT / norm;
        const double cos_r = ry / sqrt(rq * ysq), cos_t = ty / sqrt(tq * ysq);
        const double ratio = (fabs(bias_r) > 0.0) ? (fabs(bias_t) / fabs(bias_r)) : 0.0;
        CHECK(ratio >= 8.0, "T4 round-to-nearest cuts DC bias >= 8x vs naive truncation");
        CHECK(fabs(bias_r) < 0.0005, "T4 round-to-nearest |DC bias| < 5e-4");
        CHECK(bias_t > 0.001, "T4 naive truncation DC bias > 1e-3 (systematic)");
        CHECK(cos_r > 0.9999, "T4 cosine vs FP64 EMA > 0.9999");
        CHECK(cos_r > cos_t, "T4 round-to-nearest cosine > naive truncation cosine");
        printf("V142_BIAS_STEPS=%d\nV142_BIAS_D=%d\nV142_BIAS_RNE=%.9f\nV142_BIAS_TRUNC=%.9f\n"
               "V142_BIAS_RATIO=%.4f\nV142_COS_RNE=%.9f\nV142_COS_TRUNC=%.9f\n",
               T, D, bias_r, bias_t, ratio, cos_r, cos_t);
        double gd[5];
        for (int g = 0; g < 5; g++) gd[g] = (double)tail * (double)cntg[g];
        printf("V142_BIAS_RNE_SHIFT2_6=%.6f,%.6f,%.6f,%.6f,%.6f\n",
               egR[0] / gd[0], egR[1] / gd[1], egR[2] / gd[2], egR[3] / gd[3], egR[4] / gd[4]);
        printf("V142_BIAS_TRUNC_SHIFT2_6=%.6f,%.6f,%.6f,%.6f,%.6f\n",
               egT[0] / gd[0], egT[1] / gd[1], egT[2] / gd[2], egT[3] / gd[3], egT[4] / gd[4]);
        free(sR); free(sT); free(y); free(fac); free(x);
    }

    /* ---------------- T5: D=4096 state size 16 KiB + buffer canaries ------- */
    {
        const int D = 4096;
        const size_t bytes = kerna_btc_state_bytes(D);
        CHECK(bytes == 16384, "T5 state bytes D=4096 == 16,384 (16 KiB)");
        CHECK(bytes == (size_t)D * 4, "T5 state bytes == D * sizeof(int32)");
        CHECK(sizeof(kerna_btc_ssm) <= 32, "T5 struct holds only pointer/ints (no hidden state)");
        /* canary words around a caller buffer: no out-of-bounds access */
        const int pad = 16;
        int32_t *raw = (int32_t *)malloc(sizeof(int32_t) * (size_t)(D + 2 * pad));
        for (int i = 0; i < D + 2 * pad; i++) raw[i] = (int32_t)0x5A5A0000 + i;
        const int32_t pre = raw[pad - 1], post = raw[pad + D];
        int32_t *buf = raw + pad;
        kerna_btc_ssm st;
        CHECK(kerna_btc_ssm_init_buf(&st, buf, D) == 0, "T5 init_buf D=4096");
        int8_t *x = (int8_t *)malloc((size_t)D);
        for (int i = 0; i < D; i++) x[i] = (i % 3 == 0) ? (int8_t)-1 : (int8_t)1;
        for (int t = 0; t < 64; t++) kerna_btc_ssm_step(&st, x);
        CHECK(raw[pad - 1] == pre && raw[pad + D] == post,
              "T5 canary words before/after caller buffer untouched");
        CHECK(st.s == buf && st.D == D && st.owns == 0, "T5 borrowed-buffer fields intact");
        printf("V142_STATE_BYTES_D4096=%zu\nV142_STATE_STRUCT_BYTES=%zu\nV142_CANARY_OK=%d\n",
               bytes, sizeof(kerna_btc_ssm),
               (raw[pad - 1] == pre && raw[pad + D] == post) ? 1 : 0);
        kerna_btc_ssm_free(&st);
        free(x); free(raw);
    }

    /* ---------------- T6: throughput benchmark (D=4096) -------------------- */
    {
        const int D = 4096;
        kerna_btc_ssm st;
        CHECK(kerna_btc_ssm_init(&st, D) == 0, "T6 init D=4096");
        int8_t *x = (int8_t *)malloc((size_t)D);
        for (int i = 0; i < D; i++) x[i] = (i & 1) ? (int8_t)1 : (int8_t)-1;
        for (int t = 0; t < 2048; t++) kerna_btc_ssm_step(&st, x); /* warmup */
        const int trials = 3, steps = 20000;
        double us[3];
        for (int k = 0; k < trials; k++) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            for (int t = 0; t < steps; t++) {
                /* alternate the polarity vector so nothing is loop-invariant */
                kerna_btc_ssm_step(&st, x);
                x[(t + k) & 4095] = (int8_t)-x[(t + k) & 4095];
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            us[k] = ((double)(t1.tv_sec - t0.tv_sec) * 1e6 +
                     (double)(t1.tv_nsec - t0.tv_nsec) / 1e3) / (double)steps;
        }
        if (us[0] > us[1]) { const double t = us[0]; us[0] = us[1]; us[1] = t; }
        if (us[1] > us[2]) { const double t = us[1]; us[1] = us[2]; us[2] = t; }
        if (us[0] > us[1]) { const double t = us[0]; us[0] = us[1]; us[1] = t; }
        printf("V142_BENCH_D=%d\nV142_BENCH_STEPS=%d\nV142_BENCH_US_PER_STEP=%.4f\n"
               "V142_BENCH_PATH=%d\nV142_BENCH_COMPILER=\"%s\"\n",
               D, steps, us[1], kerna_btc_simd_path(),
#if defined(__clang__)
               "clang/zig cc"
#elif defined(__GNUC__)
               "gcc"
#else
               "cc"
#endif
        );
        CHECK(us[1] > 0.0 && us[1] < 100.0, "T6 throughput in a sane range");
        free(x);
        kerna_btc_ssm_free(&st);
    }

    /* ---------------- T7: 4T pool == 1T bit-identical ---------------------- */
    {
        const int D = 4096, T = 64;
        kerna_btc_ssm s1, s4;
        CHECK(kerna_btc_ssm_init(&s1, D) == 0, "T7 init 1T state");
        CHECK(kerna_btc_ssm_init(&s4, D) == 0, "T7 init 4T state");
        setenv("KERNA_THREADS", "4", 1);
        setenv("KERNA_PAR_MIN_WORK", "1000", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        CHECK(have4, "T7 4-thread pool available (KERNA_THREADS=4)");
        int8_t *x = (int8_t *)malloc((size_t)D);
        rs = 0x1420F00Du;
        int diff = 0;
        for (int t = 0; t < T; t++) {
            for (int d = 0; d < D; d++) x[d] = (ur() & 1u) ? (int8_t)1 : (int8_t)-1;
            kerna_btc_ssm_step(&s1, x);                          /* 1T */
            CHECK(kerna_btc_ssm_step_pool(&c4, &s4, x) == 0, "T7 step_pool=0");
            for (int d = 0; d < D; d++) if (s1.s[d] != s4.s[d]) diff++;
        }
        CHECK(diff == 0, "T7 4T pool == 1T bit-identical (0 differing elements)");
        printf("V142_POOL_THREADS=%d\nV142_POOL_DIFF=%d\nV142_POOL_STEPS=%d\nV142_POOL_ELEMS=%d\n",
               have4 ? c4.threads : 0, diff, T, D);
        setenv("KERNA_THREADS", "1", 1);
        unsetenv("KERNA_PAR_MIN_WORK");
        kerna_ctx_free(&c4);
        kerna_btc_ssm_free(&s1);
        kerna_btc_ssm_free(&s4);
        free(x);
    }

    /* ---------------- T8: arena delta 0 ------------------------------------ */
    {
        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        kerna_pool_destroy(c1.pool);
        c1.pool = NULL;
        c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        const int D = 512;
        kerna_btc_ssm st;
        CHECK(kerna_btc_ssm_init(&st, D) == 0, "T8 init");
        int8_t x[512];
        for (int i = 0; i < D; i++) x[i] = (i & 1) ? (int8_t)1 : (int8_t)-1;
        for (int t = 0; t < 8; t++) kerna_btc_ssm_step_pool(&c1, &st, x);
        CHECK(kerna_btc_ssm_step_shift(&st, x, 4) == 0, "T8 step_shift=0");
        uint8_t bits[64];
        memset(bits, 0xA5, sizeof(bits));
        CHECK(kerna_btc_ssm_step_bits(&st, bits) == 0, "T8 step_bits=0");
        CHECK(kerna_btc_ssm_reset(&st) == 0, "T8 reset=0");
        kerna_btc_ssm_free(&st);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        CHECK(off1 == off0 && peak1 == peak0,
              "T8 arena off/peak delta 0 across init/step/step_shift/bits/reset/free");
        printf("V142_ARENA_DELTA=%ld\n", (long)(peak1 - peak0));
        kerna_ctx_free(&c1);
    }

    /* ---------------- T9: constant-LUT hygiene ----------------------------- */
    {
        static int16_t rd[5][128], ru[3][32], rw[2][32], riu[4][32], riw[4][32];
        static uint32_t ri2[256];
        ref_build_lut_tables(rd, ru, rw, riu, riw, ri2);
        const int d_digits = memcmp(rd, g_digits, sizeof(rd));
        const int d_u = memcmp(ru, g_u32, sizeof(ru));
        const int d_w = memcmp(rw, g_w32, sizeof(rw));
        const int d_iu = memcmp(riu, g_idxu, sizeof(riu));
        const int d_iw = memcmp(riw, g_idxw, sizeof(riw));
        const int d_i2 = memcmp(ri2, g_i2_lut, sizeof(ri2));
        CHECK(d_digits == 0 && d_u == 0 && d_w == 0 && d_iu == 0 && d_iw == 0 && d_i2 == 0,
              "T9 const LUT tables == old runtime builder bit-for-bit");
        /* lut_mm_init() is a no-op: tables unchanged after calling it */
        int16_t before[5][128];
        memcpy(before, g_digits, sizeof(before));
        lut_mm_init();
        lut_mm_init();
        CHECK(memcmp(before, g_digits, sizeof(before)) == 0, "T9 lut_mm_init() no-op");
        /* functional check: LUT scalar matmul == int64 oracle; i2 decode == ref */
        const int M = 8, K = 10;
        int8_t trits[8 * 10];
        rs = 0x1420CEDEu;
        for (int i = 0; i < M * K; i++) trits[i] = (int8_t)((int)(ur() % 3u) - 1);
        lut_mat_t L;
        CHECK(lut_mat_build(&L, trits, M, K) == 0, "T9 lut_mat_build=0");
        int8_t xin[10];
        for (int k = 0; k < K; k++) xin[k] = (int8_t)((int)(ur() % 11u) - 5);
        int32_t yref[8], ylut[8];
        lut_mm_ref(&L, xin, yref);
        lut_mm_lut_scalar(&L, xin, ylut);
        const int lut_d = memcmp(yref, ylut, sizeof(yref));
        CHECK(lut_d == 0, "T9 LUT scalar matmul == int64 oracle (0 diffs)");
        lut_mat_free(&L);

        i2_mat_t I2;
        CHECK(i2_mat_build(&I2, trits, M, K) == 0, "T9 i2_mat_build=0");
        dense_mat_t Dm;
        CHECK(dense_mat_build(&Dm, trits, M, K) == 0, "T9 dense_mat_build=0");
        dense_mat_t D2;
        CHECK(dense_mat_build(&D2, trits, M, K) == 0, "T9 dense_mat_build2=0");
        i2_decode_to_dense(&I2, &D2);
        const int i2_d = memcmp(Dm.w, D2.w, (size_t)M * (size_t)Dm.Kpad);
        CHECK(i2_d == 0, "T9 i2 decode == dense reference (g_i2_lut functional)");
        i2_mat_free(&I2);
        dense_mat_free(&Dm);
        dense_mat_free(&D2);
        printf("V142_LUT_TABLE_DIFF=%d\nV142_LUT_INIT_NOOP=%d\nV142_LUT_MATMUL_DIFF=%d\n"
               "V142_I2_DECODE_DIFF=%d\n",
               (d_digits | d_u | d_w | d_iu | d_iw | d_i2), 1, lut_d, i2_d);
    }

    printf("V142_TESTS=%d\nV142_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V142_BTC_SSM_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
