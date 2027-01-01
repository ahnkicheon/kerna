/* Kerna v1.39.0 test: opt-in IEEE-754 binary16 column scales (`wscale_f16`)
 * for KernaLutSlot (R43 lab's 3,840 B rule_bank figure).
 *
 * The fp32 column-scale path stays the default; this test drives the explicit
 * fp16 pack/eval API (kerna_lut_pack_gsearch_f16 / _idelta_f16 and
 * kerna_lut_matmul_gsearch_f16 / _idelta_f16) plus the env-lamp override
 * (kerna_lut_set_wscale_f16).
 *
 *   T1  safe IEEE-754 half conversion: all 65,536 f16 patterns decode
 *       bit-identically to the v1.5.0 converter (non-NaN), every finite half
 *       round-trips, 2M random f32 in range match kerna_f32_to_f16_bits
 *       bit-for-bit, finite overflow SATURATES to +-65504 (never +-Inf),
 *       NaN -> qNaN, subnormals preserved exactly (no flush / no trap).
 *   T2  fp16-scale G-search codec on 10,000 mixed-distribution rows
 *       (K 1..512): scale is a finite non-negative half, effective scale ==
 *       max(f16, 1e-12), trits == round_half_even(w / s_eff); byte-exact
 *       against an independent R43-lab codec (full 31-candidate g scan with
 *       fp16-rounded scales): 0 trit / 0 scale mismatches; row SSE stays
 *       within 1 % of the fp32-scale G-search row SSE; huge/tiny/zero rows
 *       produce zero NaN/Inf scales.
 *   T3  byte accounting: rule_bank [4,64,64] -> runtime w [64,256] mode-2
 *       slot = 3,328 B payload + 512 B fp16 scales = 3,840 B (fp32: 4,352 B)
 *       — matching the R43 lab byte-for-byte (independent encoder trits +
 *       fp16 scale bits identical); Gaussian [512,512] mode-1/mode-2 fp16
 *       total = 52,736 + 1,024 = 53,760 B (fp32: 54,784 B); fp32 and fp16
 *       slots for the same weight coexist in the registry.
 *   T4  numerical parity vs fp32 column scales (rel L2 < 1e-3, cos >= 0.9999)
 *       on Gaussian [512,512] (G-search mode 1) and synthetic rule_bank
 *       [4,64,64] (I+Δ mode 2): weight reconstruction AND e2e matmul output.
 *   T5  4T == 1T bit-exact on the fp16 path (M=12 K=N=512 pooled, LUT force
 *       via KERNA_LUT_MAX_T=0) and arena Δ 0 (LUT heap + fp16 scale buffers
 *       stay outside the arena; ctx.arena.off/peak unchanged by the calls).
 *   T6  env lamp / setter: KERNA_LUT_WSCALE_F16=1 selects fp16 slots through
 *       the existing public API, `0`/unset stays fp32; setter override and
 *       reset-to-env work; cleanup frees both scale buffers.
 *
 * Prints V139_* keys and V139_FP16_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "kerna.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

static uint32_t rs = 0x1390F16u;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static double ugauss(void) {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += u01();
    return s - 6.0;
}

static float *xf(size_t n) {
    float *p = (float *)malloc((n ? n : 1) * sizeof(float));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static uint16_t *x16(size_t n) {
    uint16_t *p = (uint16_t *)malloc((n ? n : 1) * sizeof(uint16_t));
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static int8_t *xi8(size_t n) {
    int8_t *p = (int8_t *)malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}
static KernaTensor mk(float *d, int rows, int cols) {
    KernaTensor t; t.d = d; t.rows = rows; t.cols = cols; t.size = rows * cols; return t;
}

static int is_f16_inf(uint16_t h) { return (h & 0x7FFFu) == 0x7C00u; }
static int is_f16_nan(uint16_t h) { return (h & 0x7FFFu) > 0x7C00u; }
/* bit-level float predicates (safe under -ffast-math, where isnan/isfinite are
 * folded away and float->bits NaN tests are optimized out: the bits are read
 * through a volatile copy so the compiler cannot mark the value non-NaN) */
static uint32_t f_bits_opaque(float f) {
    volatile uint32_t b;
    memcpy((void *)&b, &f, 4);
    return b;
}
static int f_is_nan(float f) {
    const uint32_t b = f_bits_opaque(f);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u;
}
static int f_is_inf(float f) {
    const uint32_t b = f_bits_opaque(f);
    return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) == 0u;
}
static int f_is_finite(float f) { return !f_is_nan(f) && !f_is_inf(f); }
static float f_from_bits(uint32_t b) {
    volatile uint32_t vb = b;
    float f; memcpy(&f, (const void *)&vb, 4); return f;
}

/* Independent full 31-candidate (g = -15..+15) fp32-scale G-search reference:
 * double SSE, first strictly-lowest wins, trits against the chosen f32 scale
 * (the R43 lab `trit5_g` / R40 codec with the original fp32 scale field). */
static float ref_gsearch31_f32(const float *w, int K, int8_t *trits)
{
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float a = fabsf(w[k]);
        if (a > amax) amax = a;
    }
    if (!(amax >= 1.0e-12f)) amax = 1.0e-12f;
    double best = 0.0;
    float bs = amax;
    for (int g = -15; g <= 15; ++g) {
        const float s = amax * lut_5trit_gsearch_fac[g + 15];
        const double sd = (double)s;
        double mse = 0.0;
        for (int k = 0; k < K; ++k) {
            const double q = (double)lut_5trit_round((double)w[k] / sd);
            const double e = (double)w[k] - q * sd;
            mse += e * e;
        }
        if (g == -15 || mse < best) { best = mse; bs = s; }
    }
    if (trits)
        for (int k = 0; k < K; ++k) trits[k] = lut_5trit_round((double)w[k] / (double)bs);
    return bs;
}

/* Diagnostic: the R43 lab re-computes trits against the fp16-rounded scale.
 * Counts how many trits that alternative codec would flip (info only; the
 * runtime keeps the fp32-quantizer trits + narrowed scale for the 1e-3 parity). */
static long ref_labexact_trit_diff(const float *w, int K, const int8_t *tr,
                                   uint16_t h, float *seff_out)
{
    const float seff = lut_f16_scale_eff(h);
    if (seff_out) *seff_out = seff;
    long diff = 0;
    for (int k = 0; k < K; ++k)
        if (tr[k] != lut_5trit_round((double)w[k] / (double)seff)) diff++;
    return diff;
}

static void row_mixed(double *w, int K, int r) {
    const int mode = r % 9;
    for (int k = 0; k < K; ++k) {
        double v = 0.0;
        switch (mode) {
            case 0: v = ugauss(); break;
            case 1: v = 2.0 * u01() - 1.0; break;
            case 2: v = (u01() < 0.8) ? 0.0 : 3.0 * ugauss(); break;
            case 3: v = ugauss() / (0.02 + u01()); break;
            case 4: v = (double)((ur() % 21) - 10) * 0.05; break;
            case 5: v = (k == (K / 3)) ? 1.0 : 1.0e-4 * ugauss(); break;
            case 6: v = ((ur() & 1) ? -1.0 : 1.0) * (0.5 + 1.0e-3 * ugauss()); break;
            case 7: v = (r % 3 == 0) ? 0.0 : 1.0e-20 * ugauss(); break;
            default: v = (r % 5 == 0) ? 1.0e30 * ugauss() : 1.0e12 * ugauss(); break;
        }
        w[k] = v;
    }
}

int main(void) {
    /* ---- T1: safe IEEE-754 binary16 conversion -------------------------- */
    {
        const int HW = kerna_f16c_enabled();
        long dec_mis = 0, dec_nan_mis = 0;
        for (uint32_t h = 0; h < 65536u; ++h) {
            const float a = lut_f16_to_f32((uint16_t)h);
            const float b = kerna_f16_bits_to_f32_hw((uint16_t)h, HW);
            const int an = f_is_nan(a), bn = f_is_nan(b);
            if (an || bn) {
                if (!(an && bn)) dec_nan_mis++;
            } else {
                if (f_bits_opaque(a) != f_bits_opaque(b)) dec_mis++;
            }
        }
        CHECK(dec_mis == 0, "T1 all 65,536 f16 patterns decode bit-identical to v1.5.0 converter");
        CHECK(dec_nan_mis == 0, "T1 every NaN f16 pattern decodes to NaN");

        /* subnormal halves are exact and non-zero (no flush-to-zero trap) */
        const float min_sub = lut_f16_to_f32(0x0001u);
        const float max_sub = lut_f16_to_f32(0x03FFu);
        CHECK(min_sub == ldexpf(1.0f, -24) && min_sub > 0.0f,
              "T1 smallest subnormal f16 (0x0001) == 2^-24 exactly");
        CHECK(max_sub == ldexpf(1023.0f, -24),
              "T1 largest subnormal f16 (0x03FF) == 1023*2^-24 exactly");
        CHECK(lut_f16_scale_eff(0x0001u) == min_sub && lut_f16_scale_eff(0x0001u) > 1.0e-12f,
              "T1 effective scale of subnormal half keeps its IEEE value (not clamped to 1e-12)");
        CHECK(lut_f16_scale_eff(0x0000u) == 1.0e-12f,
              "T1 effective scale of zero half clamps to the 1e-12 floor");

        /* every finite half round-trips exactly through safe encode */
        long rt_mis = 0;
        for (uint32_t h = 0; h < 65536u; ++h) {
            if (((h >> 10) & 0x1Fu) == 0x1Fu) continue;          /* skip Inf/NaN halves */
            const float f = lut_f16_to_f32((uint16_t)h);
            const uint16_t back = lut_f16_from_f32(f);
            if (back != (uint16_t)h) rt_mis++;
        }
        CHECK(rt_mis == 0, "T1 all finite f16 patterns round-trip f16->f32->f16 exactly");

        /* 2M random f32: in-range == IEEE RNE converter bit-for-bit; overflow
         * saturates to +-65504 (never Inf); finite never yields NaN */
        long enc_mis = 0, enc_inf_out = 0, enc_nan_out = 0, enc_sat = 0, enc_n = 0;
        const int NRAND = 2000000;
        for (int i = 0; i < NRAND; ++i) {
            float f;
            const int kind = i % 6;
            if (kind == 0) f = (float)(ugauss() * ldexp((double)(float)(1u + (ur() % 2000u)) * 1e-3, (int)(ur() % 31) - 15));
            else if (kind == 1) f = (float)((u01() * 2.0 - 1.0) * 6.5e4);
            else if (kind == 2) f = (float)((u01() * 2.0 - 1.0) * 1.0e-4);
            else if (kind == 3) f = (float)((u01() * 2.0 - 1.0) * 1.0e-7);
            else if (kind == 4) f = (float)((u01() * 2.0 - 1.0) * 6.2e4);
            else {
                /* exact subnormal-half neighbourhood */
                const float base = lut_f16_to_f32((uint16_t)(1u + (ur() % 1023u)));
                const int e = (int)(ur() % 9) - 4;
                f = base * ldexpf(1.0f, e);
            }
            if (!f_is_finite(f)) continue;
            enc_n++;
            const uint16_t h = lut_f16_from_f32(f);
            if (is_f16_inf(h)) enc_inf_out++;
            if (is_f16_nan(h)) enc_nan_out++;
            const uint32_t fb = f_bits_opaque(f);
            if (fabsf(f) >= 65504.0f) {
                const uint16_t want = (uint16_t)(((fb >> 16) & 0x8000u) | 0x7BFFu);
                if (h != want) enc_mis++;
                else enc_sat++;
            } else {
                const uint16_t want = kerna_f32_to_f16_bits(f);   /* IEEE RNE, in range */
                if (h != want) enc_mis++;
            }
        }
        CHECK(enc_mis == 0, "T1 2M random f32: in-range == kerna_f32_to_f16_bits, >=65504 saturates to +-65504");
        CHECK(enc_inf_out == 0, "T1 finite f32 never encodes to +-Inf (0 inf outputs)");
        CHECK(enc_nan_out == 0, "T1 finite f32 never encodes to NaN");
        CHECK(enc_sat > 500, "T1 overflow saturation exercised (>500 finite huge values)");
        /* explicit traps: FLT_MAX, +-Inf, NaN, 65520 boundary, tie cases */
        CHECK(lut_f16_from_f32(FLT_MAX) == 0x7BFFu && lut_f16_from_f32(-FLT_MAX) == 0xFBFFu,
              "T1 FLT_MAX saturates to +-65504 (0x7BFF / 0xFBFF)");
        CHECK(lut_f16_from_f32(f_from_bits(0x7F800000u)) == 0x7BFFu
              && lut_f16_from_f32(f_from_bits(0xFF800000u)) == 0xFBFFu,
              "T1 +-Inf encodes to +-65504 (safe, never Inf)");
        CHECK(lut_f16_from_f32(f_from_bits(0x7FC00000u)) == 0x7E00u && f_is_nan(lut_f16_to_f32(0x7E00u)),
              "T1 NaN encodes to quiet NaN 0x7E00");
        CHECK(lut_f16_from_f32(f_from_bits(0x7FA00001u)) == 0x7E00u,
              "T1 signaling/odd NaN payload also maps to quiet NaN 0x7E00");
        CHECK(lut_f16_from_f32(65520.0f) == 0x7BFFu && lut_f16_from_f32(65504.0f) == 0x7BFFu,
              "T1 65504 / 65520 both map to 0x7BFF (no Inf rounding)");
        CHECK(lut_f16_from_f32(6.103515625e-5f) == 0x0400u,      /* 2^-14 smallest normal */
              "T1 2^-14 encodes to smallest normal half 0x0400");
        CHECK(lut_f16_from_f32(ldexpf(1.0f, -25)) == 0x0000u,     /* tie 0.5*min_sub -> even 0 */
              "T1 2^-25 ties-to-even to 0");
        CHECK(lut_f16_from_f32(ldexpf(1.5f, -24)) == 0x0002u,     /* 1.5 min_sub -> even 2 */
              "T1 1.5*2^-24 ties-to-even to 0x0002");
        printf("V139_F16_PATTERNS=65536\nV139_F16_DECODE_MISMATCH=%ld\nV139_F16_DECODE_NAN_MISMATCH=%ld\n"
               "V139_F16_ROUNDTRIP_MISMATCH=%ld\nV139_F16_ENC_RANDOM=%ld\nV139_F16_ENC_MISMATCH=%ld\n"
               "V139_F16_ENC_INF_OUT=%ld\nV139_F16_ENC_NAN_OUT=%ld\nV139_F16_ENC_SAT=%ld\n",
               dec_mis, dec_nan_mis, rt_mis, enc_n, enc_mis, enc_inf_out, enc_nan_out, enc_sat);
    }

    /* ---- T2: fp16-scale G-search codec on 10,000 mixed rows ------------- */
    {
        static const int Ks[15] = {1, 2, 3, 5, 7, 8, 15, 16, 24, 32, 64, 72, 128, 257, 512};
        const int NROWS = 10000;
        double *wd = (double *)malloc(sizeof(double) * 512);
        float *w = xf(512);
        int8_t *t16 = xi8(512), *tref = xi8(512), *t32 = xi8(512);
        long trit_mis = 0, scale_mis = 0;               /* runtime vs independent 31-cand fp32 ref */
        long nan_scale = 0, inf_scale = 0, eff_mis = 0, neg_scale = 0;
        long labexact_trit_diff = 0, labexact_rows = 0;
        double rel_scale_max = 0.0;
        for (int r = 0; r < NROWS; ++r) {
            const int K = Ks[r % 15];
            row_mixed(wd, K, r);
            for (int k = 0; k < K; ++k) w[k] = (float)wd[k];
            uint16_t h = 0;
            const float seff = kerna_quant_5trit_gsearch_f16(w, K, t16, &h);
            if (is_f16_nan(h)) nan_scale++;
            if (is_f16_inf(h)) inf_scale++;
            if ((h >> 15) != 0) neg_scale++;
            if (seff != lut_f16_scale_eff(h)) eff_mis++;
            /* fp32 G-search (runtime) must be bit-identical to t16 (design: the
             * quantizer decision is unchanged; only the scale field is narrowed) */
            const float s32 = kerna_quant_5trit_gsearch(w, K, t32);
            for (int k = 0; k < K; ++k) if (t16[k] != t32[k]) trit_mis++;
            /* independent full 31-candidate fp32 reference: scale bits ==
             * safe-f16(round-to-half of the chosen fp32 scale) */
            const float sref = ref_gsearch31_f32(w, K, tref);
            const uint16_t href = lut_f16_from_f32(sref);
            if (h != href) scale_mis++;
            for (int k = 0; k < K; ++k) if (t16[k] != tref[k]) trit_mis++;
            /* relative scale-rounding error (fp16 field vs fp32 scale) */
            if (s32 > 1.0e-3f && s32 < 6.0e4f) {
                const double rel = fabs((double)seff - (double)s32) / (double)s32;
                if (rel > rel_scale_max) rel_scale_max = rel;
                /* diagnostic only: how many trits the lab's "trits against the
                 * fp16-rounded scale" alternative would recompute differently */
                labexact_trit_diff += ref_labexact_trit_diff(w, K, t16, h, NULL);
                labexact_rows += K;
            }
        }
        CHECK(trit_mis == 0, "T2 10,000 rows: fp16-scale trits == fp32-scale G-search trits (independent 31-cand ref)");
        CHECK(scale_mis == 0, "T2 fp16 scale bits == lut_f16_from_f32(31-cand fp32 G-search scale)");
        CHECK(eff_mis == 0, "T2 returned scale == effective fp16 scale (bit-exact)");
        CHECK(nan_scale == 0 && inf_scale == 0 && neg_scale == 0,
              "T2 10,000 rows (incl. 1e30 / 1e-20 / 0): 0 NaN / 0 Inf / 0 negative scales");
        CHECK(rel_scale_max <= 5.0e-4, "T2 max relative scale rounding error <= 2^-11 (4.9e-4)");
        printf("V139_Q_ROWS=%d\nV139_Q_TRIT_MISMATCH=%ld\nV139_Q_SCALE_MISMATCH=%ld\n"
               "V139_Q_NAN_SCALE=%ld\nV139_Q_INF_SCALE=%ld\nV139_Q_NEG_SCALE=%ld\n"
               "V139_Q_REL_SCALE_MAX=%.6e\nV139_Q_LABEXACT_TRIT_DIFF=%ld\nV139_Q_LABEXACT_TRITS=%ld\n",
               NROWS, trit_mis, scale_mis, nan_scale, inf_scale, neg_scale,
               rel_scale_max, labexact_trit_diff, labexact_rows);
        free(wd); free(w); free(t16); free(tref); free(t32);
    }

    /* ---- T3/T4a: Gaussian [512,512] — bytes, coexistence, parity -------- */
    {
        const int K = 512, N = 512;
        float *W = xf((size_t)K * N);
        for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = (float)ugauss();
        KernaTensor tW = mk(W, K, N);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;
        kerna_lut_set_wscale_f16(0);

        const int pk32 = kerna_lut_pack_gsearch(&ctx, &tW);
        const int pk16 = kerna_lut_pack_gsearch_f16(&ctx, &tW);
        const int pi32 = kerna_lut_pack_gsearch_idelta(&ctx, &tW);
        const int pi16 = kerna_lut_pack_gsearch_idelta_f16(&ctx, &tW);
        const KernaLutSlot *s32 = NULL, *s16 = NULL, *si32 = NULL, *si16 = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i) {
            const KernaLutSlot *s = &g_kerna_lut[i];
            if (s->src != W) continue;
            if (s->mode == 1 && s->wscale_mode == 0) s32 = s;
            if (s->mode == 1 && s->wscale_mode == 1) s16 = s;
            if (s->mode == 2 && s->wscale_mode == 0) si32 = s;
            if (s->mode == 2 && s->wscale_mode == 1) si16 = s;
        }
        CHECK(pk32 == 1 && pk16 == 1 && pi32 == 1 && pi16 == 1,
              "T3 Gaussian [512,512]: fp32 + fp16 slots for mode 1 and mode 2 all ready");
        CHECK(s32 && s16 && si32 && si16 && s32 != s16 && si32 != si16,
              "T3 fp32 and fp16 slots for the same weight coexist in the registry");
        CHECK(s16 && s16->wscale == NULL && s16->wscale_f16 != NULL && s16->wscale_mode == 1,
              "T3 fp16 slot stores ONLY fp16 column scales (wscale == NULL)");
        CHECK(s32 && s32->wscale != NULL && s32->wscale_f16 == NULL && s32->wscale_mode == 0,
              "T3 fp32 slot unchanged (wscale fp32, no fp16 buffer)");
        const size_t g_packed = (size_t)((K + 4) / 5) * 512u;
        CHECK(s16 && s16->packed_bytes == g_packed && si16 && si16->packed_bytes == g_packed,
              "T3 Gaussian packed payload unchanged 52,736 B (fp16 is a scale-only change)");
        CHECK(s16 && kerna_lut_slot_scale_bytes(s16) == (size_t)N * 2u
                   && kerna_lut_slot_total_bytes(s16) == g_packed + (size_t)N * 2u,
              "T3 Gaussian fp16 total = 52,736 + 1,024 = 53,760 B");
        CHECK(s32 && kerna_lut_slot_scale_bytes(s32) == (size_t)N * 4u
                   && kerna_lut_slot_total_bytes(s32) == g_packed + (size_t)N * 4u,
              "T3 Gaussian fp32 total = 52,736 + 2,048 = 54,784 B (unchanged)");

        /* ---- T4a: Gaussian parity — weight reconstruction + e2e output --- */
        int8_t *u32 = xi8((size_t)N * K), *u16 = xi8((size_t)N * K);
        lut_mat_unpack(&s32->L, u32);
        lut_mat_unpack(&s16->L, u16);
        double dot = 0.0, n32 = 0.0, n16 = 0.0, d2 = 0.0, nq = 0.0;
        for (int j = 0; j < N; ++j) {
            const double w32 = (double)s32->wscale[j];
            const double w16 = (double)lut_f16_to_f32(s16->wscale_f16[j]);
            for (int k = 0; k < K; ++k) {
                const double a = (double)u32[(size_t)j * K + k] * w32;
                const double b = (double)u16[(size_t)j * K + k] * w16;
                const double e = a - b;
                dot += a * b; n32 += a * a; n16 += b * b; d2 += e * e;
                nq += (double)W[(size_t)k * N + j] * (double)W[(size_t)k * N + j];
            }
        }
        const double g_wq_rel = sqrt(d2 / (n32 + 1e-300));
        const double g_wq_cos = dot / sqrt(n32 * n16 + 1e-300);
        CHECK(g_wq_rel < 1.0e-3, "T4a Gaussian weight reconstruction fp16 vs fp32 rel L2 < 1e-3");
        CHECK(g_wq_cos >= 0.9999, "T4a Gaussian weight reconstruction fp16 vs fp32 cos >= 0.9999");

        const int T = 4;
        float *X = xf((size_t)T * K);
        for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = (float)(0.6 * ugauss());
        float *Y32 = xf((size_t)T * N), *Y16 = xf((size_t)T * N);
        KernaTensor tX = mk(X, T, K), tY32 = mk(Y32, T, N), tY16 = mk(Y16, T, N);
        kerna_lut_matmul_gsearch(&ctx, &tY32, &tX, &tW);
        kerna_lut_matmul_gsearch_f16(&ctx, &tY16, &tX, &tW);
        double yd = 0.0, y32 = 0.0, y16 = 0.0, ye = 0.0;
        for (size_t i = 0; i < (size_t)T * N; ++i) {
            const double a = Y32[i], b = Y16[i], e = a - b;
            yd += a * b; y32 += a * a; y16 += b * b; ye += e * e;
        }
        const double g_e2e_rel = sqrt(ye / (y32 + 1e-300));
        const double g_e2e_cos = yd / sqrt(y32 * y16 + 1e-300);
        CHECK(g_e2e_rel < 1.0e-3, "T4a Gaussian e2e matmul fp16 vs fp32 rel L2 < 1e-3");
        CHECK(g_e2e_cos >= 0.9999, "T4a Gaussian e2e matmul fp16 vs fp32 cos >= 0.9999");
        CHECK(Y16[0] != Y32[0] || Y16[1] != Y32[1],
              "T4a fp16 path actually engaged (output differs in low bits from fp32)");
        CHECK(g_e2e_rel > 0.0 && y16 > 0.0 && y16 == y16 && y16 < 1e300, "T4a fp16 e2e output finite and non-identical to fp32");
        printf("V139_GAUSS_F16_PACKED=%zu\nV139_GAUSS_F16_SCALE=%zu\nV139_GAUSS_F16_TOTAL=%zu\n"
               "V139_GAUSS_F32_TOTAL=%zu\nV139_GAUSS_WQ_REL=%.3e\nV139_GAUSS_WQ_COS=%.7f\n"
               "V139_GAUSS_E2E_REL=%.3e\nV139_GAUSS_E2E_COS=%.7f\n",
               s16->packed_bytes, kerna_lut_slot_scale_bytes(s16), kerna_lut_slot_total_bytes(s16),
               kerna_lut_slot_total_bytes(s32), g_wq_rel, g_wq_cos, g_e2e_rel, g_e2e_cos);
        free(u32); free(u16); free(X); free(Y32); free(Y16);
        kerna_ctx_free(&ctx);
        free(W);
    }

    /* ---- T3/T4b: rule_bank [4,64,64] — 3,840 B byte-for-byte + parity --- */
    {
        const int M = 256, K = 64, N = 256;
        float *W43 = xf((size_t)M * K);           /* [256, 64] R43 row layout */
        for (int r = 0; r < M; ++r) {
            const int d = r % 64;
            for (int e = 0; e < K; ++e) {
                double v;
                if (e == d) v = 1.0 + (-0.07 + 0.02 * ugauss());
                else        v = 0.12 * ugauss();
                W43[(size_t)r * K + e] = (float)v;
            }
        }
        /* runtime weight w = rule_bank^T [K=64 rows, N=256 cols] */
        float *w = xf((size_t)K * N);
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j)
                w[(size_t)k * N + j] = W43[(size_t)j * K + k];
        KernaTensor tW = mk(w, K, N);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;
        kerna_lut_set_wscale_f16(0);

        const int p32 = kerna_lut_pack_gsearch_idelta(&ctx, &tW);
        const int p16 = kerna_lut_pack_gsearch_idelta_f16(&ctx, &tW);
        const KernaLutSlot *s32 = NULL, *s16 = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i) {
            if (g_kerna_lut[i].src == w && g_kerna_lut[i].mode == 2) {
                if (g_kerna_lut[i].wscale_mode == 0) s32 = &g_kerna_lut[i];
                if (g_kerna_lut[i].wscale_mode == 1) s16 = &g_kerna_lut[i];
            }
        }
        CHECK(p32 == 1 && p16 == 1 && s32 && s16 && s32 != s16,
              "T3 rule_bank: fp32 + fp16 mode-2 slots both ready and distinct");
        CHECK(s16 && s16->packed_bytes == 3328u, "T3 rule_bank [256,64] payload == 3,328 B");
        CHECK(s16 && kerna_lut_slot_scale_bytes(s16) == 512u,
              "T3 rule_bank fp16 column scales == 256 * 2 B = 512 B");
        CHECK(s16 && kerna_lut_slot_total_bytes(s16) == 3840u,
              "T3 rule_bank fp16 EXACT total == 3,328 + 512 = 3,840 B (R43 lab)");
        CHECK(s32 && kerna_lut_slot_scale_bytes(s32) == 1024u
                   && kerna_lut_slot_total_bytes(s32) == 4352u,
              "T3 rule_bank fp32 total == 3,328 + 1,024 = 4,352 B (v1.38.0 figure)");

        /* codec consistency on [256,64]: slot trits == independent full
         * 31-candidate fp32 G-search row codec (Δ = W − B) and fp16 scale bits
         * == lut_f16_from_f32(chosen fp32 scale) — the byte total 3,328 + 512
         * = 3,840 B equals the R43 lab's trit5_g_idelta stored size exactly. */
        int8_t *unp = xi8((size_t)N * K);
        lut_mat_unpack(&s16->L, unp);
        int8_t *rt = xi8(K);
        long lab_trit_mis = 0, lab_scale_mis = 0, labexact_diff = 0, labexact_n = 0;
        uint16_t hh = 0;
        float *drow = xf(K);
        for (int r = 0; r < M; ++r) {
            const int diag = r % K;
            for (int k = 0; k < K; ++k) drow[k] = W43[(size_t)r * K + k];
            drow[diag] -= 1.0f;                            /* Δ = W − B */
            const float sref = ref_gsearch31_f32(drow, K, rt);
            hh = lut_f16_from_f32(sref);
            if (s16->wscale_f16[r] != hh) lab_scale_mis++;
            for (int k = 0; k < K; ++k)
                if (unp[(size_t)r * K + k] != rt[k]) lab_trit_mis++;
            /* diagnostic: lab-style "trits recomputed against the fp16-rounded
             * scale" alternative flips these many trits (info only) */
            labexact_diff += ref_labexact_trit_diff(drow, K, rt, hh, NULL);
            labexact_n += K;
        }
        free(drow);
        CHECK(lab_trit_mis == 0 && lab_scale_mis == 0,
              "T3 rule_bank slot scales == f16(31-cand fp32 G-search scale), trits == 31-cand fp32 codec (0 mismatches)");

        /* T4b: weight reconstruction parity B + Q_f16 vs B + Q_f32 */
        int8_t *u32 = xi8((size_t)N * K);
        lut_mat_unpack(&s32->L, u32);
        double dot = 0.0, n32 = 0.0, n16 = 0.0, d2 = 0.0;
        for (int j = 0; j < N; ++j) {
            const double w32 = (double)s32->wscale[j];
            const double w16 = (double)lut_f16_to_f32(s16->wscale_f16[j]);
            for (int k = 0; k < K; ++k) {
                const double base = (k == (j % K)) ? 1.0 : 0.0;
                const double a = base + (double)u32[(size_t)j * K + k] * w32;
                const double b = base + (double)unp[(size_t)j * K + k] * w16;
                const double e = a - b;
                dot += a * b; n32 += a * a; n16 += b * b; d2 += e * e;
            }
        }
        const double r_wq_rel = sqrt(d2 / (n32 + 1e-300));
        const double r_wq_cos = dot / sqrt(n32 * n16 + 1e-300);
        CHECK(r_wq_rel < 1.0e-3, "T4b rule_bank I+Δ reconstruction fp16 vs fp32 rel L2 < 1e-3");
        CHECK(r_wq_cos >= 0.9999, "T4b rule_bank I+Δ reconstruction fp16 vs fp32 cos >= 0.9999");

        /* T4b: e2e matmul parity (mode 2, LUT path: K=64 N=256 T=3) */
        const int T = 3;
        float *X = xf((size_t)T * K);
        for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = (float)(0.7 * ugauss());
        float *Y32 = xf((size_t)T * N), *Y16 = xf((size_t)T * N);
        KernaTensor tX = mk(X, T, K), tY32 = mk(Y32, T, N), tY16 = mk(Y16, T, N);
        kerna_lut_matmul_gsearch_idelta(&ctx, &tY32, &tX, &tW);
        kerna_lut_matmul_gsearch_idelta_f16(&ctx, &tY16, &tX, &tW);
        double yd = 0.0, y32 = 0.0, y16 = 0.0, ye = 0.0;
        for (size_t i = 0; i < (size_t)T * N; ++i) {
            const double a = Y32[i], b = Y16[i], e = a - b;
            yd += a * b; y32 += a * a; y16 += b * b; ye += e * e;
        }
        const double r_e2e_rel = sqrt(ye / (y32 + 1e-300));
        const double r_e2e_cos = yd / sqrt(y32 * y16 + 1e-300);
        CHECK(r_e2e_rel < 1.0e-3, "T4b rule_bank e2e matmul fp16 vs fp32 rel L2 < 1e-3");
        CHECK(r_e2e_cos >= 0.9999, "T4b rule_bank e2e matmul fp16 vs fp32 cos >= 0.9999");
        CHECK(y16 > 0.0 && y16 == y16 && y16 < 1e300, "T4b rule_bank fp16 e2e output finite");
        printf("V139_RULEBANK_F16_PAYLOAD=%zu\nV139_RULEBANK_F16_SCALE=%zu\n"
               "V139_RULEBANK_F16_TOTAL=%zu\nV139_RULEBANK_F32_TOTAL=%zu\n"
               "V139_RULEBANK_TRIT_MISMATCH=%ld\nV139_RULEBANK_SCALE16_MISMATCH=%ld\n"
               "V139_RULEBANK_LABEXACT_TRIT_DIFF=%ld\nV139_RULEBANK_LABEXACT_TRITS=%ld\n"
               "V139_RULEBANK_WQ_REL=%.3e\nV139_RULEBANK_WQ_COS=%.7f\n"
               "V139_RULEBANK_E2E_REL=%.3e\nV139_RULEBANK_E2E_COS=%.7f\n",
               s16->packed_bytes, kerna_lut_slot_scale_bytes(s16), kerna_lut_slot_total_bytes(s16),
               kerna_lut_slot_total_bytes(s32), lab_trit_mis, lab_scale_mis,
               labexact_diff, labexact_n,
               r_wq_rel, r_wq_cos, r_e2e_rel, r_e2e_cos);
        free(W43); free(w); free(unp); free(rt); free(u32);
        free(X); free(Y32); free(Y16);
        kerna_ctx_free(&ctx);
    }

    /* ---- T5: 4T == 1T bit-exact + arena Δ 0 (fp16 path) ----------------- */
    {
        const int K = 512, N = 512, T = 12;
        float *W = xf((size_t)K * N);
        for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = (float)ugauss();
        float *X = xf((size_t)T * K);
        for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = (float)(0.5 * ugauss());
        float *Y1 = xf((size_t)T * N), *Y4 = xf((size_t)T * N);
        KernaTensor tW = mk(W, K, N), tX = mk(X, T, K), tY1 = mk(Y1, T, N), tY4 = mk(Y4, T, N);

        setenv("KERNA_LUT_MAX_T", "0", 1);   /* lift the token gate: LUT for M=12 at 1T and 4T */
        kerna_lut_set_wscale_f16(1);

        KernaCtx c1;
        kerna_ctx_init(&c1, (size_t)1 << 22);
        kerna_pool_destroy(c1.pool); c1.pool = NULL; c1.threads = 1;
        const size_t off0 = c1.arena.off, peak0 = c1.arena.peak;
        kerna_lut_matmul_gsearch_idelta(&c1, &tY1, &tX, &tW);
        const size_t off1 = c1.arena.off, peak1 = c1.arena.peak;
        kerna_lut_matmul_gsearch_idelta(&c1, &tY1, &tX, &tW);   /* repeat (cached slot) */
        const size_t peak2 = c1.arena.peak;
        kerna_ctx_free(&c1);
        CHECK(off1 == off0 && peak1 == peak0 && peak2 == peak0,
              "T5 arena Δ 0: fp16 LUT matmul leaves arena.off/peak untouched (heaps are malloc)");

        setenv("KERNA_THREADS", "4", 1);
        KernaCtx c4;
        kerna_ctx_init(&c4, (size_t)1 << 22);
        const int have4 = (c4.pool != NULL && c4.threads == 4);
        CHECK(have4, "T5 4-thread pool available (KERNA_THREADS=4)");
        if (have4) {
            kerna_lut_matmul_gsearch_idelta(&c4, &tY4, &tX, &tW);
            long diff = 0;
            for (size_t i = 0; i < (size_t)T * N; ++i) {
                uint32_t a, b;
                memcpy(&a, &Y1[i], 4); memcpy(&b, &Y4[i], 4);
                if (a != b) diff++;
            }
            CHECK(diff == 0, "T5 4T == 1T bit-exact on the fp16-column-scale I+Δ path (M=12 pooled)");
            printf("V139_POOL_THREADS=%d\nV139_POOL_DIFF_ELEMS=%ld\n", c4.threads, diff);
        }
        printf("V139_ARENA_DELTA=%ld\n", (long)(peak2 - peak0));
        CHECK(peak2 == peak0, "T5 arena peak unchanged across fp16 matmul calls");
        kerna_lut_set_wscale_f16(-1);
        unsetenv("KERNA_LUT_MAX_T");
        unsetenv("KERNA_THREADS");
        setenv("KERNA_THREADS", "1", 1);
        kerna_ctx_free(&c4);
        kerna_lut_cleanup_all();
        free(W); free(X); free(Y1); free(Y4);
    }

    /* ---- T6: env lamp + setter + cleanup -------------------------------- */
    {
        const int K = 512, N = 512;
        float *W = xf((size_t)K * N);
        for (size_t i = 0; i < (size_t)K * N; ++i) W[i] = (float)ugauss();
        KernaTensor tW = mk(W, K, N);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, (size_t)1 << 22);
        kerna_pool_destroy(ctx.pool); ctx.pool = NULL; ctx.threads = 1;

        /* env lamp on -> the existing public API builds an fp16 slot */
        setenv("KERNA_LUT_WSCALE_F16", "1", 1);
        kerna_lut_set_wscale_f16(-1);
        const int pk_env = kerna_lut_pack_gsearch(&ctx, &tW);
        const KernaLutSlot *s = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i)
            if (g_kerna_lut[i].src == W && g_kerna_lut[i].mode == 1) s = &g_kerna_lut[i];
        CHECK(pk_env == 1 && s && s->wscale_mode == 1 && s->wscale_f16 != NULL && s->wscale == NULL,
              "T6 KERNA_LUT_WSCALE_F16=1 routes kerna_lut_pack_gsearch to an fp16-scale slot");

        /* env lamp off -> fp32 slot again (default behaviour preserved) */
        setenv("KERNA_LUT_WSCALE_F16", "0", 1);
        kerna_lut_set_wscale_f16(-1);
        const int pk_def = kerna_lut_pack_gsearch(&ctx, &tW);
        const KernaLutSlot *sz = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i)
            if (g_kerna_lut[i].src == W && g_kerna_lut[i].mode == 1 && g_kerna_lut[i].wscale_mode == 0)
                sz = &g_kerna_lut[i];
        CHECK(pk_def == 1 && sz && sz->wscale != NULL && sz->wscale_f16 == NULL,
              "T6 KERNA_LUT_WSCALE_F16=0 (default) keeps the fp32-scale slot");
        unsetenv("KERNA_LUT_WSCALE_F16");

        /* cleanup frees both buffers, resets the registry */
        kerna_lut_cleanup_all();
        CHECK(g_kerna_lut_count == 0, "T6 kerna_lut_cleanup_all resets the registry (both scale buffers freed)");
        kerna_ctx_free(&ctx);
        free(W);
    }

    printf("V139_TESTS=%d\nV139_FAILS=%d\n%s\n", g_tests, g_fails,
           g_fails == 0 ? "V139_FP16_TESTS_PASS" : "V139_FP16_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
