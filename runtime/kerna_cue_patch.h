/* ------------------------------------------------------------------------- */
/* Kerna v1.49.0: runtime/kerna_cue_patch.h                                    */
/*                                                                            */
/* BLT Cue-Aware Byte Patcher helper — pure C11, static entry points only,    */
/* caller-provided scratch (zero heap, zero KernaCtx arena use -> arena      */
/* delta 0).  Encodes R66 Part 1b (ADOPT, 4/4 claims; clean-room C11 of the  */
/* BLT cue-table boundary detector — no external code copied).                */
/*                                                                            */
/* R66 Part 1b measured (arXiv:2610.22100v2 cue table vs entropy patching on  */
/* a 17-symbol arithmetic/symbol byte stream, patch budget 10 % = 3 starts    */
/* per 32-byte line incl. position 0, deterministic on the 400-line eval      */
/* corpus):                                                                   */
/*   - entropy patcher (byte trigram next-byte entropy top-budget):           */
/*     computed-value start coverage 0.0 % overall (after '=' 0.0 %, after    */
/*     '$' 0.0 %), control after-space 18.2 % — the next byte after '=' or    */
/*     '$' is type-pinned to a digit, so its entropy is LOW.                  */
/*   - cue patcher (2-byte lookup table P(value start | 2-byte context)):     */
/*     coverage 62.8 % overall, after '=' 47.1 %, after '$' 93.8 %, control   */
/*     0.0 % — the '=$' context scores p = 0.9998.                            */
/*   - the hand rule (after '=' / '$' + digit) scores 66.7 % overall          */
/*     (diagnostic, not learned).                                             */
/*                                                                            */
/* This helper provides the deterministic fixed-budget detector:              */
/*   - static const .rodata tables fitted once on the R66 fitting corpus:     */
/*       kerna_cue_class[256]    byte -> 19 classes (0..16 = "0123456789+-=$:; ", */
/*                               17 = other, 18 = BOS sentinel)              */
/*       kerna_cue_table[19][19] 2-byte cue score (cue mode)                  */
/*       kerna_cue_entropy[19][19] next-byte trigram entropy (entropy mode,  */
/*                               -1 = unseen ctx -> default log2(17))         */
/*   - three scoring modes:                                                   */
/*       KERNA_CUE_MODE_CUE     score = cue_table[ctx] + 1e-6 * H(ctx)        */
/*                              (entropy only breaks cue-score ties, as R66)  */
/*       KERNA_CUE_MODE_ENTROPY score = H(ctx)  (entropy-threshold fallback)  */
/*       KERNA_CUE_MODE_MARKER  score = 1 right after '=' or '$' before a     */
/*                              digit (R66 diagnostic hand rule)              */
/*     context at byte t is (class(x[t-2]), class(x[t-1])) with BOS padding.  */
/*   - fixed-budget selection: position 0 is always a start; the remaining    */
/*     budget-1 starts are the highest-scoring positions 1..len-1 (ties by    */
/*     smaller position); returned offsets are sorted ascending.  Budget is   */
/*     clamped to [1, len] and NEVER exceeded (cap enforcement).              */
/*   - batch plan over fixed-stride lines (valid span = through the last ';' */
/*     else trailing NUL/space trimmed) returning global byte offsets         */
/*     line*line_len + t; a ctx->pool variant splits lines across workers —  */
/*     each line is computed by exactly one worker -> 4T == 1T BIT-EXACT.    */
/*                                                                            */
/* API (all static; 0+ count returned, negative on invalid input):            */
/*   kerna_cue_version() -> int (KERNA_CUE_VERSION = 14900)                   */
/*   kerna_cue_classify(byte) -> int class id 0..18                           */
/*   kerna_cue_budget(len, frac) -> int  (round half up, clamped [1, len])    */
/*   kerna_cue_entropy_default() -> float (log2(17))                          */
/*   kerna_cue_score_at(bytes, len, t, mode) -> float                        */
/*   kerna_cue_valid_len(line, line_len) -> int                              */
/*   kerna_cue_scratch_floats(line_len) -> size_t (line_len floats)           */
/*   kerna_cue_pool_scratch_floats(line_len, n_threads) -> size_t             */
/*   kerna_cue_line_starts(bytes, len, mode, budget, out, out_cap, scratch)   */
/*       -> int n_starts (>=1) or -1 invalid / -2 out_cap too small          */
/*   kerna_cue_plan_fixed(buf, n_lines, line_len, mode, budget,               */
/*                        out_offsets, out_cap, scratch, stats) -> int starts */
/*   kerna_cue_plan_fixed_pool(ctx, ...same...) -> int starts  4T == 1T exact */
/*                                                                            */
/* Static data: kerna_cue_class[256] (256 B), kerna_cue_table[19][19]         */
/* (1,444 B) and kerna_cue_entropy[19][19] (1,444 B), all static const ->    */
/* .rodata.  No .init_array, no constructor, no mutable globals, no heap.     */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_CUE_PATCH_H
#define KERNA_CUE_PATCH_H

#include <stdint.h>
#include <stddef.h>

#define KERNA_CUE_VERSION       14900
#define KERNA_CUE_N_SYMBOLS     17
#define KERNA_CUE_CLASS_OTHER   17
#define KERNA_CUE_CLASS_BOS     18
#define KERNA_CUE_N_CLASSES     19

#define KERNA_CUE_MODE_CUE      0
#define KERNA_CUE_MODE_ENTROPY  1
#define KERNA_CUE_MODE_MARKER   2

static const uint8_t kerna_cue_class[256] = {
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    16, 17, 17, 17, 13, 17, 17, 17, 17, 17, 17, 10, 17, 11, 17, 17,
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 14, 15, 17, 12, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
    17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
};

/* 2-byte cue table P(position starts a computed value | 2-byte context) from the R66 Part 1b fitting corpus (seed 51000, 3,000 lines, Laplace alpha=0.5). */
static const float kerna_cue_table[19][19] = {
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.000872600358f, 0.00165016507f, 0.741181672f, 0.0f, 0.0f, 0.0f, 0.000663129962f, 0.0f, 0.0f },
    { 0.000463821896f, 0.000586854469f, 0.000615763536f, 0.000690607761f, 0.000758725335f, 0.000768049154f, 0.000878734631f, 0.000833333354f, 0.000931098708f, 0.000941619568f, 0.000844594615f, 0.00169491523f, 0.690989256f, 0.0f, 0.0f, 0.0f, 0.0007153076f, 0.0f, 0.0f },
    { 0.000803858507f, 0.00082372321f, 0.00081037276f, 0.000833333354f, 0.000821018068f, 0.000967118016f, 0.000914076809f, 0.000950570335f, 0.000869565236f, 0.000900900923f, 0.000834724517f, 0.00157232699f, 0.714065731f, 0.0f, 0.0f, 0.0f, 0.000754147826f, 0.0f, 0.0f },
    { 0.000945179607f, 0.000992063549f, 0.000996015966f, 0.00094339624f, 0.00103519671f, 0.00100200402f, 0.000990099041f, 0.00100200402f, 0.0011547344f, 0.00103092787f, 0.000802568218f, 0.00158227852f, 0.686575055f, 0.0f, 0.0f, 0.0f, 0.000836120395f, 0.0f, 0.0f },
    { 0.00108695647f, 0.00104821799f, 0.00103734445f, 0.00101214577f, 0.000936329598f, 0.000957854383f, 0.000957854383f, 0.0010775862f, 0.00094339624f, 0.000992063549f, 0.000815660693f, 0.00163934426f, 0.636621296f, 0.0f, 0.0f, 0.0f, 0.000786163495f, 0.0f, 0.0f },
    { 0.00431034481f, 0.00409836043f, 0.00370370364f, 0.00420168089f, 0.00352112669f, 0.00337837846f, 0.00340136047f, 0.00390625f, 0.00342465751f, 0.00297619053f, 0.000814332219f, 0.00183150184f, 0.632097363f, 0.0f, 0.0f, 0.0f, 0.000874125864f, 0.0f, 0.0f },
    { 0.00328947371f, 0.00357142859f, 0.00357142859f, 0.00434782589f, 0.0040650405f, 0.00375939859f, 0.00352112669f, 0.00413223123f, 0.00423728814f, 0.00423728814f, 0.000850340119f, 0.00163398695f, 0.614982605f, 0.0f, 0.0f, 0.0f, 0.000915750919f, 0.0f, 0.0f },
    { 0.00490196096f, 0.00434782589f, 0.0045454544f, 0.00375939859f, 0.00609756075f, 0.00526315812f, 0.00609756075f, 0.00531914877f, 0.00724637695f, 0.00617283955f, 0.000843170332f, 0.00172413792f, 0.597944379f, 0.0f, 0.0f, 0.0f, 0.00102880655f, 0.0f, 0.0f },
    { 0.0094339624f, 0.00684931502f, 0.0073529412f, 0.00961538497f, 0.00847457629f, 0.00877192989f, 0.00999999978f, 0.0135135138f, 0.0121951215f, 0.0135135138f, 0.000857632956f, 0.00171232875f, 0.607006371f, 0.0f, 0.0f, 0.0f, 0.000945179607f, 0.0f, 0.0f },
    { 0.0142857144f, 0.0135135138f, 0.0192307699f, 0.0178571437f, 0.0294117648f, 0.027777778f, 0.055555556f, 0.0625f, 0.25f, 0.0f, 0.000782472605f, 0.00163934426f, 0.615760088f, 0.0f, 0.0f, 0.0f, 0.000948766596f, 0.0f, 0.0f },
    { 0.0f, 0.000339213031f, 0.000327654008f, 0.000335120654f, 0.000329163915f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.000246062991f, 0.000663129962f, 0.00238095247f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.000243072442f, 0.000595238118f, 0.00112612615f, 0.00109409192f, 0.000737463124f, 0.000772797503f, 0.00111111114f, 0.00181818183f, 0.00520833349f, 0.0f, 0.0f, 0.0f, 0.999836922f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.0f, 0.00510204071f, 0.00165016507f, 0.000972762646f, 0.000729926978f, 0.000772797503f, 0.000990099041f, 0.00204918021f, 0.00649350649f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.000525210111f, 0.000293772027f, 0.000297973776f, 0.000299043051f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
    { 0.0f, 0.00101419876f, 0.000587544055f, 0.000596658734f, 0.000608272501f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.000166611135f },
};

/* Next-byte trigram entropy H(ctx) from the R66 Part 1b fitting corpus (seed 51000, 3,000 lines); -1 = unseen context -> default log2(17). */
static const float kerna_cue_entropy[19][19] = {
    { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 2.0178895f, 0.937643588f, 2.59727049f, -1.0f, -1.0f, -1.0f, 1.98605871f, -1.0f, -1.0f },
    { 1.77638113f, 1.78163171f, 1.77700937f, 1.76641953f, 1.82094872f, 1.69745231f, 1.74866128f, 1.72083175f, 1.78660047f, 1.77832353f, 2.02413559f, 0.949870646f, 2.6825664f, -1.0f, -1.0f, -1.0f, 1.98075175f, -1.0f, -1.0f },
    { 2.06585145f, 2.03235292f, 2.06189013f, 2.07413054f, 2.08136678f, 2.10222912f, 2.01597857f, 2.12661695f, 2.07641506f, 2.07122445f, 2.02304244f, 1.05327713f, 2.79241419f, -1.0f, -1.0f, -1.0f, 1.98582375f, -1.0f, -1.0f },
    { 2.0917716f, 2.06019974f, 2.12504339f, 2.04085732f, 2.10852671f, 2.09961081f, 2.03975224f, 2.05938268f, 2.11753559f, 2.09025073f, 2.02363348f, 1.20401311f, 2.7652216f, -1.0f, -1.0f, -1.0f, 1.99395502f, -1.0f, -1.0f },
    { 2.14149833f, 2.0987854f, 2.17555809f, 2.181566f, 2.10412383f, 2.20002556f, 2.15459013f, 2.15999246f, 2.20071554f, 2.26478672f, 2.02426839f, 1.27637315f, 2.75378871f, -1.0f, -1.0f, -1.0f, 1.96980679f, -1.0f, -1.0f },
    { 1.03487599f, 0.900277078f, 1.03429317f, 0.990876973f, 1.08846188f, 1.06509185f, 0.995818913f, 1.04235435f, 1.04843867f, 1.05137706f, 2.02421308f, 1.23100328f, 2.75349545f, -1.0f, -1.0f, -1.0f, 2.00650382f, -1.0f, -1.0f },
    { 0.953777075f, 1.05935752f, 1.03315389f, 1.0186801f, 1.02632129f, 1.07917511f, 1.03410971f, 1.07388079f, 0.995057404f, 1.06232631f, 2.02259779f, 1.18750548f, 2.73421097f, -1.0f, -1.0f, -1.0f, 1.9855988f, -1.0f, -1.0f },
    { 1.05517435f, 1.07346952f, 1.06848562f, 1.04084551f, 0.974444807f, 1.07837951f, 1.13566339f, 1.15943015f, 1.13767815f, 1.13152707f, 2.02509451f, 1.31149495f, 2.75204563f, -1.0f, -1.0f, -1.0f, 2.00388193f, -1.0f, -1.0f },
    { 1.19816518f, 1.07679534f, 1.14501345f, 1.09490776f, 1.0462091f, 1.20540535f, 1.26409495f, 1.27940536f, 1.24193525f, 1.27940536f, 2.02263951f, 1.3066802f, 2.76045156f, -1.0f, -1.0f, -1.0f, 1.96990538f, -1.0f, -1.0f },
    { 1.33543754f, 1.25062871f, 1.38661122f, 1.22787941f, 1.62436068f, 1.61581743f, 2.03420377f, 2.15283179f, 3.3454895f, -1.0f, 2.02169275f, 1.40290666f, 2.77714491f, -1.0f, -1.0f, -1.0f, 2.00125217f, -1.0f, -1.0f },
    { -1.0f, 3.32295299f, 3.32491899f, 3.32370353f, 3.31991959f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, 3.2108798f, 3.27168083f, 3.09417772f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, 3.21741009f, 3.30883336f, 3.30068398f, 3.29121447f, 3.32030892f, 3.32729435f, 3.29995918f, 3.30616951f, 2.86697578f, -1.0f, -1.0f, -1.0f, 2.72964334f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, -1.0f, 3.04761744f, 3.32302737f, 3.31838346f, 3.32344317f, 3.31674266f, 3.30533934f, 3.30637574f, 2.98479128f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, 3.32271981f, 3.32119727f, 3.32398129f, 3.32375574f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f },
    { -1.0f, 3.32000589f, 3.32450652f, 3.32244086f, 3.32692671f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.97492313f },
};

typedef struct {
    int lines;         /* lines processed                                       */
    int starts;        /* total patch starts emitted                            */
    int budget;        /* effective per-line budget cap (clamp(budget,1,line))  */
    int capped;        /* lines whose valid length < effective budget            */
    int max_line_len;  /* stride used for global offsets                        */
} kerna_cue_stats_t;

static inline int kerna_cue_version(void) { return KERNA_CUE_VERSION; }

static inline int kerna_cue_classify(unsigned char b)
{
    return (int)kerna_cue_class[(int)b];
}

static inline float kerna_cue_entropy_default(void)
{
    return 4.087462841f;   /* log2(17) */
}

/* Patch-start budget for a line of `len` bytes at fraction `frac`:
 * round half up (R66 N_STARTS = round(0.10 * 32) = 3), clamped to [1, len]. */
static inline int kerna_cue_budget(int len, double frac)
{
    if (len <= 0) return 0;
    if (!(frac > 0.0)) return 1;
    const double x = frac * (double)len + 0.5;
    int b = (x >= (double)len) ? len : (int)x;
    if (b < 1) b = 1;
    if (b > len) b = len;
    return b;
}

/* Score of making byte position t a patch start (position 0 is always a start
 * and is never scored).  Context = (class(x[t-2]), class(x[t-1])), BOS padded. */
static inline float kerna_cue_score_at(const uint8_t *bytes, int len, int t, int mode)
{
    (void)len;
    if (mode == KERNA_CUE_MODE_MARKER) {
        if (t <= 0) return 0.0f;
        const unsigned char p = bytes[t - 1];
        if ((p == '=' || p == '$') && bytes[t] >= '0' && bytes[t] <= '9') return 1.0f;
        return 0.0f;
    }
    const int c0 = (t >= 2) ? (int)kerna_cue_class[bytes[t - 2]] : KERNA_CUE_CLASS_BOS;
    const int c1 = (t >= 1) ? (int)kerna_cue_class[bytes[t - 1]] : KERNA_CUE_CLASS_BOS;
    float h = kerna_cue_entropy[c0][c1];
    if (h < 0.0f) h = kerna_cue_entropy_default();
    if (mode == KERNA_CUE_MODE_ENTROPY) return h;
    return kerna_cue_table[c0][c1] + 1e-6f * h;
}

/* Valid span of a fixed-stride line: through the last ';' if present, else
 * trailing NUL/space trimmed; at least 1 byte for a non-empty line. */
static inline int kerna_cue_valid_len(const uint8_t *line, int line_len)
{
    if (!line || line_len <= 0) return 0;
    for (int i = line_len - 1; i >= 0; i--)
        if (line[i] == ';') return i + 1;
    int n = line_len;
    while (n > 0 && (line[n - 1] == 0 || line[n - 1] == ' ')) n--;
    return (n < 1) ? 1 : n;
}

/* Caller scratch floats for one line in kerna_cue_line_starts / plan_fixed. */
static inline size_t kerna_cue_scratch_floats(int line_len)
{
    return (line_len > 0) ? (size_t)line_len : 0;
}

/* Caller scratch floats for the pool variant: one line buffer per worker. */
static inline size_t kerna_cue_pool_scratch_floats(int line_len, int n_threads)
{
    if (line_len <= 0 || n_threads <= 0) return 0;
    return (size_t)line_len * (size_t)n_threads;
}

/* Deterministic fixed-budget selection for one line.
 *   - position 0 is always a start;
 *   - the remaining budget-1 starts are the highest scores among 1..len-1
 *     (strict > scan ascending -> ties keep the smaller position, as R66);
 *   - budget is clamped to [1, len]; returns that many offsets sorted ascending.
 * Returns n_starts (>= 1), -1 invalid input, -2 out_cap too small. */
static inline int kerna_cue_line_starts(const uint8_t *bytes, int len, int mode,
                                        int budget, int32_t *out_starts, int out_cap,
                                        float *scratch)
{
    if (!bytes || !out_starts || !scratch || len <= 0) return -1;
    if (mode != KERNA_CUE_MODE_CUE && mode != KERNA_CUE_MODE_ENTROPY &&
        mode != KERNA_CUE_MODE_MARKER) return -1;
    int b = budget;
    if (b < 1) b = 1;
    if (b > len) b = len;
    if (out_cap < b) return -2;
    out_starts[0] = 0;
    if (b == 1) return 1;
    for (int t = 1; t < len; t++) scratch[t] = kerna_cue_score_at(bytes, len, t, mode);
    int n = 1;
    for (int k = 1; k < b; k++) {
        int best = -1;
        float bs = 0.0f;
        for (int t = 1; t < len; t++) {
            const float s = scratch[t];
            if (s < 0.0f) continue;              /* already selected */
            if (best < 0 || s > bs) { best = t; bs = s; }
        }
        if (best < 0) break;
        scratch[best] = -1.0f;                   /* scores are >= 0 */
        out_starts[n++] = best;
    }
    for (int i = 1; i < n; i++) {                /* insertion sort ascending */
        const int32_t v = out_starts[i];
        int j = i - 1;
        while (j >= 0 && out_starts[j] > v) { out_starts[j + 1] = out_starts[j]; j--; }
        out_starts[j + 1] = v;
    }
    return n;
}

/* Batch plan over n_lines fixed-stride lines (stride line_len).  Writes global
 * byte offsets line*line_len + t, ordered by line then ascending t.
 * stats may be NULL.  Returns total starts (>= 0), -1 invalid, -2 out_cap too
 * small (nothing written).  Scratch: kerna_cue_scratch_floats(line_len). */
static inline int kerna_cue_plan_fixed(const uint8_t *buf, int n_lines, int line_len,
                                       int mode, int budget,
                                       int32_t *out_offsets, int out_cap,
                                       float *scratch, kerna_cue_stats_t *stats)
{
    if (!buf || !out_offsets || !scratch || n_lines <= 0 || line_len <= 0) return -1;
    if (mode != KERNA_CUE_MODE_CUE && mode != KERNA_CUE_MODE_ENTROPY &&
        mode != KERNA_CUE_MODE_MARKER) return -1;
    int beff = budget;
    if (beff < 1) beff = 1;
    if (beff > line_len) beff = line_len;
    /* Pass 1: count (also validates out_cap before any write). */
    long total = 0;
    int capped = 0;
    for (int l = 0; l < n_lines; l++) {
        const uint8_t *line = buf + (size_t)l * (size_t)line_len;
        const int vl = kerna_cue_valid_len(line, line_len);
        const int c = (vl < beff) ? vl : beff;
        if (c < beff) capped++;
        total += c;
    }
    if (total > (long)out_cap) {
        if (stats) {
            stats->lines = n_lines; stats->starts = (int)total; stats->budget = beff;
            stats->capped = capped; stats->max_line_len = line_len;
        }
        return -2;
    }
    /* Pass 2: deterministic per-line selection. */
    int pos = 0;
    for (int l = 0; l < n_lines; l++) {
        const uint8_t *line = buf + (size_t)l * (size_t)line_len;
        const int vl = kerna_cue_valid_len(line, line_len);
        const int c = kerna_cue_line_starts(line, vl, mode, beff, out_offsets + pos,
                                            (int)(total - pos), scratch);
        if (c < 0) return -1;
        const int32_t base = (int32_t)((long)l * (long)line_len);
        for (int i = 0; i < c; i++) out_offsets[pos + i] += base;
        pos += c;
    }
    if (stats) {
        stats->lines = n_lines; stats->starts = pos; stats->budget = beff;
        stats->capped = capped; stats->max_line_len = line_len;
    }
    return pos;
}

/* Pool worker: splits lines [l0, l1) across the Kerna pool.  Every line is
 * processed by exactly one worker with the same per-line routine, and each
 * worker starts at the prefix output index computed serially -> identical
 * offsets/counts to the 1T plan (4T == 1T bit-exact). */
typedef struct {
    const uint8_t *buf;
    int n_lines, line_len, mode, budget;
    int32_t *out_offsets;
    float *scratch;
} kerna_cue_job_t;

static void kerna_cue_worker(void *argp, int tid, int nth)
{
    kerna_cue_job_t *jb = (kerna_cue_job_t *)argp;
    int l0, l1;
    kerna_split_range(jb->n_lines, tid, nth, &l0, &l1);
    if (l0 >= l1) return;
    int beff = jb->budget;
    if (beff < 1) beff = 1;
    if (beff > jb->line_len) beff = jb->line_len;
    /* prefix output index of line l0 (counts only; no writes before l0) */
    int pos = 0;
    for (int l = 0; l < l0; l++) {
        const int vl = kerna_cue_valid_len(jb->buf + (size_t)l * (size_t)jb->line_len,
                                           jb->line_len);
        pos += (vl < beff) ? vl : beff;
    }
    float *myscr = jb->scratch + (size_t)tid * (size_t)jb->line_len;
    for (int l = l0; l < l1; l++) {
        const uint8_t *line = jb->buf + (size_t)l * (size_t)jb->line_len;
        const int vl = kerna_cue_valid_len(line, jb->line_len);
        const int c = kerna_cue_line_starts(line, vl, jb->mode, beff,
                                            jb->out_offsets + pos, jb->line_len,
                                            myscr);
        if (c <= 0) return;
        const int32_t base = (int32_t)((long)l * (long)jb->line_len);
        for (int i = 0; i < c; i++) jb->out_offsets[pos + i] += base;
        pos += c;
    }
}

/* Pool plan: same contract as kerna_cue_plan_fixed; scratch must hold
 * kerna_cue_pool_scratch_floats(line_len, ctx->threads) floats (falls back
 * to 1T / thread count 1 when ctx is NULL or has no pool). */
static inline int kerna_cue_plan_fixed_pool(KernaCtx *ctx, const uint8_t *buf,
                                            int n_lines, int line_len, int mode, int budget,
                                            int32_t *out_offsets, int out_cap,
                                            float *scratch, kerna_cue_stats_t *stats)
{
    if (!buf || !out_offsets || !scratch || n_lines <= 0 || line_len <= 0) return -1;
    if (mode != KERNA_CUE_MODE_CUE && mode != KERNA_CUE_MODE_ENTROPY &&
        mode != KERNA_CUE_MODE_MARKER) return -1;
    int beff = budget;
    if (beff < 1) beff = 1;
    if (beff > line_len) beff = line_len;
    long total = 0;
    int capped = 0;
    for (int l = 0; l < n_lines; l++) {
        const int vl = kerna_cue_valid_len(buf + (size_t)l * (size_t)line_len, line_len);
        const int c = (vl < beff) ? vl : beff;
        if (c < beff) capped++;
        total += c;
    }
    if (total > (long)out_cap) {
        if (stats) {
            stats->lines = n_lines; stats->starts = (int)total; stats->budget = beff;
            stats->capped = capped; stats->max_line_len = line_len;
        }
        return -2;
    }
    kerna_cue_job_t jb;
    jb.buf = buf; jb.n_lines = n_lines; jb.line_len = line_len; jb.mode = mode;
    jb.budget = beff; jb.out_offsets = out_offsets; jb.scratch = scratch;
    int threads = 1;
    KernaPool *pool = NULL;
    if (ctx && ctx->pool && ctx->threads > 1 && n_lines > 1) {
        const long long work = (long long)n_lines * (long long)line_len * (long long)beff;
        if (work >= kerna_par_min_work()) {
            pool = ctx->pool;
            threads = ctx->threads;
            if (threads > n_lines) threads = n_lines;
        }
    }
    if (threads > 1) kerna_pool_run_n(pool, kerna_cue_worker, &jb, threads);
    else kerna_cue_worker(&jb, 0, 1);
    if (stats) {
        stats->lines = n_lines; stats->starts = (int)total; stats->budget = beff;
        stats->capped = capped; stats->max_line_len = line_len;
    }
    return (int)total;
}

#endif /* KERNA_CUE_PATCH_H */
