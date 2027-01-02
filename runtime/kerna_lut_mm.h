/* Kerna v1.20.0: runtime/kerna_lut_mm.h                                        */
/*   v1.22.0: tiled-only single layout.  The packed container `w` itself is  */
/*   stored in the row-tile order the VBMI kernels traverse (group b0 of 32  */
/*   blocks -> row tile r0 (trows rows) -> block g < gc -> trows bytes), so  */
/*   the former second copy `wt` (a 2x mirror of `w`) is gone: one 1.600 b/w */
/*   buffer with a linear tile stream.  Every kernel, the scalar oracle and  */
/*   unpack read the same layout through the container's tile height `trows` */
/*   (64 * lut_mm_auto_row_block(M)).  `KERNA_LUT_COMPACT` is obsolete (no    */
/*   mirror is left to drop) and is ignored.                                 */
/*                                                                           */
/* Single-header static port of projects/kerna-lut-lab/ lut_mm v0.3          */
/* (clean-room C11, zero external code, zero external dependencies):         */
/*   5-trits-per-byte (1.600 b/w) balanced-ternary weights + mirror LUT      */
/*   radix-32 VPERMI2B AVX-512 VBMI kernel (VPERMI2W BW fallback, scalar     */
/*   fallback) + tiled-only packed layout (v1.22.0, no mirror) + per-token  */
/*   absmax int8 quantizer + roofline auto-dispatch.  Every entry point is  */
/*   static (Kerna runtime is one translation unit).  Included by           */
/*   runtime/kerna.h after the system includes / immintrin.h.               */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_LUT_MM_H
#define KERNA_LUT_MM_H

/* ====================== lut_mm.h (API) ====================== */
/* lut_mm.h — clean-room C11 prototype of a 5-trits-per-byte (1.600 b/w)
 * balanced-ternary matmul with mirror-symmetry lookup in AVX-512 (F+BW),
 * plus VPDPBUSD (AVX-512 VNNI) unsigned-bias baselines and a scalar oracle.
 *
 * Zero external dependencies.  No code copied from any external project.
 *
 * Packing (5 trits per byte):
 *     byte v = sum_{t=0..4} w[t] * 3^(4-t)      w[t] in {-1, 0, +1}
 *     v in [-121, +121]                         (3^5 - 1) / 2 = 121
 *     8 bits / 5 weights = 1.600 bits/weight    99.06 % of log2(3) = 1.58496
 *
 * Mirror symmetry:  T[-v] = -T[v], so only |v| in [0,121] (122 <= 128
 * entries, int16) is tabulated; 128 int16 = 4 ZMM registers, looked up with
 * AVX-512BW VPERMI2W/VPERMT2W (vpermt2w family), then re-signed with VPSIGNW.
 */



#define LUT_TRITS_PER_BYTE   5
#define LUT_BYTE_MIN        (-121)
#define LUT_BYTE_MAX        (121)
#define LUT_TABLE_ENTRIES    122   /* |v| = 0..121                        */
#define LUT_TABLE_STRIDE     128   /* padded to 128 int16 = 4 ZMM words   */
#define LUT_BITS_PER_WEIGHT  1.600
/* Rows are padded to a multiple of 256 so the 64/128/256-row blocked
 * kernels can always read whole 64-row chunks without bounds checks. */
#define LUT_M_ALIGN          256

/* ------------------------------------------------------------------ */
/* Weight containers                                                   */
/* ------------------------------------------------------------------ */

/* 5-trits-per-byte block-major packed matrix (the "lut_mm" format). */
typedef struct {
    int M, K;        /* logical shape                                  */
    int Mpad;        /* round_up(M, LUT_M_ALIGN)                       */
    int Kpad;        /* round_up(K, 5)                                 */
    int nblocks;     /* Kpad / 5                                       */
    int trows;       /* layout row-tile height, 64 * lut_mm_auto_row_block(M)
                      * (64 / 128 / 256 rows).                          */
    int8_t *w;       /* nblocks * Mpad signed packed bytes, v1.22.0 tiled-only
                      * layout (the only storage layout):
                      *   group b0 (G=32 blocks):
                      *     [row tile r0 (trows rows)][block g < gc][trows rows]
                      *   off(b, r) = b0*Mpad + (r/trows)*(trows*gc)
                      *             + (b-b0)*trows + (r % trows)
                      *   gc = min(32, nblocks - b0)
                      * A byte at off(b, r) is the packed byte for row r,
                      * columns 5b .. 5b+4.  The VBMI kernel traversal is
                      * exactly this order (linear stream, one buffer).
                      * Padding rows/cols = 0.                            */
} lut_mat_t;

/* Dense int8 ternary matrix, row-major, K padded to a multiple of 64,
 * with precomputed row sums (for the unsigned-bias VPDPBUSD trick). */
typedef struct {
    int M, K, Kpad;
    int8_t *w;       /* M * Kpad signed trits (-1/0/+1), 64B aligned    */
    int32_t *rowsum; /* rowsum[m] = sum_k w[m,k]                       */
} dense_mat_t;

/* 2-bit packed ternary matrix (4 trits/byte) for the "I2" baseline.
 * Row-major layout (BitNet I2_S style): each row is nblocks contiguous
 * bytes, byte b holds columns 4b..4b+3 of that row.
 * 2-bit code per weight (low bits first, weight j at bits [2j+1:2j]):
 *   0 -> 0,  1 -> +1,  2 -> -1,  3 -> unused (decoded as 0). */
typedef struct {
    int M, K, Kpad, nblocks; /* Kpad = round_up(K,4); nblocks = Kpad / 4 */
    uint8_t *w;      /* M * nblocks bytes, row-major                   */
} i2_mat_t;

/* ------------------------------------------------------------------ */
/* Packing helpers                                                     */
/* ------------------------------------------------------------------ */

/* Decode a signed packed byte in [-121,121] into 5 trits (w[0] is the
 * most significant, coefficient 3^4 = 81).  Returns 0 on success, -1 if
 * the byte is outside the valid balanced-ternary range. */
static int    lut_decode_byte(int8_t b, int8_t out5[5]);

/* Encode 5 trits in {-1,0,+1} into the signed packed byte [-121,121]. */
static int8_t lut_encode_trits(const int8_t w5[5]);

/* Build / free the packed matrix from row-major trits (M x K, {-1,0,+1}).
 * v1.22.0: written directly in the tiled-only layout (nb*Mpad bytes, 1.600
 * b/w, no mirror copy).  Returns 0 on success, -1 on invalid input. */
static int  lut_mat_build(lut_mat_t *m, const int8_t *trits, int M, int K);
/* v1.22.0: the tiled layout is the only container layout, so
 * lut_mat_build_tiled() is the same build as lut_mat_build() (kept as an
 * alias for callers/tests written against the v1.20-v1.21 API). */
static int  lut_mat_build_tiled(lut_mat_t *m, const int8_t *trits, int M, int K);
static int  lut_mm_auto_row_block(int M);   /* 1/2/4 = 64/128/256-row tiles */
static void lut_mat_free(lut_mat_t *m);
static void lut_mat_unpack(const lut_mat_t *m, int8_t *trits_out /* M*K row-major */);

static int  dense_mat_build(dense_mat_t *m, const int8_t *trits, int M, int K);
static void dense_mat_free(dense_mat_t *m);

static int  i2_mat_build(i2_mat_t *m, const int8_t *trits, int M, int K);
static void i2_mat_free(i2_mat_t *m);
static void i2_decode_to_dense(const i2_mat_t *src, dense_mat_t *dst /* same trits */);

/* One-time init of the balanced-ternary digit table (idempotent). */
static void lut_mm_init(void);

/* ------------------------------------------------------------------ */
/* Kernels:  y[m] = sum_k W[m,k] * x[k],   x int8[K], y int32[M]       */
/* ------------------------------------------------------------------ */

/* Portable scalar oracle: decodes packed bytes, int64 accumulation. */
static void lut_mm_ref(const lut_mat_t *W, const int8_t *x, int32_t *y);

/* Scalar mirror-LUT algorithm (same math as the AVX-512 kernel, no SIMD). */
static void lut_mm_lut_scalar(const lut_mat_t *W, const int8_t *x, int32_t *y);

/* Plain C trit loop over unpacked row-major trits (compiler may
 * auto-vectorize; reported as the "naive C loop" baseline). */
static void lut_mm_naive_trits(const int8_t *trits, int M, int K,
                        const int8_t *x, int32_t *y);

/* AVX-512 F+BW mirror-LUT kernel (VPERMI2W word-table path);
 * `lut_mm_avx512` is the row-block auto entry point of the word kernel. */
static void lut_mm_avx512(const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_avx512_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_avx512_r128(const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_avx512_r256(const lut_mat_t *W, const int8_t *x, int32_t *y);

/* Explicit alias names for the VPERMI2W (int16 word-table) kernel path. */
#define lut_mm_vpermi2w_r64  lut_mm_avx512_r64
#define lut_mm_vpermi2w_r128 lut_mm_avx512_r128
#define lut_mm_vpermi2w_r256 lut_mm_avx512_r256

/* AVX-512 VBMI byte-table kernel (VPERMI2B): 128-entry signed-byte tables.
 * v0.3 (default): radix-32 split  T = 32*Q + R  (Q in [-20,20], R in [-16,15]),
 *  6-block int8 accumulation, one combined int16 accumulator per chunk.
 * v0.2 legacy (explicit names): radix-16 split T = 16*Q + R, 3-block int8
 *  accumulation, separate int16 Q/R accumulators.
 * One VPERMI2B covers all 128 table entries for 64 rows at once (no range
 * compare/blend), so the lookup needs 2 permutes per 64 rows instead of
 * 4 permutes + 2 compares + 2 blends per 64 rows in the VPERMI2W kernel.
 * Falls back to the VPERMI2W kernel when compiled without AVX512VBMI. */
static void lut_mm_vbmi(const lut_mat_t *W, const int8_t *x, int32_t *y); /* v0.3 auto */
static void lut_mm_vbmi_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y); /* v0.3 base, r64 */
static void lut_mm_vbmi_r128(const lut_mat_t *W, const int8_t *x, int32_t *y); /* v0.3 base, r128 */
static void lut_mm_vbmi_r256(const lut_mat_t *W, const int8_t *x, int32_t *y); /* v0.3 base, r256 */

/* v0.2 legacy radix-16 VBMI kernels (kept for before/after comparison). */
static void lut_mm_vbmi16(const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi16_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi16_r128(const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi16_r256(const lut_mat_t *W, const int8_t *x, int32_t *y);

/* v0.3 hot-loop variants (r256 row tile, radix-32 split): block-loop unroll
 * 2x / 4x / 6x and software prefetch (next row tile into L2 / block-ahead). */
static void lut_mm_vbmi_u2_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_u4_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_u6_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_pf_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_u4pf_r256 (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_pfblk_r256(const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_pf_r128   (const lut_mat_t *W, const int8_t *x, int32_t *y);
static void lut_mm_vbmi_pf_r64    (const lut_mat_t *W, const int8_t *x, int32_t *y);

/* VPDPBUSD unsigned-bias baseline on dense int8 trits:
 *   sum w*x = sum w*(x+128) - 128 * sum w   (x+128 computed exactly in u8). */
static void vpdpbusd_dense(const dense_mat_t *W, const int8_t *x, int32_t *y);

/* "I2" baseline: 2-bit packed weights decoded to `scratch` then the dense
 * VPDPBUSD kernel runs (decode cost is included in every call). */
static void vpdpbusd_i2(const i2_mat_t *W2, dense_mat_t *scratch,
                 const int8_t *x, int32_t *y);

/* Runtime feature probes (compiled-in + CPU support). */
static int lut_mm_have_avx512bw(void);
static int lut_mm_have_avx512vnni(void);
static int lut_mm_have_avx512vbmi(void);

/* ------------------------------------------------------------------ */
/* v0.3: fused INT8 activation quantizer, workspace, E2E f32 pipeline  */
/* ------------------------------------------------------------------ */

/* Reusable scratch block for zero-per-call-allocation kernels (v0.3).
 * Call lut_mm_ws_init() once, lut_mm_ws_free() at the end.  A workspace is
 * NOT thread-safe; give each thread its own. */
typedef struct {
    int8_t  *Tbuf; size_t Tcap;   /* LUT table buffer  (8192 B for G=32)  */
    int16_t *x16;  size_t xcap;   /* Kpad int16 activation widen          */
    int32_t *acc;  size_t acap;   /* Mpad int32 accumulator               */
    uint8_t *xu;   size_t ucap;   /* Kpad uint8 biased activation (dense) */
    int8_t  *qx;   size_t qcap;   /* T * Kpad quantized tokens            */
    float   *sx;   size_t scap;   /* T per-token scales                   */
} lut_mm_ws_t;

static void lut_mm_ws_init(lut_mm_ws_t *ws);
static void lut_mm_ws_free(lut_mm_ws_t *ws);
/* Grow the workspace for a weight matrix M x K and T tokens (idempotent).
 * Kpad used inside is round_up(K, 64).  Returns 0 on success. */
static int  lut_mm_ws_reserve(lut_mm_ws_t *ws, int M, int K, int T);

/* Workspace-based kernels: same math as the allocating entry points, but
 * all scratch comes from `ws` (no malloc per call).  ws == NULL falls back
 * to the allocating path. */
static void lut_mm_vbmi_ws  (const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws);
static void lut_mm_vbmi16_ws(const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws);
static void lut_mm_avx512_ws(const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws);
static void vpdpbusd_dense_ws(const dense_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws);
static void lut_mm_auto_ws  (const lut_mat_t *L, const dense_mat_t *D,
                      const int8_t *x, int32_t *y, lut_mm_ws_t *ws);

/* Per-token absmax activation quantizer (W8A8, Kerna q8 convention):
 *   amax = max_k |x[k]|;  scale = amax / 127.0f;  inv = scale > 0 ? 1/scale : 0
 *   q[k] = clamp(round_half_away_from_zero(x[k] * inv), -127, 127)
 *   q[K..Kpad) = 0.
 * `x` must be finite.  The AVX-512F path is bit-identical to the scalar
 * reference `lut_mm_quant_row_scalar` (RNE-free: half away from zero, like
 * Kerna's kerna_q8_round).  `scale` receives amax/127 (0 for an all-zero
 * row).  Kpad >= K (e.g. round_up(K, 64)). */
static void lut_mm_quant_f32_to_i8   (const float *x, int K, int8_t *q, int Kpad, float *scale);
static void lut_mm_quant_rows_f32_to_i8(const float *X, int T, int K, int8_t *q, int Kpad, float *scale);
static void lut_mm_quant_row_scalar  (const float *x, int K, int8_t *q, int Kpad, float *scale);

/* ------------------------------------------------------------------ */
/* v1.36.0 (R40): 5-trit G-search per-row scale quantizer             */
/* ------------------------------------------------------------------ */
/* R40 `quant_5trit_gsearch_code` (projects/kerna-r40-5trit-mp):
 *   amax = max_k |w[k]|  (clamped to >= 1e-12, as R40 clamp_min(1e-12))
 *   for g = -15..+15 (31 candidates, 1/16-octave grid):
 *       s_g   = amax * 2^(g/16)
 *       q_k   = clamp(round_half_even(w[k] / s_g), -1, +1)   (ternary)
 *       SSE_g = sum_k (w[k] - q_k * s_g)^2
 *   pick the FIRST g with the strictly smallest SSE (g = -15 first wins
 *   ties).  g = 0 is exactly the maxabs RTN candidate, so the G-search
 *   row SSE is never larger than maxabs RTN's.
 * The chosen scale replaces the maxabs scale in the SAME per-row fp32
 * scale slot -> 0 extra storage bits: the payload stays 5 trits/byte
 * (1.600 b/w) and the scale is the existing 4-byte row scale.
 *
 * R40 measured on 3 seeds (TinyLM, PTQ 2.01 b/w): uniform 5-trit delta-CE
 * +0.2925 -> +0.0803 (-73 %) from this scale search alone. */
#define LUT_5TRIT_GSEARCH_STEP   16     /* 1/16-octave grid                    */
#define LUT_5TRIT_GSEARCH_GMAX   15     /* g in [-15, +15]                     */
#define LUT_5TRIT_GSEARCH_CANDS  (2 * LUT_5TRIT_GSEARCH_GMAX + 1)   /* 31      */
/* v1.37.0: only g in [-15, 0] can win.  For s > amax every |w[k]|/s is
 * smaller than at g = 0, and the best ternary reconstruction error at scale
 * s of each element is >= its error at amax (q=0 costs |w| >= |w-amax| when
 * w > amax/2, and is the same 0 error otherwise; a +-1 trit costs s-|w| >
 * amax-|w|).  Hence SSE(s) >= SSE(g=0) for every g > 0 and g = 0 (idx 15)
 * is always reached first, so the first strictly-smallest candidate and the
 * emitted trits/scales are bit-identical to the full 31-candidate scan
 * (test_v137_gsearch.c: 10,000 rows vs the v1.36.0 full scan -> 0 diffs). */
#define LUT_5TRIT_GSEARCH_ACTIVE (LUT_5TRIT_GSEARCH_GMAX + 1)   /* 16 (g<=0) */

/* float32(2^(g/16)), g = -15..+15 (lut_mm stores scales as fp32, like R40). */
static const float lut_5trit_gsearch_fac[LUT_5TRIT_GSEARCH_CANDS] = {
    0.522136867f, 0.545253873f, 0.56939429f,  0.594603539f, 0.620928884f,
    0.648419797f, 0.677127779f, 0.707106769f, 0.738413095f, 0.771105409f,
    0.805245161f, 0.840896428f, 0.878126085f, 0.917004049f, 0.957603276f,
    1.0f,
    1.04427373f,  1.09050775f,  1.13878858f,  1.18920708f,  1.24185777f,
    1.29683959f,  1.35425556f,  1.41421354f,  1.47682619f,  1.54221082f,
    1.61049032f,  1.68179286f,  1.75625217f,  1.8340081f,   1.91520655f
};

static inline int8_t lut_5trit_round(double x);
static float lut_5trit_gsearch_best(const float *w, int K, int *best_idx);
static float kerna_quant_5trit_gsearch(const float *w, int K, int8_t *trits);
static float kerna_quant_5trit_rtn(const float *w, int K, int8_t *trits);
static void  kerna_quant_5trit_gsearch_rows(const float *W, int M, int K,
                                            int8_t *trits, float *wscale);
static int   kerna_lut_gsearch_pack_row(const float *w, int K, int8_t *packed,
                                        float *scale_out);
static int   kerna_lut_gsearch_build(lut_mat_t *L, const float *W, int M, int K,
                                     float *wscale);

/* v1.38.0 (R43): I + Δ (`trit5_g_idelta`) — implicit block-identity base,
 * 0 stored bits.  A runtime weight w is [K rows, N cols] (K inner dim, N output
 * columns).  For N = b*K the implicit base is the block identity
 *     B[k][j] = 1  iff  k == (j % K)      ->  [I_K | I_K | ... | I_K]  (b)
 * and ONLY Δ = w − B is G-search 5-trit quantized into the SAME container and
 * per-column fp32 scale as trit5_g (identical bytes: ceil(K/5)*Mpad + 4*N).
 * The exact base term is added at inference: (x @ B)[t][j] = x[t][j % K].
 * R43 Kerna-Core v1.1 `rule_bank` is [4, d, d] -> reshape(4d, d) whose base is
 * [I_d; I_d; I_d; I_d]; in runtime layout w = rule_bank^T [K=d, N=4d], so row r
 * of the R43 matrix is output column r of w and B = [I_d|I_d|I_d|I_d]. */
static inline int lut_5trit_idelta_diag(int K, int j) { return (K > 0) ? (j % K) : 0; }
static float kerna_quant_5trit_gsearch_idelta(const float *w, int K, int diag,
                                              int8_t *trits);
static int   kerna_lut_gsearch_idelta_pack_row(const float *w, int K, int diag,
                                               int8_t *packed, float *scale_out);
static int   kerna_lut_gsearch_idelta_build(lut_mat_t *L, const float *W, int M,
                                            int K, float *wscale);
static void  lut_mm_idelta_add_base(const float *X, int T, int K, int N, float *Y);

/* v1.39.0: opt-in IEEE-754 binary16 column scales (`wscale_f16`) — the R43 lab
 * `rule_bank [256,64]` byte figure 3,840 B = 3,328 B payload + 256 x 2 B fp16
 * scales (fp32 scales: 4,352 B).  The fp32 path stays the default; these
 * helpers are used only when the runtime slot was built in fp16-scale mode.
 * Safe conversion (zero NaN/Inf/subnormal traps):
 *   - f32 -> f16: round-to-nearest-even; finite |f| >= 65504 saturates to the
 *     max finite half +-65504 (0x7BFF / 0xFBFF) instead of rounding to +-Inf,
 *     NaN -> quiet NaN; subnormal results keep the IEEE value (never flushed).
 *   - f16 -> f32: exact for every non-NaN bit pattern (all 65,536 patterns
 *     verified in tests/test_v139_fp16scale.c; bit-identical to the v1.5.0
 *     kerna_f16_bits_to_f32_hw converter for finite halves).
 *   - effective scale = max(f16_to_f32(h), 1e-12) in both the encoder search
 *     and the dequant (mirrors the R43 lab `max(s16.float(), 1e-12)` rule);
 *     an underflowed/zero half therefore never zeroes or poisons a column. */
static inline uint16_t lut_f16_from_f32(float f);
static inline float    lut_f16_to_f32(uint16_t h);
static float kerna_quant_5trit_gsearch_f16(const float *w, int K, int8_t *trits,
                                           uint16_t *scale16_out);
static float kerna_quant_5trit_gsearch_idelta_f16(const float *w, int K, int diag,
                                                  int8_t *trits, uint16_t *scale16_out);
static int   kerna_lut_gsearch_f16_build(lut_mat_t *L, const float *W, int M, int K,
                                         uint16_t *wscale16);
static int   kerna_lut_gsearch_idelta_f16_build(lut_mat_t *L, const float *W, int M,
                                                int K, uint16_t *wscale16);
static void  lut_mm_dequant_i32_to_f32_f16(const int32_t *y, int M,
                                           const uint16_t *wscale16, float sx, float *out);

/* Dequantize: out[m] = ((float)y[m] * sx) * (wscale ? wscale[m] : 1.0f)
 * (same float op order in the scalar and AVX-512 paths -> bit-exact). */
static void lut_mm_dequant_i32_to_f32(const int32_t *y, int M, const float *wscale,
                               float sx, float *out);

/* Fused end-to-end f32 pipeline (v0.3):
 *   X is T tokens of f32 activations, row-major [T][K];  Y is [T][M] f32.
 *   Y[t][m] = ((float)(sum_k W[m,k] * q_t[k]) * sx_t) * wscale[m]
 *   where q_t, sx_t = lut_mm_quant_f32_to_i8(X[t]).
 * L (packed ternary) and D (dense trits) both non-NULL -> roofline
 * lut_mm_auto_pick(M,K) per call shape; L only -> LUT path (VBMI, or
 * VPERMI2W without VBMI); D only -> dense VPDPBUSD.  wscale may be NULL.
 * `ws` must be reserved by lut_mm_ws_reserve(ws, M, K, T) (the function
 * reserves lazily, so ws_init is enough).  Returns 0 on success. */
static int lut_mm_e2e_f32(const lut_mat_t *L, const dense_mat_t *D, int T, int K,
                   const float *X, const float *wscale, float *Y, lut_mm_ws_t *ws);
static int lut_mm_e2e_lut_f32  (const lut_mat_t *L, int T, int K, const float *X,
                         const float *wscale, float *Y, lut_mm_ws_t *ws);
static int lut_mm_e2e_dense_f32(const dense_mat_t *D, int T, int K, const float *X,
                         const float *wscale, float *Y, lut_mm_ws_t *ws);
/* v1.39.0: same fused pipeline with per-column IEEE binary16 scales. */
static int lut_mm_e2e_lut_f32_f16scale(const lut_mat_t *L, int T, int K, const float *X,
                         const uint16_t *wscale16, float *Y, lut_mm_ws_t *ws);

/* ------------------------------------------------------------------ */
/* Roofline auto-dispatch (lut_mm v0.2)                                */
/* ------------------------------------------------------------------ */
/* Chooses between the dense VPDPBUSD fast path (small M: the per-block
 * LUT table build dominates) and the LUT kernel (large M: 5x less weight
 * traffic) from a small calibrated roofline model:
 *
 *   LUT   t ≈ nb * build_ns + nb * chunks_processed * chunk_ns + flush
 *   dense t ≈ max(2*M*K / peak_gops,  M*Kpad / bw_tier) + fixed
 *
 * The model constants are measured once on this host and written into
 * lut_mm.c; `lut_mm_auto_predict` exposes the prediction for tests and
 * for the benchmark report. `lut_mm_auto` needs both containers (L and
 * D) built from the same trits; pass D == NULL to force the LUT path or
 * L == NULL to force the dense path. */
typedef enum {
    LUT_MM_PATH_SCALAR   = 0,  /* no AVX-512 path available            */
    LUT_MM_PATH_DENSE    = 1,  /* VPDPBUSD dense int8 (VNNI)           */
    LUT_MM_PATH_LUT_BW   = 2,  /* VPERMI2W int16 mirror-LUT (BW)       */
    LUT_MM_PATH_LUT_VBMI = 3   /* VPERMI2B byte-table LUT (VBMI)       */
} lut_mm_path_t;

/* Pure roofline decision for shape M x K (no data / container needed). */
static lut_mm_path_t lut_mm_auto_pick(int M, int K);

/* Predicted time in ns for the LUT (best available) and dense paths.
 * Returns 1 when the prediction is available (AVX-512 compiled in). */
static int lut_mm_auto_predict(int M, int K, double *lut_ns, double *dense_ns);

/* Auto-dispatched matmul: runs the path chosen by lut_mm_auto_pick. */
static void lut_mm_auto(const lut_mat_t *L, const dense_mat_t *D,
                 const int8_t *x, int32_t *y);



/* ====================== lut_mm.c (impl) ====================== */
/* lut_mm.c — clean-room implementation (see lut_mm.h for the format). */



#if defined(__AVX512F__) && defined(__AVX512BW__)
#if defined(__AVX512F__) || defined(__AVX512BW__)
#include <immintrin.h>
#endif
#endif

/* ------------------------------------------------------------------ */
/* v1.42.0 constant-LUT hygiene (Strata #12918 lesson: never build a    */
/* lookup table at runtime or with AVX instructions before main).  The  */
/* balanced-ternary digit tables and their hierarchical code indices are */
/* now `static const` compile-time initializers in .rodata — no mutable */
/* globals, no lazy init loop, no constructor, no pre-main SIMD code.   */
/* Values are bit-identical to the v1.20-v1.41 runtime builder          */
/* (verified in tests/test_v142_btc_ssm.c: LUT table parity + asm/.rodata*/
/* hygiene check).                                                       */
/* ------------------------------------------------------------------ */
/* Balanced-ternary digit tables: g_digits[t][v] = t-th trit of v       */
/* (v = sum_t g_digits[t][v] * 3^(4-t)), zero for v >= 122.             */
static const int16_t g_digits[5][128] __attribute__((aligned(64))) = {
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0 },
    { 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0 },
    { 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0 },
    { 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0, 0, 0, 0, 0 },
};
/* v0.3 hierarchical table-build constant vectors (32 int16 lanes each):
 *   u-code 0..26 = (d0+1)*9 + (d1+1)*3 + (d2+1)  -> digits d0,d1,d2
 *   w-code 0..8  = (d3+1)*3 + (d4+1)             -> digits d3,d4
 *   g_idxu[g][i] / g_idxw[g][i] = codes of v = 32*g + i
 * so T_v = T_u[ucode] + T_w[wcode] can be assembled with two VPERMW
 * instead of five multiplies + adds per 32-entry group. */
static const int16_t g_u32[3][32] __attribute__((aligned(64))) = {
    { -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0 },
    { -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0 },
    { -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0, 0, 0, 0 },
};

static const int16_t g_w32[2][32] __attribute__((aligned(64))) = {
    { -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    { -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};

static const int16_t g_idxu[4][32] __attribute__((aligned(64))) = {
    { 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16 },
    { 17, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20 },
    { 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 23, 24 },
    { 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 26, 26, 26, 13, 13, 13, 13, 13, 13 },
};

static const int16_t g_idxw[4][32] __attribute__((aligned(64))) = {
    { 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8 },
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4 },
    { 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0 },
    { 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 4, 4, 4, 4, 4, 4 },
};

/* v1.42.0: kept as a no-op API shim for existing callers; every table is a
 * compile-time const in .rodata, so there is nothing to initialise. */
static void lut_mm_init(void)
{
}

static void *aligned_alloc64(size_t bytes)
{
    void *p = NULL;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

/* ------------------------------------------------------------------ */
/* v0.3 workspace + local scratch resolution                           */
/* ------------------------------------------------------------------ */
/* One table group: 32 blocks x 256 B (Q0,Q1,R0,R1 = 4 ZMM) = 8 KiB.    */
#define LUT_TBUF_BYTES 8192u

typedef struct {
    int8_t  *Tbuf;
    int16_t *x16;
    int32_t *acc;
} lut_local_scratch;

static void lut_mm_ws_init(lut_mm_ws_t *ws)
{
    if (ws) memset(ws, 0, sizeof(*ws));
}

static void lut_mm_ws_free(lut_mm_ws_t *ws)
{
    if (!ws) return;
    free(ws->Tbuf); free(ws->x16); free(ws->acc);
    free(ws->xu); free(ws->qx); free(ws->sx);
    memset(ws, 0, sizeof(*ws));
}

/* Ensure ws->X has at least `need` bytes (grow only; contents undefined). */
static int ws_need(void **buf, size_t *cap, size_t need)
{
    if (*cap >= need && *buf) return 0;
    free(*buf);
    *buf = aligned_alloc64(need);
    *cap = *buf ? need : 0;
    return *buf ? 0 : -1;
}

static int lut_mm_ws_reserve(lut_mm_ws_t *ws, int M, int K, int T)
{
    if (!ws || M <= 0 || K <= 0 || T <= 0) return -1;
    const size_t Mpad = (size_t)((M + LUT_M_ALIGN - 1) / LUT_M_ALIGN * LUT_M_ALIGN);
    const size_t Kpad64 = (size_t)((K + 63) / 64 * 64);
    if (ws_need((void **)&ws->Tbuf, &ws->Tcap, LUT_TBUF_BYTES) != 0) return -1;
    if (ws_need((void **)&ws->x16,  &ws->xcap, Kpad64 * sizeof(int16_t)) != 0) return -1;
    if (ws_need((void **)&ws->acc,  &ws->acap, Mpad * sizeof(int32_t)) != 0) return -1;
    if (ws_need((void **)&ws->xu,   &ws->ucap, Kpad64) != 0) return -1;
    if (ws_need((void **)&ws->qx,   &ws->qcap, (size_t)T * Kpad64) != 0) return -1;
    if (ws_need((void **)&ws->sx,   &ws->scap, (size_t)T * sizeof(float)) != 0) return -1;
    return 0;
}

/* Resolve the three kernel scratch buffers from `ws` (used as-is when big
 * enough) or from fresh aligned allocations when ws == NULL / too small.
 * In the allocating case the buffers are freed by lut_local_scratch_put. */
static int lut_local_scratch_get(lut_local_scratch *s, const lut_mat_t *W, lut_mm_ws_t *ws)
{
    const size_t need_t = LUT_TBUF_BYTES;
    const size_t need_x = (size_t)W->Kpad * sizeof(int16_t);
    const size_t need_a = (size_t)W->Mpad * sizeof(int32_t);
    s->Tbuf = NULL; s->x16 = NULL; s->acc = NULL;
    if (ws) {
        if (ws->Tcap < need_t && ws_need((void **)&ws->Tbuf, &ws->Tcap, need_t) != 0) return -1;
        if (ws->xcap < need_x && ws_need((void **)&ws->x16, &ws->xcap, need_x) != 0) return -1;
        if (ws->acap < need_a && ws_need((void **)&ws->acc, &ws->acap, need_a) != 0) return -1;
        s->Tbuf = ws->Tbuf; s->x16 = ws->x16; s->acc = ws->acc;
        return (s->Tbuf && s->x16 && s->acc) ? 0 : -1;
    }
    s->Tbuf = (int8_t *)aligned_alloc64(need_t);
    s->x16  = (int16_t *)aligned_alloc64(need_x);
    s->acc  = (int32_t *)aligned_alloc64(need_a);
    if (!s->Tbuf || !s->x16 || !s->acc) {
        free(s->Tbuf); free(s->x16); free(s->acc);
        s->Tbuf = NULL; s->x16 = NULL; s->acc = NULL;
        return -1;
    }
    return 0;
}

static void lut_local_scratch_put(lut_local_scratch *s, lut_mm_ws_t *ws)
{
    if (!ws) { free(s->Tbuf); free(s->x16); free(s->acc); }
    s->Tbuf = NULL; s->x16 = NULL; s->acc = NULL;
}

/* ------------------------------------------------------------------ */
/* Packing / decoding                                                  */
/* ------------------------------------------------------------------ */

static int lut_decode_byte(int8_t b, int8_t out5[5])
{
    int v = (int)b;
    if (v < LUT_BYTE_MIN || v > LUT_BYTE_MAX) return -1;
    for (int t = 4; t >= 0; t--) {
        int r = v % 3;
        if (r < 0) r += 3;
        int d = (r == 0) ? 0 : (r == 1 ? 1 : -1);
        out5[t] = (int8_t)d;
        v = (v - d) / 3;
    }
    return 0;
}

static int8_t lut_encode_trits(const int8_t w5[5])
{
    static const int p3[5] = {81, 27, 9, 3, 1};
    int v = 0;
    for (int t = 0; t < 5; t++) v += (int)w5[t] * p3[t];
    return (int8_t)v;
}

/* v1.22.0 tiled-only layout: byte offset of (packed block b, padded row r).
 * Group b0 of G=32 blocks -> row tile r0 (trows rows) -> block g < gc ->
 * trows rows:  off = b0*Mpad + (r/trows)*(trows*gc) + (b-b0)*trows + r%trows.
 * Non-hot callers (scalar oracle, unpack, tests) use this helper; the SIMD
 * kernels compute the same address from a per-row-tile base pointer. */
static inline size_t lut_mat_off(const lut_mat_t *m, int b, int r)
{
    const int G = 32;
    const int b0 = (b / G) * G;
    const int gc = (m->nblocks - b0 < G) ? (m->nblocks - b0) : G;
    const int t  = r / m->trows;
    const int rr = r - t * m->trows;
    return (size_t)b0 * (size_t)m->Mpad
         + (size_t)t * (size_t)gc * (size_t)m->trows
         + (size_t)(b - b0) * (size_t)m->trows
         + (size_t)rr;
}

static int lut_mat_build(lut_mat_t *m, const int8_t *trits, int M, int K)
{
    if (!m || !trits || M <= 0 || K <= 0) return -1;
    int Mpad = (M + LUT_M_ALIGN - 1) / LUT_M_ALIGN * LUT_M_ALIGN;
    int Kpad = ((K + LUT_TRITS_PER_BYTE - 1) / LUT_TRITS_PER_BYTE) * LUT_TRITS_PER_BYTE;
    int nb = Kpad / LUT_TRITS_PER_BYTE;

    /* validate first so an invalid trit never leaves a half-built buffer */
    for (int r = 0; r < M; r++) {
        const int8_t *row = trits + (size_t)r * (size_t)K;
        for (int k = 0; k < K; k++) {
            if (row[k] < -1 || row[k] > 1) return -1;
        }
    }

    m->M = M; m->K = K; m->Mpad = Mpad; m->Kpad = Kpad; m->nblocks = nb;
    m->trows = 64 * lut_mm_auto_row_block(M);
    m->w = (int8_t *)aligned_alloc64((size_t)nb * (size_t)Mpad);
    if (!m->w) return -1;

    /* v1.22.0: write the packed bytes directly in the tiled layout in layout
     * traversal order (sequential writes, one buffer, no mirror copy). */
    const int G = 32, trows = m->trows;
    for (int b0 = 0; b0 < nb; b0 += G) {
        const int gc = (nb - b0 < G) ? (nb - b0) : G;
        int8_t *dst = m->w + (size_t)b0 * (size_t)Mpad;
        for (int r0 = 0; r0 < Mpad; r0 += trows) {
            for (int g = 0; g < gc; g++) {
                const int b = b0 + g;
                for (int rr = 0; rr < trows; rr++) {
                    const int r = r0 + rr;
                    int8_t v = 0;
                    if (r < M) {
                        const int8_t *row = trits + (size_t)r * (size_t)K;
                        int8_t w5[5] = {0, 0, 0, 0, 0};
                        for (int t = 0; t < LUT_TRITS_PER_BYTE; t++) {
                            const int k = b * LUT_TRITS_PER_BYTE + t;
                            if (k < K) w5[t] = row[k];
                        }
                        v = lut_encode_trits(w5);
                    }
                    *dst++ = v;
                }
            }
        }
    }
    return 0;
}

static int lut_mm_auto_row_block(int M)
{
    return (M <= 128) ? 1 : (M <= 512 ? 2 : 4);
}

static int lut_mat_build_tiled(lut_mat_t *m, const int8_t *trits, int M, int K)
{
    /* v1.22.0: the tiled layout is the only container layout */
    return lut_mat_build(m, trits, M, K);
}

static void lut_mat_free(lut_mat_t *m)
{
    if (!m) return;
    free(m->w);
    m->w = NULL;
    m->trows = 0;
    m->M = m->K = m->Mpad = m->Kpad = m->nblocks = 0;
}

static void lut_mat_unpack(const lut_mat_t *m, int8_t *trits_out)
{
    for (int r = 0; r < m->M; r++) {
        int8_t *row = trits_out + (size_t)r * (size_t)m->K;
        for (int b = 0; b < m->nblocks; b++) {
            int8_t w5[5];
            lut_decode_byte(m->w[lut_mat_off(m, b, r)], w5);
            for (int t = 0; t < LUT_TRITS_PER_BYTE; t++) {
                int k = b * LUT_TRITS_PER_BYTE + t;
                if (k < m->K) row[k] = w5[t];
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* Dense int8 and 2-bit packed containers (baselines)                  */
/* ------------------------------------------------------------------ */

static int dense_mat_build(dense_mat_t *m, const int8_t *trits, int M, int K)
{
    if (!m || !trits || M <= 0 || K <= 0) return -1;
    int Kpad = (K + 63) / 64 * 64;
    m->M = M; m->K = K; m->Kpad = Kpad;
    m->w = (int8_t *)aligned_alloc64((size_t)M * (size_t)Kpad);
    m->rowsum = (int32_t *)aligned_alloc64((size_t)M * sizeof(int32_t));
    if (!m->w || !m->rowsum) { free(m->w); free(m->rowsum); m->w = NULL; m->rowsum = NULL; return -1; }
    memset(m->w, 0, (size_t)M * (size_t)Kpad);
    for (int r = 0; r < M; r++) {
        const int8_t *src = trits + (size_t)r * (size_t)K;
        int8_t *dst = m->w + (size_t)r * (size_t)Kpad;
        int32_t s = 0;
        for (int k = 0; k < K; k++) { dst[k] = src[k]; s += src[k]; }
        m->rowsum[r] = s;
    }
    return 0;
}

static void dense_mat_free(dense_mat_t *m)
{
    if (!m) return;
    free(m->w); free(m->rowsum);
    m->w = NULL; m->rowsum = NULL;
    m->M = m->K = m->Kpad = 0;
}

static int i2_mat_build(i2_mat_t *m, const int8_t *trits, int M, int K)
{
    if (!m || !trits || M <= 0 || K <= 0) return -1;
    int Kpad = (K + 3) / 4 * 4;
    int nb = Kpad / 4;
    m->M = M; m->K = K; m->Kpad = Kpad; m->nblocks = nb;
    m->w = (uint8_t *)aligned_alloc64((size_t)M * (size_t)nb);
    if (!m->w) return -1;
    memset(m->w, 0, (size_t)M * (size_t)nb);
    for (int r = 0; r < M; r++) {
        const int8_t *row = trits + (size_t)r * (size_t)K;
        uint8_t *dst = m->w + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            unsigned byte = 0;
            for (int j = 0; j < 4; j++) {
                int k = b * 4 + j;
                int tr = (k < K) ? row[k] : 0;
                unsigned c = (tr > 0) ? 1u : (tr < 0 ? 2u : 0u);
                byte |= c << (2 * j);
            }
            dst[b] = (uint8_t)byte;
        }
    }
    return 0;
}

static void i2_mat_free(i2_mat_t *m)
{
    if (!m) return;
    free(m->w); m->w = NULL;
    m->M = m->K = m->Kpad = m->nblocks = 0;
}

/* 256-entry decode LUT: one packed byte -> 4 int8 trits (as bytes).
 * v1.42.0: compile-time `static const` in .rodata (was built at runtime). */
static const uint32_t g_i2_lut[256] __attribute__((aligned(64))) = {
    0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u, 0x00000100u, 0x00000101u, 0x000001FFu, 0x00000100u,
    0x0000FF00u, 0x0000FF01u, 0x0000FFFFu, 0x0000FF00u, 0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u,
    0x00010000u, 0x00010001u, 0x000100FFu, 0x00010000u, 0x00010100u, 0x00010101u, 0x000101FFu, 0x00010100u,
    0x0001FF00u, 0x0001FF01u, 0x0001FFFFu, 0x0001FF00u, 0x00010000u, 0x00010001u, 0x000100FFu, 0x00010000u,
    0x00FF0000u, 0x00FF0001u, 0x00FF00FFu, 0x00FF0000u, 0x00FF0100u, 0x00FF0101u, 0x00FF01FFu, 0x00FF0100u,
    0x00FFFF00u, 0x00FFFF01u, 0x00FFFFFFu, 0x00FFFF00u, 0x00FF0000u, 0x00FF0001u, 0x00FF00FFu, 0x00FF0000u,
    0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u, 0x00000100u, 0x00000101u, 0x000001FFu, 0x00000100u,
    0x0000FF00u, 0x0000FF01u, 0x0000FFFFu, 0x0000FF00u, 0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u,
    0x01000000u, 0x01000001u, 0x010000FFu, 0x01000000u, 0x01000100u, 0x01000101u, 0x010001FFu, 0x01000100u,
    0x0100FF00u, 0x0100FF01u, 0x0100FFFFu, 0x0100FF00u, 0x01000000u, 0x01000001u, 0x010000FFu, 0x01000000u,
    0x01010000u, 0x01010001u, 0x010100FFu, 0x01010000u, 0x01010100u, 0x01010101u, 0x010101FFu, 0x01010100u,
    0x0101FF00u, 0x0101FF01u, 0x0101FFFFu, 0x0101FF00u, 0x01010000u, 0x01010001u, 0x010100FFu, 0x01010000u,
    0x01FF0000u, 0x01FF0001u, 0x01FF00FFu, 0x01FF0000u, 0x01FF0100u, 0x01FF0101u, 0x01FF01FFu, 0x01FF0100u,
    0x01FFFF00u, 0x01FFFF01u, 0x01FFFFFFu, 0x01FFFF00u, 0x01FF0000u, 0x01FF0001u, 0x01FF00FFu, 0x01FF0000u,
    0x01000000u, 0x01000001u, 0x010000FFu, 0x01000000u, 0x01000100u, 0x01000101u, 0x010001FFu, 0x01000100u,
    0x0100FF00u, 0x0100FF01u, 0x0100FFFFu, 0x0100FF00u, 0x01000000u, 0x01000001u, 0x010000FFu, 0x01000000u,
    0xFF000000u, 0xFF000001u, 0xFF0000FFu, 0xFF000000u, 0xFF000100u, 0xFF000101u, 0xFF0001FFu, 0xFF000100u,
    0xFF00FF00u, 0xFF00FF01u, 0xFF00FFFFu, 0xFF00FF00u, 0xFF000000u, 0xFF000001u, 0xFF0000FFu, 0xFF000000u,
    0xFF010000u, 0xFF010001u, 0xFF0100FFu, 0xFF010000u, 0xFF010100u, 0xFF010101u, 0xFF0101FFu, 0xFF010100u,
    0xFF01FF00u, 0xFF01FF01u, 0xFF01FFFFu, 0xFF01FF00u, 0xFF010000u, 0xFF010001u, 0xFF0100FFu, 0xFF010000u,
    0xFFFF0000u, 0xFFFF0001u, 0xFFFF00FFu, 0xFFFF0000u, 0xFFFF0100u, 0xFFFF0101u, 0xFFFF01FFu, 0xFFFF0100u,
    0xFFFFFF00u, 0xFFFFFF01u, 0xFFFFFFFFu, 0xFFFFFF00u, 0xFFFF0000u, 0xFFFF0001u, 0xFFFF00FFu, 0xFFFF0000u,
    0xFF000000u, 0xFF000001u, 0xFF0000FFu, 0xFF000000u, 0xFF000100u, 0xFF000101u, 0xFF0001FFu, 0xFF000100u,
    0xFF00FF00u, 0xFF00FF01u, 0xFF00FFFFu, 0xFF00FF00u, 0xFF000000u, 0xFF000001u, 0xFF0000FFu, 0xFF000000u,
    0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u, 0x00000100u, 0x00000101u, 0x000001FFu, 0x00000100u,
    0x0000FF00u, 0x0000FF01u, 0x0000FFFFu, 0x0000FF00u, 0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u,
    0x00010000u, 0x00010001u, 0x000100FFu, 0x00010000u, 0x00010100u, 0x00010101u, 0x000101FFu, 0x00010100u,
    0x0001FF00u, 0x0001FF01u, 0x0001FFFFu, 0x0001FF00u, 0x00010000u, 0x00010001u, 0x000100FFu, 0x00010000u,
    0x00FF0000u, 0x00FF0001u, 0x00FF00FFu, 0x00FF0000u, 0x00FF0100u, 0x00FF0101u, 0x00FF01FFu, 0x00FF0100u,
    0x00FFFF00u, 0x00FFFF01u, 0x00FFFFFFu, 0x00FFFF00u, 0x00FF0000u, 0x00FF0001u, 0x00FF00FFu, 0x00FF0000u,
    0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u, 0x00000100u, 0x00000101u, 0x000001FFu, 0x00000100u,
    0x0000FF00u, 0x0000FF01u, 0x0000FFFFu, 0x0000FF00u, 0x00000000u, 0x00000001u, 0x000000FFu, 0x00000000u,
};

static void i2_lut_init(void)
{
}

static void i2_decode_to_dense(const i2_mat_t *src, dense_mat_t *dst)
{
    i2_lut_init();
    const int M = src->M, nb = src->nblocks, Kpad = dst->Kpad;
    for (int r = 0; r < M; r++) {
        const uint8_t *in = src->w + (size_t)r * (size_t)nb;
        uint8_t *out = (uint8_t *)(dst->w + (size_t)r * (size_t)Kpad);
        for (int b = 0; b < nb; b++) {
            uint32_t v = g_i2_lut[in[b]];
            memcpy(out + 4 * (size_t)b, &v, 4);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Portable scalar oracle and scalar LUT                               */
/* ------------------------------------------------------------------ */

static void lut_mm_ref(const lut_mat_t *W, const int8_t *x, int32_t *y)
{
    const int M = W->M, K = W->K, nb = W->nblocks;
    for (int r = 0; r < M; r++) {
        int64_t acc = 0;
        for (int b = 0; b < nb; b++) {
            int8_t w5[5];
            lut_decode_byte(W->w[lut_mat_off(W, b, r)], w5);
            int base = b * LUT_TRITS_PER_BYTE;
            for (int t = 0; t < LUT_TRITS_PER_BYTE; t++) {
                int k = base + t;
                if (k < K) acc += (int64_t)w5[t] * (int64_t)x[k];
            }
        }
        y[r] = (int32_t)acc;
    }
}

static void lut_mm_naive_trits(const int8_t *trits, int M, int K,
                        const int8_t *x, int32_t *y)
{
    for (int r = 0; r < M; r++) {
        const int8_t *row = trits + (size_t)r * (size_t)K;
        int32_t s = 0;
        for (int k = 0; k < K; k++) s += (int32_t)row[k] * (int32_t)x[k];
        y[r] = s;
    }
}

static void lut_mm_lut_scalar(const lut_mat_t *W, const int8_t *x, int32_t *y)
{
    lut_mm_init();
    const int M = W->M, K = W->K, nb = W->nblocks;
    int16_t T[LUT_TABLE_STRIDE];
    for (int r = 0; r < M; r++) y[r] = 0;

    for (int b = 0; b < nb; b++) {
        int16_t xb[5] = {0, 0, 0, 0, 0};
        for (int t = 0; t < 5; t++) {
            int k = b * 5 + t;
            if (k < K) xb[t] = (int16_t)x[k];
        }
        /* Build the mirror table: T[v] = sum_t d_t(v) * x_t, for v=0..121.
         * T[0] = 0 (all-zero weights) and T[122..127] = 0. */
        for (int v = 0; v < LUT_TABLE_STRIDE; v++) {
            int32_t s = 0;
            for (int t = 0; t < 5; t++) s += (int32_t)g_digits[t][v] * (int32_t)xb[t];
            T[v] = (int16_t)s;
        }
        for (int r = 0; r < M; r++) {
            int v = (int)W->w[lut_mat_off(W, b, r)];
            int s = (v < 0) ? -(int)T[-v] : (int)T[v];
            y[r] += s;
        }
    }
}

/* ------------------------------------------------------------------ */
/* AVX-512 F+BW mirror-LUT kernel                                      */
/* ------------------------------------------------------------------ */
#if defined(__AVX512F__) && defined(__AVX512BW__)

/* Build the 128-entry int16 mirror table for one 5-activation block:
 *   Tout[v] = sum_{t=0..4} g_digits[t][v] * xb[t],   v = 0..127
 * (122 real entries + 6 zero pad). 4 ZMM words = 128 int16. */
static inline __attribute__((always_inline))
static void lut_build_table(const int16_t *xb, int16_t *Tout)
{
    const __m512i x0 = _mm512_set1_epi16(xb[0]);
    const __m512i x1 = _mm512_set1_epi16(xb[1]);
    const __m512i x2 = _mm512_set1_epi16(xb[2]);
    const __m512i x3 = _mm512_set1_epi16(xb[3]);
    const __m512i x4 = _mm512_set1_epi16(xb[4]);
    for (int g = 0; g < 4; g++) {
        const int off = g * 32;
        __m512i t = _mm512_mullo_epi16(_mm512_load_si512(g_digits[0] + off), x0);
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[1] + off), x1));
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[2] + off), x2));
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[3] + off), x3));
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[4] + off), x4));
        _mm512_store_si512(Tout + off, t);
    }
}

/* One 64-row chunk through one block's table:
 *   byte v -> sign-extend to int16 (VPMOVSXBW), |v| (VPABSW), lookup
 *   T[|v|] across 128 entries via two VPERMI2W (entries 0..63 and
 *   64..127) + mask blend (VPCMPUW + VPBLENDMW), then re-apply sign(v)
 *   with a masked negate (VPMOVW2M + masked VPSUBW; T[0] = 0 so v == 0
 *   contributes 0).  AVX-512 has no 512-bit VPSIGNW EVEX form, hence
 *   the mask-subtract.  Accumulates 64 int16 partials (32 rows/ZMM). */
static inline __attribute__((always_inline))
static void lut_step64(const int8_t *wp, __m512i t0, __m512i t1, __m512i t2, __m512i t3,
                __m512i c64, __m512i zero, __m512i *acc_lo, __m512i *acc_hi)
{
    const __m512i wa = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp)));
    const __m512i wb = _mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i *)(wp + 32)));
    const __m512i ia = _mm512_abs_epi16(wa);
    const __m512i ib = _mm512_abs_epi16(wb);

    __m512i la = _mm512_permutex2var_epi16(t0, ia, t1); /* entries 0..63   */
    __m512i ha = _mm512_permutex2var_epi16(t2, ia, t3); /* entries 64..127 */
    __m512i lb = _mm512_permutex2var_epi16(t0, ib, t1);
    __m512i hb = _mm512_permutex2var_epi16(t2, ib, t3);

    const __mmask32 ka = _mm512_cmplt_epu16_mask(ia, c64);
    const __mmask32 kb = _mm512_cmplt_epu16_mask(ib, c64);
    __m512i va = _mm512_mask_blend_epi16(ka, ha, la);
    __m512i vb = _mm512_mask_blend_epi16(kb, hb, lb);

    /* sign(v) * T[|v|]: negate where the signed word is negative. */
    const __mmask32 na = _mm512_movepi16_mask(wa);
    const __mmask32 nb = _mm512_movepi16_mask(wb);
    va = _mm512_mask_sub_epi16(va, na, zero, va);
    vb = _mm512_mask_sub_epi16(vb, nb, zero, vb);

    *acc_lo = _mm512_add_epi16(*acc_lo, va);
    *acc_hi = _mm512_add_epi16(*acc_hi, vb);
}

/* Flush 64 int16 per-row partials into the int32 accumulator buffer. */
static inline __attribute__((always_inline))
static void lut_flush64(__m512i lo, __m512i hi, int32_t *dst)
{
    const __m512i a0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(lo));
    const __m512i a1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(lo, 1));
    const __m512i a2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(hi));
    const __m512i a3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(hi, 1));
    _mm512_store_si512(dst +  0, _mm512_add_epi32(_mm512_load_si512(dst +  0), a0));
    _mm512_store_si512(dst + 16, _mm512_add_epi32(_mm512_load_si512(dst + 16), a1));
    _mm512_store_si512(dst + 32, _mm512_add_epi32(_mm512_load_si512(dst + 32), a2));
    _mm512_store_si512(dst + 48, _mm512_add_epi32(_mm512_load_si512(dst + 48), a3));
}

/* G blocks are grouped so their tables are built once into a small L1
 * buffer, and per-row int16 partials are summed over G blocks in int16
 * before being widened to int32.
 *   int16 safety: |T[v]| <= 5 * 128 = 640;  G * 640 = 20480 < 32767.    */
#define LUT_G 32

#define DEFINE_LUT_KERNEL(SUFFIX, R)                                               \
static void lut_mm_kernel_##SUFFIX(const lut_mat_t *W, const int8_t *x, int32_t *y,\
                                   lut_mm_ws_t *ws)                                \
{                                                                                  \
    const int M = W->M, K = W->K, Mpad = W->Mpad, nb = W->nblocks;                 \
    const int TL = W->trows;                                                       \
    lut_local_scratch sc;                                                          \
    if (lut_local_scratch_get(&sc, W, ws) != 0) return;                            \
    int16_t *x16 = sc.x16;                                                         \
    int32_t *acc = sc.acc;                                                         \
    int16_t *Tbuf = (int16_t *)sc.Tbuf;                                            \
    for (int i = 0; i < K; i++) x16[i] = (int16_t)x[i];                            \
    for (int i = K; i < W->Kpad; i++) x16[i] = 0;                                  \
    memset(acc, 0, (size_t)Mpad * 4u);                                             \
    const __m512i c64 = _mm512_set1_epi16(64);                                     \
    const __m512i zero = _mm512_setzero_si512();                                   \
    /* Only touch row chunks that contain at least one real row. */                \
    const int nchunks = (M + 63) / 64;                                             \
    const int rlimit = ((nchunks + (R) - 1) / (R)) * 64 * (R);                     \
    for (int b0 = 0; b0 < nb; b0 += LUT_G) {                                       \
        const int gc = (nb - b0 < LUT_G) ? (nb - b0) : LUT_G;                      \
        for (int g = 0; g < gc; g++)                                               \
            lut_build_table(x16 + 5 * (size_t)(b0 + g),                            \
                            Tbuf + (size_t)g * LUT_TABLE_STRIDE);                  \
        for (int r0 = 0; r0 < rlimit; r0 += 64 * (R)) {                            \
            __m512i lo[R], hi[R];                                                  \
            for (int j = 0; j < (R); j++) {                                        \
                lo[j] = _mm512_setzero_si512();                                    \
                hi[j] = _mm512_setzero_si512();                                    \
            }                                                                      \
            /* v1.22.0 tiled-only layout: base pointer of each 64-row chunk */     \
            const int8_t *basej[R];                                                \
            for (int j = 0; j < (R); j++) {                                        \
                const int rj = r0 + 64 * j;                                        \
                basej[j] = W->w + (size_t)b0 * (size_t)Mpad                        \
                         + (size_t)(rj / TL) * (size_t)TL * (size_t)gc             \
                         + (size_t)(rj % TL);                                      \
            }                                                                      \
            for (int g = 0; g < gc; g++) {                                         \
                const int16_t *T = Tbuf + (size_t)g * LUT_TABLE_STRIDE;            \
                const __m512i t0 = _mm512_load_si512(T + 0);                       \
                const __m512i t1 = _mm512_load_si512(T + 32);                      \
                const __m512i t2 = _mm512_load_si512(T + 64);                      \
                const __m512i t3 = _mm512_load_si512(T + 96);                      \
                for (int j = 0; j < (R); j++)                                      \
                    lut_step64(basej[j] + (size_t)g * (size_t)TL, t0, t1, t2,      \
                               t3, c64, zero, &lo[j], &hi[j]);                     \
            }                                                                      \
            for (int j = 0; j < (R); j++)                                          \
                lut_flush64(lo[j], hi[j], acc + r0 + 64 * j);                      \
        }                                                                          \
    }                                                                              \
    for (int r = 0; r < M; r++) y[r] = acc[r];                                     \
    lut_local_scratch_put(&sc, ws);                                                \
}
DEFINE_LUT_KERNEL(r64, 1)
DEFINE_LUT_KERNEL(r128, 2)
DEFINE_LUT_KERNEL(r256, 4)

static void lut_mm_avx512_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_kernel_r64 (W, x, y, NULL); }
static void lut_mm_avx512_r128(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_kernel_r128(W, x, y, NULL); }
static void lut_mm_avx512_r256(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_kernel_r256(W, x, y, NULL); }

static void lut_mm_avx512_ws(const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{
    lut_mm_init();
    if (W->M <= 128)      lut_mm_kernel_r64 (W, x, y, ws);
    else if (W->M <= 512) lut_mm_kernel_r128(W, x, y, ws);
    else                  lut_mm_kernel_r256(W, x, y, ws);
}

static void lut_mm_avx512(const lut_mat_t *W, const int8_t *x, int32_t *y)
{
    lut_mm_init();
    /* Row-block choice from the measured r64/r128/r256 sweep (RESULTS.md):
     * small M must not pay for padded 256-row chunks; large M wins with
     * 256-row blocking (one table load serves four 64-row chunks). */
    if (W->M <= 128)      lut_mm_kernel_r64 (W, x, y, NULL);
    else if (W->M <= 512) lut_mm_kernel_r128(W, x, y, NULL);
    else                  lut_mm_kernel_r256(W, x, y, NULL);
}

#else /* !(AVX512F && AVX512BW) */

static void lut_mm_avx512(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_ref(W, x, y); }
static void lut_mm_avx512_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_ref(W, x, y); }
static void lut_mm_avx512_r128(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_ref(W, x, y); }
static void lut_mm_avx512_r256(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_ref(W, x, y); }
static void lut_mm_avx512_ws(const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{ (void)ws; lut_mm_ref(W, x, y); }

#endif /* AVX512F && AVX512BW */

/* ------------------------------------------------------------------ */
/* AVX-512 VBMI byte-table mirror-LUT kernel (VPERMI2B)  — v0.2        */
/* ------------------------------------------------------------------ */
/* T[v] = sum_t d_t(v) * x_t is an int16 in [-640, 640].  Split it into
 *   Q[v] = (T[v] + 8) >> 4     (arithmetic)  in [-40, 40]
 *   R[v] = T[v] - 16*Q[v]                     in [-8, 7]
 * so T = 16*Q + R exactly and BOTH parts fit a signed byte, meaning the
 * sign flip (-Q, -R) is exact in byte lanes.
 * VPERMI2B selects from 128 bytes (two ZMM) in ONE instruction using the
 * low 7 bits of each index byte; |v| in [0,121] therefore addresses the
 * whole table with no range compare / blend.  Per 64 rows: 2 VPERMI2B
 * (was 4 VPERMI2W + 2 VPCMP + 2 VPBLENDMW per 64 rows). */
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)

#define LUT_G_B 32   /* Q table 128 B + R table 128 B per block -> 8 KiB Tbuf */

static inline __attribute__((always_inline))
static void lut_build_byte_tables(const int16_t *xb, int8_t *Qout, int8_t *Rout)
{
    const __m512i x0 = _mm512_set1_epi16(xb[0]);
    const __m512i x1 = _mm512_set1_epi16(xb[1]);
    const __m512i x2 = _mm512_set1_epi16(xb[2]);
    const __m512i x3 = _mm512_set1_epi16(xb[3]);
    const __m512i x4 = _mm512_set1_epi16(xb[4]);
    const __m512i eight = _mm512_set1_epi16(8);
    __m256i qh[4], rh[4];
    for (int g = 0; g < 4; g++) {
        const int off = g * 32;
        __m512i t = _mm512_mullo_epi16(_mm512_load_si512(g_digits[0] + off), x0);
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[1] + off), x1));
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[2] + off), x2));
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[3] + off), x3));
        t = _mm512_add_epi16(t, _mm512_mullo_epi16(_mm512_load_si512(g_digits[4] + off), x4));
        const __m512i q = _mm512_srai_epi16(_mm512_add_epi16(t, eight), 4);
        const __m512i r = _mm512_sub_epi16(t, _mm512_slli_epi16(q, 4));
        qh[g] = _mm512_cvtepi16_epi8(q);   /* VPMOVWB: 32 int16 -> 32 int8 */
        rh[g] = _mm512_cvtepi16_epi8(r);
    }
    const __m512i q0 = _mm512_inserti64x4(_mm512_castsi256_si512(qh[0]), qh[1], 1);
    const __m512i q1 = _mm512_inserti64x4(_mm512_castsi256_si512(qh[2]), qh[3], 1);
    const __m512i r0 = _mm512_inserti64x4(_mm512_castsi256_si512(rh[0]), rh[1], 1);
    const __m512i r1 = _mm512_inserti64x4(_mm512_castsi256_si512(rh[2]), rh[3], 1);
    _mm512_store_si512(Qout +  0, q0);
    _mm512_store_si512(Qout + 64, q1);
    _mm512_store_si512(Rout +  0, r0);
    _mm512_store_si512(Rout + 64, r1);
}

/* One 64-row chunk through one block's Q/R byte tables.  The signed
 * per-row Q and R bytes (each in [-40,40] resp. [-8,7]) are accumulated
 * in int8 lanes for LUT_ACC_BLOCKS blocks before widening: |3*40| = 120
 * and |3*8| = 24 both stay inside int8, so the byte adds are exact. */
#define LUT_ACC_BLOCKS 3

static inline __attribute__((always_inline))
static void lut_step64_b(const int8_t *wp,
                  __m512i tq0, __m512i tq1, __m512i tr0, __m512i tr1,
                  __m512i zero,
                  __m512i *bq, __m512i *br)
{
    const __m512i w = _mm512_load_si512((const void *)wp);
    const __m512i idx = _mm512_abs_epi8(w);               /* |v| in [0,121]    */
    __m512i q = _mm512_permutex2var_epi8(tq0, idx, tq1);  /* 128-entry Q table */
    __m512i r = _mm512_permutex2var_epi8(tr0, idx, tr1);  /* 128-entry R table */
    const __mmask64 neg = _mm512_movepi8_mask(w);         /* sign bit of v     */
    q = _mm512_mask_sub_epi8(q, neg, zero, q);            /* -Q where v < 0    */
    r = _mm512_mask_sub_epi8(r, neg, zero, r);
    *bq = _mm512_add_epi8(*bq, q);
    *br = _mm512_add_epi8(*br, r);
}

/* Widen the int8 partial sums (64 rows) to int16 and add to the Q/R
 * accumulators (one group of LUT_ACC_BLOCKS blocks per call). */
static inline __attribute__((always_inline))
static void lut_acc_bytes64(__m512i bq, __m512i br,
                     __m512i *qlo, __m512i *qhi, __m512i *rlo, __m512i *rhi)
{
    const __m512i ql = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(bq));
    const __m512i qh = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(bq, 1));
    const __m512i rl = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(br));
    const __m512i rh = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(br, 1));
    *qlo = _mm512_add_epi16(*qlo, ql);
    *qhi = _mm512_add_epi16(*qhi, qh);
    *rlo = _mm512_add_epi16(*rlo, rl);
    *rhi = _mm512_add_epi16(*rhi, rh);
}

/* Flush 64 int16 Q/R partials: acc += 16*Q + R (int32). */
static inline __attribute__((always_inline))
static void lut_flush64_b(__m512i qlo, __m512i qhi, __m512i rlo, __m512i rhi, int32_t *dst)
{
    const __m512i q0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(qlo));
    const __m512i q1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(qlo, 1));
    const __m512i q2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(qhi));
    const __m512i q3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(qhi, 1));
    const __m512i r0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(rlo));
    const __m512i r1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(rlo, 1));
    const __m512i r2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(rhi));
    const __m512i r3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(rhi, 1));
    _mm512_store_si512(dst +  0, _mm512_add_epi32(_mm512_load_si512(dst +  0),
                          _mm512_add_epi32(_mm512_slli_epi32(q0, 4), r0)));
    _mm512_store_si512(dst + 16, _mm512_add_epi32(_mm512_load_si512(dst + 16),
                          _mm512_add_epi32(_mm512_slli_epi32(q1, 4), r1)));
    _mm512_store_si512(dst + 32, _mm512_add_epi32(_mm512_load_si512(dst + 32),
                          _mm512_add_epi32(_mm512_slli_epi32(q2, 4), r2)));
    _mm512_store_si512(dst + 48, _mm512_add_epi32(_mm512_load_si512(dst + 48),
                          _mm512_add_epi32(_mm512_slli_epi32(q3, 4), r3)));
}

/* int16 safety (radix-16, v0.2): |Q| <= 40 and |R| <= 8 per block, so over
 * G = 32 blocks |sum Q| <= 1280 and |sum R| <= 256 (int16 max 32767). */
#define DEFINE_LUT_VBMI16_KERNEL(SUFFIX, R)                                      \
static void lut_mm_vbmi16_kernel_##SUFFIX(const lut_mat_t *W, const int8_t *x,   \
                                          int32_t *y, lut_mm_ws_t *ws)           \
{                                                                                \
    const int M = W->M, K = W->K, Mpad = W->Mpad, nb = W->nblocks;               \
    const int TL = W->trows;                                                     \
    lut_local_scratch sc;                                                        \
    if (lut_local_scratch_get(&sc, W, ws) != 0) return;                          \
    int16_t *x16 = sc.x16;                                                       \
    int32_t *acc = sc.acc;                                                       \
    int8_t  *Tbuf = sc.Tbuf;                                                     \
    for (int i = 0; i < K; i++) x16[i] = (int16_t)x[i];                          \
    for (int i = K; i < W->Kpad; i++) x16[i] = 0;                                \
    memset(acc, 0, (size_t)Mpad * 4u);                                           \
    const __m512i zero = _mm512_setzero_si512();                                 \
    const int nchunks = (M + 63) / 64;                                           \
    const int rlimit = ((nchunks + (R) - 1) / (R)) * 64 * (R);                   \
    for (int b0 = 0; b0 < nb; b0 += LUT_G_B) {                                   \
        const int gc = (nb - b0 < LUT_G_B) ? (nb - b0) : LUT_G_B;                \
        for (int g = 0; g < gc; g++)                                             \
            lut_build_byte_tables(x16 + 5 * (size_t)(b0 + g),                    \
                                  Tbuf + (size_t)g * 256u,                       \
                                  Tbuf + (size_t)g * 256u + 128u);               \
        for (int r0 = 0; r0 < rlimit; r0 += 64 * (R)) {                          \
            __m512i qlo[R], qhi[R], rlo[R], rhi[R];                              \
            for (int j = 0; j < (R); j++) {                                      \
                qlo[j] = _mm512_setzero_si512();                                 \
                qhi[j] = _mm512_setzero_si512();                                 \
                rlo[j] = _mm512_setzero_si512();                                 \
                rhi[j] = _mm512_setzero_si512();                                 \
            }                                                                    \
            const int8_t *basej[R];                                              \
            for (int j = 0; j < (R); j++) {                                      \
                const int rj = r0 + 64 * j;                                      \
                basej[j] = W->w + (size_t)b0 * (size_t)Mpad                      \
                         + (size_t)(rj / TL) * (size_t)TL * (size_t)gc           \
                         + (size_t)(rj % TL);                                    \
            }                                                                    \
            for (int g0 = 0; g0 < gc; g0 += LUT_ACC_BLOCKS) {                    \
                const int ge = (g0 + LUT_ACC_BLOCKS < gc)                        \
                             ? (g0 + LUT_ACC_BLOCKS) : gc;                       \
                __m512i bq[R], br[R];                                            \
                for (int j = 0; j < (R); j++) { bq[j] = zero; br[j] = zero; }    \
                for (int g = g0; g < ge; g++) {                                  \
                    const int8_t *T = Tbuf + (size_t)g * 256u;                   \
                    const __m512i tq0 = _mm512_load_si512(T +   0);              \
                    const __m512i tq1 = _mm512_load_si512(T +  64);              \
                    const __m512i tr0 = _mm512_load_si512(T + 128);              \
                    const __m512i tr1 = _mm512_load_si512(T + 192);              \
                    for (int j = 0; j < (R); j++)                                \
                        lut_step64_b(basej[j] + (size_t)g * (size_t)TL, tq0,     \
                                     tq1, tr0, tr1, zero, &bq[j], &br[j]);       \
                }                                                                \
                for (int j = 0; j < (R); j++)                                    \
                    lut_acc_bytes64(bq[j], br[j], &qlo[j], &qhi[j],              \
                                    &rlo[j], &rhi[j]);                           \
            }                                                                    \
            for (int j = 0; j < (R); j++)                                        \
                lut_flush64_b(qlo[j], qhi[j], rlo[j], rhi[j], acc + r0 + 64 * j);\
        }                                                                        \
    }                                                                            \
    for (int r = 0; r < M; r++) y[r] = acc[r];                                   \
    lut_local_scratch_put(&sc, ws);                                              \
}
DEFINE_LUT_VBMI16_KERNEL(r64, 1)
DEFINE_LUT_VBMI16_KERNEL(r128, 2)
DEFINE_LUT_VBMI16_KERNEL(r256, 4)

static void lut_mm_vbmi16_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi16_kernel_r64 (W, x, y, NULL); }
static void lut_mm_vbmi16_r128(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi16_kernel_r128(W, x, y, NULL); }
static void lut_mm_vbmi16_r256(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi16_kernel_r256(W, x, y, NULL); }

static void lut_mm_vbmi16(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi16_ws(W, x, y, NULL); }

static void lut_mm_vbmi16_ws(const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{
    lut_mm_init();
    /* Same row-block rule as the VPERMI2W kernel (RESULTS.md sweep). */
    if (W->M <= 128)      lut_mm_vbmi16_kernel_r64 (W, x, y, ws);
    else if (W->M <= 512) lut_mm_vbmi16_kernel_r128(W, x, y, ws);
    else                  lut_mm_vbmi16_kernel_r256(W, x, y, ws);
}

/* ==================================================================== */
/* v0.3 radix-32 VBMI kernel (VPERMI2B)                                 */
/* ==================================================================== */
/* T[v] = sum_t d_t(v) * x_t is int16 in [-640, 640].  Split it as
 *   Q[v] = (T[v] + 16) >> 5      (arithmetic)   in [-20, 20]
 *   R[v] = T[v] - 32*Q[v]                       in [-16, 15]     T = 32Q + R
 * Both fit signed bytes, so the sign flip is exact in byte lanes, AND the
 * int8 lane accumulation can run for 6 blocks before widening
 * (|6*20| = 120 <= 127, |6*(-16)| = 96, |6*15| = 90): v0.2's radix-16
 * split (Q in [-40,40]) only allowed 3 blocks.  After the int8 widen the
 * Q/R int16 parts are folded immediately into ONE int16 accumulator per
 * 64-row chunk (T16 = (Q16 << 5) + R16); |sum T| <= 32*640 = 20480 < 32767
 * over a 32-block group.  That halves the persistent accumulator registers
 * (2 ZMM per chunk instead of 4), which removes the 3 spills the v0.2 r256
 * kernel had, and cuts the widen work from 10 uops / 3 blocks to
 * 12 uops / 6 blocks per chunk. */
#define LUT_V3_G          32
#define LUT_V3_ACC        6
#define LUT_PF_NONE       0
#define LUT_PF_TILE       1   /* prefetch same block/chunk of next row tile (T1 -> L2) */
#define LUT_PF_BLOCK      2   /* prefetch block g+PFD at same r0 (T0)                  */

/* Loop-invariant vectors of the hierarchical build (8 permute indices +
 * masks), loaded once per 32-block group instead of once per block. */
typedef struct {
    __m512i iu[4], iw[4];
    __m512i mask31, sixteen;
} lut_build32_consts;

static inline __attribute__((always_inline))
static void lut_build32_consts_load(lut_build32_consts *c)
{
    for (int g = 0; g < 4; g++) {
        c->iu[g] = _mm512_load_si512(g_idxu[g]);
        c->iw[g] = _mm512_load_si512(g_idxw[g]);
    }
    c->mask31  = _mm512_set1_epi16(31);
    c->sixteen = _mm512_set1_epi16(16);
}

static inline __attribute__((always_inline))
static void lut_build_byte_tables32(const int16_t *xb, int8_t *Qout, int8_t *Rout,
                             const lut_build32_consts *bc)
{
    /* Hierarchical build: T_v = T_u[u-code(d0,d1,d2)] + T_w[w-code(d3,d4)].
     * T_u (+16 folded in) and T_w are 1-ZMM 32-lane tables; each 32-entry
     * group of T is 2 VPERMW + 1 add instead of 5 multiply-adds. */
    const __m512i x0 = _mm512_set1_epi16(xb[0]);
    const __m512i x1 = _mm512_set1_epi16(xb[1]);
    const __m512i x2 = _mm512_set1_epi16(xb[2]);
    const __m512i x3 = _mm512_set1_epi16(xb[3]);
    const __m512i x4 = _mm512_set1_epi16(xb[4]);
    __m512i tu = bc->sixteen;
    tu = _mm512_add_epi16(tu, _mm512_mullo_epi16(_mm512_load_si512(g_u32[0]), x0));
    tu = _mm512_add_epi16(tu, _mm512_mullo_epi16(_mm512_load_si512(g_u32[1]), x1));
    tu = _mm512_add_epi16(tu, _mm512_mullo_epi16(_mm512_load_si512(g_u32[2]), x2));
    __m512i tw = _mm512_mullo_epi16(_mm512_load_si512(g_w32[0]), x3);
    tw = _mm512_add_epi16(tw, _mm512_mullo_epi16(_mm512_load_si512(g_w32[1]), x4));
#pragma GCC unroll 4
    for (int g = 0; g < 4; g++) {
        const int off = g * 32;
        /* tp = T + 16 = 32*Q + (R + 16), R+16 in [0,31] */
        const __m512i tp = _mm512_add_epi16(_mm512_permutexvar_epi16(bc->iu[g], tu),
                                            _mm512_permutexvar_epi16(bc->iw[g], tw));
        const __m512i q = _mm512_srai_epi16(tp, 5);
        const __m512i r = _mm512_sub_epi16(_mm512_and_si512(tp, bc->mask31), bc->sixteen);
        /* VPMOVWB to memory: one instruction each (no separate store). */
        _mm512_mask_cvtepi16_storeu_epi8(Qout + off, (__mmask32)0xFFFFFFFFu, q);
        _mm512_mask_cvtepi16_storeu_epi8(Rout + off, (__mmask32)0xFFFFFFFFu, r);
    }
}

/* Widen one chunk's int8 Q/R byte sums (6 blocks) and fold into the single
 * int16 accumulator: t16 += (q16 << 5) + r16. */
static inline __attribute__((always_inline))
static void lut_acc_b32(__m512i bq, __m512i br, __m512i *tlo, __m512i *thi)
{
    const __m512i ql = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(bq));
    const __m512i qh = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(bq, 1));
    const __m512i rl = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(br));
    const __m512i rh = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(br, 1));
    *tlo = _mm512_add_epi16(*tlo, _mm512_add_epi16(_mm512_slli_epi16(ql, 5), rl));
    *thi = _mm512_add_epi16(*thi, _mm512_add_epi16(_mm512_slli_epi16(qh, 5), rh));
}

/* Flush 64 int16 T partials into the int32 accumulator: acc += T16. */
static inline __attribute__((always_inline))
static void lut_flush_t16(__m512i tlo, __m512i thi, int32_t *dst)
{
    const __m512i a0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(tlo));
    const __m512i a1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(tlo, 1));
    const __m512i a2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(thi));
    const __m512i a3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(thi, 1));
    _mm512_store_si512(dst +  0, _mm512_add_epi32(_mm512_load_si512(dst +  0), a0));
    _mm512_store_si512(dst + 16, _mm512_add_epi32(_mm512_load_si512(dst + 16), a1));
    _mm512_store_si512(dst + 32, _mm512_add_epi32(_mm512_load_si512(dst + 32), a2));
    _mm512_store_si512(dst + 48, _mm512_add_epi32(_mm512_load_si512(dst + 48), a3));
}

/* Kernel template:
 *   R    row-tile size in 64-row chunks (1 = 64 rows, 4 = 256 rows)
 *   ACC  blocks accumulated in int8 lanes before widening (<= 6 for radix 32)
 *   U    block-loop unroll factor
 *   PF   prefetch mode (LUT_PF_NONE / LUT_PF_TILE / LUT_PF_BLOCK(dist PFD))
 */
#define DEFINE_LUT_VBMI3_KERNEL(SUFFIX, R, ACC, U, PF, PFD)                    \
static void lut_mm_vbmi3_kernel_##SUFFIX(const lut_mat_t *W, const int8_t *x,  \
                                         int32_t *y, lut_mm_ws_t *ws)          \
{                                                                              \
    const int M = W->M, K = W->K, Mpad = W->Mpad, nb = W->nblocks;             \
    const int TL = W->trows;                                                   \
    lut_local_scratch sc;                                                      \
    if (lut_local_scratch_get(&sc, W, ws) != 0) return;                        \
    int16_t *x16 = sc.x16;                                                     \
    int32_t *acc = sc.acc;                                                     \
    int8_t  *Tbuf = sc.Tbuf;                                                   \
    for (int i = 0; i < K; i++) x16[i] = (int16_t)x[i];                        \
    for (int i = K; i < W->Kpad; i++) x16[i] = 0;                              \
    memset(acc, 0, (size_t)Mpad * 4u);                                         \
    const __m512i zero = _mm512_setzero_si512();                               \
    const int nchunks = (M + 63) / 64;                                         \
    const int rlimit = ((nchunks + (R) - 1) / (R)) * 64 * (R);                 \
    /* v1.22.0: the layout tile height TL = 64*lut_mm_auto_row_block(M). */    \
    /* The auto kernel's R equals TL/64 -> linear stream over W->w.  An  */    \
    /* explicit kernel with a different R still reads the same layout    */    \
    /* correctly through the per-chunk base pointers below.              */    \
    const int canon = (TL == 64 * (R));                                        \
    for (int b0 = 0; b0 < nb; b0 += LUT_V3_G) {                                \
        const int gc = (nb - b0 < LUT_V3_G) ? (nb - b0) : LUT_V3_G;            \
        { lut_build32_consts bc; lut_build32_consts_load(&bc);                 \
          for (int g = 0; g < gc; g++)                                         \
              lut_build_byte_tables32(x16 + 5 * (size_t)(b0 + g),              \
                                      Tbuf + (size_t)g * 256u,                 \
                                      Tbuf + (size_t)g * 256u + 128u, &bc); }  \
        for (int r0 = 0; r0 < rlimit; r0 += 64 * (R)) {                        \
            __m512i tlo[R], thi[R];                                            \
            for (int j = 0; j < (R); j++) { tlo[j] = zero; thi[j] = zero; }    \
            const int8_t *basej[R];                                            \
            for (int j = 0; j < (R); j++) {                                    \
                const int rj = r0 + 64 * j;                                    \
                basej[j] = W->w + (size_t)b0 * (size_t)Mpad                    \
                         + (size_t)(rj / TL) * (size_t)TL * (size_t)gc         \
                         + (size_t)(rj % TL);                                  \
            }                                                                  \
            const size_t wstride = (size_t)TL;                                 \
            const int next_tile = (r0 + 64 * (R) < rlimit);                    \
            const int64_t pf_add = (PF) == LUT_PF_TILE                         \
                ? (next_tile ? (int64_t)TL * (int64_t)gc                       \
                             : (int64_t)LUT_V3_G * (int64_t)Mpad               \
                               - (int64_t)r0 * (int64_t)gc)                    \
                : 0;                                                           \
            const int pf_ok = (PF) == LUT_PF_TILE                              \
                ? (canon && (next_tile || (b0 + LUT_V3_G < nb))) : 1;          \
            for (int g0 = 0; g0 < gc; g0 += (ACC)) {                           \
                const int ge = (g0 + (ACC) < gc) ? (g0 + (ACC)) : gc;          \
                __m512i bq[R], br[R];                                          \
                for (int j = 0; j < (R); j++) { bq[j] = zero; br[j] = zero; }  \
                int g = g0;                                                    \
                for (; g + (U) <= ge; g += (U)) {                              \
                    for (int u = 0; u < (U); u++) {                            \
                        const int gg = g + u;                                  \
                        const int8_t *T = Tbuf + (size_t)gg * 256u;            \
                        const __m512i tq0 = _mm512_load_si512(T +   0);        \
                        const __m512i tq1 = _mm512_load_si512(T +  64);        \
                        const __m512i tr0 = _mm512_load_si512(T + 128);        \
                        const __m512i tr1 = _mm512_load_si512(T + 192);        \
                        for (int j = 0; j < (R); j++) {                        \
                            const int8_t *bp = basej[j] + (size_t)gg * wstride;\
                            lut_step64_b(bp, tq0, tq1, tr0, tr1, zero,         \
                                         &bq[j], &br[j]);                      \
                            if ((PF) == LUT_PF_TILE) {                         \
                                if (pf_ok)                                     \
                                    _mm_prefetch((const char *)(bp + pf_add),  \
                                                 _MM_HINT_T1);                 \
                            } else if ((PF) == LUT_PF_BLOCK) {                 \
                                if (gg + (PFD) < gc)                           \
                                    _mm_prefetch((const char *)(bp +           \
                                        (int64_t)(PFD) * (int64_t)TL),         \
                                        _MM_HINT_T0);                          \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                }                                                              \
                for (; g < ge; g++) {                                          \
                    const int8_t *T = Tbuf + (size_t)g * 256u;                 \
                    const __m512i tq0 = _mm512_load_si512(T +   0);            \
                    const __m512i tq1 = _mm512_load_si512(T +  64);            \
                    const __m512i tr0 = _mm512_load_si512(T + 128);            \
                    const __m512i tr1 = _mm512_load_si512(T + 192);            \
                    for (int j = 0; j < (R); j++)                              \
                        lut_step64_b(basej[j] + (size_t)g * wstride, tq0, tq1, \
                                     tr0, tr1, zero, &bq[j], &br[j]);          \
                }                                                              \
                for (int j = 0; j < (R); j++)                                  \
                    lut_acc_b32(bq[j], br[j], &tlo[j], &thi[j]);               \
            }                                                                  \
            for (int j = 0; j < (R); j++)                                      \
                lut_flush_t16(tlo[j], thi[j], acc + r0 + 64 * j);              \
        }                                                                      \
    }                                                                          \
    for (int r = 0; r < M; r++) y[r] = acc[r];                                 \
    lut_local_scratch_put(&sc, ws);                                            \
}
DEFINE_LUT_VBMI3_KERNEL(r64,        1, 6, 1, LUT_PF_NONE,  0)
DEFINE_LUT_VBMI3_KERNEL(r128,       2, 6, 1, LUT_PF_NONE,  0)
DEFINE_LUT_VBMI3_KERNEL(r256,       4, 6, 1, LUT_PF_NONE,  0)
DEFINE_LUT_VBMI3_KERNEL(u2_r256,    4, 6, 2, LUT_PF_NONE,  0)
DEFINE_LUT_VBMI3_KERNEL(u4_r256,    4, 4, 4, LUT_PF_NONE,  0)
DEFINE_LUT_VBMI3_KERNEL(u6_r256,    4, 6, 6, LUT_PF_NONE,  0)
DEFINE_LUT_VBMI3_KERNEL(pf_r256,    4, 6, 2, LUT_PF_TILE,  0)
DEFINE_LUT_VBMI3_KERNEL(u4pf_r256,  4, 4, 4, LUT_PF_TILE,  0)
DEFINE_LUT_VBMI3_KERNEL(pfblk_r256, 4, 6, 2, LUT_PF_BLOCK, 8)
DEFINE_LUT_VBMI3_KERNEL(pf_r128,    2, 6, 2, LUT_PF_TILE,  0)
DEFINE_LUT_VBMI3_KERNEL(pf_r64,     1, 6, 2, LUT_PF_TILE,  0)

/* L2 size constant (kept from v1.20/v1.21; the tiled-only stream is now
 * always linear, so the auto route no longer needs a prefetch special case). */
#define LUT_L2_BYTES (1048576u)

/* Auto: row block by M (== the layout tile height trows = 64*R); the small
 * L1/L2-resident stream (<= ~512 KiB packed) uses the fully unrolled
 * 6-block loop (~2-3 % faster there), larger streams the U=1 loop. */
static void lut_mm_vbmi3_auto_impl(const lut_mat_t *W, const int8_t *x,
                                   int32_t *y, lut_mm_ws_t *ws)
{
    const int M = W->M;
    const int R = lut_mm_auto_row_block(M);
    const size_t nchunks = (size_t)((M + 63) / 64);
    const size_t stream = (size_t)W->nblocks * nchunks * 64u;
    lut_mm_init();
    if (R == 1)      lut_mm_vbmi3_kernel_r64 (W, x, y, ws);
    else if (R == 2) lut_mm_vbmi3_kernel_r128(W, x, y, ws);
    else if (stream <= (512u * 1024u)) lut_mm_vbmi3_kernel_u6_r256(W, x, y, ws);
    else                               lut_mm_vbmi3_kernel_r256   (W, x, y, ws);
}

static void lut_mm_vbmi_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_r64 (W, x, y, NULL); }
static void lut_mm_vbmi_r128(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_r128(W, x, y, NULL); }
static void lut_mm_vbmi_r256(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_r256(W, x, y, NULL); }
static void lut_mm_vbmi_u2_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_u2_r256   (W, x, y, NULL); }
static void lut_mm_vbmi_u4_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_u4_r256   (W, x, y, NULL); }
static void lut_mm_vbmi_u6_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_u6_r256   (W, x, y, NULL); }
static void lut_mm_vbmi_pf_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_pf_r256   (W, x, y, NULL); }
static void lut_mm_vbmi_u4pf_r256 (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_u4pf_r256 (W, x, y, NULL); }
static void lut_mm_vbmi_pfblk_r256(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_pfblk_r256(W, x, y, NULL); }
static void lut_mm_vbmi_pf_r128   (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_pf_r128   (W, x, y, NULL); }
static void lut_mm_vbmi_pf_r64    (const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_init(); lut_mm_vbmi3_kernel_pf_r64    (W, x, y, NULL); }

static void lut_mm_vbmi(const lut_mat_t *W, const int8_t *x, int32_t *y)
{ lut_mm_vbmi3_auto_impl(W, x, y, NULL); }

static void lut_mm_vbmi_ws(const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{ lut_mm_vbmi3_auto_impl(W, x, y, ws); }

#else /* !(AVX512F && AVX512BW && AVX512VBMI) */

static void lut_mm_vbmi16_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512_r64 (W, x, y); }
static void lut_mm_vbmi16_r128(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512_r128(W, x, y); }
static void lut_mm_vbmi16_r256(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512_r256(W, x, y); }
static void lut_mm_vbmi16     (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512     (W, x, y); }
static void lut_mm_vbmi16_ws  (const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{ lut_mm_avx512_ws(W, x, y, ws); }
static void lut_mm_vbmi_r64 (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512_r64 (W, x, y); }
static void lut_mm_vbmi_r128(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512_r128(W, x, y); }
static void lut_mm_vbmi_r256(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512_r256(W, x, y); }
static void lut_mm_vbmi_u2_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_u4_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_u6_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_pf_r256   (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_u4pf_r256 (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_pfblk_r256(const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_pf_r128   (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi_pf_r64    (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512(W, x, y); }
static void lut_mm_vbmi     (const lut_mat_t *W, const int8_t *x, int32_t *y) { lut_mm_avx512     (W, x, y); }
static void lut_mm_vbmi_ws  (const lut_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{ lut_mm_avx512_ws(W, x, y, ws); }

#endif /* AVX512F && AVX512BW && AVX512VBMI */

/* ------------------------------------------------------------------ */
/* VPDPBUSD unsigned-bias baseline (AVX-512 VNNI)                      */
/* ------------------------------------------------------------------ */
#if defined(__AVX512F__) && defined(__AVX512VNNI__)

static void vpdpbusd_dense_impl(const dense_mat_t *W, const int8_t *x, int32_t *y,
                                lut_mm_ws_t *ws)
{
    const int M = W->M, K = W->K, Kpad = W->Kpad;
    uint8_t *xu;
    if (ws) {
        if ((ws->ucap < (size_t)Kpad || !ws->xu) &&
            ws_need((void **)&ws->xu, &ws->ucap, (size_t)Kpad) != 0) return;
        xu = ws->xu;
    } else {
        xu = (uint8_t *)aligned_alloc64((size_t)Kpad);
        if (!xu) return;
    }
    /* Exact unsigned bias: -128 + 128 = 0 ... +127 + 128 = 255 (u8 range). */
    for (int i = 0; i < K; i++) xu[i] = (uint8_t)((int)x[i] + 128);
    for (int i = K; i < Kpad; i++) xu[i] = 0;
    for (int r = 0; r < M; r++) {
        const int8_t *wrow = W->w + (size_t)r * (size_t)Kpad;
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < Kpad; k += 64) {
            const __m512i a = _mm512_load_si512(xu + k);
            const __m512i b = _mm512_load_si512(wrow + k);
            acc = _mm512_dpbusd_epi32(acc, a, b);
        }
        const int32_t s = _mm512_reduce_add_epi32(acc);
        y[r] = s - 128 * W->rowsum[r];
    }
    if (!ws) free(xu);
}

static void vpdpbusd_dense(const dense_mat_t *W, const int8_t *x, int32_t *y)
{ vpdpbusd_dense_impl(W, x, y, NULL); }

static void vpdpbusd_dense_ws(const dense_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{ vpdpbusd_dense_impl(W, x, y, ws); }

static void vpdpbusd_i2(const i2_mat_t *W2, dense_mat_t *scratch,
                 const int8_t *x, int32_t *y)
{
    i2_decode_to_dense(W2, scratch);
    vpdpbusd_dense(scratch, x, y);
}

#else

static void vpdpbusd_dense(const dense_mat_t *W, const int8_t *x, int32_t *y)
{
    const int M = W->M, K = W->K, Kpad = W->Kpad;
    (void)Kpad;
    for (int r = 0; r < M; r++) {
        const int8_t *wrow = W->w + (size_t)r * (size_t)Kpad;
        int32_t s = 0;
        for (int k = 0; k < K; k++) s += (int32_t)wrow[k] * (int32_t)x[k];
        y[r] = s;
    }
}

static void vpdpbusd_dense_ws(const dense_mat_t *W, const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{ (void)ws; vpdpbusd_dense(W, x, y); }

static void vpdpbusd_i2(const i2_mat_t *W2, dense_mat_t *scratch,
                 const int8_t *x, int32_t *y)
{
    i2_decode_to_dense(W2, scratch);
    vpdpbusd_dense(scratch, x, y);
}

#endif

/* ------------------------------------------------------------------ */
/* Runtime probes (CPUID leaf 7 + XCR0 OS state; independent of any    */
/* compiler builtin, which returned 0 for every feature on this host).  */
/* ------------------------------------------------------------------ */
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <cpuid.h>

static int os_zmm_enabled(void)
{
    unsigned eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    /* XMM (bit1) | YMM (bit2) | opmask (bit5) | ZMM_hi256 (bit6) | Hi16_ZMM (bit7) */
    return (eax & 0xE6u) == 0xE6u;
}

static int cpuid_leaf7_has(int reg, int bit)
{
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    unsigned v = (reg == 0) ? a : (reg == 1 ? b : (reg == 2 ? c : d));
    return (int)((v >> bit) & 1u);
}
#endif

/* Feature probes are cached: CPUID is a serializing instruction (a few
 * hundred ns, more under a VM), which would dominate a dispatcher call. */
static int lut_mm_have_avx512bw(void)
{
    static int cached = -1;
    if (cached >= 0) return cached;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    /* CPUID.(EAX=7,ECX=0):EBX.bit16 = AVX512F, EBX.bit30 = AVX512BW */
    cached = (cpuid_leaf7_has(1, 16) && cpuid_leaf7_has(1, 30)) ? os_zmm_enabled() : 0;
#else
    cached = 0;
#endif
    return cached;
}

static int lut_mm_have_avx512vnni(void)
{
    static int cached = -1;
    if (cached >= 0) return cached;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    /* CPUID.(EAX=7,ECX=0):ECX.bit11 = AVX512VNNI */
    cached = cpuid_leaf7_has(2, 11) ? os_zmm_enabled() : 0;
#else
    cached = 0;
#endif
    return cached;
}

static int lut_mm_have_avx512vbmi(void)
{
    static int cached = -1;
    if (cached >= 0) return cached;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    /* CPUID.(EAX=7,ECX=0):ECX.bit1 = AVX512VBMI */
    cached = cpuid_leaf7_has(2, 1) ? os_zmm_enabled() : 0;
#else
    cached = 0;
#endif
    return cached;
}

/* ------------------------------------------------------------------ */
/* Roofline auto-dispatch                                              */
/* ------------------------------------------------------------------ */
/* Cost-model constants fitted against the measured min-of-9 ns of
 * `bench` on this host (AMD EPYC 9R45, 4 vCPU; fit residuals <= ~10 %,
 * see RESULTS.md).  The LUT is modelled as
 *
 *   t_lut = nb * build
 *         + nb * chunks_proc * chunk(tier)
 *         + (nb/G) * chunks_proc * flush + fixed
 *
 * where `tier` is L2-resident (packed stream <= 1 MiB) or spilled, and
 * the dense VPDPBUSD path as
 *
 *   t_dense = max(2*M*K / peak_gops,  M*Kpad / bw(tier)) + fixed
 *
 * with an L2-bandwidth tier when the dense matrix fits in 1 MiB L2 and a
 * DRAM/L3 tier above it.  Numbers are exposed by lut_mm_auto_predict(). */
typedef struct {
    double build_ns_per_block; /* mirror table build per 5-column block        */
    double chunk_ns_l2;        /* 64-row chunk per block, packed <= 1 MiB      */
    double chunk_ns_spill;     /* 64-row chunk per block, packed > 1 MiB       */
    double flush_ns_per_chunk; /* int16->int32 flush, per 64-row chunk per G   */
    double fixed_ns;           /* alloc / x16 widen / setup per call            */
} lut_cost_t;

/* VPERMI2B byte-table kernel v0.3 (radix-32, acc 6, combined int16 T) on a
 * tiled packed matrix (linear stream).  Fitted to this host's min-of-15
 * A/B numbers (see RESULTS.md v0.3 fit table): build 3.1 ns/block,
 * stream 0.84 ns/chunk-block inside L2 / 0.90 ns spilled, fixed 60 ns. */
static const lut_cost_t k_cost_vbmi = { 3.10, 0.84, 0.90, 0.06, 60.0 };
/* VPERMI2W word-table kernel (fallback when VBMI is unavailable; approx). */
static const lut_cost_t k_cost_bw   = { 3.50, 1.30, 1.55, 0.06, 40.0 };

static const double k_dense_peak_gops    = 380.0;   /* VPDPBUSD compute peak (L2-fit) */
static const double k_dense_bw_l2_gbps   = 190.0;   /* dense <= 512 KiB               */
static const double k_dense_bw_mid_gbps  = 150.0;   /* dense <= 1.5 MiB (L2 edge)     */
static const double k_dense_bw_l3_gbps   = 105.0;   /* dense <= 6 MiB                 */
static const double k_dense_bw_dram_gbps =  88.0;   /* dense > 6 MiB                  */
static const double k_dense_fixed_ns     =  70.0;   /* xu build + reduce + alloc      */
static const double k_lut_packed_l2_bytes = 1048576.0; /* packed stream <= L2     */

static int cost_model_usable(void)
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
    return lut_mm_have_avx512bw();
#else
    return 0;
#endif
}

static int vbmi_usable(void)
{
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
    return lut_mm_have_avx512vbmi();
#else
    return 0;
#endif
}

static int vnni_usable(void)
{
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    return lut_mm_have_avx512vnni();
#else
    return 0;
#endif
}

static void predict_with(const lut_cost_t *cp, int M, int K,
                         double *lut_ns, double *dense_ns)
{
    const int nb = (K + LUT_TRITS_PER_BYTE - 1) / LUT_TRITS_PER_BYTE;
    const int nchunks = (M + 63) / 64;
    const int Kpad = (K + 63) / 64 * 64;
    /* Row-block R chosen by the LUT auto entry (matches its rule). */
    const int R = (M <= 128) ? 1 : (M <= 512 ? 2 : 4);
    const int chunks_proc = ((nchunks + R - 1) / R) * R;
    const int G = 32; /* both kernels flush per 32 blocks (LUT_G / LUT_G_B) */
    const double packed_stream = (double)nb * (double)chunks_proc * 64.0;
    const double chunk_ns = (packed_stream <= k_lut_packed_l2_bytes)
                          ? cp->chunk_ns_l2 : cp->chunk_ns_spill;
    const double build  = (double)nb * cp->build_ns_per_block;
    const double stream = (double)nb * (double)chunks_proc * chunk_ns;
    const double flush  = (double)((nb + G - 1) / G) * (double)chunks_proc * cp->flush_ns_per_chunk;
    *lut_ns = build + stream + flush + cp->fixed_ns;

    const double ops   = 2.0 * (double)M * (double)K;
    const double bytes = (double)M * (double)Kpad;
    const double bw = (bytes <= 524288.0)   ? k_dense_bw_l2_gbps
                    : (bytes <= 1572864.0)  ? k_dense_bw_mid_gbps
                    : (bytes <= 6291456.0)  ? k_dense_bw_l3_gbps
                    :                         k_dense_bw_dram_gbps;
    const double tc    = ops / k_dense_peak_gops;
    const double tm    = bytes / bw;
    *dense_ns = ((tc > tm) ? tc : tm) + k_dense_fixed_ns;
}

static int lut_mm_auto_predict(int M, int K, double *lut_ns, double *dense_ns)
{
    if (M <= 0 || K <= 0) return 0;
    if (!cost_model_usable()) return 0;
    const lut_cost_t *cp = vbmi_usable() ? &k_cost_vbmi : &k_cost_bw;
    predict_with(cp, M, K, lut_ns, dense_ns);
    return 1;
}

static lut_mm_path_t lut_mm_auto_pick(int M, int K)
{
    if (M <= 0 || K <= 0) return LUT_MM_PATH_SCALAR;
    const int have_vbmi = vbmi_usable();
    const int have_lut = cost_model_usable(); /* vpermi2w needs F+BW */
    const int have_dense = vnni_usable();
    if (!have_lut && !have_dense) return LUT_MM_PATH_SCALAR;
    if (!have_dense) return have_vbmi ? LUT_MM_PATH_LUT_VBMI : LUT_MM_PATH_LUT_BW;
    if (!have_lut) return LUT_MM_PATH_DENSE;
    const lut_cost_t *cp = have_vbmi ? &k_cost_vbmi : &k_cost_bw;
    double lut_ns, dense_ns;
    predict_with(cp, M, K, &lut_ns, &dense_ns);
    if (lut_ns < dense_ns)
        return have_vbmi ? LUT_MM_PATH_LUT_VBMI : LUT_MM_PATH_LUT_BW;
    return LUT_MM_PATH_DENSE;
}

static void lut_mm_auto(const lut_mat_t *L, const dense_mat_t *D,
                 const int8_t *x, int32_t *y)
{
    if (!L && !D) return;
    if (!L || !D) {
        /* Only one container supplied: force that path. */
        if (L) {
            if (vbmi_usable()) lut_mm_vbmi(L, x, y);
            else lut_mm_avx512(L, x, y);
        } else {
            vpdpbusd_dense(D, x, y);
        }
        return;
    }
    switch (lut_mm_auto_pick(L->M, L->K)) {
        case LUT_MM_PATH_DENSE:    vpdpbusd_dense(D, x, y); break;
        case LUT_MM_PATH_LUT_VBMI: lut_mm_vbmi(L, x, y);    break;
        case LUT_MM_PATH_LUT_BW:   lut_mm_avx512(L, x, y);  break;
        default:
            if (vbmi_usable()) lut_mm_vbmi(L, x, y);
            else lut_mm_avx512(L, x, y);
            break;
    }
}

static void lut_mm_auto_ws(const lut_mat_t *L, const dense_mat_t *D,
                    const int8_t *x, int32_t *y, lut_mm_ws_t *ws)
{
    if (!L && !D) return;
    if (!L || !D) {
        if (L) {
            if (vbmi_usable()) lut_mm_vbmi_ws(L, x, y, ws);
            else lut_mm_avx512_ws(L, x, y, ws);
        } else {
            vpdpbusd_dense_ws(D, x, y, ws);
        }
        return;
    }
    switch (lut_mm_auto_pick(L->M, L->K)) {
        case LUT_MM_PATH_DENSE:    vpdpbusd_dense_ws(D, x, y, ws); break;
        case LUT_MM_PATH_LUT_VBMI: lut_mm_vbmi_ws(L, x, y, ws);    break;
        case LUT_MM_PATH_LUT_BW:   lut_mm_avx512_ws(L, x, y, ws);  break;
        default:
            if (vbmi_usable()) lut_mm_vbmi_ws(L, x, y, ws);
            else lut_mm_avx512_ws(L, x, y, ws);
            break;
    }
}

/* ------------------------------------------------------------------ */
/* v0.3: fused INT8 activation quantizer + E2E f32 pipeline            */
/* ------------------------------------------------------------------ */
/* Round half away from zero + clamp to [-127, 127]: the same convention
 * as Kerna's kerna_q8_round (runtime/kerna.h), so the lab's e2e numbers
 * match what Kerna's int8 path would pay for activations. */
static int8_t lut_q8_round_haz(float v)
{
    if (v >= 127.0f) return 127;
    if (v <= -127.0f) return -127;
    return (int8_t)(v >= 0.0f ? (int)(v + 0.5f) : (int)(v - 0.5f));
}

static float lut_f32_abs(float a)
{
    uint32_t b;
    memcpy(&b, &a, 4);
    b &= 0x7FFFFFFFu;
    memcpy(&a, &b, 4);
    return a;
}

static void lut_mm_quant_row_scalar(const float *x, int K, int8_t *q, int Kpad, float *scale)
{
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = lut_f32_abs(x[k]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 127.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    for (int k = 0; k < K; k++) q[k] = lut_q8_round_haz(x[k] * inv);
    for (int k = K; k < Kpad; k++) q[k] = 0;
    *scale = sc;
}

static void lut_mm_quant_f32_to_i8(const float *x, int K, int8_t *q, int Kpad, float *scale)
{
#if defined(__AVX512F__)
    if (lut_mm_have_avx512bw()) {
        const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 vmax = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            const __m512 v = _mm512_loadu_ps(x + k);
            const __m512i a = _mm512_and_si512(_mm512_castps_si512(v), absmask);
            vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(a));
        }
        float amax = _mm512_reduce_max_ps(vmax);
        for (; k < K; k++) {
            float a = lut_f32_abs(x[k]);
            if (a > amax) amax = a;
        }
        const float sc = amax / 127.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i halfbits = _mm512_set1_epi32(0x3F000000);   /* 0.5f */
        const __m512i signmask = _mm512_set1_epi32((int)0x80000000u);
        const __m512i vlo = _mm512_set1_epi32(-127);
        const __m512i vhi = _mm512_set1_epi32(127);
        k = 0;
        for (; k + 16 <= K; k += 16) {
            const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + k), vinv);
            /* round half away from zero: add copysign(0.5, v), truncate. */
            const __m512i sv = _mm512_castps_si512(v);
            const __m512i h = _mm512_or_si512(_mm512_and_si512(sv, signmask), halfbits);
            __m512i n = _mm512_cvttps_epi32(_mm512_add_ps(v, _mm512_castsi512_ps(h)));
            n = _mm512_max_epi32(n, vlo);
            n = _mm512_min_epi32(n, vhi);
            _mm_storeu_si128((__m128i *)(q + k), _mm512_cvtepi32_epi8(n));
        }
        for (; k < K; k++) q[k] = lut_q8_round_haz(x[k] * inv);
        for (int i = K; i < Kpad; i++) q[i] = 0;
        *scale = sc;
        return;
    }
#endif
    lut_mm_quant_row_scalar(x, K, q, Kpad, scale);
}

static void lut_mm_quant_rows_f32_to_i8(const float *X, int T, int K, int8_t *q,
                                 int Kpad, float *scale)
{
    for (int t = 0; t < T; t++)
        lut_mm_quant_f32_to_i8(X + (size_t)t * (size_t)K, K,
                               q + (size_t)t * (size_t)Kpad, Kpad, scale + t);
}

/* Ternary rounding shared by G-search and maxabs RTN: equivalent to
 * torch.clamp(torch.round(w / s), -1, 1) (round-half-to-even): a value is
 * +-1 iff |w/s| > 0.5.  Ratio is taken in double for a compiler-/fast-math-
 * independent 0.5 comparison (w and s are exact doubles). */
static inline int8_t lut_5trit_round(double x)
{
    return (int8_t)((x > 0.5) ? 1 : ((x < -0.5) ? -1 : 0));
}

/* Best candidate index (0..30 -> g = idx - 15) for row w[0..K-1]; returns the
 * clamped amax.  Row SSE is accumulated in double. */
static float lut_5trit_gsearch_best(const float *w, int K, int *best_idx)
{
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        const float a = lut_f32_abs(w[k]);
        if (a > amax) amax = a;
    }
    if (!(amax >= 1.0e-12f)) amax = 1.0e-12f;
    int bi = 0;
#if defined(__AVX512F__)
    /* v1.38.0: vectorise ACROSS the 16 active candidates (two __m512d lanes:
     * idx 0..7 and 8..15) instead of across k.  Each lane still accumulates
     * k = 0,1,...,K-1 sequentially in double in the same order as the scalar
     * loop, and the candidate scale sd = (double)(float)(amax*fac[idx]) and the
     * double quotient w[k]/sd are the same IEEE-754 operations -> the SSE of
     * every candidate is bit-identical to the scalar loop, so the first
     * strictly-smallest candidate (`mse < best`) is identical too
     * (tests/test_v138_idelta.c: 10,000 mixed rows vs the scalar reference ->
     * 0 index mismatches; paired median x1.661 vs the v1.37.0 scalar loop at
     * the harness -O3 -march=native -ffast-math flags; LUT_5TRIT_GSEARCH_ACTIVE
     * must stay 16). */
    if (lut_mm_have_avx512bw() && LUT_5TRIT_GSEARCH_ACTIVE == 16) {
        const __m512 vamax = _mm512_set1_ps(amax);
        const __m512 vfac0 = _mm512_loadu_ps(lut_5trit_gsearch_fac + 0);
        const __m512 vfac1 = _mm512_loadu_ps(lut_5trit_gsearch_fac + 8);
        const __m512d sd0 = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_mul_ps(vamax, vfac0)));
        const __m512d sd1 = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_mul_ps(vamax, vfac1)));
        const __m512d vone  = _mm512_set1_pd(1.0);
        const __m512d vneg  = _mm512_set1_pd(-1.0);
        __m512d mse0 = _mm512_setzero_pd();
        __m512d mse1 = _mm512_setzero_pd();
        for (int k = 0; k < K; k++) {
            const __m512d wk = _mm512_set1_pd((double)w[k]);
            const __m512d r0 = _mm512_div_pd(wk, sd0);
            const __m512d r1 = _mm512_div_pd(wk, sd1);
            /* lut_5trit_round(r) = clamp(round_half_even(r), -1, 1) for every
             * finite r (0.5 -> 0, -0.5 -> 0, 1.5 -> 2 -> 1, ...): one
             * vrndscalepd + min/max instead of 2 compares + 2 blends. */
            const __m512d q0 = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(r0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vneg), vone);
            const __m512d q1 = _mm512_min_pd(_mm512_max_pd(_mm512_roundscale_pd(r1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vneg), vone);
            const __m512d e0 = _mm512_sub_pd(wk, _mm512_mul_pd(q0, sd0));
            const __m512d e1 = _mm512_sub_pd(wk, _mm512_mul_pd(q1, sd1));
            mse0 = _mm512_add_pd(mse0, _mm512_mul_pd(e0, e0));
            mse1 = _mm512_add_pd(mse1, _mm512_mul_pd(e1, e1));
        }
        double mm[16];
        _mm512_storeu_pd(mm, mse0);
        _mm512_storeu_pd(mm + 8, mse1);
        double best = 0.0;
        for (int idx = 0; idx < 16; idx++) {
            if (idx == 0 || mm[idx] < best) { best = mm[idx]; bi = idx; }
        }
        *best_idx = bi;
        return amax;
    }
#endif
    double best = 0.0;
    /* v1.37.0: mathematically dominated g > 0 candidates are skipped (proof
     * above LUT_5TRIT_GSEARCH_ACTIVE); indices 0..15 are g = -15..0. */
    for (int idx = 0; idx < LUT_5TRIT_GSEARCH_ACTIVE; idx++) {
        const float sf = amax * lut_5trit_gsearch_fac[idx];
        const double sd = (double)sf;
        double mse = 0.0;
        for (int k = 0; k < K; k++) {
            const double q = (double)lut_5trit_round((double)w[k] / sd);
            const double e = (double)w[k] - q * sd;
            mse += e * e;
        }
        if (idx == 0 || mse < best) { best = mse; bi = idx; }
    }
    *best_idx = bi;
    return amax;
}

/* Quantize one row (K floats) with G-search: trits[0..K-1] in {-1,0,+1} and
 * returns the chosen per-row fp32 scale. */
static float kerna_quant_5trit_gsearch(const float *w, int K, int8_t *trits)
{
    if (!w || !trits || K <= 0) return 0.0f;
    int bi = 0;
    const float amax = lut_5trit_gsearch_best(w, K, &bi);
    const float s = amax * lut_5trit_gsearch_fac[bi];
    for (int k = 0; k < K; k++)
        trits[k] = lut_5trit_round((double)w[k] / (double)s);
    return s;
}

/* Baseline: maxabs RTN 5-trit quantizer (R37 `quant_kerna_5trit`), same
 * ternary rounding and clamped scale (s = amax, 1e-12 floor). */
static float kerna_quant_5trit_rtn(const float *w, int K, int8_t *trits)
{
    if (!w || !trits || K <= 0) return 0.0f;
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        const float a = lut_f32_abs(w[k]);
        if (a > amax) amax = a;
    }
    if (!(amax >= 1.0e-12f)) amax = 1.0e-12f;
    for (int k = 0; k < K; k++)
        trits[k] = lut_5trit_round((double)w[k] / (double)amax);
    return amax;
}

/* Row-major M x K f32 matrix -> trits [M*K] + per-row fp32 scales [M]. */
static void kerna_quant_5trit_gsearch_rows(const float *W, int M, int K,
                                           int8_t *trits, float *wscale)
{
    if (!W || !trits || !wscale || M <= 0 || K <= 0) return;
    for (int r = 0; r < M; r++)
        wscale[r] = kerna_quant_5trit_gsearch(W + (size_t)r * (size_t)K, K,
                                              trits + (size_t)r * (size_t)K);
}

/* Quantize one row with G-search and pack it directly into the lut_mm
 * balanced-ternary byte format: nblocks = ceil(K/5) signed bytes in
 * [-121,121] (same codewords lut_mat_build stores; uint8 storage = v + 121
 * in [0,242], 243/243 bijection).  Columns K..Kpad-1 are ZERO trits (do not
 * affect the dequantised value).  Returns 0 on success, -1 on bad args. */
static int kerna_lut_gsearch_pack_row(const float *w, int K, int8_t *packed,
                                      float *scale_out)
{
    if (!w || !packed || K <= 0) return -1;
    int bi = 0;
    const float amax = lut_5trit_gsearch_best(w, K, &bi);
    const float s = amax * lut_5trit_gsearch_fac[bi];
    const int nb = (K + LUT_TRITS_PER_BYTE - 1) / LUT_TRITS_PER_BYTE;
    for (int b = 0; b < nb; b++) {
        int8_t w5[5] = {0, 0, 0, 0, 0};
        for (int t = 0; t < LUT_TRITS_PER_BYTE; t++) {
            const int k = b * LUT_TRITS_PER_BYTE + t;
            if (k < K) w5[t] = lut_5trit_round((double)w[k] / (double)s);
        }
        packed[b] = lut_encode_trits(w5);
    }
    if (scale_out) *scale_out = s;
    return 0;
}

/* Full matrix helper: G-search quantize + pack an M x K row-major f32 matrix
 * (M = output channels = lut_mat_t rows) into the tiled 1.600 b/w container
 * `L` plus wscale[M].  Returns lut_mat_build_tiled's rc (0 ok, -1 fail). */
static int kerna_lut_gsearch_build(lut_mat_t *L, const float *W, int M, int K,
                                   float *wscale)
{
    if (!L || !W || !wscale || M <= 0 || K <= 0) return -1;
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    if (!trits) return -1;
    for (int r = 0; r < M; r++)
        wscale[r] = kerna_quant_5trit_gsearch(W + (size_t)r * (size_t)K, K,
                                              trits + (size_t)r * (size_t)K);
    const int rc = lut_mat_build_tiled(L, trits, M, K);
    free(trits);
    return rc;
}

/* ------------------------------------------------------------------ */
/* v1.38.0 (R43): I + Δ (`trit5_g_idelta`) — implicit block-identity   */
/* base, 0 stored bits.                                                */
/* ------------------------------------------------------------------ */
/* Row form (mirrors the R43 Kerna-Core v1.1 `rule_bank` W = [N rows, K cols],
 * N = b*K): row r is a length-K channel whose implicit base has a single 1 at
 * position diag = r % K (base = [I_K; I_K; ...] stacked vertically in this row
 * orientation).  Only Δ = w − e_diag is G-search 5-trit quantized into the
 * SAME packed container and per-column fp32 scale as trit5_g (0 extra bits:
 * ceil(K/5)*Mpad + 4*N bytes).  `kerna_lut_gsearch_idelta_build` therefore
 * takes the R43 rule_bank tensor `[4*d, d]` (or its transpose's columns) as-is.
 * The base term is added exactly at inference by `lut_mm_idelta_add_base`:
 * for the runtime weight w [K, N] (K inner dim, N output cols), B[k][j] = 1
 * iff k == (j % K), so (x @ B)[t][j] = x[t][j % K]. */
static float kerna_quant_5trit_gsearch_idelta(const float *w, int K, int diag,
                                              int8_t *trits)
{
    if (!w || !trits || K <= 0) return 0.0f;
    float *d = (float *)malloc(sizeof(float) * (size_t)K);
    if (!d) return 0.0f;
    for (int k = 0; k < K; k++) d[k] = w[k];
    if (diag >= 0 && diag < K) d[diag] -= 1.0f;          /* Δ = W − B (f32) */
    const float s = kerna_quant_5trit_gsearch(d, K, trits);
    free(d);
    return s;
}

static int kerna_lut_gsearch_idelta_pack_row(const float *w, int K, int diag,
                                             int8_t *packed, float *scale_out)
{
    if (!w || !packed || K <= 0) return -1;
    float *d = (float *)malloc(sizeof(float) * (size_t)K);
    if (!d) return -1;
    for (int k = 0; k < K; k++) d[k] = w[k];
    if (diag >= 0 && diag < K) d[diag] -= 1.0f;
    const int rc = kerna_lut_gsearch_pack_row(d, K, packed, scale_out);
    free(d);
    return rc;
}

/* Full matrix helper in the row direction (M = output channels = N = b*K rows,
 * each a length-K vector; row r's implicit base 1 sits at column r % K).
 * Returns lut_mat_build_tiled's rc (0 ok, -1 bad args/alloc). */
static int kerna_lut_gsearch_idelta_build(lut_mat_t *L, const float *W, int M,
                                          int K, float *wscale)
{
    if (!L || !W || !wscale || M <= 0 || K <= 0) return -1;
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    if (!trits) return -1;
    for (int r = 0; r < M; r++)
        wscale[r] = kerna_quant_5trit_gsearch_idelta(W + (size_t)r * (size_t)K, K,
                                                     lut_5trit_idelta_diag(K, r),
                                                     trits + (size_t)r * (size_t)K);
    const int rc = lut_mat_build_tiled(L, trits, M, K);
    free(trits);
    return rc;
}

/* ------------------------------------------------------------------ */
/* v1.39.0: opt-in fp16 column scales (R43 lab 3,840 B rule_bank figure) */
/* ------------------------------------------------------------------ */
/* IEEE-754 binary16 round-to-nearest-even (ties to even).  Unlike a bare
 * float->half cast this SATURATES finite overflow (|f| >= 65504 -> +-65504,
 * never +-Inf) and never produces a NaN from a finite input, so a huge
 * column scale can never turn the dequant multiply into inf*0 = NaN. */
static inline uint16_t lut_f16_from_f32(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);  /* NaN -> quiet NaN */
    if (ax >= 0x477FE000u) return (uint16_t)(sign | 0x7BFFu); /* >= 65504 (incl. +-Inf) -> max finite */
    const int e = (int)(ax >> 23) - 127;
    const uint32_t m = ax & 0x007FFFFFu;
    uint32_t h;
    if (e > -15) {
        int he = e + 15;
        uint32_t hm = m >> 13;
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            hm++;
            if (hm == 0x400u) { hm = 0; he++; }
        }
        h = ((uint32_t)he << 10) | hm;
    } else {
        /* subnormal half (or rounds to zero): 24-bit significand, RNE */
        const uint32_t m2 = m | 0x00800000u;
        const int sh = (-14 - e) + 13;
        if (sh > 24) {
            h = 0;
        } else {
            uint32_t hm = m2 >> sh;
            const uint32_t rem = m2 & ((1u << sh) - 1u);
            const uint32_t half = 1u << (sh - 1);
            if (rem > half || (rem == half && (hm & 1u))) hm++;
            h = hm;
        }
    }
    return (uint16_t)(sign | (uint16_t)h);
}

/* IEEE binary16 -> binary32, exact for every non-NaN pattern (subnormals
 * decoded with the same math as kerna_f16_bits_to_f32_hw). */
static inline float lut_f16_to_f32(uint16_t h)
{
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t x;
    if (e >= 1u && e <= 30u) {
        x = sign | ((e + 112u) << 23) | (m << 13);
    } else if (e == 0u) {
        if (m == 0u) {
            x = sign;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; sh++; }
            m &= 0x3FFu;
            x = sign | ((uint32_t)(113 - sh) << 23) | (m << 13);
        }
    } else {
        x = sign | 0x7F800000u | (m << 13);
        if (m != 0u) x |= 0x00400000u;   /* f16 NaN -> quiet NaN (same as F16C _cvtsh_ss) */
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* Effective fp16 column scale: max(f16->f32, 1e-12), matching the R43 lab
 * `np.maximum(s16.astype(np.float32), 1e-12)` clamp used by both the encoder
 * and the decoder (a zero/underflowed half becomes the 1e-12 floor, never 0). */
static inline float lut_f16_scale_eff(uint16_t h)
{
    const float s = lut_f16_to_f32(h);
    return (s < 1.0e-12f) ? 1.0e-12f : s;
}

/* fp16-scale G-search quantizer: the quantizer decision is the SAME as the
 * fp32-scale G-search (same 16 active candidates, same double SSE, same trits
 * computed against the chosen f32 scale) — ONLY the stored per-column scale
 * field is narrowed to IEEE binary16 (saturating, RNE).  The decoder uses
 * effective scale = max(f16_to_f32(h), 1e-12), so the e2e result differs from
 * the fp32-scale slot only by the <= 2^-11 relative scale rounding
 * (rel L2 ~2e-4 < 1e-3, cos >= 0.9999; tests/test_v139_fp16scale.c T4).
 * The R43 lab codec recomputes its trits against the fp16-rounded scale (a
 * different, equally-optimal codec); that alternative moves borderline trits
 * and shifts the rel-L2 vs the fp32 slot to ~1e-2, so the runtime keeps the
 * fp32-quantizer trits and narrows only the scale field (byte total identical
 * to the lab: payload ceil(K/5)*Mpad + 2*N scale bytes).  Returns the
 * effective f32 scale and stores the raw half bits in *scale16_out. */
static float kerna_quant_5trit_gsearch_f16(const float *w, int K, int8_t *trits,
                                           uint16_t *scale16_out)
{
    if (!w || !trits || K <= 0) { if (scale16_out) *scale16_out = 0; return 0.0f; }
    const float s32 = kerna_quant_5trit_gsearch(w, K, trits);
    const uint16_t h = lut_f16_from_f32(s32);   /* safe: saturates, never Inf/NaN from finite */
    const float seff = lut_f16_scale_eff(h);
    if (scale16_out) *scale16_out = h;
    return seff;
}

static float kerna_quant_5trit_gsearch_idelta_f16(const float *w, int K, int diag,
                                                  int8_t *trits, uint16_t *scale16_out)
{
    if (!w || !trits || K <= 0) { if (scale16_out) *scale16_out = 0; return 0.0f; }
    float *d = (float *)malloc(sizeof(float) * (size_t)K);
    if (!d) { if (scale16_out) *scale16_out = 0; return 0.0f; }
    for (int k = 0; k < K; k++) d[k] = w[k];
    if (diag >= 0 && diag < K) d[diag] -= 1.0f;          /* Δ = W − B (f32) */
    const float s = kerna_quant_5trit_gsearch_f16(d, K, trits, scale16_out);
    free(d);
    return s;
}

/* Row-major M x K f32 -> tiled container L + fp16 row scales[M] (row form). */
static int kerna_lut_gsearch_f16_build(lut_mat_t *L, const float *W, int M, int K,
                                       uint16_t *wscale16)
{
    if (!L || !W || !wscale16 || M <= 0 || K <= 0) return -1;
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    if (!trits) return -1;
    for (int r = 0; r < M; r++)
        (void)kerna_quant_5trit_gsearch_f16(W + (size_t)r * (size_t)K, K,
                                            trits + (size_t)r * (size_t)K, &wscale16[r]);
    const int rc = lut_mat_build_tiled(L, trits, M, K);
    free(trits);
    return rc;
}

static int kerna_lut_gsearch_idelta_f16_build(lut_mat_t *L, const float *W, int M,
                                              int K, uint16_t *wscale16)
{
    if (!L || !W || !wscale16 || M <= 0 || K <= 0) return -1;
    int8_t *trits = (int8_t *)malloc((size_t)M * (size_t)K);
    if (!trits) return -1;
    for (int r = 0; r < M; r++)
        (void)kerna_quant_5trit_gsearch_idelta_f16(W + (size_t)r * (size_t)K, K,
                                                   lut_5trit_idelta_diag(K, r),
                                                   trits + (size_t)r * (size_t)K, &wscale16[r]);
    const int rc = lut_mat_build_tiled(L, trits, M, K);
    free(trits);
    return rc;
}

/* Add the implicit base term x @ B to Y: (x @ B)[t][j] = x[t][j % K] for a
 * [T, K] input and [T, N] output with N % K == 0.  Exact f32 add (0 bits). */
static void lut_mm_idelta_add_base(const float *X, int T, int K, int N, float *Y)
{
    if (!X || !Y || T <= 0 || K <= 0 || N <= 0) return;
    for (int t = 0; t < T; t++) {
        const float *xt = X + (size_t)t * (size_t)K;
        float *yt = Y + (size_t)t * (size_t)N;
        for (int j = 0; j < N; j++) yt[j] += xt[j % K];
    }
}

static void lut_mm_dequant_i32_to_f32(const int32_t *y, int M, const float *wscale,
                               float sx, float *out)
{
#if defined(__AVX512F__)
    if (lut_mm_have_avx512bw()) {
        const __m512 vsx = _mm512_set1_ps(sx);
        const __m512 vone = _mm512_set1_ps(1.0f);
        int m = 0;
        for (; m + 16 <= M; m += 16) {
            __m512 f = _mm512_cvtepi32_ps(_mm512_loadu_si512((const void *)(y + m)));
            f = _mm512_mul_ps(f, vsx);
            f = _mm512_mul_ps(f, wscale ? _mm512_loadu_ps(wscale + m) : vone);
            _mm512_storeu_ps(out + m, f);
        }
        for (; m < M; m++)
            out[m] = ((float)y[m] * sx) * (wscale ? wscale[m] : 1.0f);
        return;
    }
#endif
    for (int m = 0; m < M; m++)
        out[m] = ((float)y[m] * sx) * (wscale ? wscale[m] : 1.0f);
}

/* v1.39.0: dequant with per-column IEEE binary16 scales (effective scale =
 * max(f16_to_f32(h), 1e-12), the same clamp as the encoder; NULL -> 1.0f). */
static void lut_mm_dequant_i32_to_f32_f16(const int32_t *y, int M,
                                           const uint16_t *wscale16, float sx, float *out)
{
    for (int m = 0; m < M; m++) {
        const float w = wscale16 ? lut_f16_scale_eff(wscale16[m]) : 1.0f;
        out[m] = ((float)y[m] * sx) * w;
    }
}

static int lut_mm_e2e_impl(const lut_mat_t *L, const dense_mat_t *D, int T, int K,
                   const float *X, const float *wscale, const uint16_t *wscale16,
                   float *Y, lut_mm_ws_t *ws)
{
    if (!ws || !X || !Y || T <= 0 || K <= 0 || (!L && !D)) return -1;
    const int M = L ? L->M : D->M;
    if ((L && (L->K != K || L->M != M)) || (D && (D->K != K || D->M != M))) return -1;
    if (lut_mm_ws_reserve(ws, M, K, T) != 0) return -1;
    const int Kpad = (K + 63) / 64 * 64;
    /* 1) per-token absmax f32 -> int8 quantization */
    lut_mm_quant_rows_f32_to_i8(X, T, K, ws->qx, Kpad, ws->sx);
    lut_mm_init();
    /* 2) path decision (shape only, once for all T tokens) */
    int path;   /* 0 = dense VPDPBUSD, 1 = VBMI LUT (auto rows), 2 = VPERMI2W LUT */
    if (L && D) {
        const lut_mm_path_t p = lut_mm_auto_pick(M, K);
        path = (p == LUT_MM_PATH_DENSE) ? 0
             : (p == LUT_MM_PATH_LUT_VBMI) ? 1 : 2;
    } else if (D) {
        path = 0;
    } else {
        path = vbmi_usable() ? 1 : 2;
    }
    /* 3) matmul + 4) dequantize to f32, per token */
    for (int t = 0; t < T; t++) {
        const int8_t *qt = ws->qx + (size_t)t * (size_t)Kpad;
        int32_t *acc = ws->acc;
        if (path == 0)      vpdpbusd_dense_ws(D, qt, acc, ws);
        else if (path == 1) lut_mm_vbmi_ws(L, qt, acc, ws);
        else                lut_mm_avx512_ws(L, qt, acc, ws);
        if (wscale16)
            lut_mm_dequant_i32_to_f32_f16(acc, M, wscale16, ws->sx[t],
                                          Y + (size_t)t * (size_t)M);
        else
            lut_mm_dequant_i32_to_f32(acc, M, wscale, ws->sx[t],
                                      Y + (size_t)t * (size_t)M);
    }
    return 0;
}

static int lut_mm_e2e_f32(const lut_mat_t *L, const dense_mat_t *D, int T, int K,
                   const float *X, const float *wscale, float *Y, lut_mm_ws_t *ws)
{ return lut_mm_e2e_impl(L, D, T, K, X, wscale, NULL, Y, ws); }

static int lut_mm_e2e_lut_f32(const lut_mat_t *L, int T, int K, const float *X,
                       const float *wscale, float *Y, lut_mm_ws_t *ws)
{ return lut_mm_e2e_impl(L, NULL, T, K, X, wscale, NULL, Y, ws); }

static int lut_mm_e2e_lut_f32_f16scale(const lut_mat_t *L, int T, int K, const float *X,
                       const uint16_t *wscale16, float *Y, lut_mm_ws_t *ws)
{ return lut_mm_e2e_impl(L, NULL, T, K, X, NULL, wscale16, Y, ws); }

static int lut_mm_e2e_dense_f32(const dense_mat_t *D, int T, int K, const float *X,
                         const float *wscale, float *Y, lut_mm_ws_t *ws)
{ return lut_mm_e2e_impl(NULL, D, T, K, X, wscale, NULL, Y, ws); }

/* ===================================================================== */
/* v1.40.0: EchoQuant (arXiv:2612.48228) low-bit anchor-reuse helper      */
/*                                                                       */
/*   Anchor step a:  Y^(a) = W X^(a)   (exact W, double accumulation)     */
/*   Loop step t:    Y^(t) = Y^(a) + W_hi (X^(t) - X^(a))                */
/*                                                                       */
/*   W_hi is a compact per-column high-bit approximation of W [K, N]:    */
/*     INT8  : symmetric int8  code (scale = amax/127)  N*K + 4*N bytes   */
/*     INT4  : symmetric 4-bit code (scale = amax/7)    N*ceil(K/2)+4N    */
/*     TRIT5 : 5-trit G-search code (R40 quantizer)     N*ceil(K/5)+4N    */
/*     F32   : exact W_hi = W (validation path only)    4*K*N bytes       */
/*                                                                       */
/*   The payload is column-major: output column j owns one contiguous     */
/*   slice (K bytes for INT8, ceil(K/2) nibbles for INT4, ceil(K/5)       */
/*   packed bytes for TRIT5).  Every output element (t, j) is an          */
/*   independent double accumulation over k = 0..K-1 in ascending order,  */
/*   so any partition of the output columns is bit-exact.                 */
/* ===================================================================== */
typedef enum {
    KERNA_ECHO_HI_INT8  = 0,   /* symmetric int8 per-column code            */
    KERNA_ECHO_HI_INT4  = 1,   /* symmetric 4-bit per-column code           */
    KERNA_ECHO_HI_TRIT5 = 2,   /* 5-trit G-search per-column code (R40)     */
    KERNA_ECHO_HI_F32   = 3    /* exact W_hi = W (validation path only)     */
} kerna_echo_hi_mode_t;

typedef struct {
    int K, N;             /* W is [K, N] row-major (Y = X @ W)               */
    int mode;             /* kerna_echo_hi_mode_t                            */
    int nblocks5;         /* ceil(K/5): TRIT5 bytes per column               */
    const float *wref;    /* F32 mode: W itself (not owned)                  */
    float *scale;         /* [N] per-column scale (NULL in F32 mode)         */
    uint8_t *payload;     /* column-major codes (NULL in F32 mode)           */
    uint64_t bytes;       /* honest stored bytes = payload bytes + 4*N       */
} kerna_echo_whi_t;

/* round-half-away-from-zero to an int (small helper, no libm call) */
static long long kerna_echo_round_away(double v)
{
    return (v >= 0.0) ? (long long)(v + 0.5) : -(long long)(0.5 - v);
}

/* Allocate the W_hi container (heap, outside the Kerna arena).  F32 mode
 * stores no payload: it points at W directly (0 extra bytes, 4*K*N read). */
static int kerna_echo_whi_begin(kerna_echo_whi_t *wh, const float *W, int K, int N, int mode)
{
    if (!wh) return -1;
    memset(wh, 0, sizeof(*wh));
    if (!W || K <= 0 || N <= 0) return -1;
    if (mode != KERNA_ECHO_HI_INT8 && mode != KERNA_ECHO_HI_INT4 &&
        mode != KERNA_ECHO_HI_TRIT5 && mode != KERNA_ECHO_HI_F32) return -1;
    wh->K = K; wh->N = N; wh->mode = mode; wh->nblocks5 = (K + 4) / 5;
    if (mode == KERNA_ECHO_HI_F32) {
        wh->wref = W;
        wh->bytes = (uint64_t)K * (uint64_t)N * 4u;
        return 0;
    }
    size_t pbytes;
    if (mode == KERNA_ECHO_HI_INT8)      pbytes = (size_t)N * (size_t)K;
    else if (mode == KERNA_ECHO_HI_INT4) pbytes = (size_t)N * ((size_t)(K + 1) / 2u);
    else                                 pbytes = (size_t)N * (size_t)wh->nblocks5;
    wh->scale = (float *)malloc(sizeof(float) * (size_t)N);
    wh->payload = (uint8_t *)calloc(pbytes ? pbytes : 1u, 1u);
    if (!wh->scale || !wh->payload) {
        free(wh->scale); free(wh->payload);
        wh->scale = NULL; wh->payload = NULL;
        return -1;
    }
    wh->bytes = (uint64_t)pbytes + (uint64_t)N * 4u;
    return 0;
}

static void kerna_echo_whi_free(kerna_echo_whi_t *wh)
{
    if (!wh) return;
    free(wh->scale);
    free(wh->payload);
    memset(wh, 0, sizeof(*wh));
}

/* Quantize ONE column (length K) of W into column j of the W_hi container.
 * F32 mode is a no-op (wref already points at W). */
static int kerna_echo_whi_set_col(kerna_echo_whi_t *wh, int j, const float *col)
{
    if (!wh || !col || j < 0 || j >= wh->N) return -1;
    if (wh->mode == KERNA_ECHO_HI_F32) return 0;
    const int K = wh->K;
    float amax = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = col[k];
        uint32_t b;
        memcpy(&b, &a, 4);
        b &= 0x7FFFFFFFu;
        memcpy(&a, &b, 4);
        if (((b >> 23) & 0xFFu) == 0xFFu) a = 0.0f;   /* NaN/Inf guard (fast-math safe) */
        if (a > amax) amax = a;
    }
    if (wh->mode == KERNA_ECHO_HI_INT8) {
        wh->scale[j] = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        const double inv = (amax > 0.0f) ? (127.0 / (double)amax) : 0.0;
        int8_t *dst = (int8_t *)wh->payload + (size_t)j * (size_t)K;
        for (int k = 0; k < K; k++) {
            long long q = kerna_echo_round_away((double)col[k] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[k] = (int8_t)q;
        }
        return 0;
    }
    if (wh->mode == KERNA_ECHO_HI_INT4) {
        wh->scale[j] = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
        const double inv = (amax > 0.0f) ? (7.0 / (double)amax) : 0.0;
        const int nb = (K + 1) / 2;
        uint8_t *dst = wh->payload + (size_t)j * (size_t)nb;
        for (int k = 0; k < K; k++) {
            long long q = kerna_echo_round_away((double)col[k] * inv);
            if (q > 7) q = 7;
            if (q < -7) q = -7;
            const uint8_t nib = (uint8_t)((int)q & 0x0F);
            if (k & 1) dst[k >> 1] = (uint8_t)(dst[k >> 1] | (nib << 4));
            else       dst[k >> 1] = (uint8_t)((dst[k >> 1] & 0xF0u) | nib);
        }
        return 0;
    }
    /* KERNA_ECHO_HI_TRIT5: per-column R40 5-trit G-search quantizer */
    int8_t *trits = (int8_t *)malloc((size_t)K);
    if (!trits) return -1;
    wh->scale[j] = kerna_quant_5trit_gsearch(col, K, trits);
    uint8_t *dst = wh->payload + (size_t)j * (size_t)wh->nblocks5;
    for (int b = 0; b < wh->nblocks5; b++) {
        int8_t t5[5] = {0, 0, 0, 0, 0};
        for (int r = 0; r < 5; r++) {
            const int idx = b * 5 + r;
            if (idx < K) t5[r] = trits[idx];
        }
        dst[b] = (uint8_t)lut_encode_trits(t5);
    }
    free(trits);
    return 0;
}

/* Reconstruct one column j of W_hi as f32 (length K) - diagnostics/tests. */
static int kerna_echo_whi_col(const kerna_echo_whi_t *wh, int j, float *out)
{
    if (!wh || !out || j < 0 || j >= wh->N) return -1;
    const int K = wh->K, N = wh->N;
    if (wh->mode == KERNA_ECHO_HI_F32) {
        for (int k = 0; k < K; k++) out[k] = wh->wref[(size_t)k * (size_t)N + j];
        return 0;
    }
    const double s = (double)wh->scale[j];
    if (wh->mode == KERNA_ECHO_HI_INT8) {
        const int8_t *q = (const int8_t *)wh->payload + (size_t)j * (size_t)K;
        for (int k = 0; k < K; k++) out[k] = (float)((double)q[k] * s);
        return 0;
    }
    if (wh->mode == KERNA_ECHO_HI_INT4) {
        const int nb = (K + 1) / 2;
        const uint8_t *q = wh->payload + (size_t)j * (size_t)nb;
        for (int k = 0; k < K; k++) {
            const int v0 = (k & 1) ? (q[k >> 1] >> 4) : (q[k >> 1] & 0x0F);
            const int v = (v0 >= 8) ? (v0 - 16) : v0;
            out[k] = (float)((double)v * s);
        }
        return 0;
    }
    const uint8_t *p = wh->payload + (size_t)j * (size_t)wh->nblocks5;
    int k = 0;
    for (int b = 0; b < wh->nblocks5; b++) {
        int8_t t5[5];
        lut_decode_byte((int8_t)p[b], t5);
        int lim = K - k;
        if (lim > 5) lim = 5;
        for (int r = 0; r < lim; r++) out[k + r] = (float)((double)t5[r] * s);
        k += 5;
    }
    return 0;
}

/* (W_hi x)[j] - one output element of the high-bit product.  Column j is
 * accumulated in double over k = 0..K-1 in ascending order; deterministic
 * and bit-exact under any column partition. */
static double kerna_echo_whi_dot_col(const kerna_echo_whi_t *wh, int j, const float *x)
{
    const int K = wh->K, N = wh->N;
    double acc = 0.0;
    if (wh->mode == KERNA_ECHO_HI_F32) {
        for (int k = 0; k < K; k++)
            acc += (double)x[k] * (double)wh->wref[(size_t)k * (size_t)N + j];
        return acc;
    }
    if (wh->mode == KERNA_ECHO_HI_INT8) {
        const int8_t *q = (const int8_t *)wh->payload + (size_t)j * (size_t)K;
        for (int k = 0; k < K; k++) acc += (double)q[k] * (double)x[k];
        return acc * (double)wh->scale[j];
    }
    if (wh->mode == KERNA_ECHO_HI_INT4) {
        const int nb = (K + 1) / 2;
        const uint8_t *q = wh->payload + (size_t)j * (size_t)nb;
        for (int k = 0; k < K; k++) {
            const int v0 = (k & 1) ? (q[k >> 1] >> 4) : (q[k >> 1] & 0x0F);
            const int v = (v0 >= 8) ? (v0 - 16) : v0;
            acc += (double)v * (double)x[k];
        }
        return acc * (double)wh->scale[j];
    }
    const uint8_t *p = wh->payload + (size_t)j * (size_t)wh->nblocks5;
    int k = 0;
    for (int b = 0; b < wh->nblocks5; b++) {
        int8_t t5[5];
        lut_decode_byte((int8_t)p[b], t5);
        int lim = K - k;
        if (lim > 5) lim = 5;
        for (int r = 0; r < lim; r++) acc += (double)t5[r] * (double)x[k + r];
        k += 5;
    }
    return acc * (double)wh->scale[j];
}

/* Y[t][j] = (W_hi X)[t][j] for output columns j in [j0, j1). */
static void kerna_echo_whi_matmul_range(const kerna_echo_whi_t *wh, const float *X, int T,
                                        int j0, int j1, float *Y)
{
    if (!wh || !X || !Y || T <= 0) return;
    const int K = wh->K, N = wh->N;
    if (j0 < 0) j0 = 0;
    if (j1 > N) j1 = N;
    for (int t = 0; t < T; t++) {
        const float *xt = X + (size_t)t * (size_t)K;
        float *yt = Y + (size_t)t * (size_t)N;
        for (int j = j0; j < j1; j++)
            yt[j] = (float)kerna_echo_whi_dot_col(wh, j, xt);
    }
}


#endif /* KERNA_LUT_MM_H */
