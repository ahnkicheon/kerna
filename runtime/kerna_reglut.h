/* ------------------------------------------------------------------------- */
/* Kerna v1.43.0: runtime/kerna_reglut.h                                     */
/*                                                                            */
/* RegLUT — register-blocked, tile-shared 5-trit / 2-bit ternary LUT batch    */
/* (prefill) kernel for Kerna's 1.600 b/w packed weights, pure C11            */
/* (clean-room re-derivation of the RegLUT idea, arXiv:2612.08817v1 — no      */
/* external code copied; every entry point is static, one translation unit).  */
/* Included by runtime/kerna.h AFTER runtime/kerna_lut_mm.h (it reuses the    */
/* lut_mat_t / i2_mat_t containers, the compile-time digit tables and the     */
/* VBMI radix-32 table builder).                                              */
/*                                                                            */
/* Why RegLUT (what differs from calling the single-token lut_mm kernel N     */
/* times for a batch of N tokens):                                            */
/*   1. TILE-SHARED L1 TABLES — for a token tile (KERNA_REGLUT_NT tokens) the */
/*      per-block Q/R byte tables (256 B per token-block) are built ONCE into */
/*      a shared, L1-sized buffer (KERNA_REGLUT_NT * KERNA_REGLUT_G * 256 B = */
/*      16 KiB for NT=4, G=16) and read by every output-row tile and every    */
/*      pool worker thread.  No thread rebuilds another thread's tables.      */
/*   2. WEIGHT REUSE ACROSS TOKENS — one 64-byte packed weight load (64 rows) */
/*      feeds NT tokens' lookups (load / abs / sign-mask computed once per   */
/*      weight byte, not once per token), so weight bandwidth from L2 is      */
/*      divided by the token-tile width and the packed stream is read once    */
/*      per tile instead of once per token.                                   */
/*   3. REGISTER-RESIDENT ACCUMULATION — the partial sums stay in explicit    */
/*      vector-register accumulators (int8 Q/R lanes over 6 blocks -> int16   */
/*      T over the 16-block group), then flush directly into the int32 output */
/*      Y (no separate acc buffer, no final acc->y widening copy pass).       */
/*   4. BIT-EXACT INTEGER ACCUMULATION — every path (AVX-512 VBMI, AVX2,      */
/*      portable scalar) computes the exact integer sum                    */
/*          Y[t][r] = sum_{k=0..K-1} trit[r][k] * x_t[k]                      */
/*      so SIMD == scalar (0 diffs), 4T == 1T (0 diffs), and the kernel is    */
/*      1:1 bit-identical to kerna_lut_mm.h (lut_mm_ref / lut_mm_lut_scalar / */
/*      lut_mm_vbmi_ws / i2_decode_to_dense + naive trits).                   */
/*                                                                            */
/* Weight formats (both from kerna_lut_mm.h, read-only, unchanged):           */
/*   - 5-trit packed lut_mat_t (1.600 b/w, v1.22 tiled layout): table per     */
/*     5-column block, mirror-symmetric T[-v] = -T[v] (|v| <= 121 -> 128 B    */
/*     Q + 128 B R radix-32 byte tables, VPERMI2B lookup).                    */
/*   - 2-bit packed i2_mat_t (4 trits/byte, {0->0, 1->+1, 2->-1, 3->0}):      */
/*     table per 4-column block, 81-entry balanced base-3 offset code         */
/*     (code = 40 + sum_j d_j * 3^j in [0..80]) via compile-time byte map     */
/*     g_reglut_i2_code[256]; the row-major i2 payload is repacked to         */
/*     block-major [block][Mpad64] once per call into ws->repack2 (cost is    */
/*     included in every benchmark/timing; documented honest limit).          */
/*                                                                            */
/* Compile-time constant LUT hygiene (v1.42.0 lesson, Strata #12918):         */
/*   g_reglut_i2_code[256], g_reglut_i2_code32[256] and                      */
/*   g_reglut_i2_digits[4][128] are `static const` .rodata initializers — no  */
/*   runtime table builder, no mutable globals, no constructor, no pre-main   */
/*   SIMD.  Single-thread code is reentrant; one ws per concurrent caller.    */
/*                                                                            */
/* Buffers: workspace tables/repack/x are heap (ws_init) or caller-provided   */
/* (ws_init_buf); the KernaCtx arena is never touched -> arena delta 0.       */
/*                                                                            */
/* API (all return 0 on success, -1 on invalid input):                        */
/*   kerna_reglut_ws_init(ws, M, K)          heap workspace (aligned 64)      */
/*   kerna_reglut_ws_init_buf(ws, M, K, tables, tables_bytes, repack2, r2b)   */
/*   kerna_reglut_ws_free(ws)                zeroes struct (double-free safe) */
/*   kerna_reglut_simd_path() -> int         0 scalar / 2 AVX2 / 512 AVX-512  */
/*   kerna_reglut_matmul5(W, X, N, Y, ws)    5-trit packed, N tokens [N][K]   */
/*                                     int8 -> Y [N][M] int32 (ws may be NULL */
/*                                     for an internal temporary workspace)   */
/*   kerna_reglut_matmul2(W2, X, N, Y, ws)   2-bit packed ternary, same I/O   */
/*   kerna_reglut_matmul5_pool(ctx, W, X, N, Y, ws)                           */
/*   kerna_reglut_matmul2_pool(ctx, W2, X, N, Y, ws)                          */
/*       pool variant: splits output-row tiles over ctx->pool for the same    */
/*       token tile, so the shared tables are built once and read by every    */
/*       worker (barrier-synchronised build/compute phases).  Falls back to   */
/*       one thread when ctx/pool is NULL, work < kerna_par_min_work(), or    */
/*       the scalar path is active.  4T == 1T bit-exact.                      */
/*                                                                            */
/* Row / token geometry: any M >= 1, K >= 1, N >= 1 (odd shapes, tails and    */
/* chunk boundaries handled); rows beyond M are masked in the Y store, token  */
/* tails are processed with the single-token tile (NT=1, R=4).  Token-tile    */
/* mode can be forced for benchmarks with env KERNA_REGLUT_TILE = 4x1 | 2x2   */
/* | 1x4 (default: auto).                                                     */
/*                                                                            */
/* Honest scope: batch/prefill int8-activation matmul with exact int32        */
/* accumulation for ternary-weight layers (the step between Kerna's per-     */
/* token absmax int8 quantizer lut_mm_quant_rows_f32_to_i8 and the fp32       */
/* dequant lut_mm_dequant_i32_to_f32); no f32 activation quantizer/dequant    */
/* fusion is included here (callers compose them as in kerna_lut_mm.h's       */
/* e2e path).  The 2-bit path pays the one-time block-major repack inside     */
/* the call.  Table building is per token and unavoidable; sharing removes    */
/* the per-thread / per-row-tile duplication, not the per-token build.        */
/* ------------------------------------------------------------------------- */
#ifndef KERNA_REGLUT_H
#define KERNA_REGLUT_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define KERNA_REGLUT_NT      4     /* max tokens per register tile            */
#define KERNA_REGLUT_G       32    /* blocks per shared table group (L1)      */
#define KERNA_REGLUT_ACC     6     /* blocks in int8 lanes before widening    */
#define KERNA_REGLUT_MAGIC   0x52474C54u   /* "RGLT" live-workspace guard     */
#define KERNA_REGLUT_TSTRIDE 256u  /* VBMI Q/R byte tables per (token,block)  */
#define KERNA_REGLUT_TSTRIDE32 512u /* AVX2 int32 tables per (token,block)    */

/* ------------------------------------------------------------------------- */
/* Compile-time constant tables (.rodata, no constructor / pre-main init)     */
/* ------------------------------------------------------------------------- */
/* 2-bit ternary byte -> balanced base-3 offset code:
 *   byte bits [2j+1:2j] code column 4b+j: 0->0, 1->+1, 2->-1, 3->0
 *   code = 40 + sum_{j=0..3} d_j * 3^j  in [0..80].
 * g_reglut_i2_digits[j][i] is trit j of code (i - 40), zero for i >= 81.
 * So sum_j g_reglut_i2_digits[j][g_reglut_i2_code[byte]] * x_j is exactly
 * the 4-trit dot product of the byte's decoded trits (identical to
 * g_i2_lut[byte] / i2_decode_to_dense). */
static const uint8_t g_reglut_i2_code[256] __attribute__((aligned(64))) = {
    40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40, 49, 50, 48, 49, 52, 53, 51, 52, 46, 47, 45, 46, 49, 50, 48, 49,
    31, 32, 30, 31, 34, 35, 33, 34, 28, 29, 27, 28, 31, 32, 30, 31, 40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40,
    67, 68, 66, 67, 70, 71, 69, 70, 64, 65, 63, 64, 67, 68, 66, 67, 76, 77, 75, 76, 79, 80, 78, 79, 73, 74, 72, 73, 76, 77, 75, 76,
    58, 59, 57, 58, 61, 62, 60, 61, 55, 56, 54, 55, 58, 59, 57, 58, 67, 68, 66, 67, 70, 71, 69, 70, 64, 65, 63, 64, 67, 68, 66, 67,
    13, 14, 12, 13, 16, 17, 15, 16, 10, 11, 9, 10, 13, 14, 12, 13, 22, 23, 21, 22, 25, 26, 24, 25, 19, 20, 18, 19, 22, 23, 21, 22,
    4, 5, 3, 4, 7, 8, 6, 7, 1, 2, 0, 1, 4, 5, 3, 4, 13, 14, 12, 13, 16, 17, 15, 16, 10, 11, 9, 10, 13, 14, 12, 13,
    40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40, 49, 50, 48, 49, 52, 53, 51, 52, 46, 47, 45, 46, 49, 50, 48, 49,
    31, 32, 30, 31, 34, 35, 33, 34, 28, 29, 27, 28, 31, 32, 30, 31, 40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40,
};

static const int32_t g_reglut_i2_code32[256] __attribute__((aligned(64))) = {
    40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40,
    49, 50, 48, 49, 52, 53, 51, 52, 46, 47, 45, 46, 49, 50, 48, 49,
    31, 32, 30, 31, 34, 35, 33, 34, 28, 29, 27, 28, 31, 32, 30, 31,
    40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40,
    67, 68, 66, 67, 70, 71, 69, 70, 64, 65, 63, 64, 67, 68, 66, 67,
    76, 77, 75, 76, 79, 80, 78, 79, 73, 74, 72, 73, 76, 77, 75, 76,
    58, 59, 57, 58, 61, 62, 60, 61, 55, 56, 54, 55, 58, 59, 57, 58,
    67, 68, 66, 67, 70, 71, 69, 70, 64, 65, 63, 64, 67, 68, 66, 67,
    13, 14, 12, 13, 16, 17, 15, 16, 10, 11, 9, 10, 13, 14, 12, 13,
    22, 23, 21, 22, 25, 26, 24, 25, 19, 20, 18, 19, 22, 23, 21, 22,
    4, 5, 3, 4, 7, 8, 6, 7, 1, 2, 0, 1, 4, 5, 3, 4,
    13, 14, 12, 13, 16, 17, 15, 16, 10, 11, 9, 10, 13, 14, 12, 13,
    40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40,
    49, 50, 48, 49, 52, 53, 51, 52, 46, 47, 45, 46, 49, 50, 48, 49,
    31, 32, 30, 31, 34, 35, 33, 34, 28, 29, 27, 28, 31, 32, 30, 31,
    40, 41, 39, 40, 43, 44, 42, 43, 37, 38, 36, 37, 40, 41, 39, 40,
};

static const int16_t g_reglut_i2_digits[4][128] __attribute__((aligned(64))) = {
    {
    -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0,
    1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1,
    0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    },
    {
    -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0,
    0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, -1,
    -1, -1, 0, 0, 0, 1, 1, 1, -1, -1, -1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    },
    {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    },
    {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    },
};

/* ------------------------------------------------------------------------- */
/* Workspace                                                                  */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t magic;          /* KERNA_REGLUT_MAGIC when live                  */
    int M, K;                /* logical weight shape the ws was reserved for  */
    int nblocks5;            /* round_up(K,5)/5                               */
    int nblocks2;            /* round_up(K,4)/4                               */
    int Mpad64;              /* round_up(M,64) (2-bit repack row stride)      */
    int8_t  *tables;         /* shared L1 table buffer (aligned 64)           */
    size_t   tables_cap;     /* bytes                                         */
    uint8_t *repack2;        /* block-major 2-bit repack [b][Mpad64]          */
    size_t   repack2_cap;    /* bytes                                         */
    int      owns;           /* 1 = heap-owned (freed by ws_free)             */
} kerna_reglut_ws_t;

/* Per-worker table slot: NT tokens x G blocks x 512 B (the widest table
 * layout, AVX2 int32; the VBMI Q/R layout uses the first half of the slot).
 * KERNA_REGLUT_WS_SLOTS independent slots let every pool worker build and
 * read its own L1-sized tables with no synchronisation. */
#define KERNA_REGLUT_WS_SLOTS 8
static size_t kerna_reglut_table_buf_bytes(void)
{
    return (size_t)KERNA_REGLUT_NT * (size_t)KERNA_REGLUT_G * (size_t)KERNA_REGLUT_TSTRIDE32;
}
static size_t kerna_reglut_tables_bytes(void)
{
    return (size_t)KERNA_REGLUT_WS_SLOTS * kerna_reglut_table_buf_bytes();
}

static size_t kerna_reglut_repack2_bytes(int M, int K)
{
    if (M <= 0 || K <= 0) return 0;
    const int nb2 = ((K + 3) / 4);
    const int mp64 = ((M + 63) / 64) * 64;
    return (size_t)nb2 * (size_t)mp64;
}

static int kerna_reglut_ws_fill(kerna_reglut_ws_t *ws, int M, int K)
{
    ws->M = M;
    ws->K = K;
    ws->nblocks5 = ((K + 4) / 5);
    ws->nblocks2 = ((K + 3) / 4);
    ws->Mpad64 = ((M + 63) / 64) * 64;
    return 0;
}

/* Heap workspace (posix_memalign via aligned_alloc64, never the Kerna arena). */
static int kerna_reglut_ws_init(kerna_reglut_ws_t *ws, int M, int K)
{
    if (!ws || M <= 0 || K <= 0) return -1;
    memset(ws, 0, sizeof(*ws));
    kerna_reglut_ws_fill(ws, M, K);
    const size_t tb = kerna_reglut_tables_bytes();
    const size_t rb = kerna_reglut_repack2_bytes(M, K);
    ws->tables = (int8_t *)aligned_alloc64(tb);
    ws->tables_cap = ws->tables ? tb : 0;
    ws->repack2 = (uint8_t *)aligned_alloc64(rb ? rb : 64u);
    ws->repack2_cap = ws->repack2 ? rb : 0;
    if (!ws->tables || !ws->repack2) {
        free(ws->tables); free(ws->repack2);
        memset(ws, 0, sizeof(*ws));
        return -1;
    }
    ws->owns = 1;
    ws->magic = KERNA_REGLUT_MAGIC;
    return 0;
}

/* Caller-provided buffers (64-byte aligned; sizes checked). ws must be freed
 * only for ownership of the struct (buffers stay with the caller). */
static int kerna_reglut_ws_init_buf(kerna_reglut_ws_t *ws, int M, int K,
                                    int8_t *tables_buf, size_t tables_bytes,
                                    uint8_t *repack2_buf, size_t repack2_bytes)
{
    if (!ws || M <= 0 || K <= 0 || !tables_buf || !repack2_buf) return -1;
    if (tables_bytes < kerna_reglut_tables_bytes()) return -1;
    if (repack2_bytes < kerna_reglut_repack2_bytes(M, K)) return -1;
    if (((uintptr_t)tables_buf & 63u) != 0 || ((uintptr_t)repack2_buf & 63u) != 0) return -1;
    memset(ws, 0, sizeof(*ws));
    kerna_reglut_ws_fill(ws, M, K);
    ws->tables = tables_buf; ws->tables_cap = tables_bytes;
    ws->repack2 = repack2_buf; ws->repack2_cap = repack2_bytes;
    ws->owns = 0;
    ws->magic = KERNA_REGLUT_MAGIC;
    return 0;
}

static void kerna_reglut_ws_free(kerna_reglut_ws_t *ws)
{
    if (!ws) return;
    if (ws->magic == KERNA_REGLUT_MAGIC && ws->owns) {
        free(ws->tables);
        free(ws->repack2);
    }
    memset(ws, 0, sizeof(*ws));
}

/* Active SIMD path: 0 portable scalar, 2 AVX2, 512 AVX-512 VBMI.
 * KERNA_SIMD=scalar|0|off forces 0 through kerna_simd_enabled().
 * v1.46.0: when the universal dispatch layer is visible (kerna.h includes
 * kerna_dispatch.h before this header) the tier comes from
 * kerna_dispatch_arch() — min(hardware, compiled tier, env cap) — so
 * KERNA_SIMD=avx2 really forces the AVX2 RegLUT kernels on a native AVX-512
 * build (v1.45.0 limitation fixed) and a -march=native binary never executes
 * AVX-512 VBMI on a host without it. */
static int kerna_reglut_simd_path(void)
{
#if defined(KERNA_NO_SIMD)
    return 0;
#else
    if (!kerna_simd_enabled()) return 0;
#if defined(KERNA_DISPATCH_H)
    const int lvl = kerna_dispatch_arch_simd_level(kerna_dispatch_arch());
#if KERNA_HAS_AVX512 && defined(__AVX512VBMI__)
    if (lvl >= 512) return 512;
#endif
#if KERNA_HAS_AVX2
    if (lvl >= 2) return 2;
#endif
    return 0;
#else
#if KERNA_HAS_AVX512 && defined(__AVX512VBMI__)
    return 512;
#endif
#if KERNA_HAS_AVX2
    return 2;
#endif
    return 0;
#endif
#endif
}

/* Token-tile mode: 0 auto, 4 -> (NT=4,R=1), 2 -> (NT=2,R=2), 1 -> (NT=1,R=4)
 * from env KERNA_REGLUT_TILE ("4x1" / "2x2" / "1x4" or "4"/"2"/"1"). */
static int kerna_reglut_tile_mode(void)
{
    const char *e = getenv("KERNA_REGLUT_TILE");
    if (!e || !*e) return 0;
    if (e[0] == '4') return 4;
    if (e[0] == '2') return 2;
    if (e[0] == '1') return 1;
    return 0;
}

/* Shared table build: pair index p = tt*gc + g is split p = tid, tid+nth, ...
 * so every (token, block) pair is built exactly once per tile/group. */

/* ------------------------------------------------------------------------- */
/* 5-trit packed weights: geometry helpers                                    */
/* ------------------------------------------------------------------------- */

/* Pointer to row r (multiple of 64) of the storage group containing block b0
 * in the v1.22 tiled layout; block (b0 + relb + g) sits at + (relb+g)*TL. */
static inline const int8_t *kerna_reglut5_chunk_base(const lut_mat_t *W, int b0, int r)
{
    const int b0s = (b0 / 32) * 32;
    const int gcs = (W->nblocks - b0s < 32) ? (W->nblocks - b0s) : 32;
    const int TL = W->trows;
    return W->w + (size_t)b0s * (size_t)W->Mpad
         + (size_t)(r / TL) * (size_t)TL * (size_t)gcs
         + (size_t)(r % TL);
}

/* ------------------------------------------------------------------------- */
/* Portable scalar path (5-trit and 2-bit) — exact integer LUT accumulation   */
/* ------------------------------------------------------------------------- */

static void kerna_reglut5_scalar(const lut_mat_t *W, const int8_t *X, int N, int32_t *Y)
{
    const int M = W->M, K = W->K, nb = W->nblocks, Mpad = W->Mpad, TL = W->trows;
    int16_t T16[KERNA_REGLUT_G][128];
    for (int t = 0; t < N; t++) {
        const int8_t *xt = X + (size_t)t * (size_t)K;
        int32_t *yt = Y + (size_t)t * (size_t)M;
        for (int r = 0; r < M; r++) yt[r] = 0;
        for (int b0 = 0; b0 < nb; b0 += KERNA_REGLUT_G) {
            const int gc = (nb - b0 < KERNA_REGLUT_G) ? (nb - b0) : KERNA_REGLUT_G;
            for (int g = 0; g < gc; g++) {
                int16_t xb[5];
                const int b = b0 + g;
                for (int q = 0; q < 5; q++) {
                    const int k = 5 * b + q;
                    xb[q] = (k < K) ? (int16_t)xt[k] : (int16_t)0;
                }
                for (int v = 0; v < 128; v++) {
                    int32_t s = 0;
                    for (int q = 0; q < 5; q++)
                        s += (int32_t)g_digits[q][v] * (int32_t)xb[q];
                    T16[g][v] = (int16_t)s;
                }
            }
            for (int r = 0; r < M; r++) {
                const size_t off = (size_t)b0 * (size_t)Mpad
                                 + (size_t)(r / TL) * (size_t)TL * (size_t)gc
                                 + (size_t)(r % TL);
                int32_t acc = 0;
                for (int g = 0; g < gc; g++) {
                    const int v = (int)W->w[off + (size_t)g * (size_t)TL];
                    acc += (v < 0) ? -(int32_t)T16[g][-v] : (int32_t)T16[g][v];
                }
                yt[r] += acc;
            }
        }
    }
}

static void kerna_reglut2_scalar(const i2_mat_t *W2, const int8_t *X, int N, int32_t *Y)
{
    const int M = W2->M, K = W2->K, nb = W2->nblocks;
    int16_t T16[KERNA_REGLUT_G][128];
    for (int t = 0; t < N; t++) {
        const int8_t *xt = X + (size_t)t * (size_t)K;
        int32_t *yt = Y + (size_t)t * (size_t)M;
        for (int r = 0; r < M; r++) yt[r] = 0;
        for (int b0 = 0; b0 < nb; b0 += KERNA_REGLUT_G) {
            const int gc = (nb - b0 < KERNA_REGLUT_G) ? (nb - b0) : KERNA_REGLUT_G;
            for (int g = 0; g < gc; g++) {
                int16_t xb[4];
                const int b = b0 + g;
                for (int q = 0; q < 4; q++) {
                    const int k = 4 * b + q;
                    xb[q] = (k < K) ? (int16_t)xt[k] : (int16_t)0;
                }
                for (int i = 0; i < 128; i++) {
                    int32_t s = 0;
                    for (int q = 0; q < 4; q++)
                        s += (int32_t)g_reglut_i2_digits[q][i] * (int32_t)xb[q];
                    T16[g][i] = (int16_t)s;
                }
            }
            for (int r = 0; r < M; r++) {
                const uint8_t *row = W2->w + (size_t)r * (size_t)nb;
                int32_t acc = 0;
                for (int g = 0; g < gc; g++)
                    acc += (int32_t)T16[g][(int)g_reglut_i2_code[row[b0 + g]]];
                yt[r] += acc;
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* AVX-512 VBMI path (5-trit and 2-bit)                                       */
/* ------------------------------------------------------------------------- */

#if KERNA_HAS_AVX512 && defined(__AVX512VBMI__) && !defined(KERNA_NO_SIMD)
#define KERNA_REGLUT_HAS_VBMI 1
#else
#define KERNA_REGLUT_HAS_VBMI 0
#endif
#if KERNA_HAS_AVX2 && !defined(KERNA_NO_SIMD)
#define KERNA_REGLUT_HAS_AVX2 1
#else
#define KERNA_REGLUT_HAS_AVX2 0
#endif

#if KERNA_REGLUT_HAS_VBMI || KERNA_REGLUT_HAS_AVX2
/* Widen activations of one token for blocks [b0, b0+gc) into int16:
 * dst[5*g + q] = (k < K) ? x[k] : 0, k = 5*(b0+g)+q (4 columns/block for the
 * 2-bit format).  Vectorised int8->int16 widen + scalar tail; this per-group
 * activation preparation replaces a per-block scalar copy loop in every
 * table builder. */
static void kerna_reglut_widen5(const int8_t *xt, int K, int b0, int gc, int16_t *dst)
{
    const int n = gc * 5;
    const int k0 = b0 * 5;
    int valid = K - k0;
    if (valid < 0) valid = 0;
    if (valid > n) valid = n;
    int i = 0;
#if KERNA_REGLUT_HAS_AVX2
    for (; i + 16 <= valid; i += 16) {
        const __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(xt + k0 + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_cvtepi8_epi16(b));
    }
#endif
    for (; i < valid; i++) dst[i] = (int16_t)xt[k0 + i];
    for (; i < n; i++) dst[i] = (int16_t)0;
}

static void kerna_reglut_widen2(const int8_t *xt, int K, int b0, int gc, int16_t *dst)
{
    const int n = gc * 4;
    const int k0 = b0 * 4;
    int valid = K - k0;
    if (valid < 0) valid = 0;
    if (valid > n) valid = n;
    int i = 0;
#if KERNA_REGLUT_HAS_AVX2
    for (; i + 16 <= valid; i += 16) {
        const __m128i b = _mm_loadu_si128((const __m128i *)(const void *)(xt + k0 + i));
        _mm256_storeu_si256((__m256i *)(void *)(dst + i), _mm256_cvtepi8_epi16(b));
    }
#endif
    for (; i < valid; i++) dst[i] = (int16_t)xt[k0 + i];
    for (; i < n; i++) dst[i] = (int16_t)0;
}
#endif /* VBMI || AVX2 */

#if KERNA_REGLUT_HAS_VBMI
/* Add 64 int16 partials (lo16 = rows 0..31, hi16 = rows 32..63) into Y,
 * touching only the first nvalid (1..64) rows; the full-chunk path is four
 * straight unaligned load/add/store quarters. */
static inline __attribute__((always_inline))
void kerna_reglut_flush64(__m512i lo16, __m512i hi16, int32_t *dst, int nvalid)
{
    const __m512i a0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(lo16));
    const __m512i a1 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(lo16, 1));
    const __m512i a2 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(hi16));
    const __m512i a3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(hi16, 1));
    if (nvalid == 64) {
        _mm512_storeu_si512((void *)(dst +  0), _mm512_add_epi32(
            _mm512_loadu_si512((const void *)(dst +  0)), a0));
        _mm512_storeu_si512((void *)(dst + 16), _mm512_add_epi32(
            _mm512_loadu_si512((const void *)(dst + 16)), a1));
        _mm512_storeu_si512((void *)(dst + 32), _mm512_add_epi32(
            _mm512_loadu_si512((const void *)(dst + 32)), a2));
        _mm512_storeu_si512((void *)(dst + 48), _mm512_add_epi32(
            _mm512_loadu_si512((const void *)(dst + 48)), a3));
        return;
    }
    const __m512i av[4] = { a0, a1, a2, a3 };
    for (int q = 0; q < 4; q++) {
        const int start = 16 * q;
        if (nvalid >= start + 16) {
            _mm512_storeu_si512((void *)(dst + start), _mm512_add_epi32(
                _mm512_loadu_si512((const void *)(dst + start)), av[q]));
        } else if (nvalid > start) {
            const __mmask16 k = (__mmask16)((1u << (nvalid - start)) - 1u);
            _mm512_mask_storeu_epi32(dst + start, k, _mm512_add_epi32(
                _mm512_maskz_loadu_epi32(k, (const void *)(dst + start)), av[q]));
        }
    }
}

/* ---- 5-trit shared table build (VBMI): one (token, block) = 256 B Q/R ---- */
static void kerna_reglut5_build_tables_vbmi(const lut_mat_t *W, const int8_t *X,
                                            int t0, int nt, int b0, int gc,
                                            int8_t *tables, int tid, int nth)
{
    const int K = W->K;
    lut_build32_consts bc;
    lut_build32_consts_load(&bc);
    int16_t x16[KERNA_REGLUT_NT][KERNA_REGLUT_G * 5];
    for (int tt = 0; tt < nt; tt++) {
        const int8_t *xt = X + (size_t)(t0 + tt) * (size_t)K;
        kerna_reglut_widen5(xt, K, b0, gc, x16[tt]);
        for (int g = tid; g < gc; g += nth) {
            int8_t *dst = tables + ((size_t)g * (size_t)nt + (size_t)tt) * KERNA_REGLUT_TSTRIDE;
            lut_build_byte_tables32(x16[tt] + 5 * g, dst, dst + 128, &bc);
        }
    }
}

/* ---- 5-trit register-blocked tile kernel (VBMI) ------------------------- */
/* NT tokens x R 64-row chunks in registers; one block group [b0, b0+gc).     */
/* Table layout: tables[(g*NT + t) * 256] = Q[128] | R[128].                  */
#define KERNA_REGLUT5_STEP_VBMI(GV, UV, NT, R)                                            \
    {                                                                              \
        __m512i idx[R];                                                            \
        __mmask64 neg[R];                                                          \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++) {                                            \
            const __m512i w = _mm512_load_si512((const void *)(                     \
                basej[j] + (size_t)(relb + (GV)) * (size_t)TL));                   \
            idx[j] = _mm512_abs_epi8(w);                                           \
            neg[j] = _mm512_movepi8_mask(w);                                       \
        }                                                                          \
        _Pragma("GCC unroll 4")                                                    \
        for (int t = 0; t < (NT); t++) {                                           \
            const int8_t *Tp = Tbase + ((size_t)(UV) * (NT) + (size_t)t) * KERNA_REGLUT_TSTRIDE; \
            const __m512i tq0 = _mm512_load_si512((const void *)(Tp + 0));         \
            const __m512i tq1 = _mm512_load_si512((const void *)(Tp + 64));        \
            const __m512i tr0 = _mm512_load_si512((const void *)(Tp + 128));       \
            const __m512i tr1 = _mm512_load_si512((const void *)(Tp + 192));       \
            _Pragma("GCC unroll 4")                                                \
            for (int j = 0; j < (R); j++) {                                        \
                __m512i q = _mm512_permutex2var_epi8(tq0, idx[j], tq1);            \
                __m512i r = _mm512_permutex2var_epi8(tr0, idx[j], tr1);            \
                q = _mm512_mask_sub_epi8(q, neg[j], zero, q);                      \
                r = _mm512_mask_sub_epi8(r, neg[j], zero, r);                      \
                bq[j][t] = _mm512_add_epi8(bq[j][t], q);                           \
                br[j][t] = _mm512_add_epi8(br[j][t], r);                           \
            }                                                                      \
        }                                                                          \
    }
#define KERNA_REGLUT5_TILE_VBMI(SFX, NT, R)                                       \
static void kerna_reglut5_tile_##SFX(const lut_mat_t *W, const int8_t *tables,     \
                                     const int8_t *X, int t0, int32_t *Y,          \
                                     int b0, int gc, int M, int rt0, int rt1)      \
{                                                                                  \
    (void)X;                                                                       \
    const int TL = W->trows;                                                       \
    const int b0s = (b0 / 32) * 32;                                                \
    const int relb = b0 - b0s;                                                     \
    const __m512i zero = _mm512_setzero_si512();                                   \
    for (int rt = rt0; rt < rt1; rt++) {                                           \
        const int rbase = rt * 64 * (R);                                           \
        const int8_t *basej[R];                                                    \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++)                                              \
            basej[j] = kerna_reglut5_chunk_base(W, b0, rbase + 64 * j);            \
        __m512i tlo[R][NT], thi[R][NT];                                            \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++) {                                            \
            _Pragma("GCC unroll 4")                                                \
            for (int t = 0; t < (NT); t++) {                                       \
                tlo[j][t] = zero; thi[j][t] = zero;                                \
            }                                                                      \
        }                                                                          \
        const int8_t *Tg = tables;                                                 \
        for (int g0 = 0; g0 < gc; g0 += KERNA_REGLUT_ACC) {                        \
            const int ge = (g0 + KERNA_REGLUT_ACC < gc)                            \
                         ? (g0 + KERNA_REGLUT_ACC) : gc;                           \
            const int8_t *Tbase = Tg;                                              \
            __m512i bq[R][NT], br[R][NT];                                          \
            _Pragma("GCC unroll 4")                                                \
            for (int j = 0; j < (R); j++) {                                        \
                _Pragma("GCC unroll 4")                                            \
                for (int t = 0; t < (NT); t++) {                                   \
                    bq[j][t] = zero; br[j][t] = zero;                              \
                }                                                                  \
            }                                                                      \
            int g = g0, u = 0;                                                     \
            for (; g + 1 < ge; g += 2, u += 2) {                                   \
                KERNA_REGLUT5_STEP_VBMI(g, u, NT, R)                               \
                KERNA_REGLUT5_STEP_VBMI(g + 1, u + 1, NT, R)                       \
            }                                                                      \
            if (g < ge) {                                                          \
                KERNA_REGLUT5_STEP_VBMI(g, u, NT, R)                               \
            }                                                                      \
            Tg += (size_t)KERNA_REGLUT_ACC * (NT) * KERNA_REGLUT_TSTRIDE;          \
            _Pragma("GCC unroll 4")                                                \
            for (int j = 0; j < (R); j++) {                                        \
                _Pragma("GCC unroll 4")                                            \
                for (int t = 0; t < (NT); t++) {                                   \
                    const __m512i ql = _mm512_cvtepi8_epi16(                       \
                        _mm512_castsi512_si256(bq[j][t]));                         \
                    const __m512i qh = _mm512_cvtepi8_epi16(                       \
                        _mm512_extracti64x4_epi64(bq[j][t], 1));                   \
                    const __m512i rl = _mm512_cvtepi8_epi16(                       \
                        _mm512_castsi512_si256(br[j][t]));                         \
                    const __m512i rh = _mm512_cvtepi8_epi16(                       \
                        _mm512_extracti64x4_epi64(br[j][t], 1));                   \
                    tlo[j][t] = _mm512_add_epi16(tlo[j][t],                        \
                        _mm512_add_epi16(_mm512_slli_epi16(ql, 5), rl));           \
                    thi[j][t] = _mm512_add_epi16(thi[j][t],                        \
                        _mm512_add_epi16(_mm512_slli_epi16(qh, 5), rh));           \
                }                                                                  \
            }                                                                      \
        }                                                                          \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++) {                                            \
            const int rj = rbase + 64 * j;                                         \
            if (rj >= M) continue;                                                 \
            int nvalid = M - rj;                                                   \
            if (nvalid > 64) nvalid = 64;                                          \
            _Pragma("GCC unroll 4")                                                \
            for (int t = 0; t < (NT); t++)                                         \
                kerna_reglut_flush64(tlo[j][t], thi[j][t],                         \
                    Y + (size_t)(t0 + t) * (size_t)M + rj, nvalid);                \
        }                                                                          \
    }                                                                              \
}
KERNA_REGLUT5_TILE_VBMI(nt4_r1, 4, 1)
KERNA_REGLUT5_TILE_VBMI(nt2_r2, 2, 2)
KERNA_REGLUT5_TILE_VBMI(nt1_r4, 1, 4)

/* ---- 2-bit shared table build (VBMI): one (token, block) = 256 B Q/R ---- */
static void kerna_reglut2_build_tables_vbmi(const i2_mat_t *W2, const int8_t *X,
                                            int t0, int nt, int b0, int gc,
                                            int8_t *tables, int tid, int nth)
{
    const int K = W2->K;
    const __m512i sixteen = _mm512_set1_epi16(16);
    const __m512i mask31 = _mm512_set1_epi16(31);
    int16_t x16[KERNA_REGLUT_NT][KERNA_REGLUT_G * 4];
    for (int tt = 0; tt < nt; tt++) {
        const int8_t *xt = X + (size_t)(t0 + tt) * (size_t)K;
        kerna_reglut_widen2(xt, K, b0, gc, x16[tt]);
        for (int g = tid; g < gc; g += nth) {
            const int16_t *xb = x16[tt] + 4 * g;
            const __m512i x0 = _mm512_set1_epi16(xb[0]);
            const __m512i x1 = _mm512_set1_epi16(xb[1]);
            const __m512i x2 = _mm512_set1_epi16(xb[2]);
            const __m512i x3 = _mm512_set1_epi16(xb[3]);
            int8_t *dst = tables + ((size_t)g * (size_t)nt + (size_t)tt) * KERNA_REGLUT_TSTRIDE;
            for (int gg = 0; gg < 4; gg++) {
                const int off = gg * 32;
                __m512i t = _mm512_mullo_epi16(
                    _mm512_load_si512((const void *)(g_reglut_i2_digits[0] + off)), x0);
                t = _mm512_add_epi16(t, _mm512_mullo_epi16(
                    _mm512_load_si512((const void *)(g_reglut_i2_digits[1] + off)), x1));
                t = _mm512_add_epi16(t, _mm512_mullo_epi16(
                    _mm512_load_si512((const void *)(g_reglut_i2_digits[2] + off)), x2));
                t = _mm512_add_epi16(t, _mm512_mullo_epi16(
                    _mm512_load_si512((const void *)(g_reglut_i2_digits[3] + off)), x3));
                const __m512i tp = _mm512_add_epi16(t, sixteen);
                const __m512i q = _mm512_srai_epi16(tp, 5);
                const __m512i r = _mm512_sub_epi16(_mm512_and_si512(tp, mask31), sixteen);
                _mm512_mask_cvtepi16_storeu_epi8(dst + off, (__mmask32)0xFFFFFFFFu, q);
                _mm512_mask_cvtepi16_storeu_epi8(dst + 128 + off, (__mmask32)0xFFFFFFFFu, r);
            }
        }
    }
}

/* ---- 2-bit register-blocked tile kernel (VBMI) ------------------------- */
/* Weight layout: block-major repack2[b * Mpad64 + r] (64 rows contiguous). */
#define KERNA_REGLUT2_TILE_VBMI(SFX, NT, R)                                       \
static void kerna_reglut2_tile_##SFX(const i2_mat_t *W2, const uint8_t *repack2,   \
                                     const int8_t *tables, const int8_t *X,        \
                                     int t0, int32_t *Y,                           \
                                     int b0, int gc, int M, int rt0, int rt1)      \
{                                                                                  \
    (void)W2; (void)X;                                                             \
    const int MP = ((M + 63) / 64) * 64;                                           \
    const __m512i zero = _mm512_setzero_si512();                                   \
    const __m512i mask7f = _mm512_set1_epi8((char)0x7F);                           \
    const __m512i m0 = _mm512_load_si512((const void *)(g_reglut_i2_code + 0));    \
    const __m512i m1 = _mm512_load_si512((const void *)(g_reglut_i2_code + 64));   \
    const __m512i m2 = _mm512_load_si512((const void *)(g_reglut_i2_code + 128));  \
    const __m512i m3 = _mm512_load_si512((const void *)(g_reglut_i2_code + 192));  \
    for (int rt = rt0; rt < rt1; rt++) {                                           \
        const int rbase = rt * 64 * (R);                                           \
        const uint8_t *basej[R];                                                   \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++) {                                            \
            const int rj = rbase + 64 * j;                                         \
            const int ro = (rj < MP) ? rj : (MP - 64);                             \
            basej[j] = repack2 + (size_t)ro;                                        \
        }                                                                          \
        __m512i tlo[R][NT], thi[R][NT];                                            \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++) {                                            \
            _Pragma("GCC unroll 4")                                                \
            for (int t = 0; t < (NT); t++) {                                       \
                tlo[j][t] = zero; thi[j][t] = zero;                                \
            }                                                                      \
        }                                                                          \
        for (int g0 = 0; g0 < gc; g0 += KERNA_REGLUT_ACC) {                        \
            const int ge = (g0 + KERNA_REGLUT_ACC < gc)                            \
                         ? (g0 + KERNA_REGLUT_ACC) : gc;                           \
            __m512i bq[R][NT], br[R][NT];                                          \
            _Pragma("GCC unroll 4")                                                \
            for (int j = 0; j < (R); j++) {                                        \
                _Pragma("GCC unroll 4")                                            \
                for (int t = 0; t < (NT); t++) {                                   \
                    bq[j][t] = zero; br[j][t] = zero;                              \
                }                                                                  \
            }                                                                      \
            for (int g = g0; g < ge; g++) {                                        \
                __m512i code[R];                                                   \
                _Pragma("GCC unroll 4")                                            \
                for (int j = 0; j < (R); j++) {                                    \
                    const __m512i w = _mm512_load_si512((const void *)(             \
                        basej[j] + (size_t)(b0 + g) * (size_t)MP));                \
                    const __m512i idx7 = _mm512_and_si512(w, mask7f);              \
                    const __m512i lo = _mm512_permutex2var_epi8(m0, idx7, m1);     \
                    const __m512i hi = _mm512_permutex2var_epi8(m2, idx7, m3);     \
                    const __mmask64 bit7 = _mm512_movepi8_mask(w);                 \
                    code[j] = _mm512_mask_blend_epi8(bit7, lo, hi);                \
                }                                                                  \
                _Pragma("GCC unroll 4")                                            \
                for (int t = 0; t < (NT); t++) {                                   \
                    const int8_t *Tp = tables                                    \
                        + ((size_t)g * (NT) + (size_t)t) * KERNA_REGLUT_TSTRIDE;      \
                    const __m512i tq0 = _mm512_load_si512((const void *)(Tp + 0)); \
                    const __m512i tq1 = _mm512_load_si512((const void *)(Tp + 64));\
                    const __m512i tr0 = _mm512_load_si512((const void *)(Tp + 128));\
                    const __m512i tr1 = _mm512_load_si512((const void *)(Tp + 192));\
                    _Pragma("GCC unroll 4")                                        \
                    for (int j = 0; j < (R); j++) {                                \
                        const __m512i q = _mm512_permutex2var_epi8(tq0, code[j], tq1); \
                        const __m512i r = _mm512_permutex2var_epi8(tr0, code[j], tr1); \
                        bq[j][t] = _mm512_add_epi8(bq[j][t], q);                   \
                        br[j][t] = _mm512_add_epi8(br[j][t], r);                   \
                    }                                                              \
                }                                                                  \
            }                                                                      \
            _Pragma("GCC unroll 4")                                                \
            for (int j = 0; j < (R); j++) {                                        \
                _Pragma("GCC unroll 4")                                            \
                for (int t = 0; t < (NT); t++) {                                   \
                    const __m512i ql = _mm512_cvtepi8_epi16(                       \
                        _mm512_castsi512_si256(bq[j][t]));                         \
                    const __m512i qh = _mm512_cvtepi8_epi16(                       \
                        _mm512_extracti64x4_epi64(bq[j][t], 1));                   \
                    const __m512i rl = _mm512_cvtepi8_epi16(                       \
                        _mm512_castsi512_si256(br[j][t]));                         \
                    const __m512i rh = _mm512_cvtepi8_epi16(                       \
                        _mm512_extracti64x4_epi64(br[j][t], 1));                   \
                    tlo[j][t] = _mm512_add_epi16(tlo[j][t],                        \
                        _mm512_add_epi16(_mm512_slli_epi16(ql, 5), rl));           \
                    thi[j][t] = _mm512_add_epi16(thi[j][t],                        \
                        _mm512_add_epi16(_mm512_slli_epi16(qh, 5), rh));           \
                }                                                                  \
            }                                                                      \
        }                                                                          \
        _Pragma("GCC unroll 4")                                                    \
        for (int j = 0; j < (R); j++) {                                            \
            const int rj = rbase + 64 * j;                                         \
            if (rj >= M) continue;                                                 \
            int nvalid = M - rj;                                                   \
            if (nvalid > 64) nvalid = 64;                                          \
            _Pragma("GCC unroll 4")                                                \
            for (int t = 0; t < (NT); t++)                                         \
                kerna_reglut_flush64(tlo[j][t], thi[j][t],                         \
                    Y + (size_t)(t0 + t) * (size_t)M + rj, nvalid);                \
        }                                                                          \
    }                                                                              \
}
KERNA_REGLUT2_TILE_VBMI(nt4_r1, 4, 1)
KERNA_REGLUT2_TILE_VBMI(nt2_r2, 2, 2)
KERNA_REGLUT2_TILE_VBMI(nt1_r4, 1, 4)

#endif /* KERNA_REGLUT_HAS_VBMI */

/* ------------------------------------------------------------------------- */
/* AVX2 path (5-trit and 2-bit): int32 tables + int32 lane gather             */
/* ------------------------------------------------------------------------- */

#if KERNA_REGLUT_HAS_AVX2

/* 2-bit block-major repack: repack2[b * Mpad64 + r] = W2->w[r*nb + b],
 * padding rows M..Mpad64-1 with 0 byte (code 40 -> trit 0 -> contributes 0). */
static void kerna_reglut2_repack(const i2_mat_t *W2, uint8_t *repack2, int tid, int nth)
{
    const int M = W2->M, nb = W2->nblocks;
    const int MP = ((M + 63) / 64) * 64;
    for (int b = tid; b < nb; b += nth) {
        uint8_t *dst = repack2 + (size_t)b * (size_t)MP;
        for (int r = 0; r < M; r++)
            dst[r] = W2->w[(size_t)r * (size_t)nb + (size_t)b];
        for (int r = M; r < MP; r++) dst[r] = 0;
    }
}

static void kerna_reglut5_build_tables_avx2(const lut_mat_t *W, const int8_t *X,
                                            int t0, int nt, int b0, int gc,
                                            int8_t *tables, int tid, int nth)
{
    const int K = W->K;
    int16_t x16[KERNA_REGLUT_NT][KERNA_REGLUT_G * 5];
    for (int tt = 0; tt < nt; tt++) {
        const int8_t *xt = X + (size_t)(t0 + tt) * (size_t)K;
        kerna_reglut_widen5(xt, K, b0, gc, x16[tt]);
        for (int g = tid; g < gc; g += nth) {
            const int16_t *xb = x16[tt] + 5 * g;
            int32_t *T32 = (int32_t *)(tables
                + ((size_t)g * (size_t)nt + (size_t)tt) * KERNA_REGLUT_TSTRIDE32);
            for (int v0 = 0; v0 < 128; v0 += 8) {
                __m256i s = _mm256_setzero_si256();
                for (int q = 0; q < 5; q++) {
                    const __m256i d = _mm256_cvtepi16_epi32(
                        _mm_loadu_si128((const __m128i *)(const void *)(g_digits[q] + v0)));
                    s = _mm256_add_epi32(s, _mm256_mullo_epi32(d, _mm256_set1_epi32((int)xb[q])));
                }
                _mm256_storeu_si256((__m256i *)(void *)(T32 + v0), s);
            }
        }
    }
}

static void kerna_reglut2_build_tables_avx2(const i2_mat_t *W2, const int8_t *X,
                                            int t0, int nt, int b0, int gc,
                                            int8_t *tables, int tid, int nth)
{
    const int K = W2->K;
    int16_t x16[KERNA_REGLUT_NT][KERNA_REGLUT_G * 4];
    for (int tt = 0; tt < nt; tt++) {
        const int8_t *xt = X + (size_t)(t0 + tt) * (size_t)K;
        kerna_reglut_widen2(xt, K, b0, gc, x16[tt]);
        for (int g = tid; g < gc; g += nth) {
            const int16_t *xb = x16[tt] + 4 * g;
            int32_t *T32 = (int32_t *)(tables
                + ((size_t)g * (size_t)nt + (size_t)tt) * KERNA_REGLUT_TSTRIDE32);
            for (int v0 = 0; v0 < 128; v0 += 8) {
                __m256i s = _mm256_setzero_si256();
                for (int q = 0; q < 4; q++) {
                    const __m256i d = _mm256_cvtepi16_epi32(
                        _mm_loadu_si128((const __m128i *)(const void *)(g_reglut_i2_digits[q] + v0)));
                    s = _mm256_add_epi32(s, _mm256_mullo_epi32(d, _mm256_set1_epi32((int)xb[q])));
                }
                _mm256_storeu_si256((__m256i *)(void *)(T32 + v0), s);
            }
        }
    }
}

/* AVX2 5-trit tile: NT tokens x R 8-row units per pass (R=1 here). */
#define KERNA_REGLUT5_TILE_AVX2(SFX, NT, R)                                        \
static void kerna_reglut5_tile_avx2_##SFX(const lut_mat_t *W, const int8_t *tables, \
                                     const int8_t *X, int t0, int32_t *Y,           \
                                     int b0, int gc, int M, int rt0, int rt1)       \
{                                                                                   \
    (void)X;                                                                        \
    const int TL = W->trows;                                                        \
    const int b0s = (b0 / 32) * 32;                                                 \
    const int relb = b0 - b0s;                                                      \
    for (int rt = rt0; rt < rt1; rt++) {                                            \
        const int rbase = rt * 8 * (R);                                             \
        const int8_t *basej[R];                                                     \
        _Pragma("GCC unroll 4")                                                     \
        for (int j = 0; j < (R); j++)                                               \
            basej[j] = kerna_reglut5_chunk_base(W, b0, rbase + 8 * j);              \
        __m256i acc[R][NT];                                                         \
        _Pragma("GCC unroll 4")                                                     \
        for (int j = 0; j < (R); j++) {                                             \
            _Pragma("GCC unroll 4")                                                 \
            for (int t = 0; t < (NT); t++) acc[j][t] = _mm256_setzero_si256();      \
        }                                                                           \
        for (int g = 0; g < gc; g++) {                                              \
            __m256i w32[R];                                                         \
            __m256i idx[R];                                                         \
            _Pragma("GCC unroll 4")                                                 \
            for (int j = 0; j < (R); j++) {                                         \
                const __m128i wb = _mm_loadl_epi64((const __m128i *)(const void *) \
                    (basej[j] + (size_t)(relb + g) * (size_t)TL));                  \
                w32[j] = _mm256_cvtepi8_epi32(wb);                                  \
                idx[j] = _mm256_abs_epi32(w32[j]);                                  \
            }                                                                       \
            _Pragma("GCC unroll 4")                                                 \
            for (int t = 0; t < (NT); t++) {                                        \
                const int32_t *T32 = (const int32_t *)(tables                     \
                    + ((size_t)g * (NT) + (size_t)t) * KERNA_REGLUT_TSTRIDE32); \
                _Pragma("GCC unroll 4")                                             \
                for (int j = 0; j < (R); j++) {                                     \
                    __m256i v = _mm256_i32gather_epi32(T32, idx[j], 4);             \
                    v = _mm256_sign_epi32(v, w32[j]);                               \
                    acc[j][t] = _mm256_add_epi32(acc[j][t], v);                     \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        _Pragma("GCC unroll 4")                                                     \
        for (int j = 0; j < (R); j++) {                                             \
            const int rj = rbase + 8 * j;                                           \
            if (rj >= M) continue;                                                  \
            int nvalid = M - rj;                                                    \
            if (nvalid > 8) nvalid = 8;                                             \
            const __m256i vmk = _mm256_cmpgt_epi32(                                 \
                _mm256_set1_epi32(nvalid),                                          \
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));                         \
            _Pragma("GCC unroll 4")                                                 \
            for (int t = 0; t < (NT); t++) {                                        \
                int32_t *dst = Y + (size_t)(t0 + t) * (size_t)M + rj;               \
                __m256i cur = _mm256_maskload_epi32(dst, vmk);                      \
                _mm256_maskstore_epi32(dst, vmk,                                    \
                    _mm256_add_epi32(cur, acc[j][t]));                              \
            }                                                                       \
        }                                                                           \
    }                                                                               \
}
KERNA_REGLUT5_TILE_AVX2(nt4_r1, 4, 1)
KERNA_REGLUT5_TILE_AVX2(nt2_r2, 2, 2)
KERNA_REGLUT5_TILE_AVX2(nt1_r4, 1, 4)

#define KERNA_REGLUT2_TILE_AVX2(SFX, NT, R)                                        \
static void kerna_reglut2_tile_avx2_##SFX(const i2_mat_t *W2, const uint8_t *repack2, \
                                     const int8_t *tables, const int8_t *X,         \
                                     int t0, int32_t *Y,                            \
                                     int b0, int gc, int M, int rt0, int rt1)       \
{                                                                                   \
    (void)W2; (void)X;                                                              \
    const int MP = ((M + 63) / 64) * 64;                                            \
    for (int rt = rt0; rt < rt1; rt++) {                                            \
        const int rbase = rt * 8 * (R);                                             \
        const uint8_t *basej[R];                                                    \
        _Pragma("GCC unroll 4")                                                     \
        for (int j = 0; j < (R); j++) {                                             \
            const int rj = rbase + 8 * j;                                           \
            const int ro = (rj < MP) ? rj : (MP - 8);                               \
            basej[j] = repack2 + (size_t)ro;                                         \
        }                                                                           \
        __m256i acc[R][NT];                                                         \
        _Pragma("GCC unroll 4")                                                     \
        for (int j = 0; j < (R); j++) {                                             \
            _Pragma("GCC unroll 4")                                                 \
            for (int t = 0; t < (NT); t++) acc[j][t] = _mm256_setzero_si256();      \
        }                                                                           \
        for (int g = 0; g < gc; g++) {                                              \
            __m256i code[R];                                                        \
            _Pragma("GCC unroll 4")                                                 \
            for (int j = 0; j < (R); j++) {                                         \
                const __m128i wb = _mm_loadl_epi64((const __m128i *)(const void *) \
                    (basej[j] + (size_t)(b0 + g) * (size_t)MP));                    \
                const __m256i wu = _mm256_cvtepu8_epi32(wb);                        \
                code[j] = _mm256_i32gather_epi32(g_reglut_i2_code32, wu, 4);        \
            }                                                                       \
            _Pragma("GCC unroll 4")                                                 \
            for (int t = 0; t < (NT); t++) {                                        \
                const int32_t *T32 = (const int32_t *)(tables                     \
                    + ((size_t)g * (NT) + (size_t)t) * KERNA_REGLUT_TSTRIDE32); \
                _Pragma("GCC unroll 4")                                             \
                for (int j = 0; j < (R); j++) {                                     \
                    const __m256i v = _mm256_i32gather_epi32(T32, code[j], 4);      \
                    acc[j][t] = _mm256_add_epi32(acc[j][t], v);                     \
                }                                                                   \
            }                                                                       \
        }                                                                           \
        _Pragma("GCC unroll 4")                                                     \
        for (int j = 0; j < (R); j++) {                                             \
            const int rj = rbase + 8 * j;                                           \
            if (rj >= M) continue;                                                  \
            int nvalid = M - rj;                                                    \
            if (nvalid > 8) nvalid = 8;                                             \
            const __m256i vmk = _mm256_cmpgt_epi32(                                 \
                _mm256_set1_epi32(nvalid),                                          \
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));                         \
            _Pragma("GCC unroll 4")                                                 \
            for (int t = 0; t < (NT); t++) {                                        \
                int32_t *dst = Y + (size_t)(t0 + t) * (size_t)M + rj;               \
                __m256i cur = _mm256_maskload_epi32(dst, vmk);                      \
                _mm256_maskstore_epi32(dst, vmk,                                    \
                    _mm256_add_epi32(cur, acc[j][t]));                              \
            }                                                                       \
        }                                                                           \
    }                                                                               \
}
KERNA_REGLUT2_TILE_AVX2(nt4_r1, 4, 1)
KERNA_REGLUT2_TILE_AVX2(nt2_r2, 2, 2)
KERNA_REGLUT2_TILE_AVX2(nt1_r4, 1, 4)

#endif /* KERNA_REGLUT_HAS_AVX2 */

/* ------------------------------------------------------------------------- */
/* Generic tile worker (shared-table build + barrier + row-tile compute)      */
/* ------------------------------------------------------------------------- */

/* 5-trit operations table: one entry per compiled SIMD path. */
typedef struct {
    void (*build)(const lut_mat_t *W, const int8_t *X, int t0, int nt, int b0, int gc,
                  int8_t *tables, int tid, int nth);
    void (*tile4)(const lut_mat_t *W, const int8_t *tables, const int8_t *X, int t0,
                  int32_t *Y, int b0, int gc, int M, int rt0, int rt1);
    void (*tile2)(const lut_mat_t *W, const int8_t *tables, const int8_t *X, int t0,
                  int32_t *Y, int b0, int gc, int M, int rt0, int rt1);
    void (*tile1)(const lut_mat_t *W, const int8_t *tables, const int8_t *X, int t0,
                  int32_t *Y, int b0, int gc, int M, int rt0, int rt1);
    int unit4, unit2, unit1;   /* rows per row-tile for NT=4/2/1 tiles */
} kerna_reglut5_ops_t;

typedef struct {
    void (*build)(const i2_mat_t *W2, const int8_t *X, int t0, int nt, int b0, int gc,
                  int8_t *tables, int tid, int nth);
    void (*tile4)(const i2_mat_t *W2, const uint8_t *repack2, const int8_t *tables,
                  const int8_t *X, int t0, int32_t *Y, int b0, int gc, int M, int rt0, int rt1);
    void (*tile2)(const i2_mat_t *W2, const uint8_t *repack2, const int8_t *tables,
                  const int8_t *X, int t0, int32_t *Y, int b0, int gc, int M, int rt0, int rt1);
    void (*tile1)(const i2_mat_t *W2, const uint8_t *repack2, const int8_t *tables,
                  const int8_t *X, int t0, int32_t *Y, int b0, int gc, int M, int rt0, int rt1);
    void (*repack)(const i2_mat_t *W2, uint8_t *repack2, int tid, int nth);
    int unit4, unit2, unit1;
} kerna_reglut2_ops_t;

typedef struct {
    const lut_mat_t *W;
    const i2_mat_t *W2;
    const int8_t *X;
    int N;
    int32_t *Y;
    kerna_reglut_ws_t *ws;
    int tile_mode;      /* 0 auto / 4 / 2 / 1 */
} kerna_reglut_job_t;

/* Next token-tile width for `rem` remaining tokens given forced mode. */
static inline int kerna_reglut_pick_nt(int rem, int mode, int width)
{
    if (width >= 2 && rem >= width) return width;
    if (mode == 0) {
        /* auto: fixed width passed in (width=4), tail -> 1 token tile */
        return 1;
    }
    return 1;
}

#if KERNA_REGLUT_HAS_VBMI || KERNA_REGLUT_HAS_AVX2
/* Number of token tiles for a token-tile width (full tiles of `width`
 * tokens; each leftover token is a single-token tile). */
static inline int kerna_reglut_tile_count(int N, int width)
{
    return N / width + (N - (N / width) * width);
}
static inline void kerna_reglut_tile_at(int N, int width, int idx, int *t0, int *nt)
{
    const int full = N / width;
    if (idx < full) { *t0 = idx * width; *nt = width; return; }
    *t0 = full * width + (idx - full);
    *nt = 1;
}

/* One (token tile, block group) step on a private table buffer: build the
 * tile's L1 table group, then run the tile kernel over output-row tiles
 * [rt0, rt1).  No cross-thread state: the buffer belongs to this worker. */
static void kerna_reglut5_tile_step(const kerna_reglut5_ops_t *ops, const lut_mat_t *W,
                                    const int8_t *X, int t0, int nt, int32_t *Y,
                                    int b0, int gc, int M, int rt0, int rt1,
                                    int8_t *tbuf)
{
    ops->build(W, X, t0, nt, b0, gc, tbuf, 0, 1);
    if (rt1 <= rt0) return;
    if (nt == 4)      ops->tile4(W, tbuf, X, t0, Y, b0, gc, M, rt0, rt1);
    else if (nt == 2) ops->tile2(W, tbuf, X, t0, Y, b0, gc, M, rt0, rt1);
    else              ops->tile1(W, tbuf, X, t0, Y, b0, gc, M, rt0, rt1);
}

static void kerna_reglut2_tile_step(const kerna_reglut2_ops_t *ops, const i2_mat_t *W2,
                                    const int8_t *X, int t0, int nt, int32_t *Y,
                                    int b0, int gc, int M, int rt0, int rt1,
                                    const uint8_t *repack2, int8_t *tbuf)
{
    ops->build(W2, X, t0, nt, b0, gc, tbuf, 0, 1);
    if (rt1 <= rt0) return;
    if (nt == 4)      ops->tile4(W2, repack2, tbuf, X, t0, Y, b0, gc, M, rt0, rt1);
    else if (nt == 2) ops->tile2(W2, repack2, tbuf, X, t0, Y, b0, gc, M, rt0, rt1);
    else              ops->tile1(W2, repack2, tbuf, X, t0, Y, b0, gc, M, rt0, rt1);
}

static inline int kerna_reglut_row_unit(int nt, const kerna_reglut5_ops_t *ops)
{
    return (nt == 4) ? ops->unit4 : (nt == 2 ? ops->unit2 : ops->unit1);
}
static inline int kerna_reglut_row_unit2(int nt, const kerna_reglut2_ops_t *ops)
{
    return (nt == 4) ? ops->unit4 : (nt == 2 ? ops->unit2 : ops->unit1);
}

/* Pool/1T worker for 5-trit RegLUT.
 *   - tile-parallel: when the number of token tiles >= nth, worker tid owns
 *     whole token tiles idx = tid, tid+nth, ... (each builds its own L1 table
 *     group into its private slot; tables are shared across all output rows
 *     of the tile; no synchronisation);
 *   - output-row split: when fewer tiles than workers (N < nth*width), every
 *     worker runs the same small tile(s) over a disjoint output-row slice;
 *     the table build is duplicated per worker (small, parallel, no barrier).
 * Both branches are exact integer accumulation -> 4T == 1T bit-identical. */
static void kerna_reglut5_worker_impl(void *argp, int tid, int nth,
                                      const kerna_reglut5_ops_t *ops)
{
    kerna_reglut_job_t *jb = (kerna_reglut_job_t *)argp;
    const lut_mat_t *W = jb->W;
    const int M = W->M, nb = W->nblocks;
    kerna_reglut_ws_t *ws = jb->ws;
    int width = 2;
    if (jb->tile_mode == 4) width = 4;
    else if (jb->tile_mode == 1) width = 1;
    else if (nth > 1 && jb->N / 4 >= nth) width = 4;           /* pool: 1 weight stream per 4 tokens */
    else if (kerna_reglut_tile_count(jb->N, 2) < nth && jb->N >= nth) width = 1;
    const int slot = (tid >= 0 && tid < KERNA_REGLUT_WS_SLOTS) ? tid : 0;
    int8_t *tbuf = ws->tables + (size_t)slot * kerna_reglut_table_buf_bytes();
    const int ntiles = kerna_reglut_tile_count(jb->N, width);
    if (ntiles >= nth) {
        for (int idx = tid; idx < ntiles; idx += nth) {
            int t0, nt;
            kerna_reglut_tile_at(jb->N, width, idx, &t0, &nt);
            const int unit = kerna_reglut_row_unit(nt, ops);
            const int nrt = (M + unit - 1) / unit;
            memset(jb->Y + (size_t)t0 * (size_t)M, 0, (size_t)nt * (size_t)M * sizeof(int32_t));
            for (int b0 = 0; b0 < nb; b0 += KERNA_REGLUT_G) {
                const int gc = (nb - b0 < KERNA_REGLUT_G) ? (nb - b0) : KERNA_REGLUT_G;
                kerna_reglut5_tile_step(ops, W, jb->X, t0, nt, jb->Y, b0, gc, M, 0, nrt, tbuf);
            }
        }
    } else {
        for (int idx = 0; idx < ntiles; idx++) {
            int t0, nt;
            kerna_reglut_tile_at(jb->N, width, idx, &t0, &nt);
            const int unit = kerna_reglut_row_unit(nt, ops);
            const int nrt = (M + unit - 1) / unit;
            int rt0, rt1;
            kerna_split_range(nrt, tid, nth, &rt0, &rt1);
            if (rt1 <= rt0) continue;
            const int rlo = rt0 * unit;
            int rhi = rt1 * unit;
            if (rhi > M) rhi = M;
            const size_t bytes = (size_t)(rhi - rlo) * sizeof(int32_t);
            for (int tt = 0; tt < nt; tt++)
                memset(jb->Y + (size_t)(t0 + tt) * (size_t)M + rlo, 0, bytes);
            for (int b0 = 0; b0 < nb; b0 += KERNA_REGLUT_G) {
                const int gc = (nb - b0 < KERNA_REGLUT_G) ? (nb - b0) : KERNA_REGLUT_G;
                kerna_reglut5_tile_step(ops, W, jb->X, t0, nt, jb->Y, b0, gc, M, rt0, rt1, tbuf);
            }
        }
    }
}

static void kerna_reglut2_worker_impl(void *argp, int tid, int nth,
                                      const kerna_reglut2_ops_t *ops)
{
    kerna_reglut_job_t *jb = (kerna_reglut_job_t *)argp;
    const i2_mat_t *W2 = jb->W2;
    const int M = W2->M, nb = W2->nblocks;
    kerna_reglut_ws_t *ws = jb->ws;
    int width = 2;
    if (jb->tile_mode == 4) width = 4;
    else if (jb->tile_mode == 1) width = 1;
    else if (nth > 1 && jb->N / 4 >= nth) width = 4;
    else if (kerna_reglut_tile_count(jb->N, 2) < nth && jb->N >= nth) width = 1;
    const int slot = (tid >= 0 && tid < KERNA_REGLUT_WS_SLOTS) ? tid : 0;
    int8_t *tbuf = ws->tables + (size_t)slot * kerna_reglut_table_buf_bytes();
    /* one-time block-major repack of the row-major 2-bit payload, disjoint
     * blocks per worker -> no synchronisation needed before any worker
     * touches its own token tiles (wait: compute below needs ALL blocks of
     * repack2, so parallel repack requires a sync; do the repack here by
     * worker 0 before the pool?  see kerna_reglut2_repack_split below). */
    const int ntiles = kerna_reglut_tile_count(jb->N, width);
    if (ntiles >= nth) {
        for (int idx = tid; idx < ntiles; idx += nth) {
            int t0, nt;
            kerna_reglut_tile_at(jb->N, width, idx, &t0, &nt);
            const int unit = kerna_reglut_row_unit2(nt, ops);
            const int nrt = (M + unit - 1) / unit;
            memset(jb->Y + (size_t)t0 * (size_t)M, 0, (size_t)nt * (size_t)M * sizeof(int32_t));
            for (int b0 = 0; b0 < nb; b0 += KERNA_REGLUT_G) {
                const int gc = (nb - b0 < KERNA_REGLUT_G) ? (nb - b0) : KERNA_REGLUT_G;
                kerna_reglut2_tile_step(ops, W2, jb->X, t0, nt, jb->Y, b0, gc, M, 0, nrt,
                                        ws->repack2, tbuf);
            }
        }
    } else {
        for (int idx = 0; idx < ntiles; idx++) {
            int t0, nt;
            kerna_reglut_tile_at(jb->N, width, idx, &t0, &nt);
            const int unit = kerna_reglut_row_unit2(nt, ops);
            const int nrt = (M + unit - 1) / unit;
            int rt0, rt1;
            kerna_split_range(nrt, tid, nth, &rt0, &rt1);
            if (rt1 <= rt0) continue;
            const int rlo = rt0 * unit;
            int rhi = rt1 * unit;
            if (rhi > M) rhi = M;
            const size_t bytes = (size_t)(rhi - rlo) * sizeof(int32_t);
            for (int tt = 0; tt < nt; tt++)
                memset(jb->Y + (size_t)(t0 + tt) * (size_t)M + rlo, 0, bytes);
            for (int b0 = 0; b0 < nb; b0 += KERNA_REGLUT_G) {
                const int gc = (nb - b0 < KERNA_REGLUT_G) ? (nb - b0) : KERNA_REGLUT_G;
                kerna_reglut2_tile_step(ops, W2, jb->X, t0, nt, jb->Y, b0, gc, M, rt0, rt1,
                                        ws->repack2, tbuf);
            }
        }
    }
}
#endif /* VBMI || AVX2 */

#if KERNA_REGLUT_HAS_VBMI
static void kerna_reglut5_worker_vbmi(void *argp, int tid, int nth)
{
    static const kerna_reglut5_ops_t ops = {
        kerna_reglut5_build_tables_vbmi,
        kerna_reglut5_tile_nt4_r1, kerna_reglut5_tile_nt2_r2, kerna_reglut5_tile_nt1_r4,
        64, 128, 256
    };
    kerna_reglut5_worker_impl(argp, tid, nth, &ops);
}
static void kerna_reglut2_worker_vbmi(void *argp, int tid, int nth)
{
    static const kerna_reglut2_ops_t ops = {
        kerna_reglut2_build_tables_vbmi,
        kerna_reglut2_tile_nt4_r1, kerna_reglut2_tile_nt2_r2, kerna_reglut2_tile_nt1_r4,
        kerna_reglut2_repack,
        64, 128, 256
    };
    kerna_reglut2_worker_impl(argp, tid, nth, &ops);
}
#endif

#if KERNA_REGLUT_HAS_AVX2
static void kerna_reglut5_worker_avx2(void *argp, int tid, int nth)
{
    static const kerna_reglut5_ops_t ops = {
        kerna_reglut5_build_tables_avx2,
        kerna_reglut5_tile_avx2_nt4_r1, kerna_reglut5_tile_avx2_nt2_r2, kerna_reglut5_tile_avx2_nt1_r4,
        8, 16, 32
    };
    kerna_reglut5_worker_impl(argp, tid, nth, &ops);
}
static void kerna_reglut2_worker_avx2(void *argp, int tid, int nth)
{
    static const kerna_reglut2_ops_t ops = {
        kerna_reglut2_build_tables_avx2,
        kerna_reglut2_tile_avx2_nt4_r1, kerna_reglut2_tile_avx2_nt2_r2, kerna_reglut2_tile_avx2_nt1_r4,
        kerna_reglut2_repack,
        8, 16, 32
    };
    kerna_reglut2_worker_impl(argp, tid, nth, &ops);
}
#endif

/* ------------------------------------------------------------------------- */
/* Public API                                                                 */
/* ------------------------------------------------------------------------- */

static int kerna_reglut_ws_ok(const kerna_reglut_ws_t *ws, int M, int K)
{
    return ws && ws->magic == KERNA_REGLUT_MAGIC && ws->tables && ws->repack2
        && ws->M == M && ws->K == K;
}

static int kerna_reglut5_checks(const lut_mat_t *W, const int8_t *X, int N, const int32_t *Y)
{
    if (!W || !X || !Y || N <= 0) return -1;
    if (W->M <= 0 || W->K <= 0 || !W->w || W->nblocks <= 0 || W->Mpad <= 0 || W->trows <= 0) return -1;
    if (W->nblocks != (W->K + 4) / 5) return -1;
    return 0;
}

static int kerna_reglut2_checks(const i2_mat_t *W2, const int8_t *X, int N, const int32_t *Y)
{
    if (!W2 || !X || !Y || N <= 0) return -1;
    if (W2->M <= 0 || W2->K <= 0 || !W2->w || W2->nblocks <= 0) return -1;
    if (W2->nblocks != (W2->K + 3) / 4 || W2->Kpad != W2->nblocks * 4) return -1;
    return 0;
}

static int kerna_reglut_matmul5(const lut_mat_t *W, const int8_t *X, int N,
                                int32_t *Y, kerna_reglut_ws_t *ws)
{
    if (kerna_reglut5_checks(W, X, N, Y) != 0) return -1;
    kerna_reglut_ws_t local;
    kerna_reglut_ws_t *w = ws;
    int owned = 0;
    if (!w) {
        if (kerna_reglut_ws_init(&local, W->M, W->K) != 0) return -1;
        w = &local; owned = 1;
    } else if (!kerna_reglut_ws_ok(w, W->M, W->K) || w->nblocks5 != W->nblocks) {
        return -1;
    }
    const int path = kerna_reglut_simd_path();
    kerna_reglut_job_t jb;
    jb.W = W; jb.W2 = NULL; jb.X = X; jb.N = N; jb.Y = Y; jb.ws = w;
    jb.tile_mode = kerna_reglut_tile_mode();
    if (path == 512) {
#if KERNA_REGLUT_HAS_VBMI
        kerna_reglut5_worker_vbmi(&jb, 0, 1);
#endif
    } else if (path == 2) {
#if KERNA_REGLUT_HAS_AVX2
        kerna_reglut5_worker_avx2(&jb, 0, 1);
#endif
    } else {
        kerna_reglut5_scalar(W, X, N, Y);
    }
    if (owned) kerna_reglut_ws_free(w);
    return 0;
}

static int kerna_reglut_matmul2(const i2_mat_t *W2, const int8_t *X, int N,
                                int32_t *Y, kerna_reglut_ws_t *ws)
{
    if (kerna_reglut2_checks(W2, X, N, Y) != 0) return -1;
    kerna_reglut_ws_t local;
    kerna_reglut_ws_t *w = ws;
    int owned = 0;
    if (!w) {
        if (kerna_reglut_ws_init(&local, W2->M, W2->K) != 0) return -1;
        w = &local; owned = 1;
    } else if (!kerna_reglut_ws_ok(w, W2->M, W2->K) || w->nblocks2 != W2->nblocks) {
        return -1;
    }
    const int path = kerna_reglut_simd_path();
    kerna_reglut_job_t jb;
    jb.W = NULL; jb.W2 = W2; jb.X = X; jb.N = N; jb.Y = Y; jb.ws = w;
    jb.tile_mode = kerna_reglut_tile_mode();
    if (path == 512) {
#if KERNA_REGLUT_HAS_VBMI
        kerna_reglut2_repack(W2, w->repack2, 0, 1);
        kerna_reglut2_worker_vbmi(&jb, 0, 1);
#endif
    } else if (path == 2) {
#if KERNA_REGLUT_HAS_AVX2
        kerna_reglut2_repack(W2, w->repack2, 0, 1);
        kerna_reglut2_worker_avx2(&jb, 0, 1);
#endif
    } else {
        kerna_reglut2_scalar(W2, X, N, Y);
    }
    if (owned) kerna_reglut_ws_free(w);
    return 0;
}

/* Pool variants: output-row tiles split across ctx->pool; the shared tables
 * are built once per token tile / block group by all workers together and
 * read by every worker for its own row slice.  4T == 1T bit-exact. */
static int kerna_reglut_matmul5_pool(KernaCtx *ctx, const lut_mat_t *W,
                                     const int8_t *X, int N, int32_t *Y,
                                     kerna_reglut_ws_t *ws)
{
    if (kerna_reglut5_checks(W, X, N, Y) != 0) return -1;
    kerna_reglut_ws_t local;
    kerna_reglut_ws_t *w = ws;
    int owned = 0;
    if (!w) {
        if (kerna_reglut_ws_init(&local, W->M, W->K) != 0) return -1;
        w = &local; owned = 1;
    } else if (!kerna_reglut_ws_ok(w, W->M, W->K) || w->nblocks5 != W->nblocks) {
        return -1;
    }
    const int path = kerna_reglut_simd_path();
    kerna_reglut_job_t jb;
    jb.W = W; jb.W2 = NULL; jb.X = X; jb.N = N; jb.Y = Y; jb.ws = w;
    jb.tile_mode = kerna_reglut_tile_mode();
    const long long work = (long long)W->M * (long long)N * (long long)W->K;
    const int pooled = (ctx && ctx->pool && ctx->threads > 1 && path != 0
                        && work >= kerna_par_min_work());
    if (path == 0) {
        kerna_reglut5_scalar(W, X, N, Y);
    } else if (pooled) {
        const int nth = (ctx->threads < KERNA_REGLUT_WS_SLOTS)
                      ? ctx->threads : KERNA_REGLUT_WS_SLOTS;
#if KERNA_REGLUT_HAS_VBMI
        if (path == 512) kerna_pool_run_n(ctx->pool, kerna_reglut5_worker_vbmi, &jb, nth);
#endif
#if KERNA_REGLUT_HAS_AVX2
        if (path == 2) kerna_pool_run_n(ctx->pool, kerna_reglut5_worker_avx2, &jb, nth);
#endif
    } else if (path == 512) {
#if KERNA_REGLUT_HAS_VBMI
        kerna_reglut5_worker_vbmi(&jb, 0, 1);
#endif
    } else {
#if KERNA_REGLUT_HAS_AVX2
        kerna_reglut5_worker_avx2(&jb, 0, 1);
#endif
    }
    if (owned) kerna_reglut_ws_free(w);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* v1.44.0: two-world 4T dispatch helper for the 5-trit int8 -> int32 decode  */
/* / small-batch path (same I/O as kerna_reglut_matmul5).                     */
/*                                                                            */
/* v1.43.0 measured on this host (15 paired runs):                            */
/*   - N = 1, 4T: RegLUT output-row-split pool x1.87 (15/15) vs the per-token */
/*     lut_mm token-split pool (which cannot occupy more than N workers);     */
/*   - N >= 4, 4T: the existing lut_mm token-split pool (lut_mm_vbmi_ws on a  */
/*     disjoint token range per worker, each worker its own lut_mm_ws_t) is   */
/*     x1.04-x1.12 faster than RegLUT's tile pool (RegLUT x0.89-x0.96).       */
/* So the helper takes the faster world per regime:                           */
/*   N <  workers -> output-row split via kerna_reglut_matmul5_pool (RegLUT)  */
/*   N >= workers -> token split via lut_mm_vbmi_ws (existing lut_mm kernel)  */
/* 1T / small work: token loop on 1 thread (lut_mm_vbmi_ws, the 1T winner)    */
/* when AVX-512 VBMI is active; AVX2-only / scalar builds fall back to RegLUT */
/* (AVX2 or portable scalar) exact path.  Both worlds compute the exact      */
/* integer sum Y[t][r] = sum_k trit[r][k] * X[t][k], so the outputs are       */
/* bit-identical (0 diffs in tests/test_v144_lutdispatch.c).                  */
/* Returns 0 on success, -1 on invalid input (same checks as                 */
/* kerna_reglut_matmul5).                                                     */
static int kerna_lut_mm_dispatch_row_split(int N, int nth)
{
    return (nth > 1 && N < nth) ? 1 : 0;
}

#if KERNA_REGLUT_HAS_VBMI
/* Zero-initialised per-worker workspaces (equivalent to lut_mm_ws_init);
 * lut_mm_vbmi_ws grows them on first use.  One slot per pool thread. */
static lut_mm_ws_t g_kerna_lutd_tok_ws[KERNA_REGLUT_WS_SLOTS];

typedef struct {
    const lut_mat_t *W;
    const int8_t *X;
    int N;
    int32_t *Y;
} kerna_lutd_tok_job_t;

/* Existing lut_mm token-split worker: token range [t0, t1) per worker. */
static void kerna_lutd_tok_worker(void *argp, int tid, int nth)
{
    kerna_lutd_tok_job_t *jb = (kerna_lutd_tok_job_t *)argp;
    int t0, t1;
    kerna_split_range(jb->N, tid, nth, &t0, &t1);
    if (t1 <= t0) return;
    const int slot = (tid >= 0 && tid < KERNA_REGLUT_WS_SLOTS) ? tid : 0;
    lut_mm_ws_t *ws = &g_kerna_lutd_tok_ws[slot];
    const int M = jb->W->M, K = jb->W->K;
    for (int t = t0; t < t1; t++)
        lut_mm_vbmi_ws(jb->W, jb->X + (size_t)t * (size_t)K,
                       jb->Y + (size_t)t * (size_t)M, ws);
}
#endif /* KERNA_REGLUT_HAS_VBMI */

static int kerna_lut_mm_dispatch_pool(KernaCtx *ctx, const lut_mat_t *W,
                                      const int8_t *X, int N, int32_t *Y,
                                      kerna_reglut_ws_t *rws)
{
    if (kerna_reglut5_checks(W, X, N, Y) != 0) return -1;
    const int path = kerna_reglut_simd_path();
    if (path == 512) {
#if KERNA_REGLUT_HAS_VBMI
        const long long work = (long long)W->M * (long long)N * (long long)W->K;
        const int pooled = (ctx && ctx->pool && ctx->threads > 1
                            && work >= kerna_par_min_work());
        const int nth = pooled
            ? ((ctx->threads < KERNA_REGLUT_WS_SLOTS) ? ctx->threads : KERNA_REGLUT_WS_SLOTS)
            : 1;
        if (pooled && kerna_lut_mm_dispatch_row_split(N, nth))
            return kerna_reglut_matmul5_pool(ctx, W, X, N, Y, rws);
        kerna_lutd_tok_job_t jb = { W, X, N, Y };
        if (pooled)
            kerna_pool_run_n(ctx->pool, kerna_lutd_tok_worker, &jb, nth);
        else
            kerna_lutd_tok_worker(&jb, 0, 1);
        return 0;
#else
        return kerna_reglut_matmul5(W, X, N, Y, rws);
#endif
    }
    /* AVX2 / scalar: no lut_mm SIMD int32 kernel exists -> RegLUT exact path. */
    const long long work = (long long)W->M * (long long)N * (long long)W->K;
    if (ctx && ctx->pool && ctx->threads > 1 && work >= kerna_par_min_work())
        return kerna_reglut_matmul5_pool(ctx, W, X, N, Y, rws);
    return kerna_reglut_matmul5(W, X, N, Y, rws);
}

static int kerna_reglut_matmul2_pool(KernaCtx *ctx, const i2_mat_t *W2,
                                     const int8_t *X, int N, int32_t *Y,
                                     kerna_reglut_ws_t *ws)
{
    if (kerna_reglut2_checks(W2, X, N, Y) != 0) return -1;
    kerna_reglut_ws_t local;
    kerna_reglut_ws_t *w = ws;
    int owned = 0;
    if (!w) {
        if (kerna_reglut_ws_init(&local, W2->M, W2->K) != 0) return -1;
        w = &local; owned = 1;
    } else if (!kerna_reglut_ws_ok(w, W2->M, W2->K) || w->nblocks2 != W2->nblocks) {
        return -1;
    }
    const int path = kerna_reglut_simd_path();
    kerna_reglut_job_t jb;
    jb.W = NULL; jb.W2 = W2; jb.X = X; jb.N = N; jb.Y = Y; jb.ws = w;
    jb.tile_mode = kerna_reglut_tile_mode();
    const long long work = (long long)W2->M * (long long)N * (long long)W2->K;
    const int pooled = (ctx && ctx->pool && ctx->threads > 1 && path != 0
                        && work >= kerna_par_min_work());
    if (path == 0) {
        kerna_reglut2_scalar(W2, X, N, Y);
    } else if (pooled) {
        const int nth = (ctx->threads < KERNA_REGLUT_WS_SLOTS)
                      ? ctx->threads : KERNA_REGLUT_WS_SLOTS;
#if KERNA_REGLUT_HAS_VBMI
        if (path == 512) {
            kerna_reglut2_repack(W2, w->repack2, 0, 1);
            kerna_pool_run_n(ctx->pool, kerna_reglut2_worker_vbmi, &jb, nth);
        }
#endif
#if KERNA_REGLUT_HAS_AVX2
        if (path == 2) {
            kerna_reglut2_repack(W2, w->repack2, 0, 1);
            kerna_pool_run_n(ctx->pool, kerna_reglut2_worker_avx2, &jb, nth);
        }
#endif
    } else if (path == 512) {
#if KERNA_REGLUT_HAS_VBMI
        kerna_reglut2_repack(W2, w->repack2, 0, 1);
        kerna_reglut2_worker_vbmi(&jb, 0, 1);
#endif
    } else {
#if KERNA_REGLUT_HAS_AVX2
        kerna_reglut2_repack(W2, w->repack2, 0, 1);
        kerna_reglut2_worker_avx2(&jb, 0, 1);
#endif
    }
    if (owned) kerna_reglut_ws_free(w);
    return 0;
}

#endif /* KERNA_REGLUT_H */
