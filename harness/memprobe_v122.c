/* v1.22.0 release-bench memory probe (harness/bench_v122_lut.py builds it
 * with the repo's C compiler + runtime/kerna.h):
 *
 * v1.22.0 tiled-only single layout: the LUT container `w` is the only packed
 * buffer (nb*Mpad bytes, 1.600 b/w) stored in the row-tile order the VBMI
 * kernel streams; there is no `wt` mirror copy.  KERNA_LUT_COMPACT is
 * obsolete and ignored.
 *
 * For each shape K x N (weight [K, N] ternary f32 -> LUT container):
 *   - builds the container through the runtime entry point (kerna_lut_bind),
 *   - prints the EXACT allocation the runtime owns (slot->packed_bytes =
 *     nblocks*Mpad, slot->L.trows layout tile height, wscale 4N), the
 *     analytic bits/weight, the container total, the ratio vs the W8A8 int8
 *     container (K*N + 4N) and vs the v1.21.0 tiled container (2*nb*Mpad+4N),
 *   - prints the process RSS delta across the container build
 *     (/proc/self/status VmRSS before/after),
 *   - prints the roofline lut_mm_auto_predict(N, K) numbers and pick.
 *
 * Output is `key=value` lines; not a Kerna program (no .krn builtin exposes
 * the heap container of a slot).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kerna.h"

static long rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char ln[256];
    long v = -1;
    while (fgets(ln, sizeof(ln), f)) {
        if (strncmp(ln, "VmRSS:", 6) == 0) { v = atol(ln + 6); break; }
    }
    fclose(f);
    return v;
}

typedef struct { int K, N; } Shape;

int main(int argc, char **argv) {
    static const Shape shapes[] = {
        {1024, 1024}, {4096, 4096}, {16384, 512}, {4096, 256}, {2048, 8192},
    };
    Shape single;
    int nsh = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const Shape *sh = shapes;
    /* optional: one shape only (clean process RSS delta) */
    if (argc >= 3) {
        single.K = atoi(argv[1]);
        single.N = atoi(argv[2]);
        sh = &single;
        nsh = 1;
    }
    for (int si = 0; si < nsh; ++si) {
        const int K = sh[si].K, N = sh[si].N;
        size_t arena = (size_t)K * (size_t)N * 4u + (8u << 20);
        KernaCtx ctx;
        kerna_ctx_init(&ctx, arena);
        KernaTensor w = kerna_tensor_alloc(&ctx, K, N);
        uint32_t s = 12345;
        for (size_t i = 0; i < (size_t)K * (size_t)N; ++i) {
            s = (s * 1103u + 12345u) % 104729u;
            uint32_t r = s % 3;
            w.d[i] = (r == 1) ? 1.0f : (r == 2 ? -1.0f : 0.0f);
        }
        long r0 = rss_kb();
        kerna_lut_bind(&ctx, &w);
        long r1 = rss_kb();
        const KernaLutSlot *sl = NULL;
        for (int i = 0; i < g_kerna_lut_count; ++i)
            if (g_kerna_lut[i].src == w.d) { sl = &g_kerna_lut[i]; break; }
        const size_t nb = (size_t)((K + 4) / 5);
        const size_t mpad = (size_t)((N + 255) / 256 * 256);
        const size_t wbytes = nb * mpad;
        const size_t int8_bytes = (size_t)K * (size_t)N + 4u * (size_t)N;
        const size_t v121_tiled_bytes = 2u * wbytes + 4u * (size_t)N;
        double ln = 0.0, dn = 0.0;
        int have = lut_mm_auto_predict(N, K, &ln, &dn);
        int pick = (int)lut_mm_auto_pick(N, K);
        const size_t packed = sl ? sl->packed_bytes : 0u;
        const size_t total = packed + 4u * (size_t)N;
        printf("SHAPE=%dx%d READY=%d TROWS=%d PACKED_BYTES=%zu NB=%zu MPAD=%zu "
               "W_BYTES=%zu V121_TILED_BYTES=%zu SCALE_BYTES=%zu BITS_PER_WEIGHT=%.4f "
               "CONTAINER_BYTES=%zu INT8_BYTES=%zu INT8_OVER_LUT=%.3f V121_OVER_V122=%.3f "
               "RSS_DELTA_KB=%ld PRED_HAS=%d PRED_PICK=%d PRED_LUT_US=%.2f PRED_DENSE_US=%.2f\n",
               K, N,
               sl ? sl->ready : -1,
               sl ? sl->L.trows : -1,
               packed,
               nb, mpad, wbytes, v121_tiled_bytes, 4u * (size_t)N,
               8.0 * (double)wbytes / ((double)K * (double)N),
               total, int8_bytes,
               (double)int8_bytes / (double)(total ? total : 1u),
               (double)v121_tiled_bytes / (double)(total ? total : 1u),
               r1 - r0, have, pick, ln / 1000.0, dn / 1000.0);
        kerna_ctx_free(&ctx);
    }
    return 0;
}
