/* Kerna v1.38.0 paired benchmark: 16-candidate G-search quantizer
 * (kerna_quant_5trit_gsearch_rows) on 768 Gaussian rows x K=512.
 *
 * Compiled twice by harness/bench_v138_gsearch.py: against the v1.37.0
 * runtime headers (`git show v1.37.0:runtime/...`, scalar double 16-candidate
 * loop) and the v1.38.0 runtime (AVX-512 candidate-vectorised 16-candidate
 * loop).  The FNV-1a hash over every emitted trit and fp32 scale must be
 * IDENTICAL between the two binaries (bit-exactness).
 *
 * usage: bench_v138_gsearch <inner_reps>
 * prints: V138B gsearch_us=<median> hash=<fnv64> rows=768 K=512
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "kerna.h"

static uint32_t rs = 0x1380C0DEu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double u01(void) { return (double)(ur() >> 8) * (1.0 / 16777216.0); }
static double ugauss(void) { double s = 0.0; for (int i = 0; i < 12; ++i) s += u01(); return s - 6.0; }
static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
static double median_d(double *v, int n) {
    for (int i = 1; i < n; ++i) {
        double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    const int K = 512, NR = 768;
    const int reps = (argc > 1) ? atoi(argv[1]) : 7;
    if (reps < 1 || reps > 256) return 2;
    float *W = (float *)malloc((size_t)K * (size_t)NR * sizeof(float));
    int8_t *trit = (int8_t *)malloc((size_t)K * (size_t)NR);
    float *ws = (float *)malloc((size_t)NR * sizeof(float));
    if (!W || !trit || !ws) return 2;
    for (size_t i = 0; i < (size_t)K * (size_t)NR; ++i) W[i] = (float)ugauss();

    double t[256];
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_us();
        kerna_quant_5trit_gsearch_rows(W, NR, K, trit, ws);
        t[r] = now_us() - t0;
    }
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < (size_t)K * (size_t)NR; ++i) { h ^= (uint8_t)trit[i]; h *= 1099511628211ull; }
    for (int r = 0; r < NR; ++r) { uint32_t b; memcpy(&b, &ws[r], 4); h ^= b; h *= 1099511628211ull; }
    printf("V138B gsearch_us=%.3f hash=%016llx rows=%d K=%d\n",
           median_d(t, reps), (unsigned long long)h, NR, K);
    free(W); free(trit); free(ws);
    return 0;
}
