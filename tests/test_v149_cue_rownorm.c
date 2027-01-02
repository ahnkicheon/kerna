/* Kerna v1.49.0 test: BLT Cue-Aware Byte Patcher helper (runtime/kerna_cue_patch.h)
 * + RowNorm LM-Head Optimizer helper (runtime/kerna_rownorm.h).
 *
 *   C1  Cue tables / classes / budget guards: version 14900, 19-class map
 *       (17 symbols "0123456789+-=$:; ", other=17, BOS=18; '='=12 '$'=13 ':'=14),
 *       cue table top context "=$" p=0.999837, entropy default log2(17),
 *       budget round-half-up clamp (len 32 @ 10% -> 3).
 *   C2  R66 Part 1b coverage reproduction on the 400-line eval corpus (budget
 *       10% = 3 starts/line, deterministic): cue overall 754/1200 (62.83%),
 *       after '=' 375/796 (47.11%), after '$' 379/404 (93.81%), control 0/1200;
 *       entropy 0/1200 (0%), 0/796, 0/404, control 218/1200 (18.17%);
 *       marker (diagnostic) 800/1200, 528/796, 272/404, control 0.
 *   C3  Budget cap enforcement (never exceeds budget; clamp [1,len]), replay
 *       determinism, invalid guards, out_cap -2 without writes, valid_len,
 *       mixed arithmetic/symbol byte stream incl. ':' and 'other' bytes.
 *   C4  4T pool plan == 1T plan identical offsets over 400 lines (cue /
 *       entropy / marker), arena delta 0, canary guard.
 *   R1  RowNorm tables / guards / scratch formula / simd path.
 *   R2  PRN correctness vs independent fp64 reference over 8 fixtures incl.
 *       odd shapes; properties: row mean zero, shift invariance, scale
 *       invariance, zero row finite, D(S_RN) <= eta, row diameter brute-force
 *       agreement, Hilbert shift invariance zero + manual match, apply
 *       semantics W <- W(1-lr*wd) - (eta/2)PRN, applied == (eta/2)PRN.
 *   R3  SIMD == scalar == AVX2 bit-exact (odd cols/tails), checksum printed.
 *   R4  4T pool == 1T bit-exact (prn + apply), arena delta 0, canary.
 *   R5  Analytic O(V*d) FLOPs accounting (32x48 -> 12,416; 64x64 -> 32,960).
 *   R6  Paired benchmark (interleaved same-process pairs, 1T, 32x48 head
 *       shape, skipped when V149_QUICK=1): kerna_rownorm_prn_f32 vs a naive
 *       scalar PRN with the same canonical order -> median us, pair wins,
 *       0 parity diffs.
 *
 * Build: -std=c11 -O2 -march=native -ffp-contract=off -pthread -lm (strict
 * IEEE evaluation order is required for scalar == SIMD bit-exactness and the
 * parity/benchmark byte comparison).  Prints V149_* keys and
 * V149_CUE_ROWNORM_TESTS_PASS.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include "kerna.h"
#include "v149_blt_fixture.h"

static int g_tests = 0, g_fails = 0;
static void check(int cond, const char *name, int line) {
    g_tests++;
    if (!cond) { g_fails++; printf("FAIL %s (line %d)\n", name, line); }
}
#define CHECK(cond, name) check((cond) ? 1 : 0, (name), __LINE__)

#if defined(__clang__)
#define V149_NOVEC _Pragma("clang loop vectorize(disable) interleave(disable) unroll(disable)")
#else
#define V149_NOVEC
#endif

static uint32_t rs = 0x1490C0DEu;
static uint32_t ur(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frand_r(float lo, float hi) {
    return lo + (hi - lo) * ((float)(ur() % 20001u) * 1e-4f);
}
static float g_rand(void) {
    return frand_r(-1.0f, 1.0f) + frand_r(-1.0f, 1.0f) + 0.5f * frand_r(-1.0f, 1.0f);
}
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
static void force_env(const char *v) {
    if (v) setenv("KERNA_SIMD", v, 1); else unsetenv("KERNA_SIMD");
    g_kerna_simd_mode = -1;
    kerna_dispatch_reset();
}
static int finite_f(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    return ((u >> 23) & 0xFFu) != 0xFFu;
}
static int is_digit_c(unsigned char c) { return c >= '0' && c <= '9'; }

/* ========================================================================= */
/* CUE-AWARE BYTE PATCHER (runtime/kerna_cue_patch.h)                         */
/* ========================================================================= */

/* ---------------- C1: tables / classes / budget --------------------------- */
static void run_c1_tables(void)
{
    const int ver = kerna_cue_version();
    int cls_ok = (kerna_cue_classify('0') == 0 && kerna_cue_classify('9') == 9 &&
                  kerna_cue_classify('+') == 10 && kerna_cue_classify('-') == 11 &&
                  kerna_cue_classify('=') == 12 && kerna_cue_classify('$') == 13 &&
                  kerna_cue_classify(':') == 14 && kerna_cue_classify(';') == 15 &&
                  kerna_cue_classify(' ') == 16 && kerna_cue_classify('a') == 17 &&
                  kerna_cue_classify((unsigned char)0xFF) == 17);
    /* context "=$" = row class('=')=12, col class('$')=13 */
    const float top_cue = kerna_cue_table[12][13];
    const float ent_def = kerna_cue_entropy_default();
    const int b32 = kerna_cue_budget(32, 0.10);
    const int b1 = kerna_cue_budget(1, 0.10);
    const int bneg = kerna_cue_budget(32, 0.0);
    const int bmax = kerna_cue_budget(8, 10.0);
    const int budget_ok = (b32 == 3 && b1 == 1 && bneg == 1 && bmax == 8 &&
                           kerna_cue_budget(0, 0.1) == 0);
    /* cue scores: '=' followed by digit context is high, operator other is low */
    const uint8_t line[] = "17+25=42 $23+19=42;";
    const int len = (int)sizeof(line) - 1;
    /* at t = 6 the context is ('=', '4') -> value start right after '=' is at t=6:
     * string: 1 7 + 2 5 = 4 2 _ $ 2 3 ... -> t=6 is '4', ctx=(class('5'),class('=')) */
    const float s_eq = kerna_cue_score_at(line, len, 6, KERNA_CUE_MODE_CUE);
    const float s_ent_eq = kerna_cue_score_at(line, len, 6, KERNA_CUE_MODE_ENTROPY);
    const float s_mark = kerna_cue_score_at(line, len, 6, KERNA_CUE_MODE_MARKER);
    const float s_mark_no = kerna_cue_score_at(line, len, 2, KERNA_CUE_MODE_MARKER);
    const int score_ok = (s_eq > 0.5f && s_ent_eq > 0.0f && s_ent_eq < 5.0f &&
                          s_mark == 1.0f && s_mark_no == 0.0f);
    CHECK(ver == 14900, "C1 version 14900");
    CHECK(cls_ok == 1, "C1 19-class map (symbols/other/BOS)");
    CHECK(top_cue > 0.99f && top_cue < 1.0f, "C1 cue table top context '=$' p > 0.99");
    CHECK(fabsf(ent_def - 4.087462841f) < 1e-6f, "C1 entropy default log2(17)");
    CHECK(budget_ok == 1, "C1 budget round-half-up + clamp");
    CHECK(score_ok == 1, "C1 score modes (cue/entropy/marker)");
    printf("V149_CUE_VERSION=%d\nV149_CUE_CLASS_OK=%d\nV149_CUE_TABLE_TOP=%.6f\n"
           "V149_CUE_ENT_DEFAULT=%.6f\nV149_CUE_BUDGET_OK=%d\nV149_CUE_BUDGET_32_10=%d\n"
           "V149_CUE_SCORE_OK=%d\n",
           ver, cls_ok, (double)top_cue, (double)ent_def, budget_ok, b32, score_ok);
}

/* ---------------- C2: R66 coverage reproduction ---------------------------- */
typedef struct {
    long o_hit, o_tot, eq_hit, eq_tot, d_hit, d_tot, c_hit, c_tot;
    int bad;
} cov_out_t;

static void evaluate_plan(const int32_t *offs, int n_off, int stride, cov_out_t *r)
{
    memset(r, 0, sizeof(*r));
    int p = 0;
    for (int i = 0; i < V149_BLT_N_LINES; i++) {
        const char *line = V149_BLT_LINES[i];
        const int L = (int)strlen(line);
        int st[64];
        for (int t = 0; t < 64; t++) st[t] = 0;
        int cnt = 0;
        while (p < n_off && offs[p] < (i + 1) * stride) {
            const int loc = offs[p] - i * stride;
            if (loc < 0 || loc >= L || loc >= 64) { r->bad = 1; p++; continue; }
            if (st[loc]) r->bad = 1;
            st[loc] = 1; cnt++; p++;
        }
        if (cnt != 3 || !st[0]) r->bad = 1;
        for (int t = 1; t < L; t++) {
            const unsigned char ch = (unsigned char)line[t];
            const int dig = is_digit_c(ch);
            if (dig && (t == 1 || line[t - 1] == ' ')) { r->c_tot++; r->c_hit += st[t]; }
            if (dig && (line[t - 1] == '=' || line[t - 1] == '$')) {
                if (line[t - 1] == '=') { r->eq_tot++; r->eq_hit += st[t]; }
                else { r->d_tot++; r->d_hit += st[t]; }
                r->o_tot++; r->o_hit += st[t];
            }
        }
    }
    if (p != n_off) r->bad = 1;
}

static void run_c2_coverage(void)
{
    const int stride = V149_BLT_STRIDE;
    const int budget = kerna_cue_budget(32, 0.10);   /* R66 N_STARTS = 3 */
    const int max_off = V149_BLT_N_LINES * budget;
    int32_t *off_cue = (int32_t *)malloc(sizeof(int32_t) * (size_t)max_off);
    int32_t *off_ent = (int32_t *)malloc(sizeof(int32_t) * (size_t)max_off);
    int32_t *off_mark = (int32_t *)malloc(sizeof(int32_t) * (size_t)max_off);
    float *scr = (float *)malloc(sizeof(float) * (size_t)stride);
    kerna_cue_stats_t st_cue, st_ent, st_mark;
    const uint8_t *buf = (const uint8_t *)&V149_BLT_LINES[0][0];
    const int nc = kerna_cue_plan_fixed(buf, V149_BLT_N_LINES, stride,
                                        KERNA_CUE_MODE_CUE, budget,
                                        off_cue, max_off, scr, &st_cue);
    const int ne = kerna_cue_plan_fixed(buf, V149_BLT_N_LINES, stride,
                                        KERNA_CUE_MODE_ENTROPY, budget,
                                        off_ent, max_off, scr, &st_ent);
    const int nm = kerna_cue_plan_fixed(buf, V149_BLT_N_LINES, stride,
                                        KERNA_CUE_MODE_MARKER, budget,
                                        off_mark, max_off, scr, &st_mark);
    cov_out_t cc, ce, cm;
    evaluate_plan(off_cue, nc, stride, &cc);
    evaluate_plan(off_ent, ne, stride, &ce);
    evaluate_plan(off_mark, nm, stride, &cm);

    CHECK(budget == 3, "C2 R66 budget 10% of 32 = 3");
    CHECK(nc == 1200 && ne == 1200 && nm == 1200, "C2 cue/entropy/marker plan emits 1,200 starts");
    CHECK(st_cue.starts == 1200 && st_cue.budget == 3 && st_cue.capped == 0 &&
          st_ent.starts == 1200 && st_mark.starts == 1200, "C2 stats exact");
    CHECK(cc.bad == 0 && ce.bad == 0 && cm.bad == 0, "C2 starts valid (pos0, 3/line, no dups)");
    /* R66 Part 1b coverage numbers (exact counts) */
    CHECK(cc.o_tot == 1200 && cc.eq_tot == 796 && cc.d_tot == 404 && cc.c_tot == 1200,
          "C2 span totals 1200/796/404/1200");
    CHECK(cc.o_hit == 754 && cc.eq_hit == 375 && cc.d_hit == 379 && cc.c_hit == 0,
          "C2 cue coverage == R66 (754/1200, 375/796, 379/404, control 0)");
    CHECK(ce.o_hit == 0 && ce.eq_hit == 0 && ce.d_hit == 0 && ce.c_hit == 218,
          "C2 entropy coverage == R66 (0/1200, 0/796, 0/404, control 218)");
    CHECK(cm.o_hit == 800 && cm.eq_hit == 528 && cm.d_hit == 272 && cm.c_hit == 0,
          "C2 marker coverage == R66 (800/1200, 528/796, 272/404)");
    CHECK(cc.o_hit > ce.o_hit + 600, "C2 cue beats entropy by > 50 pt overall");
    CHECK(cc.d_hit == 379 && ce.d_hit == 0, "C2 after-$ cue 93.8% vs entropy 0%");

    const double cue_overall = (double)cc.o_hit / (double)cc.o_tot;
    const double cue_eq = (double)cc.eq_hit / (double)cc.eq_tot;
    const double cue_dollar = (double)cc.d_hit / (double)cc.d_tot;
    const double cue_ctrl = (double)cc.c_hit / (double)cc.c_tot;
    const double ent_overall = (double)ce.o_hit / (double)ce.o_tot;
    const double ent_ctrl = (double)ce.c_hit / (double)ce.c_tot;
    const double mark_overall = (double)cm.o_hit / (double)cm.o_tot;
    printf("V149_CUE_CORPUS_LINES=%d\n", V149_BLT_N_LINES);
    printf("V149_CUE_CUE_OVERALL_HIT=%ld\nV149_CUE_CUE_OVERALL_TOT=%ld\n"
           "V149_CUE_CUE_EQ_HIT=%ld\nV149_CUE_CUE_EQ_TOT=%ld\n"
           "V149_CUE_CUE_DOLLAR_HIT=%ld\nV149_CUE_CUE_DOLLAR_TOT=%ld\n"
           "V149_CUE_CUE_CTRL_HIT=%ld\nV149_CUE_CUE_CTRL_TOT=%ld\n"
           "V149_CUE_CUE_OVERALL_RATIO=%.6f\nV149_CUE_CUE_EQ_RATIO=%.6f\n"
           "V149_CUE_CUE_DOLLAR_RATIO=%.6f\nV149_CUE_CUE_CTRL_RATIO=%.6f\n",
           cc.o_hit, cc.o_tot, cc.eq_hit, cc.eq_tot, cc.d_hit, cc.d_tot,
           cc.c_hit, cc.c_tot, cue_overall, cue_eq, cue_dollar, cue_ctrl);
    printf("V149_CUE_ENT_OVERALL_HIT=%ld\nV149_CUE_ENT_OVERALL_TOT=%ld\n"
           "V149_CUE_ENT_EQ_HIT=%ld\nV149_CUE_ENT_DOLLAR_HIT=%ld\n"
           "V149_CUE_ENT_CTRL_HIT=%ld\nV149_CUE_ENT_CTRL_TOT=%ld\n"
           "V149_CUE_ENT_OVERALL_RATIO=%.6f\nV149_CUE_ENT_CTRL_RATIO=%.6f\n",
           ce.o_hit, ce.o_tot, ce.eq_hit, ce.d_hit, ce.c_hit, ce.c_tot,
           ent_overall, ent_ctrl);
    printf("V149_CUE_MARK_OVERALL_HIT=%ld\nV149_CUE_MARK_EQ_HIT=%ld\n"
           "V149_CUE_MARK_DOLLAR_HIT=%ld\nV149_CUE_MARK_OVERALL_RATIO=%.6f\n",
           cm.o_hit, cm.eq_hit, cm.d_hit, mark_overall);
    free(off_cue); free(off_ent); free(off_mark); free(scr);
}

/* ---------------- C3: budget cap / guards / replay / mixed stream ---------- */
static void run_c3_rules(void)
{
    const uint8_t line[] = "x:12+3=45;y=7:$z;";      /* ':' cue + 'other' bytes + '$' */
    const int len = (int)sizeof(line) - 1;
    int32_t out1[64], out2[64];
    float scr[64], scr2[64];
    int guards_ok = 1;
    if (kerna_cue_line_starts(NULL, len, 0, 3, out1, 64, scr) != -1) guards_ok = 0;
    if (kerna_cue_line_starts(line, 0, 0, 3, out1, 64, scr) != -1) guards_ok = 0;
    if (kerna_cue_line_starts(line, len, 7, 3, out1, 64, scr) != -1) guards_ok = 0;
    if (kerna_cue_line_starts(line, len, 0, 3, NULL, 64, scr) != -1) guards_ok = 0;
    if (kerna_cue_line_starts(line, len, 0, 3, out1, 64, NULL) != -1) guards_ok = 0;
    if (kerna_cue_plan_fixed(NULL, 1, len, 0, 3, out1, 64, scr, NULL) != -1) guards_ok = 0;
    if (kerna_cue_plan_fixed(line, 0, len, 0, 3, out1, 64, scr, NULL) != -1) guards_ok = 0;
    if (kerna_cue_plan_fixed(line, 1, 0, 0, 3, out1, 64, scr, NULL) != -1) guards_ok = 0;

    /* budget cap enforcement + clamp */
    int cap_ok = 1;
    int n1 = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, 1, out1, 64, scr);
    if (n1 != 1 || out1[0] != 0) cap_ok = 0;
    int n0 = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, 0, out1, 64, scr);
    if (n0 != 1 || out1[0] != 0) cap_ok = 0;
    int nn = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, -9, out1, 64, scr);
    if (nn != 1) cap_ok = 0;
    int n3 = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, 3, out1, 64, scr);
    if (n3 != 3 || out1[0] != 0) cap_ok = 0;
    for (int i = 1; i < n3; i++) if (out1[i] <= out1[i - 1]) cap_ok = 0;
    for (int i = 0; i < n3; i++) if (out1[i] < 0 || out1[i] >= len) cap_ok = 0;
    int nall = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_ENTROPY, len + 50, out1, 64, scr);
    if (nall != len) cap_ok = 0;
    for (int i = 0; i < nall; i++) if (out1[i] != i) cap_ok = 0;
    /* out_cap too small -> -2, no buffer writes */
    int32_t guard_out[4] = { 111, 222, 333, 444 };
    int nc = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, 5, guard_out, 4, scr);
    if (nc != -2 || guard_out[0] != 111 || guard_out[1] != 222 ||
        guard_out[2] != 333 || guard_out[3] != 444) cap_ok = 0;

    /* replay determinism */
    int r1 = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, 4, out1, 64, scr);
    int r2 = kerna_cue_line_starts(line, len, KERNA_CUE_MODE_CUE, 4, out2, 64, scr2);
    int replay_ok = (r1 == r2 && r1 == 4 &&
                     memcmp(out1, out2, sizeof(int32_t) * (size_t)r1) == 0);
    /* mixed-stream sanity: ':' and letters are classified and budget respected */
    const int colon_class = kerna_cue_classify(':');
    const float s_colon_ctx = kerna_cue_score_at(line, len, 2, KERNA_CUE_MODE_CUE);
    const int mixed_ok = (colon_class == 14 && s_colon_ctx >= 0.0f &&
                          kerna_cue_classify('x') == 17 && kerna_cue_classify('y') == 17);
    /* valid_len rules */
    const char pad_line[8] = { '1', '+', '2', ';', ' ', 0, 0, 0 };
    const char nosp_line[8] = { '1', '+', '2', ' ', ' ', 0, 0, 0 };
    const int vl_ok = (kerna_cue_valid_len((const uint8_t *)pad_line, 8) == 4 &&
                       kerna_cue_valid_len((const uint8_t *)nosp_line, 8) == 3);
    /* plan_fixed capped stat + out_cap -2 without writes */
    const char short_lines[3][6] = { "1+2; ", "12+3;", "1;   " };
    int32_t poff[16];
    kerna_cue_stats_t pst;
    int np = kerna_cue_plan_fixed((const uint8_t *)short_lines, 3, 6,
                                  KERNA_CUE_MODE_CUE, 4, poff, 16, scr, &pst);
    int32_t pguard[4] = { 7, 8, 9, 10 };
    int np2 = kerna_cue_plan_fixed((const uint8_t *)short_lines, 3, 6,
                                   KERNA_CUE_MODE_CUE, 4, pguard, 2, scr, NULL);
    const int plan_cap_ok = (np == 4 + 4 + 2 && pst.capped == 1 && pst.budget == 4 &&
                             np2 == -2 && pguard[0] == 7 && pguard[1] == 8 &&
                             pguard[2] == 9 && pguard[3] == 10);

    CHECK(guards_ok == 1, "C3 invalid-arg guards -> -1");
    CHECK(cap_ok == 1, "C3 budget cap enforced / clamp [1,len] / out_cap -2");
    CHECK(replay_ok == 1, "C3 replay deterministic");
    CHECK(mixed_ok == 1, "C3 mixed arithmetic/symbol stream (':' + other bytes)");
    CHECK(vl_ok == 1, "C3 valid_len through last ';' / trim trailing");
    CHECK(plan_cap_ok == 1, "C3 plan_fixed per-line clamp + capped stat");
    printf("V149_CUE_GUARDS_OK=%d\nV149_CUE_BUDGET_CAP_OK=%d\nV149_CUE_REPLAY_OK=%d\n"
           "V149_CUE_MIXED_OK=%d\nV149_CUE_VALID_LEN_OK=%d\nV149_CUE_PLAN_CAP_OK=%d\n",
           guards_ok, cap_ok, replay_ok, mixed_ok, vl_ok, plan_cap_ok);
}

/* ---------------- C4: 4T pool == 1T + arena delta 0 ------------------------ */
static void run_c4_pool(KernaCtx *c4)
{
    const int stride = V149_BLT_STRIDE;
    const int budget = 3;
    const int max_off = V149_BLT_N_LINES * budget;
    int32_t *a = (int32_t *)malloc(sizeof(int32_t) * (size_t)max_off);
    int32_t *b = (int32_t *)malloc(sizeof(int32_t) * (size_t)max_off);
    const size_t scf = kerna_cue_scratch_floats(stride);
    const size_t pscf = kerna_cue_pool_scratch_floats(stride, c4->threads);
    float *raw = (float *)malloc((pscf + 32) * sizeof(float));
    for (int i = 0; i < 16; i++) {
        raw[i] = 4321.5f + (float)i;
        raw[16 + pscf + i] = -8765.25f - (float)i;
    }
    float *scr = raw + 16;
    const uint8_t *buf = (const uint8_t *)&V149_BLT_LINES[0][0];
    const long a0 = (long)c4->arena.off, pk0 = (long)c4->arena.peak;
    static const int modes[3] = { KERNA_CUE_MODE_CUE, KERNA_CUE_MODE_ENTROPY,
                                  KERNA_CUE_MODE_MARKER };
    long diff = 0, offs = 0;
    int calls = 0, canary_ok = 1, stats_ok = 1;
    for (int mi = 0; mi < 3; mi++) {
        kerna_cue_stats_t s1, s2;
        const int n1 = kerna_cue_plan_fixed(buf, V149_BLT_N_LINES, stride, modes[mi],
                                            budget, a, max_off, scr, &s1);
        const int n2 = kerna_cue_plan_fixed_pool(c4, buf, V149_BLT_N_LINES, stride, modes[mi],
                                                 budget, b, max_off, scr, &s2);
        if (n1 != n2 || n1 != 1200) stats_ok = 0;
        if (s1.starts != s2.starts || s1.budget != s2.budget || s1.capped != s2.capped ||
            s1.lines != s2.lines) stats_ok = 0;
        const int n = (n1 < n2) ? n1 : n2;
        for (int i = 0; i < n; i++)
            if (a[i] != b[i]) diff++;
        offs += n;
        calls++;
    }
    for (int i = 0; i < 16; i++) {
        if (raw[i] != 4321.5f + (float)i) canary_ok = 0;
        if (raw[16 + pscf + i] != -8765.25f - (float)i) canary_ok = 0;
    }
    const long arena_delta = ((long)c4->arena.off - a0) + ((long)c4->arena.peak - pk0);
    CHECK(c4->threads == 4, "C4 ctx has 4 worker threads");
    CHECK(stats_ok == 1, "C4 pool stats == 1T stats");
    CHECK(diff == 0, "C4 4T pool plan == 1T plan (0 diff)");
    CHECK(arena_delta == 0, "C4 KernaCtx arena delta 0");
    CHECK(canary_ok == 1, "C4 scratch canary guards untouched");
    printf("V149_CUE_POOL_THREADS=%d\nV149_CUE_POOL_CALLS=%d\nV149_CUE_POOL_OFFS=%ld\n"
           "V149_CUE_POOL_DIFF=%ld\nV149_CUE_ARENA_DELTA=%ld\nV149_CUE_CANARY_OK=%d\n",
           c4->threads, calls, offs, diff, arena_delta, canary_ok);
    free(a); free(b); free(raw);
}

/* ========================================================================= */
/* ROWNORM LM-HEAD OPTIMIZER (runtime/kerna_rownorm.h)                        */
/* ========================================================================= */

/* ---------------- R1: tables / guards -------------------------------------- */
static void run_r1_tables(void)
{
    const int ver = kerna_rownorm_version();
    const size_t s32 = kerna_rownorm_scratch_floats(32, 48);
    const size_t s64 = kerna_rownorm_scratch_floats(64, 64);
    const size_t dz = kerna_rownorm_scratch_floats(0, 48);
    int guards = 1;
    float a[16] = {0}, b[16] = {0}, scr[64];
    if (kerna_rownorm_prn_f32(NULL, 4, 4, b, scr) != -1) guards = 0;
    if (kerna_rownorm_prn_f32(a, 0, 4, b, scr) != -1) guards = 0;
    if (kerna_rownorm_prn_f32(a, 4, 0, b, scr) != -1) guards = 0;
    if (kerna_rownorm_prn_f32(a, 4, 4, NULL, scr) != -1) guards = 0;
    if (kerna_rownorm_prn_f32(a, 4, 4, b, NULL) != -1) guards = 0;
    if (kerna_rownorm_apply_f32(a, b, 4, 4, 0.01f, 0.01f, 0.0f, NULL, scr) != -1) guards = 0;
    const int tbl_ok = (ver == 14900 && s32 == 80 && s64 == 128 && dz == 0);
    CHECK(tbl_ok == 1, "R1 version 14900 / scratch cols+rows");
    CHECK(guards == 1, "R1 invalid-arg guards -> -1");
    printf("V149_RN_VERSION=%d\nV149_RN_SCRATCH_32x48=%zu\nV149_RN_SCRATCH_64x64=%zu\n"
           "V149_RN_GUARDS_OK=%d\n", ver, s32, s64, guards);
}

/* Independent float64 reference of PRN(G) = P RN(P G). */
static void ref_prn_f64(const float *G, int rows, int cols, double *out)
{
    double *mean = (double *)malloc(sizeof(double) * (size_t)cols);
    double *invn = (double *)malloc(sizeof(double) * (size_t)rows);
    for (int c = 0; c < cols; c++) {
        double s = 0.0;
        for (int r = 0; r < rows; r++) s += (double)G[(size_t)r * cols + c];
        mean[c] = s / (double)rows;
    }
    for (int r = 0; r < rows; r++) {
        double ss = 0.0;
        for (int c = 0; c < cols; c++) {
            const double d = (double)G[(size_t)r * cols + c] - mean[c];
            ss += d * d;
        }
        const double nrm = sqrt(ss);
        invn[r] = (nrm > 1e-8) ? (1.0 / nrm) : 0.0;
        for (int c = 0; c < cols; c++)
            out[(size_t)r * cols + c] = ((double)G[(size_t)r * cols + c] - mean[c]) * invn[r];
    }
    for (int c = 0; c < cols; c++) {
        double s = 0.0;
        for (int r = 0; r < rows; r++) s += out[(size_t)r * cols + c];
        mean[c] = s / (double)rows;
    }
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) out[(size_t)r * cols + c] -= mean[c];
    free(mean); free(invn);
}

/* ---------------- R2: PRN correctness + geometry properties ---------------- */
static void run_r2_prn(void)
{
    static const int shapes[8][2] = {
        {32, 48}, {17, 33}, {64, 64}, {8, 13}, {33, 31}, {1, 7}, {16, 16}, {100, 36}
    };
    rs = 0x1490AB01u;
    double rel_max = 0.0;
    long elems = 0;
    int finite_ok = 1;
    for (int si = 0; si < 8; si++) {
        const int m = shapes[si][0], n = shapes[si][1];
        const size_t cnt = (size_t)m * (size_t)n;
        float *G = (float *)malloc(cnt * sizeof(float));
        float *P = (float *)malloc(cnt * sizeof(float));
        double *R = (double *)malloc(cnt * sizeof(double));
        float *scr = (float *)malloc(kerna_rownorm_scratch_floats(m, n) * sizeof(float));
        for (size_t i = 0; i < cnt; i++) G[i] = g_rand();
        CHECK(kerna_rownorm_prn_f32(G, m, n, P, scr) == 0, "R2 prn run ok");
        ref_prn_f64(G, m, n, R);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < cnt; i++) {
            const double d = (double)P[i] - R[i];
            num += d * d; den += R[i] * R[i];
            if (!finite_f(P[i])) finite_ok = 0;
        }
        const double rel = (den > 1e-20) ? sqrt(num / den) : sqrt(num);
        if (rel > rel_max) rel_max = rel;
        elems += (long)cnt;
        free(G); free(P); free(R); free(scr);
    }
    CHECK(finite_ok == 1, "R2 PRN finite over 8 fixtures");
    CHECK(rel_max < 1e-4, "R2 PRN vs fp64 reference rel L2 < 1e-4");

    /* R66 geometry properties (rows=16, cols=12 as R66 test_core) */
    const int rows = 16, cols = 12;
    const size_t cnt = (size_t)rows * cols;
    float *G = (float *)malloc(cnt * sizeof(float));
    float *G2 = (float *)malloc(cnt * sizeof(float));
    float *P = (float *)malloc(cnt * sizeof(float));
    float *P2 = (float *)malloc(cnt * sizeof(float));
    float *S = (float *)malloc(cnt * sizeof(float));
    float *scr = (float *)malloc(kerna_rownorm_scratch_floats(rows, cols) * sizeof(float));
    rs = 0x1490AB02u;
    for (size_t i = 0; i < cnt; i++) G[i] = g_rand();
    CHECK(kerna_rownorm_prn_f32(G, rows, cols, P, scr) == 0, "R2 property PRN ok");
    const double mean_max = kerna_rownorm_row_mean_max(P, rows, cols);
    CHECK(mean_max < 1e-5, "R2 PRN row mean zero");

    /* shift invariance: G + common row */
    float shift[12];
    for (int c = 0; c < cols; c++) shift[c] = g_rand();
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) G2[(size_t)r * cols + c] = G[(size_t)r * cols + c] + shift[c];
    kerna_rownorm_prn_f32(G2, rows, cols, P2, scr);
    double shift_max = 0.0;
    for (size_t i = 0; i < cnt; i++) {
        const double d = fabs((double)P[i] - (double)P2[i]);
        if (d > shift_max) shift_max = d;
    }
    CHECK(shift_max < 1e-4, "R2 PRN shift invariant (common row)");

    /* scale invariance (power of two) */
    for (size_t i = 0; i < cnt; i++) G2[i] = G[i] * 4.0f;
    kerna_rownorm_prn_f32(G2, rows, cols, P2, scr);
    double scale_max = 0.0;
    for (size_t i = 0; i < cnt; i++) {
        const double d = fabs((double)P[i] - (double)P2[i]);
        if (d > scale_max) scale_max = d;
    }
    CHECK(scale_max < 1e-5, "R2 PRN scale invariant");

    /* zero row -> finite */
    memcpy(G2, G, cnt * sizeof(float));
    for (int c = 0; c < cols; c++) G2[(size_t)3 * cols + c] = 0.0f;
    kerna_rownorm_prn_f32(G2, rows, cols, P2, scr);
    int zero_ok = 1;
    for (size_t i = 0; i < cnt; i++) if (!finite_f(P2[i])) zero_ok = 0;
    CHECK(zero_ok == 1, "R2 zero row stays finite");

    /* step diameter bound: S_RN = -(eta/2) PRN -> D(S_RN) <= eta */
    const double diam_prn = kerna_rownorm_row_diameter(P, rows, cols);
    int bound_ok = 1;
    double ratio_eta = 0.0;
    {
        const float eta = 0.003f;
        for (size_t i = 0; i < cnt; i++) S[i] = P[i] * (eta * 0.5f);
        const double d = kerna_rownorm_row_diameter(S, rows, cols);
        ratio_eta = d / (double)eta;
        if (!(d <= (double)eta * 1.0001 + 1e-12)) bound_ok = 0;
        const float eta2 = 1.0f;
        for (size_t i = 0; i < cnt; i++) S[i] = P[i] * (eta2 * 0.5f);
        const double d2 = kerna_rownorm_row_diameter(S, rows, cols);
        if (!(d2 <= 1.0001)) bound_ok = 0;
    }
    CHECK(bound_ok == 1, "R2 D(S_RN) <= eta for eta=0.003 and eta=1");
    CHECK(diam_prn <= 2.0 + 1e-5, "R2 D(PRN) <= 2");

    /* row diameter brute force agreement (independent double loop) */
    {
        const int r6 = 6, c5 = 5;
        float S2[30];
        for (int i = 0; i < r6 * c5; i++) S2[i] = g_rand();
        double brute = 0.0;
        for (int i = 0; i < r6; i++)
            for (int j = i + 1; j < r6; j++) {
                double ss = 0.0;
                for (int c = 0; c < c5; c++) {
                    const double d = (double)S2[i * c5 + c] - (double)S2[j * c5 + c];
                    ss += d * d;
                }
                const double d = sqrt(ss);
                if (d > brute) brute = d;
            }
        const double got = kerna_rownorm_row_diameter(S2, r6, c5);
        CHECK(fabs(got - brute) < 1e-9, "R2 row_diameter == brute force");
    }

    /* Hilbert perturbation: common shift -> 0; manual check matches */
    {
        const int r8 = 8, c4 = 4;
        float Ssh[32], h5[20];
        float sh[4];
        for (int c = 0; c < c4; c++) sh[c] = g_rand();
        for (int r = 0; r < r8; r++)
            for (int c = 0; c < c4; c++) Ssh[r * c4 + c] = sh[c];
        for (int i = 0; i < 5 * c4; i++) h5[i] = g_rand();
        const double h_zero = kerna_rownorm_hilbert_rms(Ssh, r8, c4, h5, 5);
        CHECK(h_zero < 1e-12, "R2 Hilbert perturbation shift invariant (0)");
        const int r5 = 5, c4b = 4;
        float S3[20], h3[24];
        rs = 0x1490AB03u;
        for (int i = 0; i < r5 * c4b; i++) S3[i] = g_rand() * 0.1f;
        for (int i = 0; i < 6 * c4b; i++) h3[i] = g_rand();
        double manual_acc = 0.0;
        for (int k = 0; k < 6; k++) {
            double mn = 0.0, mx = 0.0;
            for (int i = 0; i < r5; i++) {
                double dot = 0.0;
                for (int c = 0; c < c4b; c++) dot += (double)S3[i * c4b + c] * (double)h3[k * c4b + c];
                if (i == 0 || dot < mn) mn = dot;
                if (i == 0 || dot > mx) mx = dot;
            }
            const double q = mx - mn;
            manual_acc += q * q;
        }
        const double manual = sqrt(manual_acc / 6.0);
        const double got = kerna_rownorm_hilbert_rms(S3, r5, c4b, h3, 6);
        CHECK(fabs(got - manual) < 1e-6, "R2 Hilbert RMS matches manual computation");
        printf("V149_RN_HILBERT_SHIFT=%.3e\nV149_RN_HILBERT_MANUAL_DIFF=%.3e\n",
               h_zero, fabs(got - manual));
    }

    /* apply semantics (W <- W(1-lr*wd) - (eta/2)PRN, applied == (eta/2)PRN) */
    {
        const int ar = 32, ac = 48;
        const size_t an = (size_t)ar * ac;
        float *W = (float *)malloc(an * sizeof(float));
        float *W0 = (float *)malloc(an * sizeof(float));
        float *Ga = (float *)malloc(an * sizeof(float));
        float *prn = (float *)malloc(an * sizeof(float));
        float *app = (float *)malloc(an * sizeof(float));
        float *ascr = (float *)malloc(kerna_rownorm_scratch_floats(ar, ac) * sizeof(float));
        rs = 0x1490AB04u;
        for (size_t i = 0; i < an; i++) { Ga[i] = g_rand() * 0.05f; W[i] = g_rand(); }
        memcpy(W0, W, an * sizeof(float));
        const float eta = 0.02f, lr = 0.02f, wd = 0.01f;
        const int rc = kerna_rownorm_apply_f32(W, Ga, ar, ac, eta, lr, wd, app, ascr);
        kerna_rownorm_prn_f32(Ga, ar, ac, prn, ascr);
        const float half_eta = eta * 0.5f;
        const float decay = 1.0f - lr * wd;
        int apply_ok = (rc == 0);
        for (size_t i = 0; i < an; i++) {
            const float a_exp = prn[i] * half_eta;
            if (memcmp(&app[i], &a_exp, sizeof(float)) != 0) apply_ok = 0;
            const float w_exp = W0[i] * decay - a_exp;
            if (memcmp(&W[i], &w_exp, sizeof(float)) != 0) apply_ok = 0;
        }
        const double dapp = kerna_rownorm_row_diameter(app, ar, ac);
        const int dbound = (dapp <= (double)eta * 1.0001 + 1e-12);
        CHECK(apply_ok == 1, "R2 apply semantics exact (W decay + (eta/2)PRN)");
        CHECK(dbound == 1, "R2 applied step D(applied) <= eta (32x48)");
        printf("V149_RN_APPLY_OK=%d\nV149_RN_APPLY_DIAM_RATIO=%.6f\n", apply_ok, dapp / (double)eta);
        free(W); free(W0); free(Ga); free(prn); free(app); free(ascr);
    }

    printf("V149_RN_FIXTURES=8\nV149_RN_F64_REL_MAX=%.6e\nV149_RN_F64_ELEMS=%ld\n"
           "V149_RN_MEAN_MAX=%.3e\nV149_RN_SHIFT_MAX=%.3e\nV149_RN_SCALE_MAX=%.3e\n"
           "V149_RN_DIAM_PRN=%.6f\nV149_RN_DIAM_STEP_ETA=%.6f\n"
           "V149_RN_ZERO_ROW_OK=%d\nV149_RN_DIAM_BOUND_OK=%d\n",
           rel_max, elems, mean_max, shift_max, scale_max, diam_prn, ratio_eta,
           zero_ok, bound_ok);
    free(G); free(G2); free(P); free(P2); free(S); free(scr);
}

/* ---------------- R3: SIMD == scalar == AVX2 bit-exact --------------------- */
static void run_r3_bit_exact(void)
{
    static const int shapes[12][2] = {
        {32, 48}, {32, 33}, {32, 16}, {32, 17}, {17, 16}, {17, 17},
        {64, 64}, {48, 32}, {100, 36}, {1, 7}, {9, 1}, {8, 13}
    };
    static const char *envs[3] = { NULL, "scalar", "avx2" };
    int paths[3] = { -1, -1, -1 };
    int avail[3] = { 1, 1, 1 };
    force_env(NULL);
    paths[0] = kerna_rownorm_simd_path();
    force_env("scalar");
    paths[1] = kerna_rownorm_simd_path();
    force_env("avx2");
    paths[2] = kerna_rownorm_simd_path();
    if (paths[2] == 0) avail[2] = 0;
    rs = 0x1490B17Eu;
    size_t elems = 0;
    long diff_scalar = 0, diff_avx2 = 0;
    uint64_t chk = 1469598103934665603ULL;
    for (int si = 0; si < 12; si++) {
        const int m = shapes[si][0], n = shapes[si][1];
        const size_t cnt = (size_t)m * n;
        float *G = (float *)malloc(cnt * sizeof(float));
        for (size_t i = 0; i < cnt; i++) G[i] = g_rand();
        float *scr = (float *)malloc(kerna_rownorm_scratch_floats(m, n) * sizeof(float));
        float *P = (float *)malloc(cnt * sizeof(float));
        float *ref = (float *)malloc(cnt * sizeof(float));
        for (int e = 0; e < 3; e++) {
            if (!avail[e]) continue;
            force_env(envs[e]);
            CHECK(kerna_rownorm_prn_f32(G, m, n, P, scr) == 0, "R3 PRN run ok");
            if (e == 0) {
                memcpy(ref, P, cnt * sizeof(float));
                for (size_t i = 0; i < cnt; i++) {
                    uint32_t u; memcpy(&u, &P[i], 4);
                    chk ^= (uint64_t)u; chk *= 1099511628211ULL;
                }
            } else {
                for (size_t i = 0; i < cnt; i++)
                    if (memcmp(&P[i], &ref[i], sizeof(float)) != 0) {
                        if (e == 1) diff_scalar++; else diff_avx2++;
                    }
            }
        }
        elems += cnt;
        free(G); free(scr); free(P); free(ref);
    }
    force_env(NULL);
    CHECK(paths[1] == 0, "R3 KERNA_SIMD=scalar -> path 0");
    if (avail[0] && paths[0] > 0 && avail[2])
        CHECK(paths[2] == 2, "R3 KERNA_SIMD=avx2 -> path 2");
    CHECK(diff_scalar == 0, "R3 scalar == default bit-exact (0 diff)");
    CHECK(avail[2] == 0 || diff_avx2 == 0, "R3 avx2 == default bit-exact (0 diff)");
    printf("V149_RN_PATH_DEFAULT=%d\nV149_RN_PATH_SCALAR=%d\nV149_RN_PATH_AVX2=%d\n"
           "V149_RN_SIMD_ELEMS=%zu\nV149_RN_BITDIFF_SCALAR=%ld\nV149_RN_BITDIFF_AVX2=%ld\n"
           "V149_RN_SIMD_AVX2_AVAIL=%d\nV149_RN_CHECKSUM=%016llx\n",
           paths[0], paths[1], paths[2], elems, diff_scalar, diff_avx2, avail[2],
           (unsigned long long)chk);
}

/* ---------------- R4: 4T pool == 1T ---------------------------------------- */
static void run_r4_pool(KernaCtx *c4)
{
    static const int shapes[5][2] = { {32, 48}, {17, 33}, {64, 64}, {48, 32}, {100, 36} };
    rs = 0x1490F001u;
    long diff = 0, elems = 0;
    int calls = 0, canary_ok = 1, apply_diff = 0;
    const long a0 = (long)c4->arena.off, pk0 = (long)c4->arena.peak;
    for (int si = 0; si < 5; si++) {
        const int m = shapes[si][0], n = shapes[si][1];
        const size_t cnt = (size_t)m * (size_t)n;
        float *G = (float *)malloc(cnt * sizeof(float));
        for (size_t i = 0; i < cnt; i++) G[i] = g_rand();
        const size_t scf = kerna_rownorm_scratch_floats(m, n);
        float *raw = (float *)malloc((scf + 32) * sizeof(float));
        for (int i = 0; i < 16; i++) {
            raw[i] = 1234.5f + (float)i;
            raw[16 + scf + i] = -9876.25f - (float)i;
        }
        float *scr = raw + 16;
        float *A = (float *)malloc(cnt * sizeof(float));
        float *B = (float *)malloc(cnt * sizeof(float));
        CHECK(kerna_rownorm_prn_f32(G, m, n, A, scr) == 0, "R4 1T PRN ok");
        CHECK(kerna_rownorm_prn_pool(c4, G, m, n, B, scr) == 0, "R4 pool PRN ok");
        for (size_t i = 0; i < cnt; i++)
            if (memcmp(&A[i], &B[i], sizeof(float)) != 0) diff++;
        /* apply_pool == apply_f32 on identical W copies */
        float *W1 = (float *)malloc(cnt * sizeof(float));
        float *W2 = (float *)malloc(cnt * sizeof(float));
        float *Ap1 = (float *)malloc(cnt * sizeof(float));
        float *Ap2 = (float *)malloc(cnt * sizeof(float));
        for (size_t i = 0; i < cnt; i++) { W1[i] = g_rand(); W2[i] = W1[i]; }
        kerna_rownorm_apply_f32(W1, G, m, n, 0.003f, 0.003f, 0.01f, Ap1, scr);
        kerna_rownorm_apply_pool(c4, W2, G, m, n, 0.003f, 0.003f, 0.01f, Ap2, scr);
        for (size_t i = 0; i < cnt; i++) {
            if (memcmp(&W1[i], &W2[i], sizeof(float)) != 0) apply_diff++;
            if (memcmp(&Ap1[i], &Ap2[i], sizeof(float)) != 0) apply_diff++;
        }
        for (int i = 0; i < 16; i++) {
            if (raw[i] != 1234.5f + (float)i) canary_ok = 0;
            if (raw[16 + scf + i] != -9876.25f - (float)i) canary_ok = 0;
        }
        elems += (long)cnt;
        calls++;
        free(G); free(raw); free(A); free(B); free(W1); free(W2); free(Ap1); free(Ap2);
    }
    const long arena_delta = ((long)c4->arena.off - a0) + ((long)c4->arena.peak - pk0);
    CHECK(diff == 0, "R4 4T pool PRN == 1T bit-exact (0 diff)");
    CHECK(apply_diff == 0, "R4 4T pool apply == 1T bit-exact (0 diff)");
    CHECK(arena_delta == 0, "R4 KernaCtx arena delta 0");
    CHECK(canary_ok == 1, "R4 scratch canary guards untouched");
    CHECK(c4->threads == 4, "R4 ctx has 4 worker threads");
    printf("V149_RN_POOL_THREADS=%d\nV149_RN_POOL_CALLS=%d\nV149_RN_POOL_ELEMS=%ld\n"
           "V149_RN_POOL_DIFF=%ld\nV149_RN_POOL_APPLY_DIFF=%d\n"
           "V149_RN_ARENA_DELTA=%ld\nV149_RN_CANARY_OK=%d\n",
           c4->threads, calls, elems, diff, apply_diff, arena_delta, canary_ok);
}

/* ---------------- R5: analytic O(V*d) FLOPs accounting --------------------- */
static void run_r5_flops(void)
{
    const double f32_48 = kerna_rownorm_flops(32, 48);
    const double f64 = kerna_rownorm_flops(64, 64);
    const double fz = kerna_rownorm_flops(0, 48);
    CHECK(fabs(f32_48 - 12416.0) < 1e-9, "R5 flops(32,48) == 12,416");
    CHECK(fabs(f64 - 32960.0) < 1e-9, "R5 flops(64,64) == 32,960");
    CHECK(fz == 0.0, "R5 flops invalid -> 0");
    printf("V149_RN_FLOPS_32x48=%.0f\nV149_RN_FLOPS_64x64=%.0f\n", f32_48, f64);
}

/* ---------------- R6: paired benchmark vs naive scalar PRN ----------------- */
static void naive_prn_scalar(const float *G, int rows, int cols, float *out, float *scratch)
{
    float *mean = scratch;
    float *invn = scratch + cols;
    const float inv_rows = 1.0f / (float)rows;
    for (int c = 0; c < cols; c++) {
        float s = 0.0f;
        V149_NOVEC
        for (int r = 0; r < rows; r++) s = s + G[(size_t)r * cols + c];
        mean[c] = s * inv_rows;
    }
    for (int r = 0; r < rows; r++) {
        const float *gr = G + (size_t)r * cols;
        float lane[16];
        for (int l = 0; l < 16; l++) lane[l] = 0.0f;
        int c = 0;
        for (; c + 16 <= cols; c += 16) {
            V149_NOVEC
            for (int l = 0; l < 16; l++) {
                const float v = gr[c + l] - mean[c + l];
                lane[l] = lane[l] + v * v;
            }
        }
        float ss = 0.0f;
        V149_NOVEC
        for (int l = 0; l < 16; l++) ss = ss + lane[l];
        V149_NOVEC
        for (; c < cols; c++) {
            const float v = gr[c] - mean[c];
            ss = ss + v * v;
        }
        const float nrm = sqrtf(ss);
        invn[r] = (nrm > 1e-8f) ? (1.0f / nrm) : 0.0f;
        float *orow = out + (size_t)r * cols;
        V149_NOVEC
        for (int cc = 0; cc < cols; cc++) orow[cc] = (gr[cc] - mean[cc]) * invn[r];
    }
    for (int c = 0; c < cols; c++) {
        float s = 0.0f;
        V149_NOVEC
        for (int r = 0; r < rows; r++) s = s + out[(size_t)r * cols + c];
        mean[c] = s * inv_rows;
    }
    V149_NOVEC
    for (int r = 0; r < rows; r++) {
        float *orow = out + (size_t)r * cols;
        V149_NOVEC
        for (int cc = 0; cc < cols; cc++) orow[cc] = orow[cc] - mean[cc];
    }
}

static void run_r6_bench(int quick)
{
    if (quick) {
        printf("V149_RN_BENCH_RUNS=0\nV149_RN_BENCH_PARITY_DIFF=0\n"
               "V149_RN_BENCH_FAST_US=0\nV149_RN_BENCH_NAIVE_US=0\n"
               "V149_RN_BENCH_SPEEDUP=0\nV149_RN_BENCH_WINS=0\n");
        return;
    }
    const int m = 32, n = 48;                  /* R66 Part 2a LM-head shape */
    const size_t cnt = (size_t)m * n;
    rs = 0x1490BE0Cu;
    float *G = (float *)malloc(cnt * sizeof(float));
    float *X = (float *)malloc(cnt * sizeof(float));
    float *Y = (float *)malloc(cnt * sizeof(float));
    for (size_t i = 0; i < cnt; i++) G[i] = g_rand();
    const size_t scf = kerna_rownorm_scratch_floats(m, n);
    float *s1 = (float *)malloc(scf * sizeof(float));
    float *s2 = (float *)malloc(scf * sizeof(float));
    force_env(NULL);
    kerna_rownorm_prn_f32(G, m, n, X, s1);
    naive_prn_scalar(G, m, n, Y, s2);
    long parity_diff = 0;
    for (size_t i = 0; i < cnt; i++)
        if (memcmp(&X[i], &Y[i], sizeof(float)) != 0) parity_diff++;
    const int reps = 64;
    double tf[15], tn[15];
    int wins = 0;
    for (int r = 0; r < 15; r++) {
        double t0 = now_us();
        for (int k = 0; k < reps; k++) kerna_rownorm_prn_f32(G, m, n, X, s1);
        double t1 = now_us();
        double t2 = now_us();
        for (int k = 0; k < reps; k++) naive_prn_scalar(G, m, n, Y, s2);
        double t3 = now_us();
        tf[r] = (t1 - t0) / (double)reps;
        tn[r] = (t3 - t2) / (double)reps;
        if (tf[r] < tn[r]) wins++;
    }
    for (size_t i = 0; i < cnt; i++)
        if (memcmp(&X[i], &Y[i], sizeof(float)) != 0) parity_diff++;
    const double mf = median_d(tf, 15), mn = median_d(tn, 15);
    const double speedup = (mf > 0.0) ? mn / mf : 0.0;
    CHECK(parity_diff == 0, "R6 fast vs naive scalar parity 0 diffs");
    CHECK(mf > 0.0 && mn > 0.0 && isfinite(speedup), "R6 bench finite timings");
    printf("V149_RN_BENCH_RUNS=%d\nV149_RN_BENCH_PARITY_DIFF=%ld\n"
           "V149_RN_BENCH_FAST_US=%.3f\nV149_RN_BENCH_NAIVE_US=%.3f\n"
           "V149_RN_BENCH_SPEEDUP=%.3f\nV149_RN_BENCH_WINS=%d\n",
           30, parity_diff, mf, mn, speedup, wins);
    free(G); free(X); free(Y); free(s1); free(s2);
}

/* ========================================================================= */

int main(void)
{
    const int quick = (getenv("V149_QUICK") && atoi(getenv("V149_QUICK")) != 0);
    setenv("KERNA_THREADS", "4", 1);
    setenv("KERNA_PAR_MIN_WORK", "1", 1);
    setenv("KERNA_POOL_SPIN", "0", 1);
    KernaCtx c4;
    kerna_ctx_init(&c4, (size_t)1 << 22);

    run_c1_tables();
    run_c2_coverage();
    run_c3_rules();
    run_c4_pool(&c4);
    run_r1_tables();
    run_r2_prn();
    run_r3_bit_exact();
    run_r4_pool(&c4);
    run_r5_flops();
    run_r6_bench(quick);

    kerna_ctx_free(&c4);

    printf("V149_TESTS=%d\nV149_FAILS=%d\n", g_tests, g_fails);
    if (g_fails == 0) printf("V149_CUE_ROWNORM_TESTS_PASS\n");
    return g_fails == 0 ? 0 : 1;
}
