/* v1.19.0 regression test: kerna_kv_block_hash speculative lookahead guard.
 *
 * Pure C11 (no Kerna program needed): compiles runtime/kerna.h directly.
 * From X item 26 (2026-12-31): MTP/EAGLE speculative decoding verifies a draft
 * window of lookahead_tokens=1 extra token, so the KV block boundary moves
 * with that window.  If the prefix cache key ignores lookahead_tokens, two
 * paths with different conventions either collide (wrong reuse) or - when the
 * key mixes in the wrong thing - the hit rate silently drops to 0%.
 * kerna_kv_block_hash() folds the window length and the window tokens into the
 * key, so conventions are domain separated and a mismatch is explicit:
 *
 *   T1  determinism: same (tokens, n, lookahead) -> same 64-bit key
 *   T2  boundary divergence: lookahead=0 vs lookahead=1 keys of the SAME block
 *       differ for every block in the stream (intentional)
 *   T3  no cross-convention aliasing: no lookahead=1 key equals any lookahead=0
 *       cache key on the same stream
 *   T4  prefix-cache simulation: a cache written with lookahead=0 is hit 4/4
 *       by lookahead=0 queries and 0/4 by lookahead=1 queries (hit rate 0%,
 *       never a silent wrong-key hit); a lookahead=1 cache is hit 4/4 by a
 *       matching lookahead=1 speculative path
 *   T5  speculative rejection: when the draft lookahead token is rejected (the
 *       committed token differs), the lookahead=1 key changes -> cache miss
 *   T6  lookahead-token sensitivity: lookahead=1 key follows the window token;
 *       lookahead=0 key is independent of it
 *   T7  multi-token windows (lookahead=2/3) are distinct from 0/1
 *   T8  edge cases: n=0 deterministic non-zero key, negative lookahead/n clamp
 *   T9  collision sanity: 4096 overlapping 8-token blocks -> 4096 distinct keys
 *   T10 streaming: once the next token is committed the block's lookahead=1
 *       key is stable; changing any block token changes both keys
 *
 * Prints KVHASH_TESTS=<n> KVHASH_FAILS=<n> KVHASH_TESTS_PASS on success.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "kerna.h"

static int g_tests = 0;
static int g_fails = 0;

#define CHECK(cond, name)                                                      \
    do {                                                                       \
        g_tests++;                                                             \
        if (!(cond)) {                                                         \
            g_fails++;                                                         \
            printf("FAIL %s\n", name);                                         \
        }                                                                      \
    } while (0)

int main(void) {
    enum { NB = 8, NBLK = 4, NT = NB * NBLK + 8 };
    int32_t tok[NT];
    for (int i = 0; i < NT; ++i) tok[i] = 1000 + 7 * i;

    /* T1: determinism */
    CHECK(kerna_kv_block_hash(tok, NB, 0) == kerna_kv_block_hash(tok, NB, 0), "T1 determinism L0");
    CHECK(kerna_kv_block_hash(tok, NB, 1) == kerna_kv_block_hash(tok, NB, 1), "T1 determinism L1");
    CHECK(kerna_kv_block_hash(tok + 8, NB, 2) == kerna_kv_block_hash(tok + 8, NB, 2), "T1 determinism L2");

    /* T2: lookahead=0 vs lookahead=1 keys diverge at every block boundary */
    int diverge = 0;
    for (int b = 0; b < NBLK; ++b) {
        uint64_t k0 = kerna_kv_block_hash(tok + b * NB, NB, 0);
        uint64_t k1 = kerna_kv_block_hash(tok + b * NB, NB, 1);
        if (k0 != k1) diverge++;
        CHECK(k0 != k1, "T2 L0 vs L1 diverge at block boundary");
    }
    CHECK(diverge == NBLK, "T2 all blocks diverge");

    /* T3 + T4: prefix-cache simulation on the same 4-block stream */
    uint64_t cache0[NBLK], cache1[NBLK];
    for (int b = 0; b < NBLK; ++b) {
        cache0[b] = kerna_kv_block_hash(tok + b * NB, NB, 0);
        cache1[b] = kerna_kv_block_hash(tok + b * NB, NB, 1);
    }
    int hits_match = 0, hits_mismatch = 0, hits_spec = 0, alias = 0;
    for (int b = 0; b < NBLK; ++b) {
        uint64_t q0 = kerna_kv_block_hash(tok + b * NB, NB, 0);
        uint64_t q1 = kerna_kv_block_hash(tok + b * NB, NB, 1);
        for (int c = 0; c < NBLK; ++c) {
            if (q0 == cache0[c]) hits_match++;
            if (q1 == cache0[c]) hits_mismatch++;
            if (q1 == cache0[c]) alias++;
            if (q1 == cache1[c]) hits_spec++;
        }
    }
    CHECK(hits_match == NBLK, "T4 matching L0 convention hits 4/4");
    CHECK(hits_mismatch == 0, "T4 mismatched L1 query on L0 cache hits 0/4");
    CHECK(hits_spec == NBLK, "T4 matching L1 speculative path hits 4/4");
    CHECK(alias == 0, "T3 no L1 key aliases an L0 cache key");

    /* T5: draft lookahead token rejected (committed token differs) -> miss */
    int32_t tok_rej[NT];
    memcpy(tok_rej, tok, sizeof(tok));
    tok_rej[NB] = tok[NB] + 1; /* draft for block 0's lookahead slot was wrong */
    {
        uint64_t before = kerna_kv_block_hash(tok + 0 * NB, NB, 1);
        uint64_t after = kerna_kv_block_hash(tok_rej + 0 * NB, NB, 1);
        int hit_before = (before == cache1[0]);
        int hit_after = 0;
        for (int c = 0; c < NBLK; ++c) if (after == cache1[c]) hit_after++;
        CHECK(hit_before == 1 && hit_after == 0, "T5 rejected draft lookahead token misses cache");
        /* the changed slot tok[8] is block 0's lookahead AND block 1's first
           token, so block 1's key follows it; blocks 2 and 3 are unaffected */
        CHECK(kerna_kv_block_hash(tok_rej + 2 * NB, NB, 1) == cache1[2] &&
              kerna_kv_block_hash(tok_rej + 3 * NB, NB, 1) == cache1[3],
              "T5 later blocks unaffected");
    }

    /* T6: lookahead=1 key follows the window token; lookahead=0 does not */
    CHECK(kerna_kv_block_hash(tok_rej, NB, 0) == kerna_kv_block_hash(tok, NB, 0),
          "T6 L0 independent of lookahead token");
    CHECK(kerna_kv_block_hash(tok_rej, NB, 1) != kerna_kv_block_hash(tok, NB, 1),
          "T6 L1 follows lookahead token");
    {
        int32_t tok_blk[NT];
        memcpy(tok_blk, tok, sizeof(tok));
        tok_blk[0] = tok[0] + 1;
        CHECK(kerna_kv_block_hash(tok_blk, NB, 0) != kerna_kv_block_hash(tok, NB, 0),
              "T6 L0 follows block token");
        CHECK(kerna_kv_block_hash(tok_blk, NB, 1) != kerna_kv_block_hash(tok, NB, 1),
              "T6 L1 follows block token");
    }

    /* T7: multi-token windows are distinct from 0 and 1 */
    {
        uint64_t k0 = kerna_kv_block_hash(tok, NB, 0);
        uint64_t k1 = kerna_kv_block_hash(tok, NB, 1);
        uint64_t k2 = kerna_kv_block_hash(tok, NB, 2);
        uint64_t k3 = kerna_kv_block_hash(tok, NB, 3);
        CHECK(k2 != k0 && k2 != k1 && k2 != k3 && k3 != k1, "T7 window lengths domain separated");
        /* adding a token inside lookahead=2 window changes only L1/L2 keys */
        int32_t tw[NT];
        memcpy(tw, tok, sizeof(tok));
        tw[NB + 1] = tok[NB + 1] + 1;
        CHECK(kerna_kv_block_hash(tw, NB, 0) == k0, "T7 L0 unaffected by 2nd window token");
        CHECK(kerna_kv_block_hash(tw, NB, 1) == k1, "T7 L1 unaffected by 2nd window token");
        CHECK(kerna_kv_block_hash(tw, NB, 2) != k2, "T7 L2 follows 2nd window token");
    }

    /* T8: edge cases */
    {
        uint64_t e0 = kerna_kv_block_hash(tok, 0, 0);
        uint64_t e1 = kerna_kv_block_hash(tok, 0, 0);
        uint64_t e2 = kerna_kv_block_hash(tok, 0, 1);
        CHECK(e0 == e1 && e0 != 0ULL, "T8 empty block deterministic non-zero");
        CHECK(e2 != e0, "T8 empty block with lookahead window differs");
        CHECK(kerna_kv_block_hash(tok, NB, -3) == kerna_kv_block_hash(tok, NB, 0),
              "T8 negative lookahead clamps to 0");
        CHECK(kerna_kv_block_hash(tok, -5, 0) == e0, "T8 negative n clamps to empty block");
    }

    /* T9: collision sanity over 4096 overlapping 8-token blocks */
    {
        static int32_t seq[4096 + NB];
        for (int i = 0; i < 4096 + NB; ++i) seq[i] = 31 * i + 17;
        static uint64_t keys[4096];
        for (int i = 0; i < 4096; ++i) keys[i] = kerna_kv_block_hash(seq + i, NB, 0);
        int uniq = 0;
        for (int i = 0; i < 4096; ++i) {
            int seen = 0;
            for (int j = 0; j < i; ++j) if (keys[j] == keys[i]) { seen = 1; break; }
            if (!seen) uniq++;
        }
        CHECK(uniq == 4096, "T9 4096 overlapping blocks -> 4096 distinct keys");
    }

    /* T10: streaming - a block's lookahead=1 key is stable once the next token
       is committed, and the committed token equals the draft token (accept). */
    {
        int32_t stream[NT];
        memcpy(stream, tok, sizeof(tok));
        uint64_t k1_before = kerna_kv_block_hash(stream + 2 * NB, NB, 1);
        /* append one more token downstream (does not touch block 2's window) */
        stream[3 * NB + 1] = tok[3 * NB + 1] + 99;
        uint64_t k1_after = kerna_kv_block_hash(stream + 2 * NB, NB, 1);
        CHECK(k1_before == k1_after, "T10 committed block key stable");
        /* the accepted draft token (lookahead) equals the committed token ->
           the speculative L1 key equals the verified L1 key (cache hit) */
        stream[3 * NB] = tok[3 * NB];
        CHECK(kerna_kv_block_hash(stream + 2 * NB, NB, 1) == cache1[2],
              "T10 accepted draft token hits the L1 cache");
    }

    printf("KVHASH_DIVERGE_BLOCKS=%d\n", diverge);
    printf("KVHASH_HITS_MATCH=%d\n", hits_match);
    printf("KVHASH_HITS_MISMATCH=%d\n", hits_mismatch);
    printf("KVHASH_HITS_SPEC=%d\n", hits_spec);
    printf("KVHASH_TESTS=%d\n", g_tests);
    printf("KVHASH_FAILS=%d\n", g_fails);
    printf("%s\n", g_fails == 0 ? "KVHASH_TESTS_PASS" : "KVHASH_TESTS_FAIL");
    return g_fails == 0 ? 0 : 1;
}
