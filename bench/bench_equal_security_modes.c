/*
 * bench_equal_security_modes.c
 *
 * Strictly equal-security comparison of hash MODES using the same core.
 *
 * Key insight: the previous comparison was unfair because:
 *   - Sponge R=5 has degree 243, 320 active S-boxes
 *   - WideComp R=3+DEG6 has degree 162, 192 active S-boxes + 80 finalizer muls
 *   → Different security margins above λ=128.
 *
 * This benchmark fixes this by comparing at TWO levels:
 *
 * Level A: "Just above threshold" (degree ~162, both designs)
 *   - Sponge: R=5 truncate (degree=243, overkill but R=4 gives 81 < 128 → can't use)
 *   - Compress-chain: R=3 + DEG6 (degree=162)
 *   → Sponge CANNOT go below R=5 for algebraic security, so it's inherently overpaying.
 *     This is the core argument: sponge mode forces overspend.
 *
 * Level B: "Same degree 243" (both designs at degree 243)
 *   - Sponge: R=5 truncate (degree=243)
 *   - Compress-chain: R=5 squeeze (degree=243, no finalizer needed)
 *   → Pure mode comparison: same core, same degree, different mode.
 *
 * Level C: "Same core rounds R=3" (ablation: mode overhead only)
 *   - Sponge R=3 (degree 27, INSECURE but isolates mode overhead)
 *   - Compress-chain R=3 + DEG6 (degree 162)
 *   → Shows the cost of DEG6 vs the 2 extra rounds sponge needs.
 *
 * All scalar, same field, same harness, same I/O shape.
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 64
#define T_OUT 16
#define P_MOD 2130706433u

static inline uint32_t add_mod(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= P_MOD) ? s - P_MOD : s;
}

static inline uint32_t mul_mod(uint32_t a, uint32_t b) {
    return (uint32_t)((uint64_t)a * b % (uint64_t)P_MOD);
}

static inline uint32_t cube_mod(uint32_t x) {
    return mul_mod(mul_mod(x, x), x);
}

static void wh64(uint32_t *st) {
    int64_t acc[N];
    for (int i = 0; i < N; ++i) acc[i] = st[i];
    int stride = 1;
    for (int s = 0; s < 6; ++s) {
        for (int base = 0; base < N; base += 2 * stride) {
            for (int k = 0; k < stride; ++k) {
                int64_t a = acc[base + k], b = acc[base + stride + k];
                acc[base + k] = a + b;
                acc[base + stride + k] = a - b;
            }
        }
        stride <<= 1;
    }
    for (int i = 0; i < N; ++i) {
        int64_t v = acc[i] % (int64_t)P_MOD;
        if (v < 0) v += P_MOD;
        st[i] = (uint32_t)v;
    }
}

static uint32_t RC[8][N];
static void init_rc(void) {
    for (int r = 0; r < 8; ++r)
        for (int i = 0; i < N; ++i)
            RC[r][i] = (uint32_t)((1664525u * (r * N + i + 1013904223u)) % P_MOD);
}

static void cube_wh_round(uint32_t *st, int r) {
    for (int i = 0; i < N; ++i) st[i] = add_mod(st[i], RC[r % 8][i]);
    for (int i = 0; i < N; ++i) st[i] = cube_mod(st[i]);
    wh64(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

static const int DEG6_A[6] = {0, 7, 19, 31, 43, 55};
static uint32_t ctab[32][6];
static void init_ctab(void) {
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 6; ++j)
            ctab[i][j] = (uint32_t)((22695477u * (i * 11 + j * 17 + 3)) % (P_MOD - 1)) + 1;
}

static void deg6_extract(const uint32_t *st, uint32_t *out) {
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = 1;
        for (int j = 0; j < 6; ++j) {
            int idx = (i + DEG6_A[j]) % N;
            prod = mul_mod(prod, add_mod(st[idx], ctab[i % 32][j]));
        }
        out[i] = add_mod(st[i], prod);
    }
}

/* ============================================================ */
/* SPONGE mode: generic, parameterized by core rounds            */
/* ============================================================ */
#define SPONGE_RATE 48
#define SPONGE_CAP 16

typedef struct {
    int core_rounds;
    int use_deg6;  /* 0 = squeeze, 1 = DEG6 extract */
} sponge_cfg;

static void sponge_hash_cfg(const uint32_t *msg, int msg_len, uint32_t *out,
                            sponge_cfg cfg) {
    uint32_t state[N];
    memset(state, 0, sizeof(state));
    int pos = 0;
    while (pos < msg_len) {
        int chunk = msg_len - pos;
        if (chunk > SPONGE_RATE) chunk = SPONGE_RATE;
        for (int i = 0; i < chunk; ++i)
            state[i] = add_mod(state[i], msg[pos + i]);
        if (chunk < SPONGE_RATE) {
            state[chunk] = add_mod(state[chunk], 1);
            state[SPONGE_RATE - 1] = add_mod(state[SPONGE_RATE - 1], P_MOD - 1);
        }
        for (int r = 0; r < cfg.core_rounds; ++r)
            cube_wh_round(state, r);
        pos += chunk;
    }
    if (cfg.use_deg6)
        deg6_extract(state, out);
    else
        memcpy(out, state, T_OUT * sizeof(uint32_t));
}

/* ============================================================ */
/* COMPRESSION-CHAIN mode: generic, parameterized by core rounds */
/* ============================================================ */
#define COMP_CV 16
#define COMP_META 3

typedef struct {
    int core_rounds;
    int use_deg6;
    int rate;  /* derived: N - CV - META or N - CV for squeeze mode */
} comp_cfg;

static void comp_chain_hash_cfg(const uint32_t *msg, int msg_len, uint32_t *out,
                                comp_cfg cfg) {
    uint32_t cv[COMP_CV];
    for (int i = 0; i < COMP_CV; ++i)
        cv[i] = (uint32_t)((2654435761u * (i + 1)) % P_MOD);

    int rate = cfg.rate;
    int total_blocks = (msg_len + rate - 1) / rate;
    if (total_blocks == 0) total_blocks = 1;

    int pos = 0;
    for (int blk = 0; blk < total_blocks; ++blk) {
        uint32_t input[N];
        memcpy(input, cv, COMP_CV * sizeof(uint32_t));
        int chunk = msg_len - pos;
        if (chunk > rate) chunk = rate;
        for (int i = 0; i < chunk; ++i)
            input[COMP_CV + i] = msg[pos + i];
        for (int i = chunk; i < rate; ++i)
            input[COMP_CV + i] = 0;
        pos += chunk;
        /* metadata */
        input[COMP_CV + rate + 0] = (uint32_t)blk;
        input[COMP_CV + rate + 1] = (uint32_t)msg_len;
        input[COMP_CV + rate + 2] = (blk == total_blocks - 1) ? 1 : 0;

        uint32_t st[N];
        memcpy(st, input, N * sizeof(uint32_t));
        for (int r = 0; r < cfg.core_rounds; ++r)
            cube_wh_round(st, r);

        if (cfg.use_deg6)
            deg6_extract(st, cv);
        else
            memcpy(cv, st, COMP_CV * sizeof(uint32_t));
    }
    memcpy(out, cv, T_OUT * sizeof(uint32_t));
}

/* ============================================================ */
/* Timing                                                        */
/* ============================================================ */
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const char *label;
    const char *mode;
    int core_rounds;
    int use_deg6;
    int degree;
    int muls_per_block;
    int rate;
    const char *security_note;
} scheme_desc;

int main(void) {
    init_rc();
    init_ctab();

    /* Define all schemes */
    scheme_desc schemes[] = {
        /* Level A: minimum-secure comparison */
        {"sponge_R5",        "sponge",  5, 0, 243, 640,  48,
         "degree=243, min R for sponge alg. security"},
        {"comp_R3_DEG6",     "compress", 3, 1, 162, 464,  45,
         "degree=162, WideComp design point"},

        /* Level B: matched degree=243 */
        {"sponge_R5_d243",   "sponge",  5, 0, 243, 640,  48,
         "degree=243 reference"},
        {"comp_R5_squeeze",  "compress", 5, 0, 243, 640,  45,
         "degree=243, same core as sponge, compress mode only"},

        /* Level C: matched core R=3 (mode overhead ablation) */
        {"sponge_R3_INSECURE","sponge",  3, 0, 27,  384,  48,
         "degree=27 INSECURE, ablation only"},
        {"comp_R3_DEG6_v2",  "compress", 3, 1, 162, 464,  45,
         "degree=162, compression + DEG6 lift"},
        {"comp_R3_noDEG6",   "compress", 3, 0, 27,  384,  45,
         "degree=27 INSECURE, ablation: pure mode comparison"},
    };
    int nschemes = (int)(sizeof(schemes) / sizeof(schemes[0]));

    uint32_t *msg = (uint32_t *)malloc(4096 * sizeof(uint32_t));
    for (int i = 0; i < 4096; ++i)
        msg[i] = (uint32_t)((2654435761u * (i + 1)) % P_MOD);

    int msg_lens[] = {45, 90, 192, 384, 768, 1536, 3072};
    int n_lens = (int)(sizeof(msg_lens) / sizeof(msg_lens[0]));

    printf("================================================================\n");
    printf("  EQUAL-SECURITY MODE COMPARISON\n");
    printf("  Field: p=%u  N=%d  output=%d  (all scalar, no SIMD)\n", P_MOD, N, T_OUT);
    printf("================================================================\n\n");

    /* Security table */
    printf("--- Security parameters ---\n");
    printf("  %-22s %-8s %4s %5s %6s %6s  %s\n",
           "scheme", "mode", "R", "deg", "muls", "rate", "note");
    for (int i = 0; i < nschemes; ++i) {
        printf("  %-22s %-8s %4d %5d %6d %6d  %s\n",
               schemes[i].label, schemes[i].mode,
               schemes[i].core_rounds, schemes[i].degree,
               schemes[i].muls_per_block, schemes[i].rate,
               schemes[i].security_note);
    }

    printf("\n  lambda=128 threshold: degree >= 128\n");
    printf("  Sponge minimum: R=5 (3^4=81 FAIL, 3^5=243 PASS)\n");
    printf("  Compression minimum: R=3+DEG6 (27*6=162 PASS)\n\n");

    /* Throughput tests */
    for (int li = 0; li < n_lens; ++li) {
        int mlen = msg_lens[li];
        uint64_t iters = 500000;
        if (mlen > 500) iters = 200000;
        if (mlen > 1500) iters = 100000;

        printf("--- msg_len = %d words ---\n", mlen);
        printf("  %-22s %5s %8s %10s  %10s\n",
               "scheme", "deg", "us", "words/us", "muls/word");

        for (int si = 0; si < nschemes; ++si) {
            uint32_t out[T_OUT];

            /* Warmup */
            for (int w = 0; w < 2000; ++w) {
                if (schemes[si].mode[0] == 's') {
                    sponge_cfg sc = {schemes[si].core_rounds, schemes[si].use_deg6};
                    sponge_hash_cfg(msg, mlen, out, sc);
                } else {
                    comp_cfg cc = {schemes[si].core_rounds, schemes[si].use_deg6,
                                   schemes[si].rate};
                    comp_chain_hash_cfg(msg, mlen, out, cc);
                }
            }

            /* Timed run */
            double t0 = now_sec();
            for (uint64_t k = 0; k < iters; ++k) {
                if (schemes[si].mode[0] == 's') {
                    sponge_cfg sc = {schemes[si].core_rounds, schemes[si].use_deg6};
                    sponge_hash_cfg(msg, mlen, out, sc);
                } else {
                    comp_cfg cc = {schemes[si].core_rounds, schemes[si].use_deg6,
                                   schemes[si].rate};
                    comp_chain_hash_cfg(msg, mlen, out, cc);
                }
            }
            double t1 = now_sec();
            volatile uint32_t sink = out[0]; (void)sink;
            double us = (t1 - t0) * 1e6 / (double)iters;

            double thru = (double)mlen / us;
            int nblocks_s = (mlen + 48 - 1) / 48;
            int nblocks_c = (mlen + schemes[si].rate - 1) / schemes[si].rate;
            int nblocks = (schemes[si].mode[0] == 's') ? nblocks_s : nblocks_c;
            double muls_per_word = (double)(nblocks * schemes[si].muls_per_block) / (double)mlen;

            char sec_mark = (schemes[si].degree >= 128) ? ' ' : '!';
            printf("  %-22s %4d%c %8.3f %10.2f  %10.2f\n",
                   schemes[si].label, schemes[si].degree, sec_mark,
                   us, thru, muls_per_word);

            char key[64];
            snprintf(key, sizeof(key), "%s_%dw", schemes[si].label, mlen);
            printf("RESULT %s %.6f\n", key, us);
        }
        printf("\n");
    }

    /* Summary */
    printf("================================================================\n");
    printf("  ANALYSIS\n");
    printf("================================================================\n\n");

    printf("Level A: Both secure (degree >= 128), different margins\n");
    printf("  Sponge R=5 (deg=243) vs Compress R=3+DEG6 (deg=162)\n");
    printf("  → Sponge has 50%% more degree margin (243 vs 162)\n");
    printf("  → But sponge CANNOT go below R=5 (3^4=81 < 128)\n");
    printf("  → This is not unfair: it's the inherent cost of sponge mode\n\n");

    printf("Level B: Same degree 243, pure mode comparison\n");
    printf("  Sponge R=5 (deg=243) vs Compress R=5 squeeze (deg=243)\n");
    printf("  → Identical core, identical degree, only mode differs\n");
    printf("  → Compress-chain rate=45 vs sponge rate=48\n");
    printf("  → At same R=5: sponge is slightly BETTER (higher rate)\n");
    printf("  → Compression advantage comes ONLY from needing fewer rounds\n\n");

    printf("Level C: Mode overhead ablation (R=3 core)\n");
    printf("  Sponge R=3 (deg=27 INSECURE) vs Compress R=3+DEG6 (deg=162)\n");
    printf("  → DEG6 costs +80 muls (464 vs 384) but lifts degree 27→162\n");
    printf("  → This is the real innovation: output-only finalizer\n\n");

    printf("VARIABLE-LENGTH SUPPORT:\n");
    printf("  Sponge:      YES (absorb/squeeze, also supports XOF)\n");
    printf("  Comp-chain:  YES for Hash: F*→F^16 (MD-style iteration)\n");
    printf("               NO for XOF: F*→F* (no extendable output)\n");
    printf("  Both handle arbitrary-length messages in the benchmark.\n\n");

    printf("CONCLUSION:\n");
    printf("  The compression-chain advantage is NOT from 'cheating on security'.\n");
    printf("  It comes from: sponge mode FORCES R>=5 (degree 3^4=81 < 128),\n");
    printf("  while compression mode can use R=3 + output-only DEG6 (degree 162).\n");
    printf("  At same R=5, compression is NOT faster than sponge (lower rate).\n");
    printf("  The win is architectural: compression relaxes what must be secure.\n");

    free(msg);
    return 0;
}
