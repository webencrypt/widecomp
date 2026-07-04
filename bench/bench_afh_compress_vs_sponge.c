/*
 * bench_afh_compress_vs_sponge.c
 *
 * Fair comparison: compression-chain AFH vs sponge AFH,
 * BOTH using the same cube_wh core (WH butterfly + cube S-box).
 * All scalar, same field p = 2^31 - 2^24 + 1.
 *
 * ──── Sponge mode ────
 *   State: 64 words.  Rate R = 48, Capacity C = 16.
 *   Per block: absorb R words into state, apply P_64→64 permutation.
 *   Squeeze: truncate to 16 output words.
 *   Core: cube_wh R=5 (full 64→64 permutation, 640 muls).
 *
 * ──── Compression-chain mode ────
 *   CV: 16 words.  Per block: pack [CV‖M_block‖ctr‖len‖flag] → 64 words.
 *   Apply F: 64→16 (same cube_wh core + DEG6 finalizer, 3 rounds, 80 muls).
 *   Rate = 64 - 16 - 3(metadata) = 45 words per block.
 *   Core: WideComp (cube_wh R=3 + DEG6-OFG, 464 muls).
 *
 * ──── What we measure ────
 *   1. Per-call latency (single compression / single permutation)
 *   2. Throughput: words processed per microsecond for a multi-block message
 *   3. Break-even: at what message length does each mode win?
 *
 * stdout: RESULT <key> <value>
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/widecomp_published.h"

#define N WCP_N
#define T_OUT WCP_T_OUT
#define P_MOD WCP_P_MOD

/* ============================================================ */
/* Modular arithmetic (scalar, no SIMD)                         */
/* ============================================================ */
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

/* ============================================================ */
/* WH butterfly (scalar, 6 stages for N=64)                     */
/* ============================================================ */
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

/* ============================================================ */
/* Published NUMS round constants (SHA-256 rc:r)                  */
/* ============================================================ */
static void cube_wh_round(uint32_t *st, int r) {
    for (int i = 0; i < N; ++i) st[i] = add_mod(st[i], WCP_RC[r][i]);
    for (int i = 0; i < N; ++i) st[i] = cube_mod(st[i]);
    wh64(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

/* ============================================================ */
/* DEG6-OFG output-only finalizer (published c_{i,a})             */
/* ============================================================ */
static void deg6_extract(const uint32_t *st, uint32_t *out) {
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = 1;
        for (int j = 0; j < 6; ++j) {
            int idx = (i + WCP_DEG6_A[j]) % N;
            prod = mul_mod(prod, add_mod(st[idx], WCP_CTAB_DEG6[i][j]));
        }
        out[i] = add_mod(st[i], prod);
    }
}

/* ============================================================ */
/* MODE A: Sponge (cube_wh R=5 permutation, rate=48, cap=16)    */
/* ============================================================ */
#define SPONGE_RATE 48
#define SPONGE_CAP 16
#define SPONGE_ROUNDS 5

static void sponge_permutation(uint32_t *st) {
    for (int r = 0; r < SPONGE_ROUNDS; ++r)
        cube_wh_round(st, r);
}

static void sponge_hash(const uint32_t *msg, int msg_len, uint32_t *out) {
    uint32_t state[N];
    memset(state, 0, sizeof(state));

    int pos = 0;
    while (pos < msg_len) {
        int chunk = msg_len - pos;
        if (chunk > SPONGE_RATE) chunk = SPONGE_RATE;
        for (int i = 0; i < chunk; ++i)
            state[i] = add_mod(state[i], msg[pos + i]);
        /* padding in last block */
        if (chunk < SPONGE_RATE) {
            state[chunk] = add_mod(state[chunk], 1);
            state[SPONGE_RATE - 1] = add_mod(state[SPONGE_RATE - 1], P_MOD - 1);
        }
        sponge_permutation(state);
        pos += chunk;
    }
    memcpy(out, state, T_OUT * sizeof(uint32_t));
}

/* ============================================================ */
/* MODE B: Compression-chain AFH                                */
/*   CV_{i+1} = WideComp(CV_i || M_i || ctr || len || flag)    */
/*   WideComp = cube_wh R=3 core + DEG6-OFG                    */
/*   Rate = 64 - 16(CV) - 3(metadata) = 45 words per block     */
/* ============================================================ */
#define COMP_CV_SIZE 16
#define COMP_META 3
#define COMP_RATE (N - COMP_CV_SIZE - COMP_META)  /* 45 */
#define COMP_CORE_ROUNDS 3

static void widecomp_f(const uint32_t *input64, uint32_t *out16) {
    uint32_t st[N];
    memcpy(st, input64, N * sizeof(uint32_t));
    for (int r = 0; r < COMP_CORE_ROUNDS; ++r)
        cube_wh_round(st, r);
    deg6_extract(st, out16);
}

static void compress_chain_hash(const uint32_t *msg, int msg_len, uint32_t *out) {
    uint32_t cv[COMP_CV_SIZE];
    /* IV: NUMS-derived domain-separated constant (default empty domain). */
    for (int i = 0; i < COMP_CV_SIZE; ++i)
        cv[i] = WCP_WIDEHASH_IV_DEFAULT[i];

    int total_blocks = (msg_len + COMP_RATE - 1) / COMP_RATE;
    if (total_blocks == 0) total_blocks = 1;

    int pos = 0;
    for (int blk = 0; blk < total_blocks; ++blk) {
        uint32_t input[N];
        memcpy(input, cv, COMP_CV_SIZE * sizeof(uint32_t));

        int chunk = msg_len - pos;
        if (chunk > COMP_RATE) chunk = COMP_RATE;
        int off = COMP_CV_SIZE;
        for (int i = 0; i < chunk; ++i)
            input[off + i] = msg[pos + i];
        for (int i = chunk; i < COMP_RATE; ++i)
            input[off + i] = 0;
        pos += chunk;

        /* metadata: counter, total length, final flag */
        input[COMP_CV_SIZE + COMP_RATE + 0] = (uint32_t)blk;
        input[COMP_CV_SIZE + COMP_RATE + 1] = (uint32_t)msg_len;
        input[COMP_CV_SIZE + COMP_RATE + 2] = (blk == total_blocks - 1) ? 1 : 0;

        widecomp_f(input, cv);
    }
    memcpy(out, cv, T_OUT * sizeof(uint32_t));
}

/* ============================================================ */
/* MODE C: Sponge using WideComp core (R=3) for fair core comparison */
/*   Same sponge structure, but with cube_wh R=3 as permutation */
/*   This isolates: is the advantage from fewer rounds or mode? */
/* ============================================================ */
#define SPONGE_R3_ROUNDS 3

static void sponge_r3_permutation(uint32_t *st) {
    for (int r = 0; r < SPONGE_R3_ROUNDS; ++r)
        cube_wh_round(st, r);
}

static void sponge_r3_hash(const uint32_t *msg, int msg_len, uint32_t *out) {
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
        sponge_r3_permutation(state);
        pos += chunk;
    }
    memcpy(out, state, T_OUT * sizeof(uint32_t));
}

/* ============================================================ */
/* Timing helpers                                                */
/* ============================================================ */
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef void (*hash_fn)(const uint32_t *, int, uint32_t *);

static double bench_hash(hash_fn fn, const uint32_t *msg, int msg_len,
                         uint64_t iters) {
    uint32_t out[T_OUT];
    for (int w = 0; w < 3000; ++w) fn(msg, msg_len, out);
    double t0 = now_sec();
    for (uint64_t i = 0; i < iters; ++i) fn(msg, msg_len, out);
    double t1 = now_sec();
    volatile uint32_t sink = out[0];
    (void)sink;
    return (t1 - t0) * 1e6 / (double)iters;
}

/* ============================================================ */
/* Per-call latency: single compression / single permutation     */
/* ============================================================ */
static double bench_single_compress(uint64_t iters) {
    uint32_t in[N], out[T_OUT];
    for (int i = 0; i < N; ++i) in[i] = (uint32_t)((i * 69069u) % P_MOD);
    for (int w = 0; w < 5000; ++w) widecomp_f(in, out);
    double t0 = now_sec();
    for (uint64_t i = 0; i < iters; ++i) widecomp_f(in, out);
    double t1 = now_sec();
    volatile uint32_t sink = out[0];
    (void)sink;
    return (t1 - t0) * 1e6 / (double)iters;
}

static double bench_single_perm(uint64_t iters) {
    uint32_t st[N];
    for (int i = 0; i < N; ++i) st[i] = (uint32_t)((i * 69069u) % P_MOD);
    for (int w = 0; w < 5000; ++w) sponge_permutation(st);
    double t0 = now_sec();
    for (uint64_t i = 0; i < iters; ++i) sponge_permutation(st);
    double t1 = now_sec();
    volatile uint32_t sink = st[0];
    (void)sink;
    return (t1 - t0) * 1e6 / (double)iters;
}

int main(void) {
    const uint64_t ITERS_SINGLE = 2000000;
    const uint64_t ITERS_HASH = 500000;

    printf("=== Compression-chain AFH vs Sponge AFH ===\n");
    printf("Field: p = %u,  N = %d,  output = %d words\n\n", P_MOD, N, T_OUT);

    /* --- Part 1: single-call latency --- */
    printf("--- Part 1: Single-call latency (2M iters) ---\n");
    double t_comp = bench_single_compress(ITERS_SINGLE);
    double t_perm = bench_single_perm(ITERS_SINGLE);
    printf("  WideComp F(64→16): R=3 core + DEG6  %8.3f us   (464 muls)\n", t_comp);
    printf("  Sponge P(64→64):   R=5 cube_wh      %8.3f us   (640 muls)\n", t_perm);
    printf("  Ratio: WideComp / Sponge_perm = %.3f\n\n", t_comp / t_perm);
    printf("RESULT single_widecomp_us %.6f\n", t_comp);
    printf("RESULT single_sponge_perm_us %.6f\n", t_perm);

    /* --- Part 2: multi-block throughput at various message lengths --- */
    printf("\n--- Part 2: Multi-block throughput (words/us) ---\n");
    printf("  Sponge R=5:     rate=48 words/block, 5 cube_wh rounds/block\n");
    printf("  Comp-chain:     rate=45 words/block, 3 cube_wh rounds + DEG6/block\n");
    printf("  Sponge R=3:     rate=48 words/block, 3 cube_wh rounds/block (INSECURE, for ablation)\n\n");

    int msg_lens[] = {45, 48, 96, 192, 384, 768, 1536, 3072};
    int n_lens = (int)(sizeof(msg_lens) / sizeof(msg_lens[0]));

    uint32_t *msg = (uint32_t *)malloc(3072 * sizeof(uint32_t));
    for (int i = 0; i < 3072; ++i)
        msg[i] = (uint32_t)((2654435761u * (i + 1)) % P_MOD);

    printf("  %-10s  %-14s %-14s %-14s  %-10s %-10s\n",
           "msg_words", "sponge_R5(us)", "comp_chain(us)", "sponge_R3(us)",
           "sp_wds/us", "cc_wds/us");

    for (int li = 0; li < n_lens; ++li) {
        int mlen = msg_lens[li];
        uint64_t iters = ITERS_HASH;
        if (mlen > 500) iters = 200000;
        if (mlen > 1500) iters = 100000;

        double t_sp5 = bench_hash(sponge_hash, msg, mlen, iters);
        double t_cc  = bench_hash(compress_chain_hash, msg, mlen, iters);
        double t_sp3 = bench_hash(sponge_r3_hash, msg, mlen, iters);

        double thru_sp5 = (double)mlen / t_sp5;
        double thru_cc  = (double)mlen / t_cc;
        double thru_sp3 = (double)mlen / t_sp3;

        printf("  %-10d  %14.3f %14.3f %14.3f  %9.2f %9.2f\n",
               mlen, t_sp5, t_cc, t_sp3, thru_sp5, thru_cc);

        char key[64];
        snprintf(key, sizeof(key), "sponge_R5_%dw_us", mlen);
        printf("RESULT %s %.6f\n", key, t_sp5);
        snprintf(key, sizeof(key), "comp_chain_%dw_us", mlen);
        printf("RESULT %s %.6f\n", key, t_cc);
        snprintf(key, sizeof(key), "sponge_R3_%dw_us", mlen);
        printf("RESULT %s %.6f\n", key, t_sp3);
    }

    /* --- Part 3: cost model summary --- */
    printf("\n--- Part 3: Cost model (per block) ---\n");
    printf("  Sponge R=5:     1 perm × 5 rounds × 64 cubes × 2 muls = 640 muls/block,  rate = 48 words\n");
    printf("  Comp-chain:     1 perm × 3 rounds × 64 cubes × 2 muls = 384 muls\n");
    printf("                  + DEG6 finalizer: 16 outputs × 5 muls  =  80 muls\n");
    printf("                  TOTAL                                  = 464 muls/block,  rate = 45 words\n");
    printf("  Sponge R=3:     1 perm × 3 rounds × 64 cubes × 2 muls = 384 muls/block,  rate = 48 words (INSECURE)\n\n");

    printf("  Muls per absorbed word:\n");
    printf("    Sponge R=5:   640 / 48 = %.2f muls/word\n", 640.0 / 48);
    printf("    Comp-chain:   464 / 45 = %.2f muls/word\n", 464.0 / 45);
    printf("    Sponge R=3:   384 / 48 = %.2f muls/word (INSECURE baseline)\n", 384.0 / 48);

    double mul_per_word_sp5 = 640.0 / 48;
    double mul_per_word_cc  = 464.0 / 45;
    printf("\n  Compression-chain saves %.1f%% muls per absorbed word vs Sponge R=5\n",
           (1.0 - mul_per_word_cc / mul_per_word_sp5) * 100);

    /* --- Part 4: Merkle compression (single 64→16, the main use case) --- */
    printf("\n--- Part 4: Merkle compression (64→16, single call) ---\n");
    printf("  WideComp:         %8.3f us  (3 core + DEG6, degree=162)\n", t_comp);
    printf("  Sponge R=5 trunc: %8.3f us  (5 core rounds, degree=243)\n", t_perm);
    printf("  Speedup: %.1f%%\n", (1.0 - t_comp / t_perm) * 100);

    free(msg);
    return 0;
}
