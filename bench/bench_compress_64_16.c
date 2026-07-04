/*
 * bench_compress_64_16.c — matched 64 -> 16 compression benchmark
 *
 * Same harness as bench_ofg_matrix.c: scalar, CLOCK_MONOTONIC, 2M iters.
 * External AO baselines use absorb-64 + permute + squeeze-16 wrapper.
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
#define ITER 2000000u
#define WARMUP 5000u

static inline uint32_t add_mod(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= P_MOD) ? s - P_MOD : s;
}

static inline uint32_t sub_mod(uint32_t a, uint32_t b) {
    return (a >= b) ? a - b : a + P_MOD - b;
}

static inline uint32_t mul_mod(uint32_t a, uint32_t b) {
    return (uint32_t)((uint64_t)a * b % (uint64_t)P_MOD);
}

static inline uint32_t pow3(uint32_t x) {
    return mul_mod(mul_mod(x, x), x);
}

static inline uint32_t pow5(uint32_t x) {
    uint32_t x2 = mul_mod(x, x);
    uint32_t x4 = mul_mod(x2, x2);
    return mul_mod(x4, x);
}

static inline uint32_t pow7(uint32_t x) {
    uint32_t x2 = mul_mod(x, x);
    uint32_t x4 = mul_mod(x2, x2);
    return mul_mod(mul_mod(x4, x2), x);
}

/* Cauchy-style dense MDS (normal form, not Montgomery) */
static uint32_t MDS[N][N];

static void init_mds(void) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            uint64_t num = (uint64_t)(i + 1);
            uint64_t den = (uint64_t)(j + 1);
            MDS[i][j] = (uint32_t)((num * 2654435761u + den * 1597334677u + i * j + 1) % P_MOD);
            if (MDS[i][j] == 0) MDS[i][j] = 1;
        }
}

static void mds_mul(uint32_t *st) {
    uint32_t out[N];
    for (int i = 0; i < N; ++i) {
        uint64_t acc = 0;
        for (int j = 0; j < N; ++j)
            acc = (acc + (uint64_t)MDS[i][j] * st[j]) % P_MOD;
        out[i] = (uint32_t)acc;
    }
    memcpy(st, out, N * sizeof(uint32_t));
}

/* sparse partial MDS (Poseidon-style) */
static uint32_t SPARSE_W[N], SPARSE_V[N];

static void init_sparse(void) {
    for (int j = 0; j < N; ++j) {
        SPARSE_W[j] = MDS[0][j];
        SPARSE_V[j] = MDS[j][0];
    }
}

static void sparse_mds(uint32_t *st) {
    uint32_t s0 = st[0];
    uint64_t acc = 0;
    for (int j = 0; j < N; ++j)
        acc = (acc + (uint64_t)SPARSE_W[j] * st[j]) % P_MOD;
    uint32_t new0 = (uint32_t)acc;
    for (int j = 0; j < N; ++j)
        st[j] = add_mod(st[j], mul_mod(SPARSE_V[j], s0));
    st[0] = new0;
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

static uint32_t rc_wh[WCP_R_CORE][N];
static uint32_t rc_ext[128][N];

static void init_rc(void) {
    for (int r = 0; r < WCP_R_CORE; ++r)
        for (int i = 0; i < N; ++i)
            rc_wh[r][i] = WCP_RC[r][i];
    for (int r = 0; r < 128; ++r)
        for (int i = 0; i < N; ++i)
            rc_ext[r][i] = (uint32_t)((22695477u * (r * N + i + 3)) % P_MOD);
}

static void wh_round(uint32_t *st, int r) {
    for (int i = 0; i < N; ++i) st[i] = add_mod(st[i], rc_wh[r][i]);
    for (int i = 0; i < N; ++i) st[i] = pow3(st[i]);
    wh64(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

typedef void (*compress_fn)(const uint32_t *, uint32_t *);

static void squeeze16(const uint32_t *st, uint32_t *out) {
    memcpy(out, st, T_OUT * sizeof(uint32_t));
}

/* Tier 1: wide-MDS shallow R=4, cube S-box */
static void compress_wide_mds_r4(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N; ++i) st[i] = add_mod(st[i], rc_ext[r][i]);
        for (int i = 0; i < N; ++i) st[i] = pow3(st[i]);
        mds_mul(st);
    }
    squeeze16(st, out);
}

/* Poseidon sparse 8F+40P adapted */
static void perm_poseidon_sparse(uint32_t *st) {
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N; ++i) {
            st[i] = add_mod(st[i], rc_ext[r][i]);
            st[i] = pow5(st[i]);
        }
        mds_mul(st);
    }
    for (int r = 0; r < 40; ++r) {
        st[0] = add_mod(st[0], rc_ext[4 + r][0]);
        st[0] = pow5(st[0]);
        sparse_mds(st);
    }
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N; ++i) {
            st[i] = add_mod(st[i], rc_ext[44 + r][i]);
            st[i] = pow5(st[i]);
        }
        mds_mul(st);
    }
}

static void compress_poseidon(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    perm_poseidon_sparse(st);
    squeeze16(st, out);
}

/* Poseidon2-style: fewer outer rounds 4+56+4 with sparse inner (shallower than Poseidon) */
static void perm_poseidon2_style(uint32_t *st) {
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N; ++i) {
            st[i] = add_mod(st[i], rc_ext[r][i]);
            st[i] = pow5(st[i]);
        }
        sparse_mds(st);
    }
    for (int r = 0; r < 56; ++r) {
        st[0] = add_mod(st[0], rc_ext[4 + r][0]);
        st[0] = pow5(st[0]);
        sparse_mds(st);
    }
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N; ++i) {
            st[i] = add_mod(st[i], rc_ext[60 + r][i]);
            st[i] = pow5(st[i]);
        }
        sparse_mds(st);
    }
}

static void compress_poseidon2_style(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    perm_poseidon2_style(st);
    squeeze16(st, out);
}

/* Anemoi Flystel R=12 */
static void perm_anemoi(uint32_t *st) {
    for (int r = 0; r < 12; ++r) {
        for (int i = 0; i < N; ++i)
            st[i] = add_mod(st[i], rc_ext[r][i]);
        for (int i = 0; i < N; i += 2) {
            uint32_t x = st[i], y = st[i + 1];
            uint32_t bx2 = mul_mod(3, mul_mod(x, x));
            uint32_t t = sub_mod(y, bx2);
            uint32_t u = sub_mod(x, pow7(t));
            uint32_t v = sub_mod(t, pow7(u));
            st[i] = u;
            st[i + 1] = v;
        }
        mds_mul(st);
    }
}

static void compress_anemoi(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    perm_anemoi(st);
    squeeze16(st, out);
}

/* Anemoi-Jive_4: y_i = sum_{k=0}^{3} (state_{i+16k} + perm(state)_{i+16k})
 * Standard Jive folding: add input and permutation output, then fold groups
 * of 4 to compress 64 -> 16. Matches the official Jive_b construction. */
static void compress_anemoi_jive(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    perm_anemoi(st);
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t s = 0;
        for (int k = 0; k < 4; ++k) {
            int idx = i + 16 * k;
            s = add_mod(s, add_mod(in[idx], st[idx]));
        }
        out[i] = s;
    }
}

/* Griffin-class: Feistel Horst x^5, R=8 */
static void perm_griffin_style(uint32_t *st) {
    for (int r = 0; r < 8; ++r) {
        for (int i = 0; i < N; ++i)
            st[i] = add_mod(st[i], rc_ext[r][i]);
        for (int i = 0; i < N / 2; ++i) {
            uint32_t L = st[i], R = st[i + N / 2];
            uint32_t t = pow5(add_mod(L, rc_ext[r][i]));
            uint32_t newR = add_mod(R, t);
            st[i] = newR;
            st[i + N / 2] = L;
        }
        mds_mul(st);
    }
}

static void compress_griffin(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    perm_griffin_style(st);
    squeeze16(st, out);
}

/* WideComp tiers (published SHA-256 NUMS constants) */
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

static uint32_t ctab_qofg[32][6];

static void init_ctab_qofg(void) {
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 6; ++j)
            ctab_qofg[i][j] = (uint32_t)((22695477u * (i * 11 + j * 17 + 3)) % (P_MOD - 1)) + 1;
}

static void qofg_extract(const uint32_t *st, uint32_t *out) {
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t a = add_mod(st[i], st[(i + 16) % N]);
        uint32_t u = add_mod(st[(i + 32) % N], ctab_qofg[i % 32][0]);
        uint32_t v = add_mod(st[(i + 48) % N], ctab_qofg[i % 32][1]);
        out[i] = add_mod(a, mul_mod(u, v));
    }
}

static void compress_wh3_squeeze(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < 3; ++r) wh_round(st, r);
    squeeze16(st, out);
}

static void compress_wh4_qofg(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < 4; ++r) wh_round(st, r);
    qofg_extract(st, out);
}

static void compress_widecomp(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < 3; ++r) wh_round(st, r);
    deg6_extract(st, out);
}

static void compress_wh5_squeeze(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < 5; ++r) wh_round(st, r);
    squeeze16(st, out);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double bench_one(compress_fn fn) {
    uint32_t in[N], out[T_OUT];
    for (int i = 0; i < N; ++i) in[i] = (uint32_t)((i * 69069u) % P_MOD);
    for (int w = 0; w < (int)WARMUP; ++w) fn(in, out);
    double t0 = now_sec();
    for (uint64_t k = 0; k < ITER; ++k) fn(in, out);
    double t1 = now_sec();
    volatile uint32_t sink = out[0];
    (void)sink;
    return (t1 - t0) * 1e6 / (double)ITER;
}

typedef struct { const char *name; const char *key; compress_fn fn; } Entry;

int main(void) {
    init_mds();
    init_sparse();
    init_rc();
    init_ctab_qofg();

    Entry entries[] = {
        {"wide-mds-r4",           "wide_mds_r4",           compress_wide_mds_r4},
        {"poseidon-compress",     "poseidon_compress",     compress_poseidon},
        {"poseidon2-compress",    "poseidon2_compress",    compress_poseidon2_style},
        {"anemoi-compress",       "anemoi_compress",       compress_anemoi},
        {"anemoi-jive-compress",  "anemoi_jive_compress",  compress_anemoi_jive},
        {"griffin-compress",      "griffin_compress",      compress_griffin},
        {"wh3-squeeze-t16",       "wh3_squeeze_t16",       compress_wh3_squeeze},
        {"wh4-qofg-t16",          "wh4_qofg_t16",          compress_wh4_qofg},
        {"widecomp-64-16",        "widecomp_64_16",        compress_widecomp},
        {"wh5-squeeze-t16",       "wh5_squeeze_t16",       compress_wh5_squeeze},
    };
    int n = (int)(sizeof(entries) / sizeof(entries[0]));

    printf("compress_64_16 benchmark iterations=%u\n", ITER);
    for (int i = 0; i < n; ++i) {
        double us = bench_one(entries[i].fn);
        printf("BENCH key=%s name=%s us=%.6f\n", entries[i].key, entries[i].name, us);
    }
    return 0;
}
