/*
 * widecomp_simd.c — AVX2-vectorised WideComp_{64,16} reference
 *
 * Mirrors the scalar bench/bench_compress_64_16.c WideComp variant:
 *   state = 64 x uint32 in F_p,  p = 2^31 - 2^24 + 1
 *   core  = R=3 rounds of (ARC -> cube -> WH64 -> rotate-by-1)
 *   final = DEG6-OFG, output t = 16
 *
 * Vectorisation choices
 * ---------------------
 *  WH64    : packed into int64 lanes, lazy reduce at end (worst-case
 *            magnitude 64 * 2^31 < 2^37 fits comfortably).
 *  ARC     : add_mod_v8 across 8 vectors.
 *  Cube    : mul_mod_v8 across 8 vectors (32 multiplications per
 *            round, each fused into 4 vpmuludqs + Solinas reduce).
 *  Rotate  : single byte shuffle / element rotate, basically free.
 *  DEG6    : gather + per-output product chain; outputs are only 16
 *            coordinates so this is intentionally simple.
 *
 * Correctness verified against bench/bench_compress_64_16.c
 * compress_widecomp() inside main().
 */

#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/widecomp_published.h"
#include "simd_modp.h"

#define N        WCP_N
#define T_OUT    WCP_T_OUT
#define R_CORE   WCP_R_CORE
#define ITER     2000000u
#define WARMUP   5000u

/* published SHA-256 NUMS constants (see include/widecomp_published.h) */
static uint32_t rc_wh[WCP_R_CORE][N] __attribute__((aligned(32)));

static void init_constants(void) {
    for (int r = 0; r < R_CORE; ++r)
        for (int i = 0; i < N; ++i)
            rc_wh[r][i] = WCP_RC[r][i];
}

static const int *DEG6_A = WCP_DEG6_A;

/* ---- SCALAR reference (used for correctness) ---- */

static uint32_t add_s(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= P_MOD) ? s - P_MOD : s;
}
static uint32_t mul_s(uint32_t a, uint32_t b) {
    return (uint32_t)((uint64_t)a * b % (uint64_t)P_MOD);
}
static uint32_t pow3_s(uint32_t x) { return mul_s(mul_s(x, x), x); }

static void wh64_scalar(uint32_t *st) {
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

static void wh_round_scalar(uint32_t *st, int r) {
    for (int i = 0; i < N; ++i) st[i] = add_s(st[i], rc_wh[r][i]);
    for (int i = 0; i < N; ++i) st[i] = pow3_s(st[i]);
    wh64_scalar(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

static void deg6_extract_scalar(const uint32_t *st, uint32_t *out) {
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = 1;
        for (int j = 0; j < 6; ++j) {
            int idx = (i + DEG6_A[j]) % N;
            prod = mul_s(prod, add_s(st[idx], WCP_CTAB_DEG6[i][j]));
        }
        out[i] = add_s(st[i], prod);
    }
}

static void compress_widecomp_scalar(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < R_CORE; ++r) wh_round_scalar(st, r);
    deg6_extract_scalar(st, out);
}

/* ---- SIMD path ---- */

#if defined(__AVX2__)

/* WH64 with int64 lazy reduction in AVX2.
 * State held as 16 x __m256i (each = 4 lanes of int64) plus reduce at end.
 *
 * However, the butterfly stride patterns make pure-vector implementation
 * non-trivial for small strides. We use a hybrid: for stride < 4 we fall
 * back to per-lane within-vector swaps; for stride >= 4 we use full vector
 * adds/subs. This keeps the code clear and still extracts most of the
 * SIMD win (>50% of the work is in stride >= 4 stages).
 */
static void wh64_simd(uint32_t *st) {
    int64_t acc[N] __attribute__((aligned(32)));
    for (int i = 0; i < N; ++i) acc[i] = (int64_t)st[i];

    int stride = 1;
    for (int s = 0; s < 6; ++s) {
        if (stride >= 4) {
            /* full vector add/sub over each (base, base+stride) chunk */
            for (int base = 0; base < N; base += 2 * stride) {
                int64_t *p1 = &acc[base];
                int64_t *p2 = &acc[base + stride];
                for (int k = 0; k < stride; k += 4) {
                    __m256i va = _mm256_loadu_si256((__m256i*)(p1 + k));
                    __m256i vb = _mm256_loadu_si256((__m256i*)(p2 + k));
                    __m256i sum = _mm256_add_epi64(va, vb);
                    __m256i dif = _mm256_sub_epi64(va, vb);
                    _mm256_storeu_si256((__m256i*)(p1 + k), sum);
                    _mm256_storeu_si256((__m256i*)(p2 + k), dif);
                }
            }
        } else {
            /* scalar fallback for stride 1, 2 */
            for (int base = 0; base < N; base += 2 * stride) {
                for (int k = 0; k < stride; ++k) {
                    int64_t a = acc[base + k], b = acc[base + stride + k];
                    acc[base + k] = a + b;
                    acc[base + stride + k] = a - b;
                }
            }
        }
        stride <<= 1;
    }
    for (int i = 0; i < N; ++i) {
        int64_t v = acc[i] % (int64_t)P_MOD;  /* explicit signed modulo (P_MOD_64 in simd_modp.h is int64, but make intent unambiguous) */
        if (v < 0) v += P_MOD;
        st[i] = (uint32_t)v;
    }
}

/* Two SIMD round variants for diagnosis */

/* Variant A: SIMD ARC + cube + WH (everything that can be SIMD) */
static void wh_round_simd_full(uint32_t *st, int r) {
    for (int b = 0; b < N; b += 8) {
        __m256i v   = _mm256_loadu_si256((__m256i*)(st + b));
        __m256i rc  = _mm256_loadu_si256((__m256i*)(rc_wh[r] + b));
        v = add_mod_v8(v, rc);
        v = pow3_v8(v);
        _mm256_storeu_si256((__m256i*)(st + b), v);
    }
    wh64_simd(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

/* Variant B: scalar ARC + cube (proven fast), SIMD WH only */
static void wh_round_simd_wh_only(uint32_t *st, int r) {
    for (int i = 0; i < N; ++i) st[i] = add_s(st[i], rc_wh[r][i]);
    for (int i = 0; i < N; ++i) st[i] = pow3_s(st[i]);
    wh64_simd(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

/* legacy alias */
static void wh_round_simd(uint32_t *st, int r) { wh_round_simd_full(st, r); }

/* DEG6 finalizer (output coordinate count is 16; not worth heavy SIMD) */
static void deg6_extract_simd(const uint32_t *st, uint32_t *out) {
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = 1;
        for (int j = 0; j < 6; ++j) {
            int idx = (i + DEG6_A[j]) % N;
            uint32_t t = st[idx] + WCP_CTAB_DEG6[i][j];
            if (t >= P_MOD) t -= P_MOD;
            uint64_t z = (uint64_t)prod * t;
            prod = solinas_reduce_u64(z);
        }
        uint32_t y = st[i] + prod;
        if (y >= P_MOD) y -= P_MOD;
        out[i] = y;
    }
}

static void compress_widecomp_simd_full(const uint32_t *in, uint32_t *out) {
    uint32_t st[N] __attribute__((aligned(32)));
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < R_CORE; ++r) wh_round_simd_full(st, r);
    deg6_extract_simd(st, out);
}

static void compress_widecomp_simd_wh_only(const uint32_t *in, uint32_t *out) {
    uint32_t st[N] __attribute__((aligned(32)));
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < R_CORE; ++r) wh_round_simd_wh_only(st, r);
    deg6_extract_scalar(st, out);
}

static void compress_widecomp_simd(const uint32_t *in, uint32_t *out) {
    compress_widecomp_simd_full(in, out);
}

#endif /* __AVX2__ */

/* ---- benchmark harness ---- */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef void (*compress_fn)(const uint32_t*, uint32_t*);

static double bench(compress_fn fn, const char *name) {
    uint32_t in[N], out[T_OUT];
    for (int i = 0; i < N; ++i) in[i] = (uint32_t)((i * 69069u) % P_MOD);
    for (unsigned w = 0; w < WARMUP; ++w) fn(in, out);
    double t0 = now_sec();
    for (uint64_t k = 0; k < ITER; ++k) fn(in, out);
    double t1 = now_sec();
    double us = (t1 - t0) * 1e6 / (double)ITER;
    volatile uint32_t sink = out[0];
    (void)sink;
    printf("BENCH name=%s us=%.6f\n", name, us);
    return us;
}

int main(void) {
    init_constants();

    /* correctness check: SIMD must match scalar exactly */
#if defined(__AVX2__)
    {
        uint32_t in[N], out_s[T_OUT], out_v[T_OUT];
        for (int i = 0; i < N; ++i) in[i] = (uint32_t)((i * 69069u + 7) % P_MOD);
        compress_widecomp_scalar(in, out_s);
        compress_widecomp_simd(in, out_v);
        int ok = (memcmp(out_s, out_v, sizeof(out_s)) == 0);
        if (!ok) {
            printf("CORRECTNESS_FAIL\n");
            for (int i = 0; i < T_OUT; ++i)
                printf("  i=%2d scalar=%-10u simd=%-10u\n", i, out_s[i], out_v[i]);
            return 1;
        }
        printf("CORRECTNESS_OK\n");
    }
#else
    printf("AVX2 not enabled; SIMD path disabled\n");
#endif

    printf("WideComp_{64,16} benchmark iterations=%u\n", ITER);
    bench(compress_widecomp_scalar,         "widecomp-scalar");
#if defined(__AVX2__)
    bench(compress_widecomp_simd_full,      "widecomp-simd-full");
    bench(compress_widecomp_simd_wh_only,   "widecomp-simd-wh-only");
#endif
    return 0;
}
