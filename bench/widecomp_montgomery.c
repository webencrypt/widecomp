/*
 * widecomp_montgomery.c — Montgomery-form WideComp_{64,16}, scalar + AVX2.
 *
 * Goal: get an honest SIMD speedup over the scalar WideComp by switching
 * to Montgomery arithmetic, where REDC needs only ~6 SIMD ops per 4 u64
 * lanes (vs ~25 ops for full Solinas reduction in our earlier
 * widecomp_simd.c experiment).
 *
 * Mirrors bench/bench_compress_64_16.c WideComp variant:
 *   state = 64 x uint32 in F_p,  p = 2^31 - 2^24 + 1
 *   core  = R=3 rounds of (ARC -> cube -> WH64 -> rotate-by-1)
 *   final = DEG6-OFG, output t = 16
 *
 * Correctness is verified at startup against the non-Montgomery scalar
 * reference (which is identical to bench/bench_compress_64_16.c's
 * compress_widecomp()).
 */

#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../include/widecomp_published.h"
#include "montgomery_simd.h"

#define N        WCP_N
#define T_OUT    WCP_T_OUT
#define R_CORE   WCP_R_CORE
#define ITER     2000000u
#define WARMUP   5000u

/* canonical (non-Montgomery) constants, used for the reference and as
 * the source for to_mont conversion. */
static uint32_t rc_wh_canon[WCP_R_CORE][N] __attribute__((aligned(32)));
static uint32_t ctab_canon[T_OUT][6];

/* Montgomery-form constants, used by both scalar-Mont and SIMD-Mont paths. */
static uint32_t rc_wh_mont[WCP_R_CORE][N] __attribute__((aligned(32)));
static uint32_t ctab_mont[T_OUT][6];

static void init_constants(void) {
    for (int r = 0; r < R_CORE; ++r)
        for (int i = 0; i < N; ++i)
            rc_wh_canon[r][i] = WCP_RC[r][i];
    for (int i = 0; i < T_OUT; ++i)
        for (int j = 0; j < 6; ++j)
            ctab_canon[i][j] = WCP_CTAB_DEG6[i][j];

    /* convert to Montgomery form */
    for (int r = 0; r < R_CORE; ++r)
        for (int i = 0; i < N; ++i)
            rc_wh_mont[r][i] = to_mont_s(rc_wh_canon[r][i]);
    for (int i = 0; i < T_OUT; ++i)
        for (int j = 0; j < 6; ++j)
            ctab_mont[i][j] = to_mont_s(ctab_canon[i][j]);
}

static const int *DEG6_A = WCP_DEG6_A;

/* ---------------------------------------------------------------- */
/* Reference (non-Montgomery) scalar                                 */
/* ---------------------------------------------------------------- */

static uint32_t add_s(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= P_MOD) ? s - P_MOD : s;
}
static uint32_t mul_s(uint32_t a, uint32_t b) {
    return (uint32_t)((uint64_t)a * b % (uint64_t)P_MOD);
}
static uint32_t pow3_s(uint32_t x) { return mul_s(mul_s(x, x), x); }

static void wh64_ref(uint32_t *st) {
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

static void compress_widecomp_ref(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    memcpy(st, in, N * sizeof(uint32_t));
    for (int r = 0; r < R_CORE; ++r) {
        for (int i = 0; i < N; ++i) st[i] = add_s(st[i], rc_wh_canon[r][i]);
        for (int i = 0; i < N; ++i) st[i] = pow3_s(st[i]);
        wh64_ref(st);
        uint32_t t = st[0];
        memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
        st[N - 1] = t;
    }
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = 1;
        for (int j = 0; j < 6; ++j) {
            int idx = (i + DEG6_A[j]) % N;
            prod = mul_s(prod, add_s(st[idx], ctab_canon[i][j]));
        }
        out[i] = add_s(st[i], prod);
    }
}

/* ---------------------------------------------------------------- */
/* Montgomery scalar (correctness reference for SIMD-Mont)           */
/* ---------------------------------------------------------------- */

static void wh64_mont_scalar(uint32_t *st) {
    /* WH is linear in F_p, and (a*R + b*R) = (a+b)*R, so plain add/sub
     * mod p of Mont values is fine. We use int64 lazy accumulation. */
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

static void compress_widecomp_mont_scalar(const uint32_t *in, uint32_t *out) {
    uint32_t st[N];
    /* convert input to Mont form */
    for (int i = 0; i < N; ++i) st[i] = to_mont_s(in[i]);

    for (int r = 0; r < R_CORE; ++r) {
        for (int i = 0; i < N; ++i) st[i] = mont_add_s(st[i], rc_wh_mont[r][i]);
        for (int i = 0; i < N; ++i) st[i] = mont_pow3_s(st[i]);
        wh64_mont_scalar(st);
        uint32_t t = st[0];
        memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
        st[N - 1] = t;
    }

    /* DEG6 in Mont form: prod starts as Mont(1) = R_MOD_P. */
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = R_MOD_P;  /* = to_mont(1) */
        for (int j = 0; j < 6; ++j) {
            int idx = (i + DEG6_A[j]) % N;
            uint32_t f = mont_add_s(st[idx], ctab_mont[i][j]);
            prod = mont_mul_s(prod, f);
        }
        uint32_t y_mont = mont_add_s(st[i], prod);
        out[i] = from_mont_s(y_mont);
    }
}

/* ---------------------------------------------------------------- */
/* Montgomery SIMD (the headline)                                    */
/* ---------------------------------------------------------------- */

#if defined(__AVX2__)

static void wh64_simd(uint32_t *st) {
    /* Identical to widecomp_simd.c wh64_simd: int64 lazy accumulation. */
    int64_t acc[N] __attribute__((aligned(32)));
    for (int i = 0; i < N; ++i) acc[i] = (int64_t)st[i];

    int stride = 1;
    for (int s = 0; s < 6; ++s) {
        if (stride >= 4) {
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
        int64_t v = acc[i] % (int64_t)P_MOD;     /* signed modulo: do NOT use P_MOD_64 (uint64) here */
        if (v < 0) v += P_MOD;
        st[i] = (uint32_t)v;
    }
}

static void wh_round_mont_simd(uint32_t *st, int r) {
    /* ARC + cube in SIMD over 8 vectors of 8 lanes */
    for (int b = 0; b < N; b += 8) {
        __m256i v   = _mm256_loadu_si256((__m256i*)(st + b));
        __m256i rc  = _mm256_loadu_si256((__m256i*)(rc_wh_mont[r] + b));
        v = mont_add_v8(v, rc);
        v = mont_pow3_v8(v);
        _mm256_storeu_si256((__m256i*)(st + b), v);
    }
    wh64_simd(st);
    uint32_t t = st[0];
    memmove(st, st + 1, (N - 1) * sizeof(uint32_t));
    st[N - 1] = t;
}

static void deg6_extract_mont_simd(const uint32_t *st, uint32_t *out) {
    /* Output is only 16 coordinates; per-output product chain stays scalar.
     * SIMD-ifying across the 16 outputs would require gather/scatter for
     * the index pattern (i + DEG6_A[j]) % N and is not worth it. */
    for (int i = 0; i < T_OUT; ++i) {
        uint32_t prod = R_MOD_P;
        for (int j = 0; j < 6; ++j) {
            int idx = (i + DEG6_A[j]) % N;
            uint32_t f = mont_add_s(st[idx], ctab_mont[i][j]);
            prod = mont_mul_s(prod, f);
        }
        uint32_t y = mont_add_s(st[i], prod);
        out[i] = from_mont_s(y);
    }
}

static void compress_widecomp_mont_simd(const uint32_t *in, uint32_t *out) {
    uint32_t st[N] __attribute__((aligned(32)));
    /* convert input to Mont form (scalar; only 64 conversions, low cost) */
    for (int i = 0; i < N; ++i) st[i] = to_mont_s(in[i]);

    for (int r = 0; r < R_CORE; ++r) wh_round_mont_simd(st, r);
    deg6_extract_mont_simd(st, out);
}

#endif /* __AVX2__ */

/* ---------------------------------------------------------------- */
/* Bench harness                                                     */
/* ---------------------------------------------------------------- */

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
    printf("BENCH name=%-28s us=%.6f\n", name, us);
    return us;
}

int main(void) {
    init_constants();

    /* correctness: Mont scalar and Mont SIMD must match non-Mont reference */
    uint32_t in[N], out_ref[T_OUT], out_ms[T_OUT];
    for (int i = 0; i < N; ++i) in[i] = (uint32_t)((i * 69069u + 7) % P_MOD);

    compress_widecomp_ref(in, out_ref);
    compress_widecomp_mont_scalar(in, out_ms);
    int ms_ok = (memcmp(out_ref, out_ms, sizeof(out_ref)) == 0);
    if (!ms_ok) {
        printf("CORRECTNESS_FAIL mont-scalar\n");
        for (int i = 0; i < T_OUT; ++i)
            printf("  i=%2d ref=%-10u mont-scalar=%-10u\n", i, out_ref[i], out_ms[i]);
        return 1;
    }

#if defined(__AVX2__)
    uint32_t out_mv[T_OUT];
    compress_widecomp_mont_simd(in, out_mv);
    int mv_ok = (memcmp(out_ref, out_mv, sizeof(out_ref)) == 0);
    if (!mv_ok) {
        printf("CORRECTNESS_FAIL mont-simd\n");
        for (int i = 0; i < T_OUT; ++i)
            printf("  i=%2d ref=%-10u mont-simd=%-10u\n", i, out_ref[i], out_mv[i]);
        return 1;
    }
#endif
    printf("CORRECTNESS_OK (ref == mont-scalar == mont-simd)\n");

    printf("WideComp_{64,16} Montgomery benchmark iterations=%u\n", ITER);
    bench(compress_widecomp_ref,         "widecomp-ref-scalar");
    bench(compress_widecomp_mont_scalar, "widecomp-mont-scalar");
#if defined(__AVX2__)
    bench(compress_widecomp_mont_simd,   "widecomp-mont-simd");
#endif
    return 0;
}
