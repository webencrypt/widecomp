/* Montgomery arithmetic for p = 2^31 - 2^24 + 1 = 0x7F000001.
 *
 * Conventions:
 *   - All "Mont form" values are u32 < p.
 *   - x in Mont form means x stored as (x * R) mod p, R = 2^32.
 *   - REDC(T) for T < p*R returns T * R^{-1} mod p, a canonical u32 < p.
 *
 * Constants computed once via scripts/montgomery_constants.py (see header
 * of bench/widecomp_montgomery.c for the recipe).
 */
#ifndef MONTGOMERY_SIMD_H
#define MONTGOMERY_SIMD_H

#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>

#define P_MOD       2130706433u    /* 2^31 - 2^24 + 1 = 0x7F000001 */
#define N_PRIME     2130706431u    /* -p^{-1} mod 2^32 = 0x7EFFFFFF */
#define R_MOD_P     33554430u      /* 2^32 mod p */
#define R2_MOD_P    402124772u     /* 2^64 mod p */
/* NOTE: P_MOD_64 is INTENTIONALLY signed int64. The sibling header simd_modp.h
 * uses the same int64 definition, so any signed-vs-unsigned modulo footgun
 * (e.g. `int64 acc % uint64 P` adding R^2 for negative acc) cannot arise.
 * The unsigned variant we need internally for REDC clamps below is named
 * P_MOD_U64 to make the type explicit at every use site. */
#define P_MOD_64    ((int64_t)P_MOD)
#define P_MOD_U64   ((uint64_t)P_MOD)

/* ---------- scalar Montgomery ---------- */

static inline uint32_t redc_s(uint64_t T) {
    /* T must be < p * R = ~2^63. */
    uint32_t m  = (uint32_t)T * N_PRIME;            /* low 32 bits of T_lo * N' */
    uint64_t mp = (uint64_t)m * P_MOD;              /* < 2^63 */
    uint64_t t  = (T + mp) >> 32;                   /* < 2p */
    if (t >= P_MOD_U64) t -= P_MOD_U64;
    return (uint32_t)t;
}

static inline uint32_t mont_mul_s(uint32_t a, uint32_t b) {
    return redc_s((uint64_t)a * b);
}

static inline uint32_t to_mont_s(uint32_t a) {
    return redc_s((uint64_t)a * R2_MOD_P);
}

static inline uint32_t from_mont_s(uint32_t a) {
    return redc_s((uint64_t)a);
}

static inline uint32_t mont_add_s(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    /* a,b < p so s < 2p < 2^32 (no u32 overflow since p < 2^31). */
    if (s >= P_MOD) s -= P_MOD;
    return s;
}

static inline uint32_t mont_sub_s(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (a + P_MOD - b);
}

static inline uint32_t mont_pow3_s(uint32_t x) {
    uint32_t x2 = mont_mul_s(x, x);
    return mont_mul_s(x2, x);
}

/* ---------- AVX2 Montgomery ---------- */

/* REDC on 4 x u64 lanes. Inputs T_i < p*R (~2^63). Outputs canonical u32
 * stored in the low 32 bits of each u64 lane (high 32 bits zero).
 */
static inline __m256i redc_v4(__m256i T) {
    const __m256i MASK32   = _mm256_set1_epi64x(0xFFFFFFFFLL);
    const __m256i N_PRIME_V = _mm256_set1_epi64x((int64_t)(uint64_t)N_PRIME);
    const __m256i P_V       = _mm256_set1_epi64x((int64_t)(uint64_t)P_MOD);

    __m256i T_lo  = _mm256_and_si256(T, MASK32);                 /* T mod 2^32 */
    __m256i m_raw = _mm256_mul_epu32(T_lo, N_PRIME_V);           /* 32x32 -> 64 */
    __m256i m     = _mm256_and_si256(m_raw, MASK32);             /* low 32 -> m */
    __m256i mp    = _mm256_mul_epu32(m, P_V);                    /* m * p, < 2^63 */
    __m256i sum   = _mm256_add_epi64(T, mp);                     /* < 2^64 */
    __m256i t     = _mm256_srli_epi64(sum, 32);                  /* high half -> t < 2p */
    __m256i t_sub = _mm256_sub_epi64(t, P_V);                    /* t - p; if negative t < p */
    __m256i is_lt = _mm256_cmpgt_epi64(_mm256_setzero_si256(), t_sub);
    return _mm256_blendv_epi8(t_sub, t, is_lt);
}

/* 8-lane Montgomery multiply: a, b are 8 canonical u32 in Mont form. */
static inline __m256i mont_mul_v8(__m256i a, __m256i b) {
    const __m256i MASK32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
    /* even 32-bit lanes (0,2,4,6) */
    __m256i ae = _mm256_and_si256(a, MASK32);
    __m256i be = _mm256_and_si256(b, MASK32);
    __m256i pe = _mm256_mul_epu32(ae, be);
    pe = redc_v4(pe);                                /* canonical, low 32 of each u64 */

    /* odd 32-bit lanes (1,3,5,7) */
    __m256i ao = _mm256_srli_epi64(a, 32);
    __m256i bo = _mm256_srli_epi64(b, 32);
    __m256i po = _mm256_mul_epu32(ao, bo);
    po = redc_v4(po);

    __m256i po_shifted = _mm256_slli_epi64(po, 32);
    return _mm256_or_si256(pe, po_shifted);
}

/* 8-lane add mod p (works on Mont form because (aR+bR) mod p = (a+b)R mod p) */
static inline __m256i mont_add_v8(__m256i a, __m256i b) {
    __m256i P_V32 = _mm256_set1_epi32((int32_t)P_MOD);
    __m256i s   = _mm256_add_epi32(a, b);            /* < 2p < 2^32 */
    __m256i ssub = _mm256_sub_epi32(s, P_V32);
    /* select ssub if ssub >= 0 (i.e. s >= p) else s; AVX2 has cmpgt_epi32 */
    __m256i is_neg = _mm256_cmpgt_epi32(_mm256_setzero_si256(), ssub);
    return _mm256_blendv_epi8(ssub, s, is_neg);
}

static inline __m256i mont_sub_v8(__m256i a, __m256i b) {
    __m256i P_V32 = _mm256_set1_epi32((int32_t)P_MOD);
    __m256i d  = _mm256_sub_epi32(a, b);             /* may be negative */
    __m256i da = _mm256_add_epi32(d, P_V32);
    __m256i is_neg = _mm256_cmpgt_epi32(_mm256_setzero_si256(), d);
    return _mm256_blendv_epi8(d, da, is_neg);
}

static inline __m256i mont_pow3_v8(__m256i x) {
    __m256i x2 = mont_mul_v8(x, x);
    return mont_mul_v8(x2, x);
}

#endif /* MONTGOMERY_SIMD_H */
