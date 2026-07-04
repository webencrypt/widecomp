/*
 * simd_modp.h — AVX2 modular arithmetic for p = 2^31 - 2^24 + 1
 *
 * Strategy:
 *   - p < 2^31, so reduced values fit in uint32_t (31 bits used).
 *   - Lane width: __m256i holds 8 x int32 or 4 x int64.
 *   - Multiply: vpmuludq does 4 u32xu32 -> 4 u64 per call; we issue two
 *     (even-lane / odd-lane) to cover all 8 input lanes per vector.
 *   - Reduce: Solinas reduction using 2^31 ≡ 2^24 − 1 (mod p), iterated
 *     twice plus a conditional subtract; full 62-bit product reduces to
 *     a 31-bit canonical value.
 *
 * Conventions:
 *   - All inputs / outputs are canonical values in [0, p−1] unless noted.
 *   - Lazy-reduced state (used inside WH) is signed int64 per lane.
 */

#ifndef SIMD_MODP_H
#define SIMD_MODP_H

#include <stdint.h>
#include <string.h>

#define P_MOD 2130706433u            /* 2^31 - 2^24 + 1 */
#define P_MOD_64 ((int64_t)P_MOD)

#if defined(__AVX2__)
#include <immintrin.h>

/* ---- scalar (reference) ---- */

static inline uint32_t add_mod_p_scalar(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= P_MOD) ? s - P_MOD : s;
}

static inline uint32_t sub_mod_p_scalar(uint32_t a, uint32_t b) {
    return (a >= b) ? a - b : a + P_MOD - b;
}

static inline uint32_t reduce_mod_p_scalar(int64_t x) {
    int64_t r = x % P_MOD_64;
    if (r < 0) r += P_MOD_64;
    return (uint32_t)r;
}

static inline uint32_t mul_mod_p_scalar(uint32_t a, uint32_t b) {
    return (uint32_t)((uint64_t)a * b % (uint64_t)P_MOD);
}

/* ---- AVX2 ---- */

#define V_P (_mm256_set1_epi32((int32_t)P_MOD))

/* add 8 lanes mod p; inputs / outputs canonical (uint32, < p) */
static inline __m256i add_mod_v8(__m256i a, __m256i b) {
    __m256i s = _mm256_add_epi32(a, b);
    __m256i t = _mm256_sub_epi32(s, V_P);
    /* if t < 0 use s, else use t */
    __m256i sign = _mm256_srai_epi32(t, 31);   /* all 1s when negative */
    return _mm256_blendv_epi8(t, s, sign);
}

static inline __m256i sub_mod_v8(__m256i a, __m256i b) {
    __m256i t = _mm256_sub_epi32(a, b);
    __m256i fix = _mm256_add_epi32(t, V_P);
    __m256i sign = _mm256_srai_epi32(t, 31);
    return _mm256_blendv_epi8(t, fix, sign);
}

/* Scalar reference: reduce 64-bit unsigned product < 2^62 to canonical < p */
static inline uint32_t solinas_reduce_u64(uint64_t z) {
    uint64_t lo = z & 0x7FFFFFFFull;
    uint64_t hi = z >> 31;
    int64_t  w  = (int64_t)lo + (int64_t)(hi << 24) - (int64_t)hi;
    if (w < 0) w += ((int64_t)P_MOD << 1);
    uint64_t w2 = (uint64_t)w;
    uint64_t lo2 = w2 & 0x7FFFFFFFull;
    uint64_t hi2 = w2 >> 31;
    int64_t  v   = (int64_t)lo2 + (int64_t)(hi2 << 24) - (int64_t)hi2;
    if (v < 0) v += P_MOD_64;
    while (v >= P_MOD_64) v -= P_MOD_64;
    return (uint32_t)v;
}

/* Pure-SIMD Solinas reduction on 4 x u64 lanes, z < 2^62.
 *
 * Identity: 2^31 ≡ 2^24 - 1 (mod p), so for z = lo + 2^31 * hi with
 *  lo < 2^31, hi < 2^31:
 *   z ≡ lo + hi*(2^24 - 1) = lo + (hi << 24) - hi   (mod p)
 *
 * Bit budget after each iteration (starting from z < 2^62):
 *   iter 1:  < 2^55     iter 2:  < 2^48     iter 3:  < 2^41
 *   iter 4:  < 2^34     iter 5:  < 2^31+2^26 (fits in 32 bits)
 *
 * After 5 iterations the result is < 2*p and a single conditional
 * subtract canonicalises. All intermediates fit in signed int64.
 */
#define SOLINAS_STEP(in, out)                                                    \
    do {                                                                          \
        __m256i lo   = _mm256_and_si256((in), MASK31);                            \
        __m256i hi   = _mm256_srli_epi64((in), 31);                               \
        __m256i hi24 = _mm256_slli_epi64(hi, 24);                                 \
        (out)        = _mm256_sub_epi64(_mm256_add_epi64(lo, hi24), hi);          \
    } while (0)

static inline __m256i solinas_reduce_v4(__m256i z) {
    const __m256i MASK31 = _mm256_set1_epi64x(0x7FFFFFFFLL);
    __m256i v1, v2, v3, v4, v5;
    SOLINAS_STEP(z,  v1);
    SOLINAS_STEP(v1, v2);
    SOLINAS_STEP(v2, v3);
    SOLINAS_STEP(v3, v4);
    SOLINAS_STEP(v4, v5);
    /* v5 < ~2^31 + 2^26, may be >= p; conditional subtract */
    __m256i p_v = _mm256_set1_epi64x(P_MOD_64);
    __m256i sub = _mm256_sub_epi64(v5, p_v);
    /* cmpgt(0, sub) returns all 1s where sub < 0, i.e. v5 < p */
    __m256i lt  = _mm256_cmpgt_epi64(_mm256_setzero_si256(), sub);
    return _mm256_blendv_epi8(sub, v5, lt);
}

#undef SOLINAS_STEP

/* Multiply 8 lanes of canonical u32 (< p) and return 8 canonical u32.
 * Uses two vpmuludq calls (even/odd 32-bit lanes), pure-SIMD reduce,
 * then re-packs.
 */
static inline __m256i mul_mod_v8(__m256i a, __m256i b) {
    /* even lanes 0,2,4,6: hold low 32 bits */
    __m256i mask = _mm256_set1_epi64x(0xFFFFFFFFLL);
    __m256i ae = _mm256_and_si256(a, mask);
    __m256i be = _mm256_and_si256(b, mask);
    __m256i pe = _mm256_mul_epu32(ae, be);          /* 4 x u64 products */

    /* odd lanes 1,3,5,7: shifted up */
    __m256i ao = _mm256_srli_epi64(a, 32);
    __m256i bo = _mm256_srli_epi64(b, 32);
    __m256i po = _mm256_mul_epu32(ao, bo);

    pe = solinas_reduce_v4(pe);                     /* 4 x canonical u64 < p */
    po = solinas_reduce_v4(po);

    /* re-pack: pe contains lanes 0,2,4,6 of result (low 32 bits of each u64);
     * po contains lanes 1,3,5,7. Combine via shift+or. */
    __m256i po_shift = _mm256_slli_epi64(po, 32);
    return _mm256_or_si256(pe, po_shift);
}

/* cube S-box on 8 lanes */
static inline __m256i pow3_v8(__m256i x) {
    __m256i x2 = mul_mod_v8(x, x);
    return mul_mod_v8(x2, x);
}

/* x^5 (for Poseidon2) */
static inline __m256i pow5_v8(__m256i x) {
    __m256i x2 = mul_mod_v8(x, x);
    __m256i x4 = mul_mod_v8(x2, x2);
    return mul_mod_v8(x4, x);
}

#endif /* __AVX2__ */

#endif /* SIMD_MODP_H */
