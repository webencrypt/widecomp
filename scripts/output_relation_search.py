#!/usr/bin/env python3
"""
Bounded low-degree output-relation certificate for WideComp_{64,16}.

For each target degree q in {2, 3, 4} we search for a nonzero polynomial

    R(Y_0, ..., Y_{15})   with total degree <= q

such that R(H(x)) = 0 as a polynomial identity on F_p^{64}, where H is
the published WideComp_{64,16}.

Method (bounded evaluation-plus-rank certificate).
  1. Enumerate the M_q := binomial(16 + q, q) monomials Y^alpha of
     total degree <= q.
  2. Sample S >= M_q + margin inputs x_1, ..., x_S deterministically
     from a seeded PRNG, compute Y^{(l)} = H(x_l).
  3. Build the S x M_q evaluation matrix V with V[l, m] = m(Y^{(l)}),
     and compute rank_{F_p}(V).
  4. If rank_{F_p}(V) = M_q, then the only coefficient vector a with
     V a = 0 is a = 0, so no nonzero R of degree <= q vanishes on the
     S sampled outputs (and, since S >> M_q, does not vanish on the
     image of H in the Schwartz-Zippel sense on the sampled inputs).

INTERPRETATION.  This is a bounded certificate: it rules out, for the
tested S sample points and the fixed monomial basis {Y^alpha : |alpha|
<= q}, every nontrivial polynomial relation R of total degree <= q.
It is NOT a proof of algebraic security and does not imply anything
about relations of degree > q.

Output: scripts/out/output_relation_cert.json.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ofg_matrix_core import (
    P, N, DEG6_A, CTAB_DEG6_16, deg_extract, wisp_perm,
)

T_OUT = 16


# ---------- helpers ----------

def base_from_seed(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, P - 1) for _ in range(N)]


def evaluate_H(x: list[int]) -> list[int]:
    z = wisp_perm(x, 3, P)
    return deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P)


def enumerate_monomial_supports(t: int, q_max: int) -> list[tuple[int, ...]]:
    """All exponent tuples alpha in Z_{>=0}^t with sum(alpha) <= q_max,
    ordered lexicographically."""
    out: list[tuple[int, ...]] = []
    def rec(pos: int, remaining: int, prefix: list[int]):
        if pos == t:
            out.append(tuple(prefix))
            return
        for a in range(remaining + 1):
            prefix.append(a)
            rec(pos + 1, remaining - a, prefix)
            prefix.pop()
    rec(0, q_max, [])
    return out


def rank_mod_p_numpy(V: np.ndarray, p: int) -> int:
    """Row-reduce V mod p using numpy int64; return the rank.
    V must be int64.  Rows are reduced in place; only the row echelon
    structure matters (upper triangular is enough for rank).
    """
    A = V.copy()
    A %= p
    nrows, ncols = A.shape
    pivot_row = 0
    for col in range(ncols):
        if pivot_row >= nrows:
            break
        # Locate a nonzero pivot at or below pivot_row.
        sub = A[pivot_row:, col]
        offset = int(np.argmax(sub != 0))
        if sub[offset] == 0:
            continue
        pivot = pivot_row + offset
        if pivot != pivot_row:
            A[[pivot_row, pivot]] = A[[pivot, pivot_row]]
        # Normalize pivot row so leading entry is 1.
        piv_val = int(A[pivot_row, col]) % p
        inv = pow(piv_val, p - 2, p)
        # Only rows below need updating for rank.  Numpy in-place ops.
        A[pivot_row] = (A[pivot_row].astype(object) * inv % p).astype(np.int64)
        # Eliminate below.
        if pivot_row + 1 < nrows:
            factors = A[pivot_row + 1:, col].copy()          # (r',)
            if np.any(factors != 0):
                # A[k] -= factors[k] * A[pivot_row], all mod p.
                # Do this in chunks to avoid huge intermediate overflow.
                # int64 max ~ 9.2e18; factors < 2^31, pivot row < 2^31,
                # so factors * A[pivot_row] fits in int64 for a single mul.
                update = (factors[:, None] * A[pivot_row][None, :])  # int64
                # Now new = A[below] - update  (might be negative but fits int64
                # because |A|+|update| < 2 * p * p < 2^63).
                A[pivot_row + 1:] = (A[pivot_row + 1:] - update) % p
        pivot_row += 1
    return pivot_row


def compute_evaluation_matrix(monoms: list[tuple[int, ...]],
                              samples: int,
                              sample_seed: int) -> tuple[np.ndarray, str]:
    """Build the samples x |monoms| matrix V; return (V, sha256_hex).
    Uses numpy int64 element type.  H is evaluated in pure Python; the
    monomial evaluation loop is Python but vectorized per sample.
    """
    rng = random.Random(sample_seed)
    n_mono = len(monoms)
    V = np.zeros((samples, n_mono), dtype=np.int64)
    hasher = hashlib.sha256()
    for l in range(samples):
        x = [rng.randint(0, P - 1) for _ in range(N)]
        y = evaluate_H(x)  # 16-vector over F_p
        # Precompute powers y[i]^k up to max_deg to avoid repeated pow.
        max_deg = max((max(alpha) if alpha else 0) for alpha in monoms)
        pow_tbl = [[1] * (max_deg + 1) for _ in range(T_OUT)]
        for i in range(T_OUT):
            for k in range(1, max_deg + 1):
                pow_tbl[i][k] = pow_tbl[i][k - 1] * y[i] % P
        for m_idx, alpha in enumerate(monoms):
            v = 1
            for i, ai in enumerate(alpha):
                if ai == 0:
                    continue
                v = v * pow_tbl[i][ai] % P
            V[l, m_idx] = v
        hasher.update(int(l).to_bytes(4, "little"))
        for yi in y:
            hasher.update(int(yi).to_bytes(4, "little"))
    return V, hasher.hexdigest()[:16]


def run_certificate(q: int, sample_seed: int) -> dict:
    n_mono = comb(T_OUT + q, q)
    # Use M = n_mono + margin so that a certificate that rank = n_mono
    # implies no relation among the sampled outputs.
    margin = max(64, n_mono // 20)
    samples = n_mono + margin
    print(f"\n[q = {q}]  monomials = {n_mono}, samples = {samples}")
    monoms = enumerate_monomial_supports(T_OUT, q)
    assert len(monoms) == n_mono
    print(f"  building {samples} x {n_mono} evaluation matrix ...")
    t0 = time.time()
    V, evals_hash = compute_evaluation_matrix(monoms, samples, sample_seed)
    t_build = time.time() - t0
    print(f"  built in {t_build:.1f}s (evals_hash = {evals_hash})")
    print(f"  computing rank mod p ...")
    t0 = time.time()
    r = rank_mod_p_numpy(V, P)
    t_rank = time.time() - t0
    print(f"  rank_{{F_p}}(V) = {r} / {n_mono}  ({t_rank:.1f}s)")
    result = {
        "q": q,
        "n_monomials": n_mono,
        "samples": samples,
        "sample_seed": sample_seed,
        "rank_mod_p": r,
        "rank_is_full": r == n_mono,
        "relation_ruled_out": r == n_mono,
        "matrix_build_time_s": round(t_build, 3),
        "rank_compute_time_s": round(t_rank, 3),
        "evaluations_hash": evals_hash,
    }
    if r == n_mono:
        print(f"  CERTIFIED: no nonzero R with deg R <= {q} vanishes on "
              f"the sampled outputs.")
    else:
        kernel_dim = n_mono - r
        print(f"  RELATION FOUND: kernel dimension {kernel_dim} at deg <= {q}.")
    return result


def main():
    print("WideComp-64-16 output-relation certificate (deg <= q)")
    print(f"  p = {P}, n_out = {T_OUT}")

    results: list[dict] = []
    for q in (2, 3, 4):
        results.append(run_certificate(q, sample_seed=0xC0DE01 + q))

    out = {
        "scheme": "WideComp-64-16",
        "claim": ("For each q in {2, 3, 4}: no nonzero polynomial "
                  "R(Y_0,...,Y_15) of total degree <= q satisfies "
                  "R(H(x)) = 0 on the sampled inputs."),
        "method": ("Evaluate all C(16+q, q) monomials on S > C(16+q, q) "
                   "seeded random samples of H; check that the S x #monom "
                   "matrix has full column rank over F_p."),
        "interpretation": ("Bounded certificate.  Not a proof of algebraic "
                           "security.  Does not restrict relations of "
                           "degree > q or relations of any degree that "
                           "hold only on strict subvarieties not touched "
                           "by the samples."),
        "p": P,
        "n_out": T_OUT,
        "results_by_q": results,
    }
    path = ROOT / "scripts/out/output_relation_cert.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"\nArtifact: {path}")


if __name__ == "__main__":
    main()
