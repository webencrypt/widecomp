#!/usr/bin/env python3
"""
Output-projection rank certificate for WideComp-64-16.

For each (output coordinate i in 0..15, direction j in 0..63), compute
    kappa_{i,j} = the 162-nd-order forward difference of
                  f_{i,j}(t) := y_i(b + t * e_j)
                  at t = 0
sampled from a fixed seeded base point b in F_p^64.

By the forward-difference characterisation of polynomial degree, if a
single (i,j) pair satisfies kappa_{i,j} != 0 and the 163-rd-order
difference vanishes, then deg(y_i) >= 162 along direction j.

The 16x64 matrix K = (kappa_{i,j}) over F_p then captures, for every
output coordinate, the leading-coefficient contribution from every
direction.  By linearity of forward differences, for any output mask
lambda in F_p^16 \ {0} the 162-nd forward difference of
    L_lambda(b + t * e_j) := sum_i lambda_i * y_i(b + t * e_j)
along direction j is exactly (lambda^T K)_j mod p.

CONSEQUENCE.  If rank_{F_p}(K) = 16, then for every nonzero lambda we
have lambda^T K != 0 in F_p^{64}, so there exists a direction j with
(lambda^T K)_j != 0, certifying

    deg(L_lambda) >= 162  for ALL nonzero lambda in F_p^16.

Combined with the compositional upper bound deg(L_lambda) <= 3^3 * 6
= 162, this gives an equality

    deg(L_lambda) = 162  for ALL nonzero lambda in F_p^16

for the published constants.  This is strictly stronger than the
sparse-lambda enumeration in scripts/linear_degree_check.py.

Output: scripts/out/rank_cert_K.json
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ofg_matrix_core import (
    P, N, DEG6_A, CTAB_DEG6_16, deg_extract, wisp_perm,
)

T_OUT = 16
TARGET = 162
SAMPLES = TARGET + 3  # need 163 samples to compute order-162 forward diff


def base_from_seed(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, P - 1) for _ in range(N)]


def base_hash(b: list[int]) -> str:
    h = hashlib.sha256()
    for v in b:
        h.update(int(v).to_bytes(4, "little"))
    return h.hexdigest()[:16]


def y_full_at(b: list[int], j: int, t: int) -> list[int]:
    x = list(b)
    x[j] = (x[j] + t) % P
    z = wisp_perm(x, 3, P)
    return deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P)


def forward_diff_order(seq: list[int], order: int) -> list[int]:
    cur = list(seq)
    for _ in range(order):
        cur = [(cur[k + 1] - cur[k]) % P for k in range(len(cur) - 1)]
    return cur


def matrix_rank_mod_p(M: list[list[int]], p: int = P) -> int:
    """Row-reduce M (rows-by-cols) over F_p; return rank."""
    A = [row[:] for row in M]
    nrows = len(A)
    ncols = len(A[0]) if A else 0
    r = 0
    col = 0
    while r < nrows and col < ncols:
        # Find pivot row at column `col` at or below row r
        pivot = None
        for k in range(r, nrows):
            if A[k][col] % p != 0:
                pivot = k
                break
        if pivot is None:
            col += 1
            continue
        A[r], A[pivot] = A[pivot], A[r]
        inv = pow(A[r][col] % p, p - 2, p)
        for c in range(col, ncols):
            A[r][c] = A[r][c] * inv % p
        for k in range(nrows):
            if k == r:
                continue
            factor = A[k][col] % p
            if factor == 0:
                continue
            for c in range(col, ncols):
                A[k][c] = (A[k][c] - factor * A[r][c]) % p
        r += 1
        col += 1
    return r


def build_K(b: list[int]) -> tuple[list[list[int]], list[list[bool]]]:
    """Return K[16][64] (kappa values) and certified[16][64] (boolean grid).
    A cell is 'certified' if the corresponding 162nd-order forward
    difference is constant AND the 163rd-order difference vanishes.
    Cells whose order-162 difference is identically zero have kappa=0
    but are still consistent with degree-162 globally (since the
    leading coefficient along that 1-D direction is just zero)."""
    K = [[0] * N for _ in range(T_OUT)]
    certified = [[False] * N for _ in range(T_OUT)]
    t_start = time.time()
    for j in range(N):
        # collect y_full(b + t*e_j) for t = 0..SAMPLES-1
        seqs_per_i: list[list[int]] = [[] for _ in range(T_OUT)]
        for t in range(SAMPLES):
            y = y_full_at(b, j, t)
            for i in range(T_OUT):
                seqs_per_i[i].append(y[i])
        for i in range(T_OUT):
            seq = seqs_per_i[i]
            d162 = forward_diff_order(seq, TARGET)
            d163 = forward_diff_order(seq, TARGET + 1)
            const = d162[0] if d162 else 0
            const_pattern = all(v == const for v in d162)
            vanishes_163 = all(v == 0 for v in d163)
            if const_pattern and vanishes_163:
                certified[i][j] = True
                K[i][j] = const % P
            else:
                # 162nd diff not constant or 163rd nonzero: this would
                # contradict deg <= 162, which we know is the upper bound.
                # In practice this should not happen for the published
                # instance; flag it as a hard failure for diagnostics.
                K[i][j] = -1  # poisoned cell
                certified[i][j] = False
        elapsed = time.time() - t_start
        if (j + 1) % 8 == 0 or j == N - 1:
            print(f"  direction j={j+1:2d}/{N} certified rows so far: "
                  f"{sum(1 for row in certified for c in row if c)} "
                  f"(elapsed {elapsed:.1f}s)")
    return K, certified


def main(base_seed: int = 1234567):
    print(f"WideComp-64-16 leading-coefficient rank certificate")
    print(f"  base_seed={base_seed}  TARGET={TARGET}  SAMPLES={SAMPLES}")
    print(f"  Total evaluations: {T_OUT} outputs x {N} dirs x {SAMPLES} t-values"
          f" = {T_OUT * N * SAMPLES}")
    print()

    b = base_from_seed(base_seed)
    print(f"  base_hash = {base_hash(b)}")
    print()

    K, certified = build_K(b)

    print()
    print("Per-row certified column counts (nonzero kappa entries):")
    nonzero_per_row = []
    for i in range(T_OUT):
        nz = sum(1 for v in K[i] if v != 0 and v != -1)
        nonzero_per_row.append(nz)
        print(f"  y_{i:2d}: {nz:>3} nonzero kappa entries out of {N}")
    print()

    # Sanity: any poisoned cells?
    poisoned = sum(1 for i in range(T_OUT) for j in range(N) if K[i][j] == -1)
    print(f"Poisoned cells (deg > 162 detected, should be 0): {poisoned}")
    if poisoned > 0:
        print("ERROR: published-instance upper bound 162 appears violated.")
        sys.exit(1)
    print()

    print("Computing rank_{F_p}(K) for the 16 x 64 leading-coefficient matrix...")
    K_for_rank = [row[:] for row in K]  # rank wrapper mutates
    rank = matrix_rank_mod_p(K_for_rank)
    print(f"  rank_{{F_p}}(K) = {rank} (target: 16)")
    print()

    if rank == T_OUT:
        print("=" * 72)
        print("  CERTIFIED: rank(K) = 16")
        print("  Consequence: deg(L_lambda) = 162 for ALL nonzero lambda in F_p^16.")
        print("=" * 72)
        all_lambda_certified = True
    else:
        print("=" * 72)
        print(f"  WARNING: rank(K) = {rank} < 16")
        kernel_dim = T_OUT - rank
        print(f"  There exists a {kernel_dim}-dimensional family of nonzero lambda")
        print(f"  for which the leading-degree contribution vanishes; deg(L_lambda)")
        print(f"  along ALL directions is < 162 for those lambda.")
        print("  This would weaken the multivariate degree claim.")
        print("=" * 72)
        all_lambda_certified = False

    out = {
        "scheme": "WideComp-64-16",
        "claim": "rank_{F_p}(K) = 16, hence deg(L_lambda) = 162 for all nonzero lambda",
        "method": "16x64 leading-coefficient matrix K from per-direction forward differences; rank computed over F_p via Gaussian elimination",
        "base_seed": base_seed,
        "base_hash": base_hash(b),
        "target_degree": TARGET,
        "n_outputs": T_OUT,
        "n_directions": N,
        "p": P,
        "rank_K_mod_p": rank,
        "rank_target": T_OUT,
        "all_nonzero_lambda_certified": all_lambda_certified,
        "poisoned_cells": poisoned,
        "nonzero_per_row": nonzero_per_row,
    }

    path = ROOT / "scripts/out/rank_cert_K.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Avoid dumping the full 16x64 K (too verbose); record summary only.
    out["note"] = "K matrix not serialised to keep the JSON small; rerun the script to reproduce."
    path.write_text(json.dumps(out, indent=2))
    print(f"Artifact: {path}")


if __name__ == "__main__":
    main()
