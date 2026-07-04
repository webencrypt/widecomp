#!/usr/bin/env python3
"""
Jacobian full-rank certificate for the published WideComp_{64,16}.

Concretely: exhibit a point x_0 in F_p^64 and a set J of 16 column
indices in {0,...,63} such that the 16x16 minor of the Jacobian
J_H(x_0) selected by columns J has nonzero determinant modulo p.

Consequence.  For generic x, the 16 output coordinates y_0, ..., y_{15}
are algebraically independent as functions of the 64 input coordinates,
so no nontrivial polynomial relation R(Y_0, ..., Y_{15}) = 0 that
holds *identically* over F_p^64 exists.  This is a Jacobian criterion
for algebraic independence (positive characteristic p >= deg(y_i)^2
suffices in our case; deg = 162 << p = 2^31 - 2^24 + 1).

Method.  We compute J_H(x_0) exactly, not by finite differences.  Since
H = G_16 . Rot . WH . Cube_{ARC_2} . Rot . WH . Cube_{ARC_1} . Rot .
WH . Cube_{ARC_0}, chain rule gives

    J_H(x_0) = J_{G_16}(z_3) . J_{Rot} . J_{WH} . diag(3 (z_2 + RC_2)^2)
              . J_{Rot} . J_{WH} . diag(3 (z_1 + RC_1)^2)
              . J_{Rot} . J_{WH} . diag(3 (z_0 + RC_0)^2)

where z_r is the state entering round r, all matrix products taken
mod p.  This is a small, exact computation (single WideComp evaluation
+ three 64x64 matrix multiplies + one 16x64 chain-rule step for G_16).

Output: scripts/out/jacobian_rank_cert.json.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ofg_matrix_core import (
    P, N, DEG6_A, CTAB_DEG6_16, nums_rc, wh_int64,
)

T_OUT = 16
R = 3


# ---------- linear layers as explicit matrices (built once) ----------

def build_wh_matrix(n: int, p: int) -> list[list[int]]:
    """Sylvester WH64: H[i][j] = (-1)^<i,j>_{F_2} interpreted in F_p."""
    H = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            # inner product of bits of i and j
            s = bin(i & j).count("1") & 1
            H[i][j] = (p - 1) if s == 1 else 1
    return H


def build_rot_matrix(n: int) -> list[list[int]]:
    """Out-of-place rotation used by wisp_perm: T_i = S_{(i+1) mod n};
    matrix form so that (Rot . s)_i = s_{(i+1) mod n}, i.e. row i of
    Rot has a single 1 at column (i+1) mod n."""
    R = [[0] * n for _ in range(n)]
    for i in range(n):
        R[i][(i + 1) % n] = 1
    return R


WH_MAT = build_wh_matrix(N, P)
ROT_MAT = build_rot_matrix(N)


# ---------- 64x64 matrix arithmetic mod p ----------

def mat_mul(A: list[list[int]], B: list[list[int]], p: int) -> list[list[int]]:
    n = len(A)
    k = len(A[0])
    m = len(B[0])
    assert k == len(B)
    out = [[0] * m for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        Oi = out[i]
        for kk in range(k):
            a = Ai[kk]
            if a == 0:
                continue
            Bk = B[kk]
            for j in range(m):
                Oi[j] = (Oi[j] + a * Bk[j]) % p
    return out


def mat_mul_left_diag(diag: list[int], B: list[list[int]], p: int) -> list[list[int]]:
    n = len(diag)
    m = len(B[0])
    out = [[(diag[i] * B[i][j]) % p for j in range(m)] for i in range(n)]
    return out


# ---------- forward evaluation collecting intermediate states ----------

def forward_states(x: list[int], p: int = P) -> tuple[list[list[int]], list[list[int]]]:
    """Return (states, arcs) where
       states[r] = x^{(r)}, the state entering round r  (r = 0, ..., R)
                  with states[R] = z, the state going into finalizer.
       arcs[r]   = x^{(r)} + RC_r, the input to the cube layer of round r.
    """
    states: list[list[int]] = [list(x)]
    arcs: list[list[int]] = []
    cur = list(x)
    for r in range(R):
        rc = nums_rc(r, p)
        arc = [(cur[i] + rc[i]) % p for i in range(N)]
        arcs.append(arc)
        cubed = [pow(v, 3, p) for v in arc]
        # WH
        w = wh_int64(cubed)
        w = [v % p for v in w]
        # Rotation
        cur = w[1:] + w[:1]
        states.append(list(cur))
    return states, arcs


# ---------- finalizer Jacobian at z ----------

def finalizer_jacobian(z: list[int], p: int = P) -> list[list[int]]:
    """Return the 16 x 64 Jacobian of
           G_i(z) = z_{i mod n} + prod_{j=0..5} ( z_{(i + alpha_j) mod n} + c_{i,j} )
       evaluated at z, mod p.
    """
    J = [[0] * N for _ in range(T_OUT)]
    for i in range(T_OUT):
        cs = CTAB_DEG6_16[i]  # tap constants c_{i,0..5}
        idxs = [(i + a) % N for a in DEG6_A]
        T = [(z[idxs[j]] + cs[j]) % p for j in range(6)]
        # d G_i / d z_k = 1_{k == i mod n} + sum_{j : idxs[j] == k} prod_{j' != j} T[j']
        # First, the linear "z_{i mod n}" term:
        J[i][i % N] = (J[i][i % N] + 1) % p
        # Product-term derivatives.  Build the prefix / suffix product of T.
        # Prefix[j] = T[0]*...*T[j-1], Suffix[j] = T[j+1]*...*T[5]
        prefix = [1] * (6 + 1)
        for j in range(6):
            prefix[j + 1] = (prefix[j] * T[j]) % p
        suffix = [1] * (6 + 1)
        for j in range(5, -1, -1):
            suffix[j] = (suffix[j + 1] * T[j]) % p
        # Now sum contributions per tap position.  Duplicate tap indices are
        # handled naturally (each j contributes an additive term).
        for j in range(6):
            deriv_j = (prefix[j] * suffix[j + 1]) % p  # product of T[j'] for j' != j
            J[i][idxs[j]] = (J[i][idxs[j]] + deriv_j) % p
    return J


# ---------- rank / minor over F_p ----------

def rank_and_pivots(M: list[list[int]], p: int) -> tuple[int, list[int]]:
    """Row-reduce M (rows x cols) mod p; return (rank, pivot column indices)."""
    A = [row[:] for row in M]
    nrows = len(A)
    ncols = len(A[0]) if A else 0
    pivots: list[int] = []
    r = 0
    col = 0
    while r < nrows and col < ncols:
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
            f = A[k][col] % p
            if f == 0:
                continue
            for c in range(col, ncols):
                A[k][c] = (A[k][c] - f * A[r][c]) % p
        pivots.append(col)
        r += 1
        col += 1
    return r, pivots


def det_mod_p(M: list[list[int]], p: int) -> int:
    """Determinant of a square matrix M mod p by Gauss elimination."""
    n = len(M)
    A = [row[:] for row in M]
    det = 1
    sign = 1
    for k in range(n):
        pivot = None
        for r in range(k, n):
            if A[r][k] % p != 0:
                pivot = r
                break
        if pivot is None:
            return 0
        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            sign = -sign
        piv = A[k][k] % p
        det = (det * piv) % p
        inv = pow(piv, p - 2, p)
        for c in range(k, n):
            A[k][c] = A[k][c] * inv % p
        for r in range(k + 1, n):
            f = A[r][k] % p
            if f == 0:
                continue
            for c in range(k, n):
                A[r][c] = (A[r][c] - f * A[k][c]) % p
    return (det * (1 if sign == 1 else p - 1)) % p


# ---------- x_0 sampling ----------

def base_from_seed(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, P - 1) for _ in range(N)]


def base_hash(b: list[int]) -> str:
    h = hashlib.sha256()
    for v in b:
        h.update(int(v).to_bytes(4, "little"))
    return h.hexdigest()[:16]


# ---------- main ----------

def compute_jacobian(x0: list[int]) -> list[list[int]]:
    states, arcs = forward_states(x0)
    # J_H = J_G(z_R) . [Rot . WH . diag(3 * arcs[R-1]^2)] . ... . [Rot . WH . diag(3 * arcs[0]^2)]
    JG = finalizer_jacobian(states[R])
    # Build 64x64 chain matrix C = Rot_2 . WH . D_2 . Rot_1 . WH . D_1 . Rot_0 . WH . D_0.
    # We accumulate right-to-left so that at step r we form:
    #   C_r = Rot . WH . diag(3 * arcs[r]^2) . C_{r-1}
    # with C_{-1} = Identity.
    C = [[(1 if i == j else 0) for j in range(N)] for i in range(N)]
    for r in range(R):
        # diag . C : left-multiply C by diag(3 * arcs[r]^2 mod p)
        diag = [(3 * pow(arcs[r][i], 2, P)) % P for i in range(N)]
        C = mat_mul_left_diag(diag, C, P)
        # WH . C
        C = mat_mul(WH_MAT, C, P)
        # Rot . C
        C = mat_mul(ROT_MAT, C, P)
    # J_H = J_G . C  (J_G is 16x64, C is 64x64  =>  16x64 result)
    JH = mat_mul(JG, C, P)
    return JH


def main(base_seed: int = 20250701):
    print(f"WideComp-64-16 Jacobian rank certificate")
    print(f"  base_seed = {base_seed}")

    x0 = base_from_seed(base_seed)
    print(f"  x_0 hash = {base_hash(x0)}")

    JH = compute_jacobian(x0)
    print(f"  built J_H(x_0), {len(JH)} rows x {len(JH[0])} cols mod p")

    rank, pivots = rank_and_pivots(JH, P)
    print(f"  rank_{{F_p}}(J_H(x_0)) = {rank}")
    print(f"  pivot columns J = {pivots}")

    minor = [[JH[i][pivots[j]] for j in range(len(pivots))] for i in range(len(JH))]
    if len(pivots) == T_OUT:
        d = det_mod_p(minor, P)
        print(f"  det(J_H(x_0)[:, J]) mod p = {d}")
        assert d != 0
    else:
        d = None
        print(f"  Not enough pivots to form a {T_OUT}x{T_OUT} minor "
              f"(only {len(pivots)}).")

    # For an independent cross-check, also try a few other random column
    # subsets to demonstrate this isn't a special choice.
    rng = random.Random(base_seed ^ 0xabc)
    cross_checks = []
    for k in range(5):
        cols = sorted(rng.sample(range(N), T_OUT))
        sub = [[JH[i][c] for c in cols] for i in range(T_OUT)]
        cross_checks.append({"cols": cols, "det_mod_p": det_mod_p(sub, P)})
    non_zero_cross = sum(1 for c in cross_checks if c["det_mod_p"] != 0)
    print(f"  random-column cross-check: {non_zero_cross}/5 random 16-subsets have nonzero minor")

    out = {
        "scheme": "WideComp-64-16",
        "claim": "Jacobian J_H(x_0) has rank 16 over F_p; a specific 16x16 minor has nonzero determinant.",
        "consequence": ("Algebraic independence of the 16 output coordinates as "
                        "functions of the 64 input coordinates over F_p; "
                        "in particular, no nontrivial polynomial relation "
                        "R(Y_0,...,Y_15) can hold identically."),
        "method": ("Exact chain-rule computation of J_H(x_0) = "
                   "J_G(z_R) * prod_{r=R-1..0} (Rot . WH . diag(3*(z_r+RC_r)^2)); "
                   "rank and one 16x16 minor determinant computed by "
                   "Gauss elimination over F_p."),
        "p": P,
        "n_inputs": N,
        "n_outputs": T_OUT,
        "rounds": R,
        "base_seed": base_seed,
        "base_hash": base_hash(x0),
        "rank_JH_mod_p": rank,
        "rank_target": T_OUT,
        "pivot_columns_J": pivots,
        "minor_determinant_mod_p": d,
        "cross_check_random_16_col_subsets": cross_checks,
    }
    path = ROOT / "scripts/out/jacobian_rank_cert.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"\nArtifact: {path}")


if __name__ == "__main__":
    main()
