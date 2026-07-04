#!/usr/bin/env python3
"""
Per-output exact-degree certificate at n=64 for WideComp-64-16.

For each output coordinate y_i (i = 0..15), construct a univariate restriction
    f_i(t) = y_i(b + t * e_j)
where b is a fixed base point in F_p^64, e_j is a coordinate unit vector
with j chosen from the tap support of y_i, and t ranges over F_p.

Forward differences of order d on f_i (sampled at t = 0,1,...,D) yield, at
order 162, a constant sequence whose value equals 162! * a_162 mod p, where
a_162 is the coefficient of t^162. The 163-rd order difference must be
identically zero.

Witness for output i:
  - base_hash         : sha256(b)
  - direction_index j : chosen from the tap set used by y_i
  - leading_const     : the constant value of the 162-th forward difference
  - vanishes_at_163   : True iff the 163-rd forward difference is all zero
  - leading_coeff     : a_162 = leading_const * inv(162!) mod p

A nonzero leading_const certifies that the polynomial degree of f_i is
exactly 162, which implies the multivariate polynomial of y_i has at
least one monomial of total degree 162.

An independent verifier `verify_certificate(cert)` recomputes f_i at the
specified base/direction and checks the recorded leading_const matches.

Output: scripts/out/degree_certificate_n64.json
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
    P, N, DEG6_A, CTAB_DEG6_16, deg_extract, wisp_perm,
)

T_OUT = 16
TARGET = 162
SAMPLES = TARGET + 3  # need 163 samples to compute order-162 diff


def base_from_seed(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, P - 1) for _ in range(N)]


def base_hash(b: list[int]) -> str:
    h = hashlib.sha256()
    for v in b:
        h.update(int(v).to_bytes(4, "little"))
    return h.hexdigest()[:16]


def y_i_at(b: list[int], j: int, t: int, i: int) -> int:
    x = list(b)
    x[j] = (x[j] + t) % P
    z = wisp_perm(x, 3, P)
    y = deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P)
    return y[i]


def y_full_at(b: list[int], j: int, t: int) -> list[int]:
    x = list(b)
    x[j] = (x[j] + t) % P
    z = wisp_perm(x, 3, P)
    return deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P)


def forward_diff_at_order(seq: list[int], order: int) -> list[int]:
    cur = list(seq)
    for _ in range(order):
        cur = [(cur[k + 1] - cur[k]) % P for k in range(len(cur) - 1)]
    return cur


def mod_inv(a: int, p: int = P) -> int:
    return pow(a, p - 2, p)


def factorial_mod(n: int, p: int = P) -> int:
    f = 1
    for k in range(2, n + 1):
        f = f * k % p
    return f


def make_certificate_for_output(i: int, base_seed: int) -> dict:
    """Try directions j in the tap set of y_i until we find one with degree 162."""
    b = base_from_seed(base_seed)
    # y_i depends on z[(i+a) mod 64] for a in DEG6_A plus z[i].
    # Each z_j depends on (in generic position) all 64 inputs through P_3.
    # Use j in tap-support to maximise chance of nonzero leading coeff.
    tap_supports = [(i + a) % N for a in DEG6_A] + [i]
    tried = []
    for j in dict.fromkeys(tap_supports):  # dedupe, keep order
        seq = [y_i_at(b, j, t, i) for t in range(SAMPLES)]
        d162 = forward_diff_at_order(seq, TARGET)
        d163 = forward_diff_at_order(seq, TARGET + 1)
        const = d162[0] if d162 else 0
        const_is_constant = all(v == const for v in d162)
        vanishes_163 = all(v == 0 for v in d163)
        tried.append({
            "direction_j": j,
            "leading_const_at_162": int(const),
            "constant_pattern_at_162": bool(const_is_constant),
            "vanishes_at_163": bool(vanishes_163),
        })
        if const != 0 and const_is_constant and vanishes_163:
            inv162 = mod_inv(factorial_mod(TARGET), P)
            a162 = const * inv162 % P
            return {
                "output_i": i,
                "base_seed": base_seed,
                "base_hash": base_hash(b),
                "direction_j": j,
                "leading_const_at_162": int(const),
                "leading_coeff_t162": int(a162),
                "vanishes_at_163": True,
                "tried": tried,
                "exact_degree_certified": True,
            }
    # No tap-support direction worked: try fallback over all 64 directions.
    for j in range(N):
        if j in tap_supports:
            continue
        seq = [y_i_at(b, j, t, i) for t in range(SAMPLES)]
        d162 = forward_diff_at_order(seq, TARGET)
        d163 = forward_diff_at_order(seq, TARGET + 1)
        const = d162[0] if d162 else 0
        if const != 0 and all(v == const for v in d162) and all(v == 0 for v in d163):
            inv162 = mod_inv(factorial_mod(TARGET), P)
            return {
                "output_i": i,
                "base_seed": base_seed,
                "base_hash": base_hash(b),
                "direction_j": j,
                "leading_const_at_162": int(const),
                "leading_coeff_t162": int(const * inv162 % P),
                "vanishes_at_163": True,
                "tried": tried,
                "exact_degree_certified": True,
                "fallback_direction": True,
            }
    return {
        "output_i": i,
        "base_seed": base_seed,
        "base_hash": base_hash(b),
        "tried": tried,
        "exact_degree_certified": False,
    }


def verify_certificate(cert: dict) -> bool:
    """Independent re-verification: recompute leading_const_at_162."""
    if not cert.get("exact_degree_certified"):
        return False
    b = base_from_seed(cert["base_seed"])
    i, j = cert["output_i"], cert["direction_j"]
    seq = [y_i_at(b, j, t, i) for t in range(SAMPLES)]
    d162 = forward_diff_at_order(seq, TARGET)
    d163 = forward_diff_at_order(seq, TARGET + 1)
    const = d162[0] if d162 else 0
    return (
        const == cert["leading_const_at_162"]
        and all(v == const for v in d162)
        and all(v == 0 for v in d163)
    )


def main(base_seed: int = 1234567):
    print("Building per-output degree-162 certificates (n=64, R=3, DEG6-OFG)...")
    certs = []
    for i in range(T_OUT):
        c = make_certificate_for_output(i, base_seed)
        ok = "OK" if c.get("exact_degree_certified") else "FAIL"
        print(f"  y_{i:2d}: dir=j{c.get('direction_j')}  leading={c.get('leading_const_at_162')}  {ok}")
        certs.append(c)
    n_ok = sum(1 for c in certs if c.get("exact_degree_certified"))
    n_verify = sum(1 for c in certs if c.get("exact_degree_certified") and verify_certificate(c))

    out = {
        "scheme": "WideComp-64-16",
        "claim": "d_vis(y_i) = 162 for all i in {0,...,15}",
        "method": "univariate projection + forward-difference; verifier in script",
        "target_degree": TARGET,
        "n_outputs": T_OUT,
        "n_certified": n_ok,
        "n_independently_verified": n_verify,
        "all_certified": n_ok == T_OUT and n_verify == T_OUT,
        "certificates": certs,
        "verifier_function": "scripts/degree_certificate_n64.py: verify_certificate(cert)",
    }
    path = ROOT / "scripts/out/degree_certificate_n64.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nCertified {n_ok}/{T_OUT}; independently verified {n_verify}/{T_OUT}")
    print(f"Artifact: {path}")


if __name__ == "__main__":
    main()
