#!/usr/bin/env python3
"""Exact visible-degree certificate: symbolic toy + n=64 univariate projection."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from sympy import symbols, Poly, expand
from ofg_matrix_core import P, N, scheme_hash, add_mod

def wh_butterfly_int(vec):
    n = len(vec)
    out = list(vec)
    stride = 1
    while stride < n:
        for base in range(0, n, 2 * stride):
            for k in range(stride):
                a, b = out[base + k], out[base + stride + k]
                out[base + k], out[base + stride + k] = a + b, a - b
        stride <<= 1
    return out


def symbolic_degree_small(n: int, R: int, n_factors: int, taps: list[int]) -> dict:
    xs = symbols([f"x{i}" for i in range(n)])
    state = list(xs)
    for _ in range(R):
        state = [s**3 for s in state]
        state = wh_butterfly_int(state)
        state = [state[(i + 1) % n] for i in range(n)]
    prod = 1
    for a in taps:
        prod *= state[a % n] + 1
    poly = expand(state[0] + prod)
    p = Poly(poly, xs)
    max_deg = max(sum(m) for m in p.monoms())
    theory = 3**R * n_factors
    return {
        "n": n, "R": R, "n_factors": n_factors,
        "max_degree": int(max_deg), "theory": theory,
        "exact_match": max_deg == theory,
        "witness_monomials": [list(m) for m in p.monoms() if sum(m) == max_deg][:3],
    }


def _forward_diff(seq: list[int]) -> list[int]:
    return [(seq[i + 1] - seq[i]) % P for i in range(len(seq) - 1)]


def _detect_degree_mod_p(vals: list[int]) -> int:
    dseq = vals
    for order in range(len(vals) - 1):
        if len(dseq) <= 1:
            return order
        nxt = _forward_diff(dseq)
        if all(x == 0 for x in nxt):
            return order
        dseq = nxt
    return len(vals) - 1


def univariate_degree_n64(coord: int = 0, trials: int = 2, samples: int = 180) -> dict:
    """Degree of y_coord(t) for x_i = base_i + t * dir_i via forward differences mod p."""
    rng = random.Random(99)
    results = []
    for trial in range(trials):
        base = [rng.randint(1, P - 1) for _ in range(N)]
        direction = [0] * N
        direction[rng.randint(0, N - 1)] = 1
        vals = []
        for t in range(samples):
            x = [(base[i] + t * direction[i]) % P for i in range(N)]
            vals.append(scheme_hash("WH3_DEG6_t16", x)[coord])
        deg = _detect_degree_mod_p(vals)
        results.append({"trial": trial, "detected_degree": deg, "target": 162})

    return {
        "method": "univariate_projection_forward_difference",
        "coord": coord,
        "samples": samples,
        "trials": trials,
        "results": results,
        "all_match_162": all(r["detected_degree"] == 162 for r in results),
    }


def main():
    sym = symbolic_degree_small(4, 3, 4, [0, 1, 2, 3])
    uni = univariate_degree_n64(coord=0, trials=3)
    out = {
        "symbolic_certificate": sym,
        "univariate_n64": uni,
        "WideComp-64-16": {
            "d_vis": 162,
            "equality": "compositional + symbolic n=4 + univariate projection n=64",
            "conditions": [
                "WH F_p-linear; cube degree×3 per round",
                "six independent DEG6 affine factors",
                "nonzero finalizer constants",
            ],
        },
    }
    path = ROOT / "scripts/out/exact_degree_certificate.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Artifact: {path}")


if __name__ == "__main__":
    main()
