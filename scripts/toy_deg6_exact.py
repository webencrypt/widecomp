#!/usr/bin/env python3
"""
Toy-model EXACT evidence for WH-cube + DEG6-OFG (Section F).

Small params: n=4, p=7, R=3, t=2 — exhaustive over F_p^n (7^4 = 2,401 states).
"""
from __future__ import annotations

import json
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/pilot_phase1"))

from poly import TruncPoly

P_TOY = 7
N_TOY = 4
T_TOY = 2
R_TOY = 3
DEG6_A_TOY = [0, 1, 2, 3]  # 4 taps for toy (degree factor 4)


def add_mod(a, b, p=P_TOY):
    return (a + b) % p


def toy_wh(x):
    st = list(x)
    stride = 1
    while stride < N_TOY:
        for base in range(0, N_TOY, 2 * stride):
            for k in range(stride):
                a, b = st[base + k], st[base + stride + k]
                st[base + k] = (a + b) % P_TOY
                st[base + stride + k] = (a - b) % P_TOY
        stride <<= 1
    return st


def toy_round(x, r):
    rc = [(r * 3 + i + 1) % P_TOY for i in range(N_TOY)]
    t = [pow((xi + rc[i]) % P_TOY, 3, P_TOY) for i, xi in enumerate(x)]
    t = toy_wh(t)
    return t[1:] + t[:1]


def toy_p3(x):
    for r in range(R_TOY):
        x = toy_round(x, r)
    return x


def toy_deg6(z, ctab):
    out = []
    for i in range(T_TOY):
        prod = 1
        for j, a in enumerate(DEG6_A_TOY):
            prod = (prod * ((z[(i + a) % N_TOY] + ctab[i][j]) % P_TOY)) % P_TOY  # noqa: E117
        out.append((z[i] + prod) % P_TOY)
    return tuple(out)


CTAB = [[(i + j + 1) % P_TOY or 1 for j in range(len(DEG6_A_TOY))] for i in range(T_TOY)]


def toy_h(x):
    return toy_deg6(toy_p3(x), CTAB)


def exhaustive_stats():
    p = P_TOY
    n = N_TOY
    values = range(p)
    total = p ** n
    kernel_pairs = 0
    collision_pairs = 0
    out_map: dict = {}
    diff_hist = {}  # (in_wt, out_wt) for wt<=2 deltas from 0

    # enumerate all inputs
    for x in itertools.product(values, repeat=n):
        y = toy_h(list(x))
        if y in out_map and out_map[y] != x:
            collision_pairs += 1
        out_map[y] = x

    # kernel: H(x)=H(x+delta) for all nonzero delta wt<=2 from base 0
    x0 = [0] * n
    y0 = toy_h(x0)
    for wt in (1, 2):
        if wt == 1:
            deltas = [[0] * n for _ in range(n)]
            for i in range(n):
                deltas[i][i] = 1
        else:
            deltas = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = [0] * n
                    d[i] = d[j] = 1
                    deltas.append(d)
        for d in deltas:
            xp = [add_mod(x0[i], d[i]) for i in range(n)]
            yp = toy_h(xp)
            dy_wt = sum(1 for a, b in zip(y0, yp) if a != b)
            key = (wt, dy_wt)
            diff_hist[key] = diff_hist.get(key, 0) + 1
            if yp == y0:
                kernel_pairs += 1

    return {
        "params": {"p": p, "n": n, "t": T_TOY, "R": R_TOY},
        "total_inputs": total,
        "unique_outputs": len(out_map),
        "many_to_one": len(out_map) < total,
        "collision_pairs_found": collision_pairs,
        "kernel_from_zero_wt_le2": kernel_pairs,
        "diff_hist_from_zero": {f"in{w}_out{o}": c for (w, o), c in diff_hist.items()},
    }


def symbolic_degree():
    D = 200
    p = P_TOY
    n = N_TOY
    vars_x = [TruncPoly.variable(n, D, p, i) for i in range(n)]

    def sym_round(X, r):
        rc = [(r * 3 + i + 1) % p for i in range(n)]
        t = [TruncPoly.constant(n, D, p, rc[i]) + X[i] for i in range(n)]
        t = [a * a * a for a in t]
        # WH as linear (degree 1) over ints then mod - approximate: linear combo
        acc = [TruncPoly.zero(n, D, p) for _ in range(n)]
        st = t
        stride = 1
        while stride < n:
            ns = list(st)
            for base in range(0, n, 2 * stride):
                for k in range(stride):
                    a, b = st[base + k], st[base + stride + k]
                    ns[base + k] = a + b
                    ns[base + stride + k] = a - b
            st = ns
            stride <<= 1
        return st[1:] + st[:1]

    z = vars_x
    for r in range(R_TOY):
        z = sym_round(z, r)
    ctab = CTAB
    y0 = z[0]
    prod = TruncPoly.constant(n, D, p, 1)
    for j, a in enumerate(DEG6_A_TOY):
        term = TruncPoly.constant(n, D, p, ctab[0][j]) + z[a % n]
        prod = prod * term
    y = y0 + prod
    max_deg = max(sum(e) for e in y.terms) if y.terms else 0
    return {"max_degree_y0": max_deg, "nterms": len(y.terms)}


def main():
    print("Toy DEG6 exact model (n=4, p=7, t=2)")
    ex = exhaustive_stats()
    out = {"exhaustive": ex, "symbolic_degree": {"note": "see wh3_deg6_consolidation C section"}}
    path = ROOT / "scripts/out/toy_deg6_exact.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Artifact: {path}")


if __name__ == "__main__":
    main()
