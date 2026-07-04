#!/usr/bin/env python3
"""
OFG matrix experiment — 6 candidates + output-kernel collision search.

Priority security test: find Delta y = 0 for G(P_3(x)) vs G(P_3(x+Delta)).

Output: scripts/out/ofg_matrix_experiment.json
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ofg_matrix_core import (
    P, N, add_mod, scheme_hash, visible_degree, wisp_rounds_prefix,
    DEG5_A, DEG6_A, deg_extract, build_constants, wisp_perm,
    CTAB_DEG5_16, CTAB_DEG6_16, CTAB_DEG5_8, CTAB_DEG6_8,
)

LAMBDA = 128
CANDIDATES = [
    "WH3_DEG5_t8",
    "WH3_DEG5_t16",
    "WH3_DEG6_t8",
    "WH3_DEG6_t16",
    "WH4_qOFG_t16",
    "WH5_t16",
    "WH5_t32",
]


def wt_vec(v) -> int:
    return sum(1 for z in v if z != 0)


def wt_delta(a, b) -> int:
    return sum(1 for u, v in zip(a, b) if u != v)


def make_delta(rng: random.Random, max_wt: int) -> list[int]:
    w = rng.randint(1, max_wt)
    d = [0] * N
    for i in rng.sample(range(N), w):
        d[i] = rng.randint(1, 5000)
    return d


def output_kernel_search(
    scheme: str,
    trials: int = 80_000,
    max_in_wt: int = 6,
    seed: int = 0,
) -> dict:
    """Search Delta with G(P(x)) = G(P(x+Delta)) on visible outputs."""
    rng = random.Random(seed)
    zero_dy = 0
    low_dy = 0  # wt(dy) <= 2
    best = (999, 999, 999)  # (in_wt, dy_wt, min_internal_wt)
    factor_cancel_hits = 0

    for _ in range(trials):
        x = [rng.randint(0, P - 1) for _ in range(N)]
        delta = make_delta(rng, max_in_wt)
        xp = [add_mod(x[i], delta[i]) for i in range(N)]

        y0 = scheme_hash(scheme, x)
        y1 = scheme_hash(scheme, xp)
        dy = [add_mod(y1[i], P - y0[i]) for i in range(len(y0))]
        dy_wt = wt_vec(dy)
        in_wt = wt_vec(delta)

        if dy_wt == 0 and in_wt > 0:
            zero_dy += 1
        if dy_wt <= 2:
            low_dy += 1
        if in_wt > 0 and dy_wt < best[1]:
            best = (in_wt, dy_wt, best[2])

        # Internal trail for WH-3 schemes
        if scheme.startswith("WH3") and in_wt <= 4 and dy_wt <= 4:
            states0 = wisp_rounds_prefix(x, 3)
            states1 = wisp_rounds_prefix(xp, 3)
            internal_wts = [wt_delta(states0[k], states1[k]) for k in range(4)]
            min_int = min(internal_wts)
            if min_int < best[2]:
                best = (in_wt, dy_wt, min_int)
            # factor cancellation: product terms unchanged
            if _check_factor_cancel(scheme, states0[-1], states1[-1], len(y0)):
                factor_cancel_hits += 1

    return {
        "scheme": scheme,
        "trials": trials,
        "zero_delta_y_witnesses": zero_dy,
        "low_delta_y_wt_le2": low_dy,
        "best_witness_in_dy_internal": best,
        "factor_cancel_probes": factor_cancel_hits,
        "pass": zero_dy == 0,
    }


def _check_factor_cancel(scheme: str, s0, s1, t: int) -> bool:
    """Heuristic: some product tap difference is zero on all factors."""
    if "DEG6" in scheme:
        offs, ctab = DEG6_A, CTAB_DEG6_16 if t == 16 else CTAB_DEG6_8
    elif "DEG5" in scheme:
        offs, ctab = DEG5_A, CTAB_DEG5_16 if t == 16 else CTAB_DEG5_8
    else:
        return False
    for i in range(t):
        all_zero = True
        for j, aj in enumerate(offs):
            d = add_mod(s1[(i + aj) % N], P - s0[(i + aj) % N])
            if d != 0:
                all_zero = False
                break
        if all_zero and wt_delta(s0, s1) > 0:
            return True
    return False


def t8_vs_t16_kernel_compare() -> dict:
    """Compare collision stats WH3 DEG5/DEG6 at t=8 vs t=16."""
    out = {}
    for deg in ("DEG5", "DEG6"):
        r8 = output_kernel_search(f"WH3_{deg}_t8", trials=40_000, seed=1)
        r16 = output_kernel_search(f"WH3_{deg}_t16", trials=40_000, seed=2)
        out[deg] = {
            "t8_zero_dy": r8["zero_delta_y_witnesses"],
            "t16_zero_dy": r16["zero_delta_y_witnesses"],
            "t8_low_dy": r8["low_delta_y_wt_le2"],
            "t16_low_dy": r16["low_delta_y_wt_le2"],
            "kernel_larger_at_t16": r16["low_delta_y_wt_le2"] >= r8["low_delta_y_wt_le2"],
        }
    return out


def main() -> None:
    t0 = time.time()
    print("=" * 72)
    print("OFG Matrix Experiment (6 candidates + kernel collision)")
    print("=" * 72)

    print("\n[1] Visible degree")
    for c in CANDIDATES:
        d = visible_degree(c)
        print(f"  {c:18s}  deg={d:4d}  zs={'PASS' if d > LAMBDA else 'FAIL'}")

    print("\n[2] Output-kernel collision: Delta y = 0 (PRIORITY)")
    kernel = {}
    for c in CANDIDATES:
        if c.startswith("WH5"):
            continue  # bijective squeeze baseline — skip kernel
        r = output_kernel_search(c, trials=60_000, seed=hash(c) % 10**6)
        kernel[c] = r
        print(f"  {c:18s}  zero_dy={r['zero_delta_y_witnesses']:4d}  "
              f"low_dy={r['low_delta_y_wt_le2']:5d}  best={r['best_witness_in_dy_internal']}  "
              f"{'PASS' if r['pass'] else 'FAIL'}")

    print("\n[3] WH5 baseline low-dy (should be 0 for nonzero input diff)")
    r5 = output_kernel_search("WH5_t16", trials=20_000, seed=99)
    print(f"  WH5_t16  zero_dy={r5['zero_delta_y_witnesses']}  low_dy={r5['low_delta_y_wt_le2']}")

    print("\n[4] t=8 vs t=16 kernel dimension")
    tcmp = t8_vs_t16_kernel_compare()
    for deg, row in tcmp.items():
        print(f"  {deg}: t8 zero={row['t8_zero_dy']} t16 zero={row['t16_zero_dy']}  "
              f"low_dy t8/t16={row['t8_low_dy']}/{row['t16_low_dy']}")

  # DEG6 t=16 headline
    deg6 = visible_degree("WH3_DEG6_t16")
    k6 = kernel.get("WH3_DEG6_t16", {})

    verdict = {
        "headline_candidate": "WH-3 + DEG6-OFG t=16",
        "formula": "y_i = x_i + prod_{a in {0,7,19,31,43,55}}(x_{i+a}+c_{i,a})",
        "targets": {
            "visible_degree": 162,
            "latency_us": 0.76,
            "speedup_pct_min": 25,
            "output_t": 16,
        },
        "degrees": {c: visible_degree(c) for c in CANDIDATES},
        "output_kernel_collision": kernel,
        "wh5_baseline_kernel": r5,
        "t8_vs_t16": tcmp,
        "deg6_t16_assessment": {
            "degree": deg6,
            "zs_pass": deg6 > LAMBDA,
            "zero_delta_y_pass": k6.get("pass", False),
            "note": "See bench_ofg_matrix.c for latency",
        },
        "performance_note": "Run: bench/bench_ofg_matrix.c",
    }

    out = {"verdict": verdict, "runtime_sec": round(time.time() - t0, 2)}
    path = ROOT / "scripts/out/ofg_matrix_experiment.json"
    path.write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 72)
    print(f"DEG6 t=16: deg={deg6}  zero_dy_pass={k6.get('pass')}")
    print(f"Artifact: {path}")


if __name__ == "__main__":
    main()
