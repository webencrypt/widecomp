#!/usr/bin/env python3
"""
Linear-combination degree / cancellation check (fast version).

Insight: for a fixed base b and direction j, each y_i(b + t*e_j) is a
univariate polynomial of degree exactly 162 (Section: degree certificate).
Its 162-th forward difference is a constant L_i (= 162! * a_162,i).

For L_lambda(y) = sum_i lambda_i * y_i, the 162-th forward difference is
  sum_i lambda_i * L_i  (mod p),
and the 163-rd forward difference vanishes (linearity). Hence
  deg(L_lambda) < 162  iff  sum_i lambda_i * L_i = 0 mod p.

We then walk down to find the exact degree of L_lambda whenever the leading
term cancels, by detecting the smallest d such that the d-th forward
difference is constant and (d+1)-st vanishes.

We enumerate all unit-coefficient supports of weight <= 4 and a large sample
of signed (+/-1) and random small-coefficient lambda. We also independently
verify a few witnesses across two different base/direction pairs.

Output: scripts/out/linear_degree_check.json
"""
from __future__ import annotations

import itertools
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
SAMPLES = TARGET + 3


def base_from_seed(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, P - 1) for _ in range(N)]


def y_full_seq(b: list[int], j: int) -> list[list[int]]:
    out = []
    for t in range(SAMPLES):
        x = list(b)
        x[j] = (x[j] + t) % P
        z = wisp_perm(x, 3, P)
        out.append(deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P))
    return out


def forward_diff(seq, order):
    cur = list(seq)
    for _ in range(order):
        cur = [(cur[k + 1] - cur[k]) % P for k in range(len(cur) - 1)]
    return cur


def detect_degree(seq) -> int:
    """Smallest d with order-d const, order-(d+1) zero."""
    cur = list(seq)
    for d in range(len(cur)):
        if not cur:
            return -1
        const = cur[0]
        if all(v == const for v in cur):
            # constant -> degree exactly d when previous order was non-constant
            # We test next-order zero as a corroboration.
            nxt = [(cur[k + 1] - cur[k]) % P for k in range(len(cur) - 1)]
            if all(v == 0 for v in nxt) and const != 0:
                return d
            if const == 0:
                # all-zero sequence means polynomial is identically zero from order d on,
                # i.e. degree < d. Continue searching downward isn't meaningful; the
                # polynomial of L_lambda being all-zero means lambda = 0 effectively.
                return d - 1
        cur = [(cur[k + 1] - cur[k]) % P for k in range(len(cur) - 1)]
    return -1


def run_for(base_seed: int, direction_j: int):
    b = base_from_seed(base_seed)
    y_seq = y_full_seq(b, direction_j)  # SAMPLES x T_OUT
    # Per-output leading 162-th diff (constant): L_i
    leading = []
    per_deg = []
    for i in range(T_OUT):
        seq_i = [y_seq[t][i] for t in range(SAMPLES)]
        d162 = forward_diff(seq_i, TARGET)
        d163 = forward_diff(seq_i, TARGET + 1)
        const = d162[0]
        assert all(v == const for v in d162), f"y_{i} 162-th diff not constant"
        assert all(v == 0 for v in d163), f"y_{i} 163-rd diff not zero"
        leading.append(const)
        per_deg.append(TARGET if const != 0 else detect_degree(seq_i))

    def lcombo_seq(lam):
        return [
            sum(lam[i] * y_seq[t][i] for i in range(T_OUT)) % P
            for t in range(SAMPLES)
        ]

    def leading_drop(lam):
        return sum(lam[i] * leading[i] for i in range(T_OUT)) % P == 0

    results = {
        "base_seed": base_seed,
        "direction_j": direction_j,
        "per_output_leading_const": [int(v) for v in leading],
        "per_output_observed_degree": per_deg,
        "min_per_output_degree": min(per_deg),
        "max_per_output_degree": max(per_deg),
        "wt": {},
        "cancellation_witnesses": [],
    }

    rng = random.Random(7 + base_seed)
    for w in (1, 2, 3, 4):
        supports = list(itertools.combinations(range(T_OUT), w))
        n_supports = len(supports)
        n_unit_drop = 0
        n_pm1_total = 0
        n_pm1_drop = 0
        n_rand_total = 0
        n_rand_drop = 0
        min_deg_when_drop = TARGET
        for sup in supports:
            lam = [0] * T_OUT
            for k, idx in enumerate(sup):
                lam[idx] = 1
            if leading_drop(lam):
                n_unit_drop += 1
                d = detect_degree(lcombo_seq(lam))
                min_deg_when_drop = min(min_deg_when_drop, d)
                results["cancellation_witnesses"].append(
                    {"wt": w, "support": list(sup), "coeffs": [1] * w, "degree": d})

            # +/- 1 coefficients
            for signs in itertools.product((1, P - 1), repeat=w):
                lam = [0] * T_OUT
                for k, idx in enumerate(sup):
                    lam[idx] = signs[k]
                n_pm1_total += 1
                if leading_drop(lam):
                    n_pm1_drop += 1
                    d = detect_degree(lcombo_seq(lam))
                    min_deg_when_drop = min(min_deg_when_drop, d)
                    if len(results["cancellation_witnesses"]) < 32:
                        results["cancellation_witnesses"].append(
                            {"wt": w, "support": list(sup),
                             "coeffs": [int(c) if c < P // 2 else int(c) - P for c in signs],
                             "degree": d})

            # Random small coefficients in [1..100]
            for _ in range(8):
                lam = [0] * T_OUT
                for k, idx in enumerate(sup):
                    lam[idx] = rng.randint(1, 100)
                n_rand_total += 1
                if leading_drop(lam):
                    n_rand_drop += 1
                    d = detect_degree(lcombo_seq(lam))
                    min_deg_when_drop = min(min_deg_when_drop, d)

        results["wt"][f"wt={w}"] = {
            "n_supports": n_supports,
            "unit_drops": n_unit_drop,
            "signed_pm1_total": n_pm1_total,
            "signed_pm1_drops": n_pm1_drop,
            "random_total": n_rand_total,
            "random_drops": n_rand_drop,
            "min_drop_degree_observed": int(min_deg_when_drop) if min_deg_when_drop < TARGET else None,
        }
    return results


def multi_direction_check(base_seed: int, directions: list[int]):
    """For each direction j, compute the per-output leading constant L_{i,j}.
    Then for every enumerated lambda (wt<=4), report:
      - min univariate degree across all probed directions
      - whether at least one direction yields degree 162 (multivariate-degree witness)
    """
    b = base_from_seed(base_seed)
    # L[j][i] = leading 162-th diff of y_i(b + t*e_j)
    L = {}
    print(f"Precomputing leading-162 constants for {len(directions)} directions...")
    for j in directions:
        y_seq = y_full_seq(b, j)
        per_out = []
        for i in range(T_OUT):
            seq_i = [y_seq[t][i] for t in range(SAMPLES)]
            d162 = forward_diff(seq_i, TARGET)
            const = d162[0]
            per_out.append(const)
        L[j] = per_out
    return L, b


def main():
    print("Linear-combination degree check (fast, multi-direction)...")
    base_seed = 1234567
    directions = list(range(N))  # all 64
    L, b = multi_direction_check(base_seed, directions)

    rng = random.Random(7)
    wt_stats = {}
    multivar_witness_failures = []
    min_univariate_overall = TARGET

    for w in (1, 2, 3, 4):
        supports = list(itertools.combinations(range(T_OUT), w))
        n_unit_no_witness = 0
        n_pm1_total = 0
        n_pm1_no_witness = 0
        n_rand_total = 0
        n_rand_no_witness = 0
        min_univ_along_any_dir = TARGET

        def lam_witnesses(lam):
            """For lambda, return list of directions where leading-162 != 0."""
            return [j for j in directions if sum(lam[i] * L[j][i] for i in range(T_OUT)) % P != 0]

        for sup in supports:
            # unit coefficients
            lam = [0] * T_OUT
            for idx in sup:
                lam[idx] = 1
            witnesses = lam_witnesses(lam)
            if not witnesses:
                n_unit_no_witness += 1
                multivar_witness_failures.append({"wt": w, "support": list(sup), "coeffs": [1] * w})
            else:
                pass
            # signed +/-1
            for signs in itertools.product((1, P - 1), repeat=w):
                lam = [0] * T_OUT
                for k, idx in enumerate(sup):
                    lam[idx] = signs[k]
                if not any(s for s in lam):
                    continue
                witnesses = lam_witnesses(lam)
                n_pm1_total += 1
                if not witnesses:
                    n_pm1_no_witness += 1
                    if len(multivar_witness_failures) < 64:
                        multivar_witness_failures.append({
                            "wt": w, "support": list(sup),
                            "coeffs": [int(c) if c < P // 2 else int(c) - P for c in signs],
                        })
            # random small
            for _ in range(8):
                lam = [0] * T_OUT
                for idx in sup:
                    lam[idx] = rng.randint(1, 100)
                witnesses = lam_witnesses(lam)
                n_rand_total += 1
                if not witnesses:
                    n_rand_no_witness += 1

        wt_stats[f"wt={w}"] = {
            "n_supports": len(supports),
            "unit_no_direction_witness": n_unit_no_witness,
            "signed_pm1_total": n_pm1_total,
            "signed_pm1_no_direction_witness": n_pm1_no_witness,
            "random_total": n_rand_total,
            "random_no_direction_witness": n_rand_no_witness,
        }
        print(f"  wt={w}: supports={len(supports)}  "
              f"unit_no_witness={n_unit_no_witness}  "
              f"pm1_no_witness={n_pm1_no_witness}/{n_pm1_total}  "
              f"rand_no_witness={n_rand_no_witness}/{n_rand_total}")

    # Also keep the single-direction degree-drop scan (for comparison with prior version)
    print("\nSingle-direction min univariate degree probes...")
    single_runs = []
    for j in (0, 11, 3, 27, 43):
        r = run_for(base_seed, j)
        min_univ = TARGET
        for w, s in r["wt"].items():
            if s["min_drop_degree_observed"] is not None:
                min_univ = min(min_univ, s["min_drop_degree_observed"])
        print(f"  dir=j{j}  min observed univariate degree under any lambda (wt<=4): {min_univ}")
        single_runs.append({"direction_j": j, "min_univariate_degree": min_univ, "details": r["wt"]})

    summary = {
        "scheme": "WideComp-64-16",
        "base_seed": base_seed,
        "directions_probed": len(directions),
        "method": (
            "For each lambda with wt(lambda)<=4 (unit, +/-1, and random small coeffs), "
            "check whether ANY direction j in {0..63} yields a nonzero degree-162 "
            "leading constant. Existence of such a direction certifies multivariate "
            "degree(L_lambda) = 162."
        ),
        "wt": wt_stats,
        "single_direction_runs": single_runs,
        "all_lambda_have_multivariate_degree_162": all(
            s["unit_no_direction_witness"] == 0 and
            s["signed_pm1_no_direction_witness"] == 0 and
            s["random_no_direction_witness"] == 0
            for s in wt_stats.values()),
        "examples_without_witness": multivar_witness_failures[:8],
    }
    out = ROOT / "scripts/out/linear_degree_check.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nArtifact: {out}")
    print(f"all_lambda_certified_multivariate_degree_162 = "
          f"{summary['all_lambda_have_multivariate_degree_162']}")


if __name__ == "__main__":
    main()
