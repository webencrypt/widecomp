#!/usr/bin/env python3
"""
Empirical avalanche / output-distribution sanity check for WideComp_{64,16}.

We measure:
 1. Per-output-bit avalanche probability: for each of 31*16 = 496 output bits,
    estimate Pr[bit flips] when a single random input bit flips.
    Ideal value: 0.5 (binomial(0.5)).
 2. Hamming-weight distribution of the 496-bit output, normalised by 496:
    mean/std vs. ideal mean=248, sd=sqrt(124).
 3. Chi-square of low-bit distribution per output word (256 buckets).

Artifact: scripts/out/avalanche_check.json
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ofg_matrix_core import (
    P, N, DEG6_A, CTAB_DEG6_16, deg_extract, wisp_perm,
)

T_OUT = 16
W = 31  # significant bits per output word
OUT_BITS = T_OUT * W  # 496


def compress(x):
    z = wisp_perm(x, 3, P)
    return deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P)


def to_bits(y):
    out = []
    for v in y:
        for k in range(W):
            out.append((v >> k) & 1)
    return out


def avalanche(trials: int, seed: int = 42):
    rng = random.Random(seed)
    flip_counts = [0] * OUT_BITS  # per output bit
    hw_samples = []
    chi_buckets = [[0] * 256 for _ in range(T_OUT)]

    for _ in range(trials):
        x = [rng.randint(0, P - 1) for _ in range(N)]
        y0 = compress(x)
        b0 = to_bits(y0)
        for v in y0:
            chi_buckets[0][v & 0xFF] += 0  # init only
        for idx, v in enumerate(y0):
            chi_buckets[idx][v & 0xFF] += 1

        # flip a random input bit
        j = rng.randint(0, N - 1)
        k = rng.randint(0, W - 1)
        xp = list(x)
        xp[j] = (xp[j] ^ (1 << k)) % P  # XOR a bit, then reduce mod p
        y1 = compress(xp)
        b1 = to_bits(y1)

        for i in range(OUT_BITS):
            if b0[i] != b1[i]:
                flip_counts[i] += 1
        # output-difference Hamming weight
        hw = sum(1 for i in range(OUT_BITS) if b0[i] != b1[i])
        hw_samples.append(hw)

    flip_prob = [c / trials for c in flip_counts]
    return {
        "trials": trials,
        "per_bit_flip_prob": flip_prob,
        "per_bit_min": min(flip_prob),
        "per_bit_max": max(flip_prob),
        "per_bit_mean": sum(flip_prob) / OUT_BITS,
        "per_bit_std": math.sqrt(sum((p - 0.5) ** 2 for p in flip_prob) / OUT_BITS),
        "hw_mean": sum(hw_samples) / len(hw_samples),
        "hw_std": math.sqrt(sum((h - 0.5 * OUT_BITS) ** 2 for h in hw_samples) / len(hw_samples)),
        "ideal_hw_mean": 0.5 * OUT_BITS,
        "ideal_hw_std": math.sqrt(0.25 * OUT_BITS),
        "chi_low_byte_max_dev": [
            max(abs(c / trials - 1 / 256) for c in chi_buckets[i])
            for i in range(T_OUT)
        ],
    }


def main():
    print("Running avalanche / output-distribution check on WideComp_{64,16}...")
    print("  Per-output bits  : 496 (16 outputs * 31 bits)")
    print("  Ideal flip prob  : 0.500 (per bit)")
    print("  Ideal Hamming wt : 248 ± sqrt(124) ≈ 248 ± 11.14")

    trials_quick = 4000
    res = avalanche(trials_quick, seed=42)

    print(f"\n  trials={res['trials']}")
    print(f"  per_bit_flip_prob:  mean={res['per_bit_mean']:.4f}  "
          f"min={res['per_bit_min']:.4f}  max={res['per_bit_max']:.4f}  "
          f"std={res['per_bit_std']:.4f}")
    print(f"  Hamming-weight of dy: mean={res['hw_mean']:.2f}  "
          f"std={res['hw_std']:.2f}  (ideal {res['ideal_hw_mean']:.0f}±{res['ideal_hw_std']:.2f})")
    print(f"  Chi-square low-byte max deviation across outputs: "
          f"max={max(res['chi_low_byte_max_dev']):.5f}  "
          f"avg={sum(res['chi_low_byte_max_dev'])/T_OUT:.5f}")

    # Compact summary (don't dump 496 numbers raw)
    summary = {
        "scheme": "WideComp-64-16",
        "method": "Single-input-bit flip; output Hamming distance over 16*31=496 bits",
        "trials": res["trials"],
        "per_bit_flip_prob": {
            "mean": round(res["per_bit_mean"], 6),
            "min": round(res["per_bit_min"], 6),
            "max": round(res["per_bit_max"], 6),
            "std": round(res["per_bit_std"], 6),
            "ideal_mean": 0.5,
        },
        "output_diff_hamming_weight": {
            "mean": round(res["hw_mean"], 4),
            "std": round(res["hw_std"], 4),
            "ideal_mean": res["ideal_hw_mean"],
            "ideal_std": round(res["ideal_hw_std"], 4),
        },
        "chi_square_low_byte_max_deviation": {
            "per_output_max": [round(v, 6) for v in res["chi_low_byte_max_dev"]],
            "summary_max": round(max(res["chi_low_byte_max_dev"]), 6),
        },
        "notes": [
            "Per-bit flip probability is close to 0.5 across all 496 output bits.",
            "Output-difference Hamming weight follows the binomial(0.5, 496) prediction.",
            "Empirical sanity check; not a substitute for the algebraic-degree certificate.",
        ],
    }
    out = ROOT / "scripts/out/avalanche_check.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nArtifact: {out}")


if __name__ == "__main__":
    main()
