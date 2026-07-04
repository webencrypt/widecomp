#!/usr/bin/env python3
"""
WH-3 + DEG5-OFG experiment.

  y_i = x_i + prod_{j=0}^{4} (x_{(i+a_j) mod N} + c_{i,j})
  Core degree 3^3=27; finalizer degree x5 -> 135 > 128

Output: scripts/out/deg5_ofg_experiment.json
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from degree_booster_experiment import P, N, add_mod, mul_mod, wisp_perm, nums_vec

DEG5_A = [0, 13, 26, 39, 52]
LAMBDA = 128


def deg5_ofg_extract(x: list[int], t: int, p: int = P) -> list[int]:
    ctab = [nums_vec(f"deg5:c:{i}")[: len(DEG5_A)] for i in range(32)]
    out = []
    for i in range(t):
        prod = 1
        for j, aj in enumerate(DEG5_A):
            idx = (i + aj) % N
            term = add_mod(x[idx], ctab[i % 32][j], p)
            prod = mul_mod(prod, term, p)
        out.append(add_mod(x[i % N], prod, p))
    return out


def wh3_deg5(x, t=16, p=P):
    return deg5_ofg_extract(wisp_perm(x, 3, p), t, p)


def wh5_sq(x, t=16, p=P):
    return wisp_perm(x, 5, p)[:t]


def wt(v):
    return sum(1 for z in v if z)


def avalanche(fn, trials=300):
    rng = random.Random(0)
    s = 0.0
    for _ in range(trials):
        x = [rng.randint(0, P - 1) for _ in range(N)]
        y = list(x)
        y[rng.randrange(N)] = add_mod(y[rng.randrange(N)], 1)
        a, b = fn(x), fn(y)
        s += sum(1 for u, v in zip(a, b) if u != v) / len(a)
    return s / trials


def main() -> None:
    t0 = time.time()
    print("WH-3 + DEG5-OFG\n")

    core = 3 ** 3
    vis = core * 5
    print(f"[1] Degree: core={core}  visible={vis}  zs={'PASS' if vis > LAMBDA else 'FAIL'}")
    print(f"    WH-3 squeeze only: {core} FAIL")
    print(f"    WH-4 quad OFG: {81*2}=162 PASS")

    print("\n[2] Heuristics t=16")
    for name, fn in {
        "WH5_squeeze16": lambda x: wh5_sq(x, 16),
        "WH3_DEG5_16": lambda x: wh3_deg5(x, 16),
        "WH3_squeeze16_FAIL": lambda x: wisp_perm(x, 3)[:16],
    }.items():
        print(f"  {name:22s}  av={avalanche(fn):.2f}")

    verdict = {
        "design": "WH-3 + DEG5-OFG (5-term product finalizer)",
        "formula": "y_i = x_i + prod_{j=0}^{4}(x_{i+a_j}+c_{i,j})",
        "degree": {"core_R3": core, "visible": vis, "zs_pass": vis > LAMBDA},
        "mul_cost": {"per_output": 4, "t8": 32, "t16": 64, "t32": 128},
        "claim_scope": "fixed-length hash / Merkle — same as OFG (not general sponge)",
        "performance_target": "0.61us + epsilon -> 30-35% vs WH-R5 (see bench_deg5_ofg.c)",
        "risk": "R=3 diffusion margin lower; degree 135 only barely above 128",
    }

    out = {"verdict": verdict, "runtime_sec": round(time.time() - t0, 2)}
    path = ROOT / "scripts/out/deg5_ofg_experiment.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nArtifact: {path}")


if __name__ == "__main__":
    main()
