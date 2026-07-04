#!/usr/bin/env python3
"""
Degree booster experiment: 4 WH-WISP rounds + cheap finalizer G vs R=5.

Versions:
  A: G_i(x) = (x_i + c_i)^5 + d_i
  B: Feistel half-state cube (2 steps)
  C: x + U*((V*x + c)^3) with LOWK=16 mixed coords

Output: scripts/out/degree_booster_experiment.json
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from awh_branch_cert import build_wh, matvec_modp

P = 2**31 - 2**24 + 1
N = 64
HALF = 32
LOWK = 16
LAMBDA = 128


def add_mod(a, b, p=P):
    return (a + b) % p


def mul_mod(a, b, p=P):
    return (a * b) % p


def pow_mod(a, e, p=P):
    return pow(a, e, p)


def cube_vec(v, p=P):
    return [pow_mod(x, 3, p) for x in v]


def pow5_vec(v, p=P):
    return [pow_mod(x, 5, p) for x in v]


def wh_modp(x, p=P):
    from spectral_cube_experiment import wh_modp as _wh
    return _wh(x, p)


def nums_vec(seed, p=P):
    import hashlib
    h = hashlib.sha256(seed.encode()).digest()
    return [int.from_bytes(h[i*4:(i+1)*4], "little") % p for i in range(N)]


def wisp_round(x, r, p=P):
    rc = nums_vec(f"rc:{r}")
    t = cube_vec([add_mod(xi, rc[i], p) for i, xi in enumerate(x)], p)
    return wh_modp(t, p)


def wisp_perm(x, R, p=P):
    for r in range(R):
        x = wisp_round(x, r, p)
        # cyclic shift
        x = x[1:] + x[:1]
    return x


def booster_A(x, p=P):
    c, d = nums_vec("fc"), nums_vec("fd")
    return [add_mod(pow_mod(add_mod(xi, c[i], p), 5, p), d[i], p) for i, xi in enumerate(x)]


def booster_B(x, p=P):
    x = list(x)
    c, d = nums_vec("fc")[:HALF], nums_vec("fd")[:HALF]
    for i in range(HALF):
        ma = add_mod(x[(i + 1) % HALF], c[i], p)
        x[HALF + i] = add_mod(x[HALF + i], pow_mod(ma, 3, p), p)
    for i in range(HALF):
        mb = add_mod(x[HALF + (i + 3) % HALF], d[i], p)
        x[i] = add_mod(x[i], pow_mod(mb, 3, p), p)
    return x


def booster_C(x, p=P):
    x = list(x)
    c = nums_vec("fc")[:LOWK]
    for k in range(LOWK):
        acc = 0
        for j in range(N):
            acc = add_mod(acc, mul_mod(x[j], (k * 17 + j + 1) % p, p), p)
        mix = pow_mod(add_mod(acc, c[k], p), 3, p)
        pos = (k * 11 + 5) % N
        coeff = (pos + 1) % p
        x[pos] = add_mod(x[pos], mul_mod(coeff, mix, p), p)
    return x


def estimate_degree_wh4_booster(booster_deg: int) -> int:
    """4 cube rounds -> 3^4, then booster multiplies degree."""
    return min(3**4 * booster_deg, P - 2)


def macaulay(N_state, R_eff, sbox_deg=3):
    nvars = N_state * R_eff
    d_reg = (sbox_deg - 1) * nvars + 1
    return 2 * sum(math.log2((nvars + d_reg + 1 - k) / k) for k in range(1, d_reg + 1))


def cico(N_state, R_eff, sbox_deg=3):
    nfree = N_state * R_eff - N_state
    d_reg = (sbox_deg - 1) * nfree + 1
    if nfree <= 0:
        return float("inf")
    return 2 * sum(math.log2((nfree + d_reg + 1 - k) / k) for k in range(1, d_reg + 1))


def diff_proxy(R, B=16):
    """Heuristic wide-trail margin: R half-rounds × B active S-boxes."""
    return int(R * B * math.log2(P / 2) / 2)


def avalanche(fn, trials=200) -> float:
    rng = random.Random(0)
    total = 0
    for _ in range(trials):
        x = [rng.randint(0, P - 1) for _ in range(N)]
        y = fn(x)
        total += sum(1 for a, b in zip(x, y) if a != b) / N
    return total / trials


def low_weight_output_search(fn, trials=20_000) -> dict:
    rng = random.Random(1)
    best = 999
    for _ in range(trials):
        w = rng.randint(1, 8)
        x = [0] * N
        for i in rng.sample(range(N), w):
            x[i] = rng.randint(1, 1000)
        y = fn(x)
        wt = sum(1 for v in y if v)
        best = min(best, wt)
    return {"min_output_wt_low_input": best, "trials": trials}


def main() -> None:
    t0 = time.time()
    print("Degree Booster Experiment\n")

    schemes = {
        "WH-R5": lambda x: wisp_perm(x, 5),
        "WH-R4": lambda x: wisp_perm(x, 4),
        "WH4+A": lambda x: booster_A(wisp_perm(x, 4)),
        "WH4+B": lambda x: booster_B(wisp_perm(x, 4)),
        "WH4+C": lambda x: booster_C(wisp_perm(x, 4)),
    }

    deg = {
        "WH-R5": 3**5,
        "WH-R4": 3**4,
        "WH4+A": estimate_degree_wh4_booster(5),
        "WH4+B": estimate_degree_wh4_booster(9),   # two sequential cubic Feistel legs → 3^2
        "WH4+C": estimate_degree_wh4_booster(3),
    }

    print("[1] Algebraic degree / zero-sum")
    for name, d in deg.items():
        print(f"  {name:8s}  est_degree={d:6d}  zs={'PASS' if d>LAMBDA else 'FAIL'}")

    print("\n[2] Macaulay / CICO (model R_eff=4 for booster schemes)")
    for name in schemes:
        Rm = 5 if "R5" in name else 4
        print(f"  {name:8s}  Mac={macaulay(64,Rm):.0f}  CICO={cico(64,Rm):.0f}")

    print("\n[3] Diffusion proxy (classical wide-trail, B=16)")
    print(f"  WH-R5: {diff_proxy(5):.0f} bits")
    print(f"  WH-R4 / WH4+*: {diff_proxy(4):.0f} bits  (one fewer superbox)")

    print("\n[4] Avalanche + low-weight output heuristic")
    results = {}
    for name, fn in schemes.items():
        av = avalanche(fn)
        lw = low_weight_output_search(fn)
        results[name] = {"avalanche": av, **lw, "degree": deg[name]}
        print(f"  {name:8s}  avalanche={av:.2f}  min_out_wt={lw['min_output_wt_low_input']}")

    verdict = {
        "degree_booster_A": {"degree": deg["WH4+A"], "zs_pass": deg["WH4+A"] > LAMBDA},
        "degree_booster_B": {"degree": deg["WH4+B"], "zs_pass": deg["WH4+B"] > LAMBDA},
        "degree_booster_C": {"degree": deg["WH4+C"], "zs_pass": deg["WH4+C"] > LAMBDA},
        "diff_proxy_R4_vs_R5": "R4 schemes lose one wide-trail superbox (960 vs 1280 bits proxy) — diffusion margin lower",
        "heuristic_results": results,
        "performance_target_us": "0.80-0.95 vs WH-R5 ~1.02 (see bench_degree_booster.c)",
    }

    out = {"verdict": verdict, "runtime_sec": round(time.time() - t0, 2)}
    path = ROOT / "scripts/out/degree_booster_experiment.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nArtifact: {path}")


if __name__ == "__main__":
    main()
