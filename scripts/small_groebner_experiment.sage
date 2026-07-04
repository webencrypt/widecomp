#!/usr/bin/env sage
"""
Scaled-down Groebner-basis sanity check for the WideComp-family
sparse round structure.

For a suite of parameter triples (n, R, m) with n a power of 2, we build
a *scaled-down* instance with the same structural template as
WideComp:

    * n input variables over F_p_small,
    * R rounds of ARC (add round-constant), cube S-box, WH_n diffusion,
      and out-of-place cyclic rotation by 1,
    * an output-only DEG6 finalizer producing m outputs.

We introduce round-state variables u^{(r)}_i for r = 1, ..., R so that
each round contributes n cube relations of degree 3 rather than being
expanded into a degree-3^R polynomial.  A CICO-style query fixes all
m outputs to random targets and asks Sage / libSingular to compute a
Groebner basis of the resulting polynomial system in the degrevlex
order; we record

    - solve_time_s        (wall time of I.groebner_basis())
    - gb_size             (number of GB elements)
    - max_gb_degree       (max total degree in the returned GB)
    - dimension           (Krull dimension of the ideal)

Three constant schemes are compared to isolate whether the specific
NUMS constants of the paper enable unexpectedly cheap algebraic
solving, or whether the sparse round structure alone does:

    * "nums"   : SHA-256 seeded constants, mirroring the published
                 WideComp instance
    * "random" : uniformly random constants over F_p_small
    * "zero"   : all round-constants set to 0 (degenerate sanity check;
                 we expect GB solving to become drastically easier)

INTERPRETATION.  These are scaled-down experiments (n <= 8 in the
default sweep).  Results MUST NOT be extrapolated to the published
n = 64 instance.  Their role is (a) an internal sanity check that
sparse round structure does not accidentally collapse degree of
regularity on toy sizes, and (b) a control experiment showing that
the SHA-256 NUMS constants behave like generic random constants under
Groebner solving, rather than enabling an unexpected shortcut.

Each instance is run under a per-instance wall-clock timeout so a
single hung case cannot block the sweep.  Results are flushed to
JSON after every instance completes (or times out).

Output: scripts/out/small_groebner_experiment.json
"""
from __future__ import annotations

import hashlib
import json
import random
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "scripts/out/small_groebner_experiment.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Small prime for the toy field: same 32-bit shape as the paper's
# p = 2^31 - 2^24 + 1 but scaled down to keep coefficient arithmetic
# fast in libSingular.  Any prime >= 2*162 works for exact-degree
# arithmetic; we pick a small prime for speed.
P_SMALL = 65521       # largest prime < 2^16
FIELD = GF(P_SMALL)

# Per-instance wall-clock cap.  Any GB computation exceeding this is
# reported as timeout rather than allowed to block the sweep.
TIMEOUT_S = 120

# DEG6 tap set adapted to the state width via modulo.
TAP_SET_FULL = [0, 7, 19, 31, 43, 55]


def wh_matrix(n: int):
    """Sylvester WH_n over the small field."""
    n = int(n)
    assert n > 0 and (n & (n - 1)) == 0, "n must be a power of two"
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            s = bin(i & j).count("1") & 1
            row.append(FIELD(-1) if s == 1 else FIELD(1))
        rows.append(row)
    return matrix(FIELD, rows)


def sha_seeded_int(label: str) -> int:
    h = hashlib.sha256(label.encode()).digest()
    return int.from_bytes(h[:4], "little")


def nums_rc_small(r: int, i: int, p: int) -> int:
    return sha_seeded_int(f"WideComp:rc:{int(r)}:{int(i)}") % int(p)


def nums_const_small(i: int, j: int, tag: str, p: int) -> int:
    return sha_seeded_int(f"WideComp:{tag}:{int(i)}:{int(j)}") % (int(p) - 1) + 1


def build_constants(n: int, R: int, m: int, taps: list, scheme: str, seed: int):
    n = int(n); R = int(R); m = int(m); seed = int(seed)
    if scheme == "zero":
        RC = [[0] * n for _ in range(R)]
        C = [[0] * len(taps) for _ in range(m)]
    elif scheme == "nums":
        RC = [[nums_rc_small(r, i, P_SMALL) for i in range(n)] for r in range(R)]
        C = [[nums_const_small(i, j, "deg6", P_SMALL) for j in range(len(taps))]
             for i in range(m)]
    elif scheme == "random":
        rng = random.Random(seed)
        RC = [[rng.randrange(int(P_SMALL)) for _ in range(n)] for _ in range(R)]
        C = [[rng.randrange(1, int(P_SMALL)) for _ in range(len(taps))] for _ in range(m)]
    else:
        raise ValueError(scheme)
    return RC, C


def numeric_forward(x: list, RC, WH, R: int, n: int):
    n = int(n); R = int(R)
    cur = [FIELD(int(v)) for v in x]
    for r in range(R):
        cur = [cur[i] + FIELD(int(RC[r][i])) for i in range(n)]
        cur = [v ** 3 for v in cur]
        cur = list(WH * vector(FIELD, cur))
        cur = cur[1:] + cur[:1]
    return cur


def numeric_finalize(z: list, C, taps: list, m: int, n: int):
    m = int(m); n = int(n)
    out = []
    for i in range(m):
        prod = FIELD(1)
        for j, aj in enumerate(taps):
            idx = (i + int(aj)) % n
            prod = prod * (z[idx] + FIELD(int(C[i][j])))
        out.append(z[i % n] + prod)
    return out


class _Timeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _Timeout()


def run_one(n: int, R: int, m: int, scheme: str, seed: int) -> dict:
    """Set up the system for the (n, R, m, scheme) instance, sample a
    random preimage x*, compute y* forward, fix outputs to y*, and time
    the Groebner-basis computation under a wall-clock cap.
    """
    n = int(n); R = int(R); m = int(m); seed = int(seed)

    # 1. adapt taps to width n
    taps = [int(a) % n for a in TAP_SET_FULL]
    seen = set()
    taps = [a for a in taps if not (a in seen or seen.add(a))]
    if len(taps) < 2:
        taps = list(range(min(3, n)))  # fallback

    RC, C = build_constants(n, R, m, taps, scheme, seed)
    WH = wh_matrix(n)

    # 2. generate a valid preimage and its digest.
    rng = random.Random(int(seed ^ 0xABCDEF))
    x_star = [rng.randrange(int(P_SMALL)) for _ in range(n)]
    z_star = numeric_forward(x_star, RC, WH, R, n)
    y_star = numeric_finalize(z_star, C, taps, m, n)

    # 3. build symbolic polynomial ring.
    var_names = [f"x{i}" for i in range(n)]
    for r in range(1, R + 1):
        for i in range(n):
            var_names.append(f"u{r}_{i}")
    S = PolynomialRing(FIELD, var_names, order="degrevlex")
    x_syms = [S.gen(k) for k in range(n)]
    u_syms = {}
    idx = n
    for r in range(1, R + 1):
        for i in range(n):
            u_syms[(r, i)] = S.gen(idx)
            idx += 1

    # 4. round relations.
    equations = []
    prev = list(x_syms)
    for r in range(1, R + 1):
        cubed = [(prev[i] + S(int(RC[r - 1][i]))) ** 3 for i in range(n)]
        v = []
        for i in range(n):
            expr = S(0)
            for j in range(n):
                coef = WH[i, j]
                if coef != 0:
                    expr += S(int(coef)) * cubed[j]
            v.append(expr)
        # rotation:  u^{(r)}[j] - v[(j + 1) mod n] = 0
        for j in range(n):
            equations.append(u_syms[(r, j)] - v[(j + 1) % n])
        prev = [u_syms[(r, i)] for i in range(n)]

    # 5. output relations fixed to y_star.
    for i in range(m):
        prod = S(1)
        for j, aj in enumerate(taps):
            idx = (i + int(aj)) % n
            prod = prod * (u_syms[(R, idx)] + S(int(C[i][j])))
        equations.append(u_syms[(R, i % n)] + prod - S(int(y_star[i])))

    # 6. compute Groebner basis under wall-clock cap.
    I = Ideal(equations)
    t0 = time.time()
    gb_ok = False; timed_out = False; err = None
    gb_size = -1; max_deg = -1; dim = -1
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(int(TIMEOUT_S))
    try:
        gb = I.groebner_basis()
        elapsed = time.time() - t0
        gb_ok = True
        gb_size = int(len(gb))
        max_deg = int(max((g.total_degree() for g in gb), default=0))
    except _Timeout:
        elapsed = time.time() - t0
        timed_out = True
    except Exception as e:
        elapsed = time.time() - t0
        err = f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    vec_dim = -1
    if gb_ok:
        try:
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(int(TIMEOUT_S))
            dim = int(I.dimension())
        except Exception:
            dim = -1
        finally:
            signal.alarm(0)
        if dim == 0:
            try:
                signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(int(TIMEOUT_S))
                vec_dim = int(I.vector_space_dimension())
            except Exception:
                vec_dim = -1
            finally:
                signal.alarm(0)

    return {
        "n": int(n),
        "R": int(R),
        "m": int(m),
        "scheme": scheme,
        "seed": int(seed),
        "n_variables": int(len(var_names)),
        "n_equations": int(len(equations)),
        "field_prime": int(P_SMALL),
        "timeout_cap_s": int(TIMEOUT_S),
        "solve_time_s": round(float(elapsed), 3),
        "gb_ok": bool(gb_ok),
        "timed_out": bool(timed_out),
        "error": err,
        "gb_size": int(gb_size),
        "max_gb_degree": int(max_deg),
        "krull_dimension": int(dim),
        "vector_space_dimension": int(vec_dim),
    }


def flush_json(results: list):
    out = {
        "scheme": "WideComp-family scaled-down toy sweep",
        "field_prime": int(P_SMALL),
        "per_instance_timeout_s": int(TIMEOUT_S),
        "notes": ("Intermediate round-state variables u^{(r)}_i are introduced "
                  "so that each round contributes n cube relations of degree 3 "
                  "rather than being expanded into a degree-3^R polynomial. "
                  "This is the natural sparse system a Groebner attacker would "
                  "set up.  Comparison of `nums` vs `random` schemes tests "
                  "whether the SHA-256 NUMS constants enable an unexpected "
                  "shortcut; comparison against `zero` gives a degenerate "
                  "baseline that should be dramatically easier."),
        "disclaimer": ("These are TOY sizes.  Results do not imply anything "
                       "quantitative about the published n = 64 instance."),
        "results": results,
    }

    class _IntCoerce(json.JSONEncoder):
        def default(self, o):
            try:
                return int(o)
            except Exception:
                return super().default(o)

    OUT_PATH.write_text(json.dumps(out, indent=2, cls=_IntCoerce))


def main():
    print(f"Small-instance Groebner sanity sweep (p = {int(P_SMALL)}, "
          f"per-instance timeout = {int(TIMEOUT_S)}s)", flush=True)
    print(f"  toy-model interpretation only; NOT security evidence for the")
    print(f"  published n = 64 instance.\n", flush=True)

    sweep = [
        # (n, R, m).  m = n is fully-constrained CICO so the ideal is
        # 0-dimensional and vector_space_dimension counts (Bezout-bounded)
        # solutions.  n = 4 and n = 8 with R up to 4 all complete in
        # sub-second time and give a full nums-vs-random-vs-zero
        # comparison.  n = 16 fully-constrained CICO with R >= 2 has
        # been observed to exceed the 120 s per-instance cap in
        # libSingular; because libSingular's F4 implementation runs
        # native code that does not always yield to Python SIGALRM, we
        # do not include it in the default sweep.  Rerunning with
        # (n, R, m) = (16, 2, 16) is possible for users with a larger
        # time / memory budget by extending the list below.
        (4, 2, 4),
        (4, 3, 4),
        (4, 4, 4),
        (8, 2, 8),
        (8, 3, 8),
        (8, 4, 8),
    ]
    schemes = ["nums", "random", "zero"]
    seed_base = 20250701

    results = []
    for (n, R, m) in sweep:
        for scheme in schemes:
            seed = int(seed_base + int(n) * 1000 + int(R) * 100 + int(m) * 10
                       + (hash(scheme) & 0x7))
            print(f"[n={n}, R={R}, m={m}, scheme={scheme}]  computing GB ...",
                  flush=True)
            try:
                res = run_one(n, R, m, scheme, seed)
            except Exception as e:
                res = {
                    "n": int(n), "R": int(R), "m": int(m), "scheme": scheme,
                    "seed": int(seed), "crash": str(e),
                }
                print(f"    CRASH: {e}", flush=True)
            else:
                if res.get("timed_out"):
                    print(f"    TIMEOUT at {res['solve_time_s']}s (cap {TIMEOUT_S}s)",
                          flush=True)
                elif res.get("gb_ok"):
                    print(f"    solve_time = {res['solve_time_s']}s   "
                          f"gb_size = {res['gb_size']}   "
                          f"max_deg = {res['max_gb_degree']}   "
                          f"dim = {res['krull_dimension']}   "
                          f"n_sol = {res['vector_space_dimension']}",
                          flush=True)
                else:
                    print(f"    FAILED: {res.get('error')}", flush=True)
            results.append(res)
            flush_json(results)  # checkpoint after every instance

    print(f"\nArtifact: {OUT_PATH}", flush=True)


main()
