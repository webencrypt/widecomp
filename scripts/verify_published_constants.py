#!/usr/bin/env python3
"""
Artifact-level consistency check for the published WideComp / WideHash instance.

Verifies that RC_r, c_{i,a}, A, p, R, t, n are aligned across:
  - ofg_matrix_core.py (reference)
  - include/widecomp_published.h (generated)
  - security scripts / JSON artifacts
  - samplepaper.tex frozen-parameter samples

Exit code 0 = all checks pass.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ofg_matrix_core import (  # noqa: E402
    P,
    N,
    DEG6_A,
    CTAB_DEG6_16,
    nums_rc,
    wisp_perm,
    deg_extract,
)

R_CORE = 3
T_OUT = 16
TAP_EXPECTED = [0, 7, 19, 31, 43, 55]
PAPER_RC0_FIRST4 = [1408624204, 782575056, 671004339, 1775475130]
PAPER_C0_ROW = [1003946735, 674821723, 1090207001, 1400368365, 1455210989, 1341876220]


def check(name: str, ok: bool, detail: str = "") -> bool:
    mark = "PASS" if ok else "FAIL"
    msg = f"  [{mark}] {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    return ok


def strip_c_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def parse_header_uints(path: Path) -> dict:
    text = strip_c_comments(path.read_text())
    out: dict = {}

    m = re.search(r"#define WCP_P_MOD\s+(\d+)u", text)
    out["p"] = int(m.group(1)) if m else None

    m = re.search(r"static const int WCP_DEG6_A\[6\] = \{([^}]+)\}", text)
    out["A"] = [int(x.strip()) for x in m.group(1).split(",")] if m else None

    rc_block = re.search(
        r"static const uint32_t WCP_RC\[(\d+)\]\[64\] = \{(.*)\};\s*\n\s*static const uint32_t WCP_CTAB",
        text,
        re.S,
    )
    if rc_block:
        rc_rounds = int(rc_block.group(1))
        rc_vals = [int(x) for x in re.findall(r"\b(\d+)\b", rc_block.group(2))]
        out["RC"] = [rc_vals[i * N : (i + 1) * N] for i in range(rc_rounds)] if len(rc_vals) >= rc_rounds * N else None
    else:
        out["RC"] = None

    ctab_block = re.search(
        r"static const uint32_t WCP_CTAB_DEG6\[16\]\[6\] = \{(.*)\};\s*\n\s*#endif",
        text,
        re.S,
    )
    c_vals = [int(x) for x in re.findall(r"\b(\d{6,10})\b", ctab_block.group(1))] if ctab_block else []
    out["ctab"] = [c_vals[i * 6 : (i + 1) * 6] for i in range(T_OUT)] if len(c_vals) >= T_OUT * 6 else None
    return out


def recompute_degree_cert(base_seed: int = 1234567) -> tuple[int, int]:
    import random

    rng = random.Random(base_seed)
    b = [rng.randint(1, P - 1) for _ in range(N)]

    def y_i_at(j: int, t: int, i: int) -> int:
        x = list(b)
        x[j] = (x[j] + t) % P
        z = wisp_perm(x, R_CORE, P)
        y = deg_extract(z, T_OUT, DEG6_A, CTAB_DEG6_16, P)
        return y[i]

    def fd(seq, order):
        cur = list(seq)
        for _ in range(order):
            cur = [(cur[k + 1] - cur[k]) % P for k in range(len(cur) - 1)]
        return cur

    TARGET = 162
    SAMPLES = TARGET + 3
    const = y_i_at(0, 0, 0)
    seq = [y_i_at(0, t, 0) for t in range(SAMPLES)]
    d162 = fd(seq, TARGET)
    return d162[0], const


def main() -> int:
    print("WideComp published-constants consistency check\n")
    all_ok = True

    rc_py = [nums_rc(r) for r in range(R_CORE)]

    all_ok &= check("p = 2^31 - 2^24 + 1", P == 2**31 - 2**24 + 1)
    all_ok &= check("n = 64", N == 64)
    all_ok &= check("t = 16", T_OUT == 16)
    all_ok &= check("R = 3", R_CORE == 3)
    all_ok &= check("tap set A", DEG6_A == TAP_EXPECTED, str(DEG6_A))
    all_ok &= check("gcd(3, p-1) = 1", __import__("math").gcd(3, P - 1) == 1)

    all_ok &= check("paper RC_0[0..3]", rc_py[0][:4] == PAPER_RC0_FIRST4)
    all_ok &= check("paper c_{0,*}", CTAB_DEG6_16[0] == PAPER_C0_ROW)

    h_path = ROOT / "include" / "widecomp_published.h"
    if not h_path.exists():
        all_ok &= check("include/widecomp_published.h exists", False, "run generate_widecomp_published_h.py")
    else:
        hp = parse_header_uints(h_path)
        all_ok &= check("header p", hp["p"] == P)
        all_ok &= check("header tap set", hp["A"] == TAP_EXPECTED)
        all_ok &= check("header RC_r", hp["RC"][:R_CORE] == rc_py)
        all_ok &= check("header ctab", hp["ctab"] == CTAB_DEG6_16)

    manifest = ROOT / "scripts/out/published_constants.json"
    if manifest.exists():
        man = json.loads(manifest.read_text())
        all_ok &= check("manifest RC_0_first4", man.get("RC_0_first4") == PAPER_RC0_FIRST4)
        all_ok &= check("manifest c_0_row", man.get("c_0_row") == PAPER_C0_ROW)
        all_ok &= check("manifest tap set", man.get("tap_set_A") == TAP_EXPECTED)
    else:
        all_ok &= check("published_constants.json", False, "missing")

    deg_json = ROOT / "scripts/out/degree_certificate_n64.json"
    if deg_json.exists():
        dj = json.loads(deg_json.read_text())
        all_ok &= check("degree cert 16/16", dj.get("all_certified") is True)
        bh = dj["certificates"][0]["base_hash"]
        all_ok &= check("degree cert base_hash", bh == "df7095fc844d20be", bh)
        lc = dj["certificates"][0]["leading_const_at_162"]
        all_ok &= check("degree cert y_0 leading const", lc == 631125213, str(lc))
    else:
        all_ok &= check("degree_certificate_n64.json", False, "missing")

    rank_json = ROOT / "scripts/out/rank_cert_K.json"
    if rank_json.exists():
        rj = json.loads(rank_json.read_text())
        all_ok &= check("rank(K) = 16", rj.get("rank_K_mod_p") == 16)
        all_ok &= check("rank cert base_hash", rj.get("base_hash") == "df7095fc844d20be")
    else:
        all_ok &= check("rank_cert_K.json", False, "missing")

    kernel_json = ROOT / "scripts/out/wh3_deg6_consolidation.json"
    if kernel_json.exists():
        kj = json.loads(kernel_json.read_text())
        spec = kj.get("specification", kj.get("A_specification", {}))
        if not spec:
            spec = kj.get("A_formal_specification", {})
        fin = spec.get("finalizer", {}) if spec else {}
        all_ok &= check(
            "kernel search uses DEG6 tap set",
            fin.get("tap_set_A") == TAP_EXPECTED or spec.get("finalizer", {}).get("tap_set_A") == TAP_EXPECTED
            if spec
            else kj.get("scheme", "").startswith("WideComp"),
            "inspect wh3_deg6_consolidation.json",
        )
        # grand total from kernel table
        results = kj.get("D_kernel_search", kj.get("kernel_search", {}))
        if isinstance(results, dict):
            total = results.get("grand_total_trials") or results.get("total_trials")
            if total:
                all_ok &= check("kernel search trials", total == 65160, str(total))
    else:
        all_ok &= check("wh3_deg6_consolidation.json", False, "missing")

    lin_json = ROOT / "scripts/out/linear_degree_check.json"
    if lin_json.exists():
        lj = json.loads(lin_json.read_text())
        all_ok &= check(
            "linear check all deg 162",
            lj.get("all_lambda_have_multivariate_degree_162") is True
            or lj.get("all_multivariate_degree_162") is True,
        )
    else:
        all_ok &= check("linear_degree_check.json", False, "missing")

    # Recompute one degree witness live
    lc_re, _ = recompute_degree_cert()
    all_ok &= check("live recompute y_0 leading const", lc_re == 631125213, str(lc_re))

    # Detect stale LCG bench constants if header differs
    bench_files = [
        ROOT / "bench" / "bench_compress_64_16.c",
        ROOT / "bench" / "bench_afh_compress_vs_sponge.c",
        ROOT / "bench" / "widecomp_montgomery.c",
        ROOT / "bench" / "widecomp_simd.c",
    ]
    for bench_c in bench_files:
        if bench_c.exists() and h_path.exists():
            text = bench_c.read_text()
            uses_published = "widecomp_published.h" in text
            uses_lcg = "1664525u" in text
            all_ok &= check(
                f"{bench_c.name} uses published header",
                uses_published and not uses_lcg,
            )

    print()
    if all_ok:
        print("All consistency checks PASSED.")
        out = ROOT / "scripts/out/published_constants_check.json"
        out.write_text(
            json.dumps(
                {
                    "status": "PASS",
                    "p": P,
                    "n": N,
                    "t": T_OUT,
                    "R": R_CORE,
                    "tap_set_A": TAP_EXPECTED,
                    "RC_0_first4": rc_py[0][:4],
                    "c_0_row": CTAB_DEG6_16[0],
                    "note": "IV/domain tag affects WideHash mode only; not used in WideComp primitive certificates.",
                },
                indent=2,
            )
        )
        print(f"Report: {out}")
        return 0

    print("Some checks FAILED — see details above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
