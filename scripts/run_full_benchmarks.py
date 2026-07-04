#!/usr/bin/env python3
"""
Run all WideComp benchmarks (5 runs median) and write summary JSON.
Output: scripts/out/full_benchmark_summary.json
"""
from __future__ import annotations

import json
import re
import subprocess
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = 5
ITER = 2_000_000


def median(vals: list[float]) -> float:
    vals = sorted(vals)
    return vals[len(vals) // 2]


def compile_bench(src: str, out: str) -> None:
    subprocess.run(
        ["gcc", "-O3", "-o", out, src],
        check=True, cwd=str(ROOT),
    )


def run_compress_bench(exe: Path, runs: int) -> dict:
    data: dict[str, list[float]] = {}
    for _ in range(runs):
        proc = subprocess.run([str(exe)], capture_output=True, text=True, cwd=str(ROOT))
        for line in proc.stdout.splitlines():
            m = re.match(r"BENCH key=(\S+) name=\S+ us=([\d.]+)", line)
            if m:
                data.setdefault(m.group(1), []).append(float(m.group(2)))
    stats = {}
    for k, vals in data.items():
        stats[k] = {
            "runs": len(vals),
            "median_us": round(median(vals), 3),
            "min_us": round(min(vals), 3),
            "max_us": round(max(vals), 3),
            "mean_us": round(statistics.mean(vals), 3),
        }
    return stats


def run_ofg_matrix_bench(exe: Path, runs: int) -> dict:
    key_map = {
        "WH-3 squeeze t=16": "wh3_squeeze_t16",
        "WH-3+DEG6 t=16": "widecomp_64_16",
        "WH-4+qOFG t=16": "wh4_qofg_t16",
        "WH-R5 t=16": "wh5_squeeze_t16",
    }
    data: dict[str, list[float]] = {}
    baseline: list[float] = []
    for _ in range(runs):
        proc = subprocess.run([str(exe)], capture_output=True, text=True, cwd=str(ROOT))
        for line in proc.stdout.splitlines():
            if "baseline" in line and "WH-R5" in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == "us" and i > 0:
                        try:
                            baseline.append(float(parts[i - 1]))
                        except ValueError:
                            pass
            for label, key in key_map.items():
                if label in line and "us" in line and "baseline" not in line:
                    parts = line.split()
                    for i, p in enumerate(parts):
                        if p == "us" and i > 0:
                            try:
                                data.setdefault(key, []).append(float(parts[i - 1]))
                            except ValueError:
                                pass
    stats = {}
    for k, vals in data.items():
        stats[k] = {"median_us": round(median(vals), 3), "runs": len(vals)}
    if baseline:
        stats["_wh5_baseline"] = {"median_us": round(median(baseline), 3)}
    if "widecomp_64_16" in stats and "_wh5_baseline" in stats:
        m, b = stats["widecomp_64_16"]["median_us"], stats["_wh5_baseline"]["median_us"]
        stats["internal_speedup_pct"] = round((1 - m / b) * 100, 1)
    return stats


def main():
    compress_exe = ROOT / "bench/bench_compress_64_16"
    ofg_exe = ROOT / "bench/bench_ofg_matrix"
    compile_bench("bench/bench_compress_64_16.c", str(compress_exe))
    compile_bench("bench/bench_ofg_matrix.c", str(ofg_exe))

    print("Running compress_64_16 (%d runs)..." % RUNS)
    compress = run_compress_bench(compress_exe, RUNS)
    print("Running ofg_matrix (%d runs)..." % RUNS)
    ofg = run_ofg_matrix_bench(ofg_exe, RUNS)

    # prefer compress bench for unified harness (same file for external + ablation)
    merged = {**compress}
    for k, v in ofg.items():
        if not k.startswith("_"):
            merged.setdefault(k, v)

    summary = {
        "harness": {
            "cpu": "Intel i7-14700KF",
            "compiler": "gcc -O3",
            "mode": "scalar",
            "iterations": ITER,
            "warmup": 5000,
            "workload": "Merkle compression 64 -> 16",
            "runs": RUNS,
            "primary_binary": "bench/bench_compress_64_16.c",
        },
        "table_a_external_compress": {
            k: merged[k] for k in (
                "poseidon_compress", "poseidon2_compress", "anemoi_compress",
                "griffin_compress", "widecomp_64_16",
            ) if k in merged
        },
        "table_b_ablation": {
            k: merged[k] for k in (
                "wide_mds_r4", "wh3_squeeze_t16", "wh4_qofg_t16",
                "widecomp_64_16", "wh5_squeeze_t16",
            ) if k in merged
        },
        "internal_speedup_pct": ofg.get("internal_speedup_pct"),
        "all_latencies": merged,
    }

    if "widecomp_64_16" in merged and "wh5_squeeze_t16" in merged:
        m = merged["widecomp_64_16"]["median_us"]
        b = merged["wh5_squeeze_t16"]["median_us"]
        summary["internal_speedup_pct"] = round((1 - m / b) * 100, 1)

    out = ROOT / "scripts/out/full_benchmark_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Artifact: {out}")


if __name__ == "__main__":
    main()
