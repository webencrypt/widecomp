# WideComp / WideHash — Reproducibility Artifact

This archive is the anonymous reproducibility artifact accompanying the
paper *WideComp: A Compression-First Arithmetization-Friendly Hash for
Fixed-Output Field-Vector Workloads*.  Everything a reviewer needs to
re-derive the paper's tables, certificates, and benchmarks is included
here in-place: reference implementations, security-certificate
generators and their frozen JSON outputs, the same-harness performance
drivers, and the Rust driver used for the Plonky3 same-hardware
comparison.

**Nothing in this archive depends on network access.**  All scripts,
constants, and drivers are self-contained.

---

## Contents

```
.
├── README.md                       (this file)
├── CMakeLists.txt                  build recipe for the five C benches
├── include/
│   └── widecomp_published.h        frozen p, RC_r, DEG6 taps and constants
├── bench/                          scalar and AVX2 C drivers (Section 5)
│   ├── bench_afh_compress_vs_sponge.c   Layer A/B/C same-harness (Tables
│   │                                      perf-oneshot, perf-throughput,
│   │                                      samecore)
│   ├── bench_compress_64_16.c           64->16 external-reference /
│   │                                      Anemoi-Jive scalar harness
│   │                                      (Appendix external-bench table)
│   ├── bench_equal_security_modes.c     Layer C same-core equal-security
│   │                                      variant
│   ├── widecomp_montgomery.c            Montgomery-form AVX2 driver
│   │                                      (Table plonky3, WideComp Mont AVX2)
│   ├── widecomp_simd.c                  Solinas-form AVX2 reference driver
│   │                                      (cross-validation only)
│   ├── montgomery_simd.h                Montgomery REDC helpers
│   └── simd_modp.h                      Solinas mod-p SIMD helpers
├── scripts/                        Python / Sage security certificates and
│   │                               reduction utilities (Section 4)
│   ├── ofg_matrix_core.py               reference implementation of
│   │                                      WideComp_{64,16}, NUMS constant
│   │                                      derivation, WideHash IV, and
│   │                                      shared numerical helpers.  All
│   │                                      other Python scripts import from
│   │                                      this module
│   ├── jacobian_rank_cert.py            Proposition prop:jacobian-rank
│   │                                      (Section 4.9): full-rank Jacobian
│   │                                      minor at a seeded base point
│   ├── output_relation_search.py        Proposition
│   │                                      prop:no-low-degree-relation
│   │                                      (Section 4.9): bounded-degree
│   │                                      output-relation non-existence
│   │                                      for q in {2,3,4}
│   ├── small_groebner_experiment.sage   Section 4.9 scaled-down Groebner
│   │                                      sanity sweep (NUMS vs random vs
│   │                                      zero constants, n in {4,8})
│   ├── small_groebner_experiment.sage.py  auto-generated Sage preparse
│   ├── rank_cert_K.py                   Theorem thm:rankK (Section 4.5):
│   │                                      rank(K) = 16 all-lambda
│   │                                      certificate
│   ├── exact_degree_certificate.py      Section 4.4: per-output
│   │                                      deg(y_i) = 162 certificate
│   ├── degree_certificate_n64.py        n = 64 variant of the exact-degree
│   │                                      certificate
│   ├── linear_degree_check.py           auxiliary univariate degree
│   │                                      probe used by the rank
│   │                                      certificate build
│   ├── ofg_matrix_experiment.py         output-kernel low-weight search
│   │                                      (Section 4.6)
│   ├── wh3_deg6_consolidation.py        Table degree-compare row
│   │                                      generation for WH3 + DEG6
│   ├── hash_finalizer_experiment.py     finalizer variant sweep
│   ├── deg5_ofg_experiment.py           DEG5 vs DEG6 visible-degree
│   │                                      comparison (Table
│   │                                      degree-compare)
│   ├── degree_booster_experiment.py     WH-4 + finalizer ablation
│   │                                      (Table degree-compare)
│   ├── wide_trail_bounds.py             Section 4.3 single-trail DP / LP
│   │                                      numerical evaluation
│   ├── avalanche_check.py               Table tab:avalanche
│   ├── toy_deg6_exact.py                Appendix regression test
│   │                                      (n=4, p=7, t=2 toy instance)
│   ├── arithmetization_costs.py         Table tab:r1cs (Section 5.4)
│   ├── equal_security_matched_compare.py  helper used by Layer C
│   ├── generate_widecomp_published_h.py   regenerates
│   │                                      include/widecomp_published.h
│   │                                      from the reference module
│   ├── verify_published_constants.py    artifact-level consistency check
│   │                                      between the C header, the
│   │                                      reference module, and the
│   │                                      published JSON constants
│   ├── run_full_benchmarks.py           orchestrator that re-runs the C
│   │                                      benches (5 runs, medians) and
│   │                                      writes a summary JSON
│   └── out/                             frozen certificate outputs and
│                                          session logs referenced by the
│                                          paper
└── plonky3_bench/                  Rust driver for the same-hardware
    │                               Plonky3 comparison (Table plonky3)
    ├── Cargo.toml
    ├── Cargo.lock
    └── src/main.rs
```

---

## Prerequisites

- Linux (or WSL2) with an x86-64 CPU.  The AVX2 drivers require AVX2;
  the paper's fastest number was taken on an Intel i7-14700KF.
- **CMake** >= 3.10 and **GCC** (or Clang) with AVX2 support
  (`-mavx2 -march=native`).
- **Python** 3.10+ with `sympy` for `exact_degree_certificate.py`;
  every other Python script uses only the standard library.
  Optional: install with `pip install sympy`.
- **SageMath** 9+ (only for `small_groebner_experiment.sage`, which
  drives libSingular).  If Sage is unavailable, skip this experiment
  and consult the frozen `scripts/out/small_groebner_experiment.json`.
- **Rust** stable toolchain (only for `plonky3_bench/`).

---

## Reproducing the paper

### 1. Build the C benches

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
cd ..
```

The build produces five standalone executables in `build/`:

| Executable                        | Paper location                                                                                     |
|-----------------------------------|----------------------------------------------------------------------------------------------------|
| `bench_afh_compress_vs_sponge`    | Layer A/B (Tables `perf-oneshot`, `perf-throughput`) and Layer C (Table `samecore`) same-harness   |
| `bench_compress_64_16`            | Appendix external-reference table (Anemoi-Jive and scalar Poseidon2-style reimplementations)       |
| `bench_equal_security_modes`      | Layer C equal-security ablation                                                                    |
| `widecomp_montgomery`             | Table `plonky3` "WideComp (Mont AVX2)" row                                                         |
| `widecomp_simd`                   | Solinas AVX2 reference; cross-check for the Montgomery driver                                      |

Each binary prints `BENCH key=... us=...` and `RESULT` lines on stdout.
The `run_full_benchmarks.py` orchestrator re-runs them five times each
and reports medians:

```bash
python3 scripts/run_full_benchmarks.py
# -> scripts/out/full_benchmark_summary.json
```

### 2. Regenerate the frozen constants and verify the C header

The published `RC_r`, `c_{i,j}`, and `IV(dom)` values are derived from
per-cell SHA-256 seeds (see the Appendix of the paper).  The full
manifest lives in `scripts/out/published_constants.json` and is
imported by both the C header and the security scripts.

```bash
python3 scripts/generate_widecomp_published_h.py   # regenerates include/widecomp_published.h
python3 scripts/verify_published_constants.py      # asserts C header <-> Python <-> JSON <-> paper samples match
```

`verify_published_constants.py` prints one `PASS` line per check and
exits with status 0 iff every constant table is consistent across the
four sources.

### 3. Re-run the security certificates (Section 4)

Each of the following writes a JSON artifact to `scripts/out/`.  All
runtimes are on a single core of the same i7-14700KF used for the
performance measurements.

```bash
# Section 4.4 -- per-output visible degree deg(y_i) = 162
python3 scripts/exact_degree_certificate.py        # ~30 s
python3 scripts/degree_certificate_n64.py

# Section 4.5 -- all-lambda rank(K) = 16 certificate
python3 scripts/rank_cert_K.py                     # ~1 min
#   -> scripts/out/rank_cert_K.json

# Section 4.6 -- output-kernel low-weight search (structural
# wt<=2 slice + medium-weight random scan)
python3 scripts/ofg_matrix_experiment.py

# Section 4 -- avalanche sanity check
python3 scripts/avalanche_check.py

# Section 4.3 -- single-trail differential and linear numerical bounds
python3 scripts/wide_trail_bounds.py

# Section 4.9 (a) -- Jacobian full-rank certificate
python3 scripts/jacobian_rank_cert.py
#   -> scripts/out/jacobian_rank_cert.json

# Section 4.9 (b) -- bounded low-degree output-relation certificate
# for q in {2, 3, 4}.  Requires sympy; dominated by the q = 4 rank
# computation, ~5-6 minutes total.
python3 scripts/output_relation_search.py
#   -> scripts/out/output_relation_cert.json

# Section 4.9 (c) -- scaled-down Groebner sanity sweep in Sage /
# libSingular.  Compares SHA-256 NUMS constants vs random constants vs
# zero constants across (n, R) in {4, 8} x {2, 3, 4}.  A per-instance
# wall-clock cap (default 120 s) prevents a single hung case from
# blocking the sweep.  If Sage is unavailable, the frozen JSON output
# from a previous run is included below.
sage scripts/small_groebner_experiment.sage
#   -> scripts/out/small_groebner_experiment.json

# Appendix toy-model regression check (n = 4, p = 7, t = 2)
python3 scripts/toy_deg6_exact.py
```

Together these produce the certificates cited in Sections 4.3-4.9 of
the paper.  Every script also prints a human-readable summary on
stdout.

### 4. Section 5.4 arithmetization costs (R1CS / Plonkish)

```bash
python3 scripts/arithmetization_costs.py
```

Derives the Table `r1cs` counts (R1CS multiplication constraints and
Plonkish rows with a cube custom gate) directly from the reference
module.

### 5. Rebuild the Plonky3 same-hardware comparison

```bash
cd plonky3_bench
cargo run --release
```

The Rust driver measures `permute_mut` for the default Plonky3
Poseidon2 permutation over KoalaBear (width 16) and prints one line
per iteration count.  The full six-row table in Table `plonky3` of the
paper was produced by re-running the same driver against Plonky3's
BabyBear, KoalaBear, and Mersenne31 configurations; see
`scripts/out/plonky3_poseidon2_i7_14700kf.log` for the exact session
log.

---

## Frozen outputs

`scripts/out/` contains the raw JSON and log files that were the input
to every number in the paper:

- `published_constants.json` -- the frozen NUMS constants manifest
- `published_constants_check.json` -- the verifier's per-field report
- `jacobian_rank_cert.json`, `output_relation_cert.json`,
  `small_groebner_experiment.json` -- Section 4.9 certificates
- `rank_cert_K.json`, `exact_degree_certificate.json`,
  `degree_certificate_n64.json`, `linear_degree_check.json` -- degree
  and rank certificates
- `avalanche_check.json`, `wide_trail_bounds.json`,
  `toy_deg6_exact.json` -- avalanche, trail, and toy-model checks
- `deg5_ofg_experiment.json`, `degree_booster_experiment.json`,
  `hash_finalizer_experiment.json`, `wh3_deg6_consolidation.json`,
  `ofg_matrix_experiment.json` -- Table `degree-compare` and Section
  4.6 supporting data
- `afh_compress_vs_sponge.{json,log}`, `equal_security_matched_compare.json`,
  `full_benchmark_summary.json` -- Section 5 same-harness Layer A/B/C
  measurements
- `compress_64_16_with_jive.log` -- Appendix external-bench session
- `plonky3_poseidon2_i7_14700kf.log`, `plonky3_final_simd_session.log`,
  `widecomp_bench_alongside_plonky3.log`,
  `widecomp_final_simd_session.log` -- Table `plonky3` session logs
- `widecomp_montgomery_rerun.json`, `widecomp_montgomery_v1.log`,
  `widecomp_simd_v{1,2,3}.log` -- WideComp AVX2 driver measurement
  logs

Every JSON is human-readable and dated by the modification time of
its parent script.

---

## Notes for reviewers

- The published field is `p = 2^{31} - 2^{24} + 1`, the same
  KoalaBear prime that Plonky3 uses.  The header
  `include/widecomp_published.h` is auto-generated from
  `scripts/ofg_matrix_core.py`; re-running
  `generate_widecomp_published_h.py` after any edit of the reference
  module is sufficient to keep the two in sync.
- All security-certificate scripts are deterministic given the
  published constants and the seed set frozen in
  `ofg_matrix_core.py`.  Reviewer-side re-runs should produce
  byte-identical JSON up to floating-point-free integer fields; the
  wall-clock and memory statistics reported by
  `small_groebner_experiment.sage` will of course vary.
- No benchmark result reported in the paper depends on the presence of
  the compiled binaries: the same-hardware numbers were obtained by
  running the four Layer A/B/C plus Montgomery drivers on the target
  machine, and the Plonky3 numbers by re-running the Rust driver on
  the same machine with three Plonky3 field configurations.
