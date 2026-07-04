"""
Arithmetization Cost Comparison: WISP-p vs Poseidon

Computes ZKP constraint costs under three frameworks:
  1. R1CS                          (degree-2 gates)
  2. PLONKish (degree-2 only)      (no custom gate)
  3. PLONKish + custom gate        (cube-3 for WISP-p, deg-5 for Poseidon)

WISP-p uses the cube map y = x^3 over the 31-bit NTT-friendly prime
F_{2130706433} (KoalaBear) where gcd(3, p-1) = 1.  Poseidon uses x^5
over the same field for the controlled comparison.
"""

print("=" * 76)
print("  Arithmetization Cost Comparison: WISP-p (cube) vs Poseidon (x^5)")
print("  Field: F_{2130706433}  (KoalaBear, gcd(3, p-1) = 1)")
print("  Security target: 128 bits")
print("=" * 76)

# ----- parameters -----------------------------------------------------
N_WISP = 64
R_WISP_BF = 5   # WISP-Butterfly (WH linear layer, cube S-box)
RATE_WISP = 32

N_POS = 64       # Poseidon at same width for controlled comparison
R_F_POS = 8
R_P_POS = 40
RATE_POS = 32

N_POS_NAT = 12
R_F_POS_NAT = 8
R_P_POS_NAT = 57
RATE_POS_NAT = 4

# ----- S-box gate cost table -----------------------------------------
# x^5 (Poseidon)
#   R1CS:                t = x^2;  y = t^2 * x   => 3 constraints
#   PLONKish (deg-2):    same                    => 3 gates
#   Custom gate (deg-5): single gate row         => 1 gate
#
# x^3 (WISP-p, cube map)
#   R1CS:                t = x*x;  y = t*x       => 2 constraints
#   PLONKish (deg-2):    same                    => 2 gates
#   Custom gate (deg-3): single gate row         => 1 gate

SBOX_COST = {
    "x^5 (R1CS)":          3,
    "x^5 (PLONK-deg2)":    3,
    "x^5 (Custom-deg5)":   1,
    "x^3 (R1CS)":          2,
    "x^3 (PLONK-deg2)":    2,
    "x^3 (Custom-deg3)":   1,
}

print("\n--- S-box gate cost (per S-box invocation) ---\n")
for name, cost in SBOX_COST.items():
    print(f"  {name:<25}: {cost} multiplication gate(s)")

# ----- total nonlinear gate count -----------------------------------
print("\n--- Total nonlinear gates per permutation ---\n")
print(f"  {'Config':<46} | {'S-boxes':>8} | {'Gates':>6} | {'Gates/elem':>11}")
print("  " + "-" * 80)


def compute_wisp(N, R, rate, sbox_cost):
    sb = R * N
    g = sb * sbox_cost
    return sb, g, g / rate


def compute_poseidon(N, Rf, Rp, rate, full_cost, partial_cost):
    sb_full = Rf * N
    sb_partial = Rp * 1
    sb_total = sb_full + sb_partial
    g_total = sb_full * full_cost + sb_partial * partial_cost
    return sb_total, g_total, g_total / rate


sb, g, gpe = compute_wisp(N_WISP, R_WISP_BF, RATE_WISP, 2)
print(f"  {'WISP-p (N=64, R=5) -- R1CS / PLONK-deg2':<46} | {sb:>8} | {g:>6} | {gpe:>11.1f}")

sb, g, gpe = compute_wisp(N_WISP, R_WISP_BF, RATE_WISP, 1)
print(f"  {'WISP-p (N=64, R=5) -- Custom deg-3':<46} | {sb:>8} | {g:>6} | {gpe:>11.1f}")

sb, g, gpe = compute_poseidon(N_POS, R_F_POS, R_P_POS, RATE_POS, 3, 3)
print(f"  {'Poseidon (N=64, 8F+40P) -- R1CS':<46} | {sb:>8} | {g:>6} | {gpe:>11.1f}")

sb, g, gpe = compute_poseidon(N_POS, R_F_POS, R_P_POS, RATE_POS, 1, 1)
print(f"  {'Poseidon (N=64, 8F+40P) -- Custom deg-5':<46} | {sb:>8} | {g:>6} | {gpe:>11.1f}")

sb, g, gpe = compute_poseidon(N_POS_NAT, R_F_POS_NAT, R_P_POS_NAT, RATE_POS_NAT, 3, 3)
print(f"  {'Poseidon (N=12, 8F+57P) -- R1CS':<46} | {sb:>8} | {g:>6} | {gpe:>11.1f}")

sb, g, gpe = compute_poseidon(N_POS_NAT, R_F_POS_NAT, R_P_POS_NAT, RATE_POS_NAT, 1, 1)
print(f"  {'Poseidon (N=12, 8F+57P) -- Custom deg-5':<46} | {sb:>8} | {g:>6} | {gpe:>11.1f}")

# ----- trace depth (sequential rounds) ------------------------------
print("\n--- Trace depth (sequential round count) ---")
print("  In STARK/FRI the trace HEIGHT (rows) dominates proof size.\n")

trace_wisp_bf = R_WISP_BF
trace_pos64 = R_F_POS + R_P_POS
trace_pos12 = R_F_POS_NAT + R_P_POS_NAT

print(f"  WISP-p   (N=64, R=5):          {trace_wisp_bf:>3} sequential rounds")
print(f"  Poseidon (N=64, 8F+40P):       {trace_pos64:>3} sequential rounds")
print(f"  Poseidon (N=12, 8F+57P):       {trace_pos12:>3} sequential rounds")
print(f"\n  WISP-p trace is {trace_pos64/trace_wisp_bf:.1f}x shallower than Poseidon-64,")
print(f"  and {trace_pos12/trace_wisp_bf:.1f}x shallower than Poseidon-12.")

# ----- per-element gates summary ------------------------------------
print("\n--- Per-element throughput (R1CS / PLONK-deg2 gates per element) ---\n")

wisp_bf_gpe_r1cs   = (R_WISP_BF * N_WISP * 2) / RATE_WISP
wisp_bf_gpe_custom = (R_WISP_BF * N_WISP * 1) / RATE_WISP
pos64_gpe          = (R_F_POS * N_POS * 3 + R_P_POS * 1 * 3) / RATE_POS
pos64_gpe_custom   = (R_F_POS * N_POS + R_P_POS * 1) / RATE_POS
pos12_gpe          = (R_F_POS_NAT * N_POS_NAT * 3 + R_P_POS_NAT * 1 * 3) / RATE_POS_NAT
pos12_gpe_custom   = (R_F_POS_NAT * N_POS_NAT + R_P_POS_NAT * 1) / RATE_POS_NAT

print(f"  WISP-p   (R1CS):                       {wisp_bf_gpe_r1cs:>6.1f} gates/elem")
print(f"  WISP-p   (custom deg-3):               {wisp_bf_gpe_custom:>6.1f} gates/elem")
print(f"  Poseidon (R1CS, N=64):                 {pos64_gpe:>6.1f} gates/elem")
print(f"  Poseidon (custom deg-5, N=64):         {pos64_gpe_custom:>6.1f} gates/elem")
print(f"  Poseidon (R1CS, N=12):                 {pos12_gpe:>6.1f} gates/elem")
print(f"  Poseidon (custom deg-5, N=12):         {pos12_gpe_custom:>6.1f} gates/elem")

print()
print(f"  WISP-p (R1CS)   is {pos64_gpe / wisp_bf_gpe_r1cs:.1f}x more gate-efficient than Poseidon-64 (R1CS).")
print(f"  WISP-p (custom) is {pos64_gpe_custom / wisp_bf_gpe_custom:.1f}x more gate-efficient than Poseidon-64 (custom).")
print(f"  Both rest on the cube S-box's 1-gate custom-deg-3 arithmetization.")

# ----- MDS / WH linear-layer scalar mul count ------------------------
print("\n--- Linear layer scalar multiplications ---")
print("  These are LINEAR ops: zero R1CS/AIR cost, but they appear in the")
print("  native execution profile and in custom-gate ladders.\n")

mds_pos64_opt = R_F_POS * N_POS * N_POS + R_P_POS * 2 * N_POS
mds_pos12_opt = R_F_POS_NAT * N_POS_NAT * N_POS_NAT + R_P_POS_NAT * 2 * N_POS_NAT
wh_adds       = R_WISP_BF * 2 * N_WISP * 6  # 6 stages, 2*N add/sub per stage

print(f"  WISP-p (N=64, R=5, WH butterfly):       0 muls   "
      f"({wh_adds} additions/subtractions only)")
print(f"  Poseidon-64 (sparse partial layer):     {mds_pos64_opt:,} scalar muls")
print(f"  Poseidon-12 (sparse partial layer):     {mds_pos12_opt:,} scalar muls")

print(f"""
  WISP-p's WH butterfly costs ZERO field multiplications in the linear
  layer; Poseidon-64 needs {mds_pos64_opt:,} for its MDS routing.
""")

# ----- MPCitH per-S-box accounting -----------------------------------
print("--- MPCitH (FAEST cost model) ---")
print("  Linear layers are FREE in additive-share MPCitH.  Only nonlinear")
print("  gates (S-boxes / inversions) contribute to signature size.\n")

wisp8_inversions  = 32 * 4   # WISP-8: 32 S-boxes/round (k=2 NL lanes), R=4
aes128_inversions = 200       # 10 rounds * 16 S-boxes + 40 key-schedule

def faest_kb(n_inv):
    return (1500 + n_inv * 15) / 1024.0

print(f"  WISP-8:   {wisp8_inversions} inversions  ->  ~{faest_kb(wisp8_inversions):.2f} KB (FAEST)")
print(f"  AES-128:  {aes128_inversions} inversions  ->  ~{faest_kb(aes128_inversions):.2f} KB (FAEST)")
print(f"  Linear-layer overhead: 0 bytes (additive-share MPCitH).")

print()
print("=" * 76)
print("  Table data ready (paper Section 5 / Table 4).")
print("=" * 76)
