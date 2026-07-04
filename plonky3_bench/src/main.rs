//! Tier C / Phase C3: native-latency benchmark of the *real* Plonky3
//! Poseidon2 over KoalaBear (width 16, RF=8, RP=20), as the reference
//! Poseidon2 baseline against which WISP-p Tier C (R=4) must be measured.
//!
//! Usage:  cargo run --release [LOOPS]
//! Default LOOPS = 200 000.
//!
//! Output is timing of `permute_mut` per call and a summary that can be
//! pasted directly into the paper's Section 6 table.
//!
//! Note: WISP-p hashes a 256-bit message via a sponge; for an apples-to-
//! apples permutation comparison we measure the ONE permutation call that
//! drives both designs (Poseidon2 width-16 vs WISP-p Tier C N=64).

use std::time::Instant;

use p3_field::PrimeCharacteristicRing;
use p3_koala_bear::{KoalaBear, default_koalabear_poseidon2_16};
use p3_symmetric::Permutation;

fn main() {
    let loops: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);

    let perm = default_koalabear_poseidon2_16();
    let mut state: [KoalaBear; 16] = std::array::from_fn(|i| KoalaBear::from_u32(i as u32 + 1));

    // Warm-up to avoid measuring branch predictor / page-fault noise.
    for _ in 0..1_000 {
        perm.permute_mut(&mut state);
    }

    let t0 = Instant::now();
    for _ in 0..loops {
        perm.permute_mut(&mut state);
    }
    let elapsed = t0.elapsed();

    let total_ns = elapsed.as_nanos() as f64;
    let per_call_ns = total_ns / loops as f64;
    let per_call_us = per_call_ns / 1000.0;

    println!("=================================================================");
    println!("  Plonky3 Poseidon2-KoalaBear width=16 native-latency benchmark");
    println!("  RF = 8  (4 + 4),   RP = 20,  S-box: x^3");
    println!("  Plonky3 v0.5 (the official Poseidon2 reference)");
    println!("=================================================================");
    println!();
    println!("  Loops              : {}", loops);
    println!("  Total wall-time    : {:.3} ms", total_ns / 1e6);
    println!("  Per permutation    : {:.3} us  ({:.1} ns)", per_call_us, per_call_ns);
    println!();
    println!("  Final state[0..4]  : {:?}", &state[0..4]);
    println!();
    println!("=================================================================");
    println!("  HEADLINE  (paste into paper Section 6, Plonky3 Poseidon2 cell)");
    println!("=================================================================");
    println!("  Plonky3 Poseidon2 KoalaBear (w=16, native): {:.3} us / call",
             per_call_us);
    println!("=================================================================");
}
