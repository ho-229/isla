//! Hard architectural invariant verification (`isla-lab verify`) for the Stage 14.0+
//! anonymous multi-hop local predictive-coding core (`MetaPhasePoolAgent`).
//!
//! Historical Stage 13.0–13.10 `UnifiedDynAgent` verification pillars (`verify 6/6`) are
//! preserved verbatim on read-only archive branch `archive/v2-stage13` (`b3e1b29`).

mod meta_phase;

#[inline]
pub(super) fn next_u32(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

pub fn run_verify() -> bool {
    println!("=== ISLA v2 Dynamics (Stage 14.0+) Hard Architectural Invariant Verification ===");
    let ok = meta_phase::check_stage14_0_meta_phase();
    println!(
        "VERIFY SUMMARY: meta_phase={} => {}",
        ok_str(ok),
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn ok_str(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}
