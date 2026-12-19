//! Hard architectural invariant verification (`isla-lab verify`) for the unified dynamics core.

mod credit_cal;
mod dynamics;
mod takeover;

#[inline]
pub(super) fn next_u32(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

pub fn run_verify() -> bool {
    println!("=== ISLA v2 Dynamics Hard Architectural Invariant Verification ===");
    let c122 = dynamics::check_stage12_2_unified();
    let c123 = dynamics::check_stage12_3_second_order();
    let c124 = dynamics::check_stage12_4_selection_pressure();
    let c125 = dynamics::check_stage12_5_coverage_and_fixes();
    let c126 = dynamics::check_stage12_6_plasticity_memory();
    let c127 = takeover::check_stage12_7_takeover_credit();
    let c128 = credit_cal::check_stage12_8_credit_calibration();
    let all = c122 && c123 && c124 && c125 && c126 && c127 && c128;
    println!(
        "VERIFY SUMMARY: stage12_2_unified={} stage12_3_second_order={} stage12_4_selection_pressure={} stage12_5_coverage_fixes={} stage12_6_plasticity_memory={} stage12_7_takeover_credit={} stage12_8_credit_calibration={} => {}",
        ok_str(c122),
        ok_str(c123),
        ok_str(c124),
        ok_str(c125),
        ok_str(c126),
        ok_str(c127),
        ok_str(c128),
        if all { "PASS" } else { "FAIL" }
    );
    all
}

fn ok_str(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}
