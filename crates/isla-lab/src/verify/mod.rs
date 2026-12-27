//! Hard architectural invariant verification (`isla-lab verify`) for the unified 4-pillar
//! Stage 13.0 dynamical core, takeover controller, credit self-calibrator, and Stage 14.0
//! anonymous multi-hop local predictive-coding core (`MetaPhasePoolAgent`).

mod core_dyn;
mod credit_cal;
mod meta_phase;
mod takeover;

#[inline]
pub(super) fn next_u32(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

pub fn run_verify() -> bool {
    println!(
        "=== ISLA v2 Dynamics (Stage 13.0–14.0) Hard Architectural Invariant Verification ==="
    );
    let c1 = core_dyn::check_coordinate_and_rollout();
    let c2 = core_dyn::check_equation_conservation_and_triple();
    let c3 = core_dyn::check_epistemic_and_wn_silence();
    let c4 = core_dyn::check_plasticity_invariants();
    let c5 = takeover::check_stage12_7_takeover_credit();
    let c6 = credit_cal::check_stage12_8_credit_calibration();
    let c7 = meta_phase::check_stage14_0_meta_phase();
    let all = c1 && c2 && c3 && c4 && c5 && c6 && c7;
    println!(
        "VERIFY SUMMARY: coord_rollout={} eq_cons_triple={} epistemic_wn={} plasticity={} takeover={} credit_cal={} meta_phase={} => {}",
        ok_str(c1),
        ok_str(c2),
        ok_str(c3),
        ok_str(c4),
        ok_str(c5),
        ok_str(c6),
        ok_str(c7),
        if all { "PASS" } else { "FAIL" }
    );
    all
}

fn ok_str(b: bool) -> &'static str {
    if b { "PASS" } else { "FAIL" }
}
