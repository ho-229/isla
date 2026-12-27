//! Stage 14.0+ confirmatory benchmark suites (`MetaPhasePoolAgent`).
//!
//! Historical Stage 13.0–13.10 suites (`s13_0..s13_10`) are preserved verbatim on read-only
//! archive branch `archive/v2-stage13` (`b3e1b29`); Stage 12.2–12.8 suites are preserved on
//! `archive/v2-stage12` (`16b6d66`).

pub mod s14_0;
pub mod s14_1;

pub(super) use isla_lab::par_map_seeds;

#[allow(dead_code)]
#[inline]
pub(super) fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[allow(dead_code)]
#[inline]
pub(super) fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[allow(dead_code)]
#[inline]
pub(super) fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}
