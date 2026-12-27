//! Unified dynamics confirmatory benchmark suites (`Stage 13.0+`).
//!
//! Historical Stage 12.2–12.8 suites are preserved verbatim on branch `archive/v2-stage12` (`16b6d66`).

pub mod s13_0;
pub mod s13_1;
pub mod s13_10;
pub mod s13_2;
pub mod s13_4;
pub mod s13_5;
pub mod s13_6;
pub mod s13_7;
pub mod s13_8;
pub mod s13_9;
pub mod s14_0;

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
