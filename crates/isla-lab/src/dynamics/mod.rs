//! Unified dynamics confirmatory benchmark suites (`Stage 12.2..Stage 12.8`).

pub mod s12_2;
pub mod s12_3;
pub mod s12_4;
pub mod s12_5;
pub mod s12_6;
pub mod s12_7;
pub mod s12_8;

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

#[inline]
pub(super) fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
pub(super) fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

pub(super) fn permute_actions(act_dim: usize, rng: &mut u64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..act_dim).collect();
    for i in (1..act_dim).rev() {
        let j = (rng_u64(rng) as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}
