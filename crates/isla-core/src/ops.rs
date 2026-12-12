//! Shared internal math, RNG, validation, and sparse top-k projection primitives
//! reused across `isla-core` and `isla-embodied`.

use crate::{CoreError, Mode};

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn brier_scaled(p: f32, y: f32) -> f32 {
    (2.0 * (p - y).powi(2)).min(1.0)
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(0, |(i, _)| i)
}

#[inline]
pub fn sm_unit(s: &mut u64) -> f32 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (*s ^ (*s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16_777_216.0)
}

#[inline]
pub fn check_bin(cells: &[u8]) -> Result<(), CoreError> {
    cells
        .iter()
        .enumerate()
        .find(|&(_, &v)| v > 1)
        .map_or(Ok(()), |(index, &value)| {
            Err(CoreError::NonBinaryCell { index, value })
        })
}

#[inline]
pub fn val_bin_obs(obs: &[u8], expected: usize) -> Result<(), CoreError> {
    if obs.len() != expected {
        Err(CoreError::LengthMismatch {
            expected,
            got: obs.len(),
        })
    } else {
        check_bin(obs)
    }
}

#[inline]
pub fn val_act_id(action: u16, num_actions: u16) -> Result<(), CoreError> {
    if action >= num_actions {
        Err(CoreError::InvalidAction {
            action,
            num_actions,
        })
    } else {
        Ok(())
    }
}

pub fn sparse_topk_ed(
    w_in: &[f32],
    x: &[u8],
    h: usize,
    d: usize,
    k: usize,
    mode: Mode,
    ed: bool,
) -> Vec<(usize, f32)> {
    sparse_topk_inner(w_in, None, x, h, d, k, mode, false, ed)
}

pub fn sparse_topk_theta(
    w_in: &[f32],
    theta: &[f32],
    x: &[u8],
    h: usize,
    d: usize,
    k: usize,
    mode: Mode,
    ed: bool,
) -> Vec<(usize, f32)> {
    sparse_topk_inner(w_in, Some(theta), x, h, d, k, mode, false, ed)
}

pub fn sparse_topk_inner(
    w_in: &[f32],
    theta: Option<&[f32]>,
    x: &[u8],
    h: usize,
    d: usize,
    k: usize,
    mode: Mode,
    ei_balanced: bool,
    ed: bool,
) -> Vec<(usize, f32)> {
    let (mut act_idx, mut n_act, mut extra) = ([0usize; 64], 0usize, Vec::new());
    let ones = if ed {
        for (i, &b) in x.iter().enumerate() {
            if b != 0 {
                if n_act < 64 {
                    act_idx[n_act] = i;
                    n_act += 1;
                } else {
                    extra.push(i);
                }
            }
        }
        n_act + extra.len()
    } else {
        x.iter().map(|&b| usize::from(b != 0)).sum()
    };
    if ones == 0 {
        return Vec::new();
    }
    let (inv, mut best) = (1.0 / (ones as f32).sqrt(), Vec::with_capacity(k));
    let better =
        |a: (usize, f32, f32), b: (usize, f32, f32)| a.1 > b.1 || (a.1 == b.1 && a.0 < b.0);
    for j in 0..h {
        let row = j * d;
        let acc: f32 = if ed {
            let mut a = 0.0f32;
            for &i in &act_idx[..n_act] {
                a += w_in[row + i];
            }
            for &i in &extra {
                a += w_in[row + i];
            }
            a
        } else {
            x.iter()
                .enumerate()
                .filter(|&(_, &b)| b != 0)
                .map(|(i, _)| w_in[row + i])
                .sum()
        };
        let raw = if ei_balanced {
            1.0 - (acc * inv).abs()
        } else {
            acc * inv
        };
        let sel = theta.map_or(raw, |th| raw - th[j]);
        let c = (j, sel, raw);
        if best.len() < k {
            best.push(c);
        } else if better(c, best[k - 1]) {
            best[k - 1] = c;
        } else {
            continue;
        }
        let mut p = best.len() - 1;
        while p > 0 && better(best[p], best[p - 1]) {
            best.swap(p, p - 1);
            p -= 1;
        }
    }
    best.into_iter()
        .map(|(j, _, raw)| {
            (
                j,
                if mode == Mode::SpikingBinary {
                    1.0
                } else {
                    sigmoid(raw)
                },
            )
        })
        .collect()
}
