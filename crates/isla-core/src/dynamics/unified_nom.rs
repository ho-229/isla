//! Acyclic leaf helper module for `UnifiedDynAgent`:
//! local experience ring buffer frames (multi-channel error vectors, ring-rotation invariant),
//! signed source evaluation with monotonic observation envelope scaling, canonical keys, and
//! two-stage replay of ordinary candidate wires for prospective nomination.

use serde::{Deserialize, Serialize};

use super::{SignedSrc, Src};

pub(super) const HIST_LEN: usize = 256;

#[inline]
pub(super) fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
pub(super) fn next_f64(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
pub(super) fn next_usize(state: &mut u64, bound: usize) -> usize {
    if bound <= 1 {
        0
    } else {
        (next_u64(state) as usize) % bound
    }
}

pub(super) fn canonical_tuple(
    mut j: SignedSrc,
    mut k: SignedSrc,
    l: SignedSrc,
    alpha: f64,
) -> (SignedSrc, SignedSrc, SignedSrc, u64) {
    if j.neg && k.neg {
        j.neg = false;
        k.neg = false;
    }
    if j > k {
        std::mem::swap(&mut j, &mut k);
    }
    (j, k, l, alpha.to_bits())
}

#[inline]
pub(super) fn lookup_state(states: &[(u64, f64)], id: u64) -> f64 {
    states
        .iter()
        .find(|(uid, _)| *uid == id)
        .map_or(0.0, |(_, v)| *v)
}

#[inline]
pub(super) fn eval_signed(
    s: SignedSrc,
    obs: &[f64],
    obs_scales: &[f64],
    prev_act: Option<usize>,
    outcome: f64,
    states: &[(u64, f64)],
) -> f64 {
    let raw = match s.src {
        Src::ConstOne => 1.0,
        Src::Obs(idx) => {
            let v = obs.get(idx).copied().unwrap_or(0.0);
            let sc = obs_scales.get(idx).copied().unwrap_or(1.0).max(1.0);
            (v / sc).clamp(-1.0, 1.0)
        }
        Src::Act(a) => match prev_act {
            Some(pa) if pa == a => 1.0,
            Some(_) => -1.0,
            None => 0.0,
        },
        Src::Unit(id) => lookup_state(states, id),
        Src::Outcome => outcome,
    };
    if s.neg { -raw } else { raw }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct HistFrame {
    /// Already envelope-scaled observation at frame capture (unit-scale `[-1, 1]` consistent with `substep_states`).
    pub(super) obs: Vec<f64>,
    pub(super) prev_act: Option<usize>,
    pub(super) outcome: f64,
    pub(super) substep_states: Vec<Vec<(u64, f64)>>,
    #[serde(default)]
    pub(super) post_states: Vec<(u64, f64)>,
    pub(super) act: usize,
    /// Multi-channel prediction residual vector: `[err_r_bg]` (or `[err_r_bg, err_obs_0, ...]`).
    pub(super) err_vec: Vec<f64>,
}

type Gene = (SignedSrc, SignedSrc, SignedSrc, f64);
type Key = (SignedSrc, SignedSrc, SignedSrc, u64);
pub(super) struct NomView<'a> {
    pub(super) act_dim: usize,
    pub(super) hist: &'a [HistFrame],
    pub(super) hist_pos: usize,
    pub(super) existing_keys: &'a [Key],
    pub(super) err_scales: &'a [f64],
    pub(super) shuffle_residual: bool,
    pub(super) enable_second_order: bool,
    pub(super) shuffle_s2_time: bool,
}

struct Trial {
    input: Vec<f64>,
    drive: Vec<f64>,
    rate: Vec<f64>,
    before: Vec<f64>,
}
// Per channel, add the in-sample reduction in squared loss across executed
// actions from fitting one coefficient per action. Only nomination uses it.
fn evaluate(xs: &[f64], rows: &[&HistFrame], scales: &[f64], ax: &mut [(f64, f64)]) -> f64 {
    let mut best = 0.0_f64;
    for (d, &scale) in scales.iter().enumerate() {
        ax.fill((0., 0.));
        for (row, &x) in rows.iter().zip(xs) {
            if let Some(&e) = row.err_vec.get(d) {
                let (c, v) = &mut ax[row.act];
                *c += e * x;
                *v += x * x;
            }
        }
        let ss: f64 = ax.iter().map(|&(c, v)| c * c / (v + 1e-8)).sum();
        best = best.max(ss / scale.max(1e-12));
    }
    best
}

// Store pre-update state so a subsequent replay cannot see its input a microstep early.
fn replay(src: &[f64], out: &Trial, ticks: &[usize], xs: &mut [f64], mut pre: Option<&mut [f64]>) {
    let mut x = 0.;
    let mut r = 0;
    for (t, &end) in ticks.iter().enumerate() {
        while r < end {
            if let Some(z) = &mut pre {
                z[r] = x;
            }
            x = (x + out.rate[r] * (src[r] * out.drive[r] - x)).clamp(-1., 1.);
            r += 1;
        }
        xs[t] = x;
    }
}
pub(super) fn pick_by_residual_unified(
    view: &NomView<'_>,
    cands: &[Gene],
    rng: &mut u64,
    ops: &mut u64,
) -> Gene {
    let n = view.hist.len();
    let start = if n < HIST_LEN { 0 } else { view.hist_pos };
    let mut rows: Vec<_> = (n.saturating_sub(128)..n)
        .map(|k| &view.hist[(start + k) % n])
        .collect();
    let mut steps = 0;
    let ticks: Vec<_> = rows
        .iter()
        .map(|r| {
            steps += r.substep_states.len();
            steps
        })
        .collect();
    let mut trials: Vec<_> = cands
        .iter()
        .map(|&(j, k, l, a)| {
            let mut trial = Trial {
                input: Vec::with_capacity(steps),
                drive: Vec::with_capacity(steps),
                rate: Vec::with_capacity(steps),
                before: vec![0.; steps],
            };
            for row in &rows {
                for snap in &row.substep_states {
                    let value = |s| eval_signed(s, &row.obs, &[], row.prev_act, row.outcome, snap);
                    trial.input.push(value(j));
                    trial.drive.push(value(k));
                    trial.rate.push((a * 0.5 * (1. + value(l))).clamp(0., 1.));
                }
            }
            trial
        })
        .collect();
    if view.shuffle_residual {
        for i in (1..rows.len()).rev() {
            rows.swap(i, next_usize(rng, i + 1));
        }
    }
    let mut xs = vec![0.; rows.len()];
    let mut ax = vec![(0., 0.); view.act_dim];
    let mut best = (f64::NEG_INFINITY, cands[0]);
    let mut rank = |xs: &[f64], gene: Gene| {
        let score = evaluate(xs, &rows, view.err_scales, &mut ax);
        *ops += (xs.len() * view.err_scales.len()) as u64;
        if score > best.0 {
            best = (score, gene);
        }
    };
    for (i, tr) in trials.iter_mut().enumerate() {
        let mut pre = std::mem::take(&mut tr.before);
        replay(&tr.input, tr, &ticks, &mut xs, Some(&mut pre));
        tr.before = pre;
        rank(&xs, cands[i]);
    }
    if !view.enable_second_order {
        return best.1;
    }
    if view.shuffle_s2_time {
        let mut perm: Vec<_> = (0..rows.len()).collect();
        let mut rand = *rng ^ n as u64;
        for a in 0..view.act_dim {
            let ix: Vec<_> = (0..rows.len()).filter(|&i| rows[i].act == a).collect();
            for t in (1..ix.len()).rev() {
                perm.swap(ix[t], ix[next_usize(&mut rand, t + 1)]);
            }
        }
        for tr in &mut trials {
            let keep = tr.before.clone();
            for (t, &p) in perm.iter().enumerate() {
                let s = if t == 0 { 0 } else { ticks[t - 1] };
                let h = if p == 0 { 0 } else { ticks[p - 1] };
                if ticks[t] - s == ticks[p] - h {
                    tr.before[s..ticks[t]].copy_from_slice(&keep[h..ticks[p]]);
                }
            }
        }
    }

    // Try one direction per unordered pair. The second ordinary proposal supplies
    // the gate, other input and rate. Every trial starts from the same zero state.
    for j in 1..trials.len() {
        let (_, k, l, alpha) = cands[j];
        for i in 0..j {
            let src = cands[i].0;
            if !view
                .existing_keys
                .contains(&canonical_tuple(src, k, l, alpha))
            {
                replay(&trials[i].input, &trials[j], &ticks, &mut xs, None);
                rank(&xs, (src, k, l, alpha));
            }
            // If this child wins, nominate just the absent parent with normal
            // initial credit. No child, link reservation or score is retained.
            replay(&trials[i].before, &trials[j], &ticks, &mut xs, None);
            rank(&xs, cands[i]);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_rotation_with_terminal_at_slot_zero_is_bit_invariant() {
        let mut hist = Vec::with_capacity(HIST_LEN);
        for t in 0..HIST_LEN {
            let s0 = if (t & 1) == 0 { 0.7 } else { -0.7 };
            let s1 = if ((t / 2) & 1) == 0 { 0.4 } else { -0.4 };
            let is_term = t == 17 || t == 65;
            let err_vec = if is_term {
                vec![0.0]
            } else {
                vec![0.0, 0.5 * s0, -0.3 * s1]
            };
            hist.push(HistFrame {
                obs: vec![s0, s1],
                prev_act: Some(t & 1),
                outcome: 0.0,
                substep_states: vec![Vec::new(), Vec::new()],
                post_states: Vec::new(),
                act: t & 1,
                err_vec,
            });
        }
        let cands = vec![
            (
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
            ),
            (
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
            ),
            (
                SignedSrc::new(Src::Act(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
            ),
        ];
        let err_scales = [0.0, 0.25, 0.16];
        let eval_at = |rot: usize, second: bool| {
            let mut rhist = Vec::with_capacity(HIST_LEN);
            for i in 0..HIST_LEN {
                rhist.push(hist[(i + rot) % HIST_LEN].clone());
            }
            let hist_pos = (HIST_LEN - rot) % HIST_LEN;
            let view = NomView {
                act_dim: 2,
                enable_second_order: second,
                shuffle_residual: false,
                shuffle_s2_time: false,
                hist: &rhist,
                hist_pos,
                err_scales: &err_scales,
                existing_keys: &[],
            };
            let mut ops = 0u64;
            let mut rng = 42u64;
            let picked = pick_by_residual_unified(&view, &cands, &mut rng, &mut ops);
            (picked, ops)
        };
        for second in [false, true] {
            let base = eval_at(0, second);
            // Rotations 17 and 65 place a terminal frame (`err_vec.len() == 1`) directly in physical slot 0!
            for rot in [1, 17, 65, 127] {
                assert_eq!(
                    eval_at(rot, second),
                    base,
                    "ring rotation {rot} changed nomination"
                );
            }
        }
    }
}
