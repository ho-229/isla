//! Acyclic leaf helper module for `UnifiedDynAgent`:
//! local experience ring buffer frames (multi-channel error vectors, ring-rotation invariant),
//! signed source evaluation with monotonic observation envelope scaling, canonical keys, and
//! dimensionless Pearson 1st/2nd-order `Propose != Validate` nomination over `substep_states[1]`.

use serde::{Deserialize, Serialize};

use super::{SignedSrc, Src};

pub(super) const HIST_LEN: usize = 256;

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
pub(super) fn coprime_obs_step(obs_dim: usize) -> usize {
    if obs_dim <= 6 {
        return 0;
    }
    for k in (1..=6).rev() {
        if gcd_usize(k, obs_dim) == 1 {
            return k;
        }
    }
    1
}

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
    pub(super) act: usize,
    /// Multi-channel prediction residual vector: `[err_r_bg]` (or `[err_r_bg, err_obs_0, ...]`).
    pub(super) err_vec: Vec<f64>,
}

pub(super) struct NomView<'a> {
    pub(super) obs_dim: usize,
    pub(super) obs_cursor: usize,
    pub(super) act_dim: usize,
    pub(super) enable_gating: bool,
    pub(super) shuffle_residual: bool,
    pub(super) enable_second_order: bool,
    pub(super) shuffle_s2_time: bool,
    pub(super) hist: &'a [HistFrame],
    pub(super) hist_pos: usize,
    /// Pre-observation baseline variance scales `[r_var, obs_var_0, ...]` for dimensionless noise guards.
    pub(super) err_scales: &'a [f64],
    pub(super) living_units: &'a [(u64, f64)],
    pub(super) existing_keys: &'a [(SignedSrc, SignedSrc, SignedSrc, u64)],
}

struct TargetSeries {
    src: SignedSrc,
    m: Vec<Option<f64>>,
    act: Vec<usize>,
}

struct SecondOrderStats {
    chi2: f64,
    pos_mag: f64,
    neg_mag: f64,
    sign_agree: f64,
    valid_n: usize,
}

/// Ring-buffer rotation-invariant maximum error channel count across the chronological window.
fn max_err_channels(hist: &[HistFrame], order: &[usize]) -> usize {
    order
        .iter()
        .map(|&fi| hist[fi].err_vec.len())
        .max()
        .unwrap_or(1)
        .max(1)
}

/// Select the residual channel in `err_vec` with the largest normalized residual variance
/// across chronological `order` (strictly invariant to physical ring-buffer rotation and
/// unaffected by terminal frames missing sensory residuals).
fn dominant_err_channel(hist: &[HistFrame], order: &[usize], err_scales: &[f64]) -> usize {
    let n_ch = max_err_channels(hist, order);
    if n_ch <= 1 {
        return 0;
    }
    let mut best_ch = 0usize;
    let mut best_rel_var = -1.0f64;
    for ch in 0..n_ch {
        let mut s = 0.0;
        let mut s2 = 0.0;
        let mut cnt = 0.0;
        for &fi in order {
            if let Some(&e) = hist[fi].err_vec.get(ch) {
                s += e;
                s2 += e * e;
                cnt += 1.0;
            }
        }
        if cnt < 16.0 {
            continue;
        }
        let mean = s / cnt;
        let var = (s2 / cnt - mean * mean).max(0.0);
        let scale = err_scales.get(ch).copied().unwrap_or(0.0);
        let rel = if scale > 1e-12 {
            var / scale
        } else if var > 1e-12 {
            1.0
        } else {
            0.0
        };
        if rel > best_rel_var {
            best_rel_var = rel;
            best_ch = ch;
        }
    }
    best_ch
}

fn eval_second_order(
    xs: &[Option<f64>],
    target: &TargetSeries,
    time_perm: &[usize],
    delta: usize,
    act_dim: usize,
    err_scale: f64,
) -> SecondOrderStats {
    let hlen = xs.len();
    let skip = 8.min(hlen / 2);
    if hlen <= skip + delta + 16 {
        return SecondOrderStats {
            chi2: 0.0,
            pos_mag: 0.0,
            neg_mag: 0.0,
            sign_agree: 0.0,
            valid_n: 0,
        };
    }

    let mut cnt = vec![0.0; act_dim];
    let mut sx = vec![0.0; act_dim];
    let mut sm = vec![0.0; act_dim];
    let mut sxx = vec![0.0; act_dim];
    let mut smm = vec![0.0; act_dim];
    let mut sxm = vec![0.0; act_dim];
    let mut p_cnt = vec![0.0; act_dim];
    let mut p_sum = vec![0.0; act_dim];
    let mut n_cnt = vec![0.0; act_dim];
    let mut n_sum = vec![0.0; act_dim];
    let mut valid_n = 0usize;

    for pos in skip..(hlen - delta) {
        let Some(xv) = xs[pos] else {
            continue;
        };
        let tpos = time_perm[pos + delta];
        let Some(mv) = target.m[tpos] else {
            continue;
        };
        let a = target.act[tpos];
        if a >= act_dim {
            continue;
        }
        valid_n += 1;
        cnt[a] += 1.0;
        sx[a] += xv;
        sm[a] += mv;
        sxx[a] += xv * xv;
        smm[a] += mv * mv;
        sxm[a] += xv * mv;
        if xv > 0.0 {
            p_cnt[a] += 1.0;
            p_sum[a] += mv;
        } else if xv < 0.0 {
            n_cnt[a] += 1.0;
            n_sum[a] += mv;
        }
    }
    if valid_n < 48 {
        return SecondOrderStats {
            chi2: 0.0,
            pos_mag: 0.0,
            neg_mag: 0.0,
            sign_agree: 0.0,
            valid_n,
        };
    }

    let vm_floor = (1e-6 * err_scale).max(1e-18);
    let vm_reg = 0.002 * err_scale;
    let mut chi2 = 0.0;
    let mut pos_mag = 0.0;
    let mut neg_mag = 0.0;
    let mut sign_agree = 0.0;
    let tot = valid_n as f64;
    for a in 0..act_dim {
        if cnt[a] < 8.0 {
            continue;
        }
        let mx = sx[a] / cnt[a];
        let mm = sm[a] / cnt[a];
        let vx = (sxx[a] / cnt[a] - mx * mx).max(0.0);
        let vm = (smm[a] / cnt[a] - mm * mm).max(0.0);
        let cov = sxm[a] / cnt[a] - mx * mm;
        if vx > 1e-12 && vm > vm_floor {
            chi2 += cnt[a] * (cov * cov) / (vx * (vm + vm_reg));
        }
        let wa = cnt[a] / tot;
        let mp = if p_cnt[a] >= 4.0 {
            p_sum[a] / p_cnt[a]
        } else {
            0.0
        };
        let mn = if n_cnt[a] >= 4.0 {
            n_sum[a] / n_cnt[a]
        } else {
            0.0
        };
        pos_mag += wa * mp.abs();
        neg_mag += wa * mn.abs();
        sign_agree += wa * (mp * mn);
    }

    SecondOrderStats {
        chi2,
        pos_mag,
        neg_mag,
        sign_agree,
        valid_n,
    }
}

fn eval_first_order_chi2(
    xs: &[f64],
    hist: &[HistFrame],
    order: &[usize],
    err_idx: &[usize],
    err_scales: &[f64],
    act_dim: usize,
) -> (f64, usize) {
    let hlen = xs.len();
    let skip = 8.min(hlen / 2);
    if hlen <= skip + 8 {
        return (0.0, 0);
    }
    let m = (hlen - skip) as f64;
    let mean_x = xs[skip..].iter().sum::<f64>() / m;
    let var_x = xs[skip..].iter().map(|v| (v - mean_x).powi(2)).sum::<f64>() / m;
    if var_x < 1e-12 {
        return (0.0, hlen - skip);
    }
    let n_ch = max_err_channels(hist, order);
    let mut best_chi2 = 0.0f64;
    for ch in 0..n_ch {
        let ch_scale = err_scales.get(ch).copied().unwrap_or(0.0);
        let ve_floor = (1e-6 * ch_scale).max(1e-18);
        let ve_reg = 0.002 * ch_scale;
        let mut sum_x = vec![0.0; act_dim];
        let mut sum_e = vec![0.0; act_dim];
        let mut sum_xe = vec![0.0; act_dim];
        let mut sum_xx = vec![0.0; act_dim];
        let mut sum_ee = vec![0.0; act_dim];
        let mut cnt = vec![0.0; act_dim];
        for pos in skip..hlen {
            let ef = &hist[order[err_idx[pos]]];
            let Some(&err_val) = ef.err_vec.get(ch) else {
                continue;
            };
            let xc = xs[pos] - mean_x;
            let a = ef.act;
            if a < act_dim {
                cnt[a] += 1.0;
                sum_x[a] += xc;
                sum_e[a] += err_val;
                sum_xe[a] += xc * err_val;
                sum_xx[a] += xc * xc;
                sum_ee[a] += err_val * err_val;
            }
        }
        let mut chi2 = 0.0;
        for a in 0..act_dim {
            if cnt[a] >= 4.0 {
                let mx = sum_x[a] / cnt[a];
                let me = sum_e[a] / cnt[a];
                let vx = (sum_xx[a] / cnt[a] - mx * mx).max(0.0);
                let ve = (sum_ee[a] / cnt[a] - me * me).max(0.0);
                let cov = sum_xe[a] / cnt[a] - mx * me;
                if vx > 1e-12 && ve > ve_floor {
                    chi2 += cnt[a] * (cov * cov) / (vx * (ve + ve_reg));
                }
            }
        }
        if chi2 > best_chi2 {
            best_chi2 = chi2;
        }
    }
    (best_chi2, (hlen - skip) * n_ch)
}

fn build_target_series(
    view: &NomView<'_>,
    order: &[usize],
    err_idx: &[usize],
    err_ch: usize,
    include_units: bool,
    unit_cursor: usize,
) -> Vec<TargetSeries> {
    let hlen = order.len();
    let take_obs = view.obs_dim.min(6);
    let mut srcs: Vec<SignedSrc> = (0..take_obs)
        .map(|k| {
            let idx = if view.obs_dim > 0 {
                (view.obs_cursor + k) % view.obs_dim
            } else {
                0
            };
            SignedSrc::new(Src::Obs(idx), false)
        })
        .collect();
    if include_units && !view.living_units.is_empty() {
        let max_u = 2.min(view.living_units.len());
        for k in 0..max_u {
            let (uid, x_var) = view.living_units[(unit_cursor + k) % view.living_units.len()];
            if x_var >= 1e-12 {
                srcs.push(SignedSrc::new(Src::Unit(uid), false));
            }
        }
    }

    let unit_scales: &[f64] = &[];
    let mut out = Vec::with_capacity(srcs.len());
    for src in srcs {
        let mut m = Vec::with_capacity(hlen);
        let mut act = Vec::with_capacity(hlen);
        for pos in 0..hlen {
            let f = &view.hist[order[pos]];
            let ef = &view.hist[order[err_idx[pos]]];
            let snap = f.substep_states.last().map(Vec::as_slice).unwrap_or(&[]);
            let xv = eval_signed(src, &f.obs, unit_scales, f.prev_act, f.outcome, snap);
            m.push(ef.err_vec.get(err_ch).copied().map(|ev| xv * ev));
            act.push(ef.act);
        }
        out.push(TargetSeries { src, m, act });
    }
    out
}

fn extract_living_sub1(src: SignedSrc, hist: &[HistFrame], order: &[usize]) -> Vec<Option<f64>> {
    let unit_scales: &[f64] = &[];
    let mut xs = Vec::with_capacity(order.len());
    for &fi in order {
        let f = &hist[fi];
        let snap = f.substep_states.last().map(Vec::as_slice).unwrap_or(&[]);
        match src.src {
            Src::Unit(uid) => {
                let found = snap
                    .iter()
                    .find(|(id, _)| *id == uid)
                    .map(|&(_, v)| if src.neg { -v } else { v });
                xs.push(found);
            }
            _ => {
                xs.push(Some(eval_signed(
                    src,
                    &f.obs,
                    unit_scales,
                    f.prev_act,
                    f.outcome,
                    snap,
                )));
            }
        }
    }
    xs
}

pub(super) fn propose_second_order_single(
    view: &NomView<'_>,
    rr_cursor: &mut usize,
    rng: &mut u64,
    ops_total: &mut u64,
) -> Option<(SignedSrc, SignedSrc, SignedSrc, f64)> {
    let hlen = view.hist.len();
    if !view.enable_second_order || hlen < 96 {
        return None;
    }
    let start = if hlen < HIST_LEN { 0 } else { view.hist_pos };
    let order: Vec<usize> = (0..hlen).map(|k| (start + k) % hlen).collect();
    let mut err_idx: Vec<usize> = (0..hlen).collect();
    if view.shuffle_residual {
        for i in (1..hlen).rev() {
            let j = next_usize(rng, i + 1);
            err_idx.swap(i, j);
        }
    }
    let mut time_perm: Vec<usize> = (0..hlen).collect();
    if view.shuffle_s2_time {
        for i in (1..hlen).rev() {
            let j = next_usize(rng, i + 1);
            time_perm.swap(i, j);
        }
    }

    let err_ch = dominant_err_channel(view.hist, &order, view.err_scales);
    let err_scale = view.err_scales.get(err_ch).copied().unwrap_or(0.0);
    let cursor = *rr_cursor;
    let take_obs = view.obs_dim.min(6);
    let mut sources: Vec<SignedSrc> = (0..take_obs)
        .map(|k| {
            let idx = if view.obs_dim > 0 {
                (view.obs_cursor + k) % view.obs_dim
            } else {
                0
            };
            SignedSrc::new(Src::Obs(idx), false)
        })
        .collect();
    let n_units = view.living_units.len();
    if n_units > 0 {
        let take = 6.min(n_units);
        for k in 0..take {
            let (uid, x_var) = view.living_units[(cursor + k) % n_units];
            if x_var >= 1e-12 {
                sources.push(SignedSrc::new(Src::Unit(uid), false));
            }
        }
        *rr_cursor = (cursor + take) % n_units;
    }

    let targets = build_target_series(view, &order, &err_idx, err_ch, true, cursor);
    if sources.is_empty() || targets.is_empty() {
        return None;
    }

    let mut n_tests = 0usize;
    let mut best_cand: Option<(SignedSrc, SignedSrc, SignedSrc, f64)> = None;
    let mut best_chi2 = 0.0f64;

    for &src in &sources {
        let xs = extract_living_sub1(src, view.hist, &order);
        for target in &targets {
            if src == target.src {
                continue;
            }
            for delta in [0usize, 1usize] {
                let st = eval_second_order(&xs, target, &time_perm, delta, view.act_dim, err_scale);
                *ops_total += st.valid_n as u64;
                if st.valid_n < 48 {
                    continue;
                }
                n_tests += 1;
                if st.chi2 <= best_chi2 {
                    continue;
                }
                let cand = if delta == 1 {
                    (src, SignedSrc::ONE, SignedSrc::ONE, 1.0)
                } else {
                    let min_m = st.pos_mag.min(st.neg_mag);
                    let max_m = st.pos_mag.max(st.neg_mag);
                    let opposite =
                        st.sign_agree < -0.25 * st.pos_mag * st.neg_mag && min_m > 0.35 * max_m;
                    if opposite || !view.enable_gating {
                        (src, target.src, SignedSrc::ONE, 1.0)
                    } else {
                        let gate = if st.pos_mag >= st.neg_mag {
                            src
                        } else {
                            SignedSrc::new(src.src, !src.neg)
                        };
                        (target.src, SignedSrc::ONE, gate, 1.0)
                    }
                };
                let key = canonical_tuple(cand.0, cand.1, cand.2, cand.3);
                if !view.existing_keys.contains(&key) {
                    best_chi2 = st.chi2;
                    best_cand = Some(cand);
                }
            }
        }
    }

    let penalty = 2.0 * (n_tests.max(1) as f64).ln();
    if best_chi2 - penalty >= 8.0 {
        best_cand
    } else {
        None
    }
}

pub(super) fn pick_by_residual_unified(
    view: &NomView<'_>,
    cands: &[(SignedSrc, SignedSrc, SignedSrc, f64)],
    rng: &mut u64,
    ops_total: &mut u64,
) -> (SignedSrc, SignedSrc, SignedSrc, f64) {
    let hlen = view.hist.len();
    let start = if hlen < HIST_LEN { 0 } else { view.hist_pos };
    let order: Vec<usize> = (0..hlen).map(|k| (start + k) % hlen).collect();
    let mut err_idx: Vec<usize> = (0..hlen).collect();
    if view.shuffle_residual {
        for i in (1..hlen).rev() {
            let j = next_usize(rng, i + 1);
            err_idx.swap(i, j);
        }
    }
    let mut time_perm: Vec<usize> = (0..hlen).collect();
    if view.shuffle_s2_time {
        for i in (1..hlen).rev() {
            let j = next_usize(rng, i + 1);
            time_perm.swap(i, j);
        }
    }

    let err_ch = dominant_err_channel(view.hist, &order, view.err_scales);
    let err_scale = view.err_scales.get(err_ch).copied().unwrap_or(0.0);
    let use_s2 = view.enable_second_order && hlen >= 96;
    let targets = if use_s2 {
        build_target_series(view, &order, &err_idx, err_ch, false, 0)
    } else {
        Vec::new()
    };
    let s2_penalty = 2.0 * ((targets.len() * 2).max(1) as f64).ln();

    let unit_scales: &[f64] = &[];
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut s2_checked = 0usize;
    for (ci, &(j, k, l, alpha)) in cands.iter().enumerate() {
        let mut x = 0.0f64;
        let mut xs_end = Vec::with_capacity(hlen);
        let mut xs_sub1 = Vec::with_capacity(hlen);
        for &fi in &order {
            let f = &view.hist[fi];
            let mut x_sub1 = x;
            for (si, snap) in f.substep_states.iter().enumerate() {
                let vj = eval_signed(j, &f.obs, unit_scales, f.prev_act, f.outcome, snap);
                let vk = eval_signed(k, &f.obs, unit_scales, f.prev_act, f.outcome, snap);
                let g = if !view.enable_gating || l == SignedSrc::ONE {
                    1.0
                } else {
                    let vl = eval_signed(l, &f.obs, unit_scales, f.prev_act, f.outcome, snap);
                    (0.5 * (1.0 + vl)).clamp(0.0, 1.0)
                };
                let rate = (alpha * g).clamp(0.0, 1.0);
                x = (x + rate * (vj * vk - x)).clamp(-1.0, 1.0);
                if si == 0 {
                    x_sub1 = x;
                }
            }
            xs_sub1.push(Some(x_sub1));
            xs_end.push(x);
        }
        let (s1, ops1) = eval_first_order_chi2(
            &xs_end,
            view.hist,
            &order,
            &err_idx,
            view.err_scales,
            view.act_dim,
        );
        *ops_total += ops1 as u64;
        let mut score = s1;
        if use_s2 && s2_checked < 4 {
            let skip = 8.min(hlen / 2);
            let m = (hlen - skip).max(1) as f64;
            let mean_s = xs_sub1[skip..].iter().flatten().sum::<f64>() / m;
            let var_s = xs_sub1[skip..]
                .iter()
                .flatten()
                .map(|v| (v - mean_s).powi(2))
                .sum::<f64>()
                / m;
            if var_s >= 1e-12 {
                s2_checked += 1;
                let mut s2_max = 0.0f64;
                for target in &targets {
                    for delta in [0usize, 1usize] {
                        let st = eval_second_order(
                            &xs_sub1,
                            target,
                            &time_perm,
                            delta,
                            view.act_dim,
                            err_scale,
                        );
                        *ops_total += st.valid_n as u64;
                        if st.chi2 > s2_max {
                            s2_max = st.chi2;
                        }
                    }
                }
                let s2_adj = (s2_max - s2_penalty).max(0.0);
                if s2_adj > score {
                    score = s2_adj;
                }
            }
        }
        if score > best_score {
            best_score = score;
            best_idx = ci;
        }
    }
    cands[best_idx]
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
        let eval_at = |rot: usize| {
            let mut rhist = Vec::with_capacity(HIST_LEN);
            for i in 0..HIST_LEN {
                rhist.push(hist[(i + rot) % HIST_LEN].clone());
            }
            let hist_pos = (HIST_LEN - rot) % HIST_LEN;
            let view = NomView {
                obs_dim: 2,
                act_dim: 2,
                obs_cursor: 0,
                enable_gating: false,
                enable_second_order: false,
                shuffle_residual: false,
                shuffle_s2_time: false,
                hist: &rhist,
                hist_pos,
                err_scales: &err_scales,
                living_units: &[],
                existing_keys: &[],
            };
            let mut ops = 0u64;
            let mut rng = 42u64;
            let picked = pick_by_residual_unified(&view, &cands, &mut rng, &mut ops);
            (picked, ops)
        };
        let base = eval_at(0);
        // Rotations 17 and 65 place a terminal frame (`err_vec.len() == 1`) directly in physical slot 0!
        for rot in [1, 17, 65, 127] {
            assert_eq!(eval_at(rot), base, "ring rotation {rot} changed nomination");
        }
    }
}
