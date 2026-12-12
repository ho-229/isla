//! Zero-object-tracker dual-pathway reafference-cancellation agency field (`ReafferenceField`).
//!
//! Contains **ZERO** blob extraction, **ZERO** connected components, **ZERO** object IDs, and
//! **ZERO** third-person assumptions. Separates controllable from autonomous dynamics via
//! `Delta = err_world - err_self` across global shift (`ego_world` vs `ego_self`), shared-weight
//! local `3x3` neighborhoods (`world_local` vs `self_local`) with slow pixel-local velocity &
//! multi-tick edge traces (for slow subpixel objects), and a padded topographic `belief` field
//! transported by the online-learned action kernel `K(a)`.

use crate::SensoryInput;
use crate::motion::MotionCompLayer;
use isla_core::authority::AuthorityGate;
use isla_core::ops::{argmax, sm_unit, sparse_topk_ed};
use isla_core::{CoreError, Mode};
use serde::{Deserialize, Serialize};

const BELIEF_MARGIN_I32: i32 = BELIEF_MARGIN as i32;
pub const BELIEF_MARGIN: usize = 4;
const STAY: usize = 4;
const EDGE_WIN: u8 = 4;
const DIRS: [(i32, i32); 9] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (0, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];
const NBR8: [(i32, i32); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];
const CARD4: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

#[inline]
fn dir_idx(dx: i32, dy: i32) -> usize {
    ((dy + 1) * 3 + (dx + 1)) as usize
}
#[inline]
fn top2_conf(p: &[f32; 9]) -> f32 {
    let (mut m1, mut m2) = (0.0f32, 0.0f32);
    for &v in p {
        if v > m1 {
            m2 = m1;
            m1 = v;
        } else if v > m2 {
            m2 = v;
        }
    }
    (m1 - m2).clamp(0.0, 1.0)
}
#[inline]
fn brier_of(conf: f32, err: f32) -> f64 {
    f64::from(((0.5 + 0.5 * conf) - (1.0 - err)).powi(2))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgencyMode {
    #[default]
    Unknown,
    LocalBody,
    EgoMotion,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgencyConfig {
    pub width: u16,
    pub height: u16,
    pub num_actions: u16,
    pub seed: u64,
    pub mode: Mode,
    pub base_hold: u8,
    pub use_motion_comp: bool,
    pub use_transport: bool,
    #[serde(default)]
    pub use_body_slots: bool,
    #[serde(default)]
    pub use_event_driven: bool,
}

impl AgencyConfig {
    pub fn new(width: u16, height: u16, num_actions: u16, seed: u64, mode: Mode) -> Self {
        Self {
            width,
            height,
            num_actions,
            seed,
            mode,
            base_hold: 1,
            use_motion_comp: true,
            use_transport: true,
            use_body_slots: false,
            use_event_driven: false,
        }
    }
    pub fn validate(&self) -> Result<(), CoreError> {
        let n = usize::from(self.width) * usize::from(self.height);
        if n == 0 || n > usize::from(u16::MAX) {
            return Err(CoreError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        if self.num_actions < 2 {
            return Err(CoreError::InvalidActionCount {
                actions: self.num_actions,
            });
        }
        if self.base_hold == 0 {
            return Err(CoreError::InvalidHoldLength);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgencyStep {
    pub tick: u64,
    pub global_shift: (i8, i8),
    pub pred_ego_shift: (i8, i8),
    pub exafferent_shift: (i8, i8),
    pub ego_auth: f32,
    pub local_auth: f32,
    pub vis_conf: f32,
    pub occluded: bool,
    pub mode: AgencyMode,
    pub peak_pos: Option<(i32, i32)>,
    pub peak_val: f32,
    pub pre_belief_at_onset: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SparseMap {
    in_dim: usize,
    h: usize,
    k: usize,
    mode: Mode,
    w_in: Vec<f32>,
    w_out: Vec<f32>,
    #[serde(default)]
    ed: bool,
}

impl SparseMap {
    fn new(in_dim: usize, h: usize, k: usize, seed: u64, mode: Mode) -> Self {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        Self {
            in_dim,
            h,
            k,
            mode,
            w_in: (0..h * in_dim)
                .map(|_| 2.0 * sm_unit(&mut s) - 1.0)
                .collect(),
            w_out: vec![0.0; 9 * h],
            ed: false,
        }
    }
    fn new_disjoint(in_dim: usize, k: usize, seed: u64, mode: Mode) -> Self {
        let (mut s, h) = (
            seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            (in_dim * k).min(256).max(k),
        );
        let mut perm: Vec<usize> = (0..h).collect();
        for i in (1..h).rev() {
            perm.swap(i, (sm_unit(&mut s) * (i + 1) as f32) as usize % (i + 1));
        }
        let mut w_in = vec![0.0f32; h * in_dim];
        for c in 0..in_dim {
            for t in 0..k {
                w_in[perm[(c * k + t) % h] * in_dim + c] = 0.8 + 0.4 * sm_unit(&mut s);
            }
        }
        Self {
            in_dim,
            h,
            k,
            mode,
            w_in,
            w_out: vec![0.0; 9 * h],
            ed: false,
        }
    }
    fn with_ed(mut self, ed: bool) -> Self {
        self.ed = ed;
        self
    }
    fn predict_from(&self, act: &[(usize, f32)]) -> [f32; 9] {
        let mut out = [0.0f32; 9];
        for (o, dst) in out.iter_mut().enumerate() {
            let row = o * self.h;
            *dst = act
                .iter()
                .map(|&(j, v)| self.w_out[row + j] * v)
                .sum::<f32>()
                .clamp(0.0, 1.0);
        }
        out
    }
    fn predict(&self, x: &[u8]) -> [f32; 9] {
        let act = sparse_topk_ed(
            &self.w_in,
            x,
            self.h,
            self.in_dim,
            self.k,
            self.mode,
            self.ed,
        );
        if act.is_empty() {
            [0.0; 9]
        } else {
            self.predict_from(&act)
        }
    }
    fn update(&mut self, x: &[u8], target: usize, lr: f32) {
        let act = sparse_topk_ed(
            &self.w_in,
            x,
            self.h,
            self.in_dim,
            self.k,
            self.mode,
            self.ed,
        );
        if act.is_empty() {
            return;
        }
        let (norm, pred) = (
            act.iter().map(|&(_, v)| v * v).sum::<f32>().max(1.0),
            self.predict_from(&act),
        );
        for (o, &po) in pred.iter().enumerate() {
            let (step, row) = (
                (lr / norm) * (if o == target { 1.0 } else { 0.0 } - po),
                o * self.h,
            );
            for &(j, v) in &act {
                self.w_out[row + j] = (self.w_out[row + j] + step * v).clamp(-1.5, 1.5);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReafferenceField {
    cfg: AgencyConfig,
    tick: u64,
    mc: MotionCompLayer,
    ego_world: SparseMap,
    ego_self: SparseMap,
    world_local: SparseMap,
    self_local: SparseMap,
    ego_gate: AuthorityGate,
    local_gate: AuthorityGate,
    has_prev1: bool,
    has_prev2: bool,
    prev1: Vec<u8>,
    prev2: Vec<u8>,
    vel_x: Vec<i8>,
    vel_y: Vec<i8>,
    vel_age: Vec<u8>,
    on_age: Vec<u8>,
    off_age: Vec<u8>,
    prev_shift_dir: usize,
    last_act: Option<u16>,
    key_streak: u16,
    stale_peak: u16,
    pw: usize,
    ph: usize,
    belief: Vec<f32>,
    pre_belief: Vec<f32>,
    vis_conf: f32,
    occluded: bool,
    #[serde(default)]
    last_anchor: Option<(i32, i32)>,
    #[serde(default)]
    body_slots: Vec<SparseMap>,
    #[serde(default)]
    slot_gates: Vec<AuthorityGate>,
    #[serde(default)]
    cur_err_ema: f32,
    #[serde(default)]
    slots_armed: bool,
    #[serde(default)]
    prev_onsets: Vec<usize>,
    pub action_updates: u64,
    pub missing_ticks: u64,
}

impl ReafferenceField {
    pub fn new(cfg: AgencyConfig) -> Result<Self, CoreError> {
        cfg.validate()?;
        let (w, h, na, s) = (
            usize::from(cfg.width),
            usize::from(cfg.height),
            usize::from(cfg.num_actions),
            cfg.seed,
        );
        let (n, pw, ph) = (w * h, w + 2 * BELIEF_MARGIN, h + 2 * BELIEF_MARGIN);
        Ok(Self {
            cfg,
            tick: 0,
            mc: MotionCompLayer::new(cfg.width, cfg.height)?,
            ego_world: SparseMap::new_disjoint(9, 8, s.wrapping_add(0x101), cfg.mode),
            ego_self: SparseMap::new_disjoint(na, 8, s.wrapping_add(0x202), cfg.mode),
            world_local: SparseMap::new(17, 256, 8, s.wrapping_add(0x303), cfg.mode)
                .with_ed(cfg.use_event_driven),
            self_local: SparseMap::new_disjoint(na, 8, s.wrapping_add(0x404), cfg.mode)
                .with_ed(cfg.use_event_driven),
            ego_gate: AuthorityGate::new(4),
            local_gate: AuthorityGate::new(4),
            has_prev1: false,
            has_prev2: false,
            prev1: vec![0; n],
            prev2: vec![0; n],
            vel_x: vec![0; n],
            vel_y: vec![0; n],
            vel_age: vec![255; n],
            on_age: vec![255; n],
            off_age: vec![255; n],
            prev_shift_dir: STAY,
            last_act: None,
            key_streak: 0,
            stale_peak: 0,
            pw,
            ph,
            belief: vec![0.0; pw * ph],
            pre_belief: vec![0.0; pw * ph],
            vis_conf: 0.0,
            occluded: false,
            last_anchor: None,
            body_slots: Vec::new(),
            slot_gates: Vec::new(),
            cur_err_ema: 0.0,
            slots_armed: false,
            prev_onsets: Vec::new(),
            action_updates: 0,
            missing_ticks: 0,
        })
    }

    pub fn config(&self) -> AgencyConfig {
        self.cfg
    }
    #[inline]
    pub fn ego_auth(&self) -> f32 {
        self.ego_gate.authority()
    }
    #[inline]
    pub fn local_auth(&self) -> f32 {
        self.local_gate.authority()
    }
    pub fn is_occluded(&self) -> bool {
        self.occluded
    }
    pub fn vis_conf(&self) -> f32 {
        self.vis_conf
    }
    pub fn body_slots_len(&self) -> usize {
        self.body_slots.len()
    }
    fn map_sig(m: &SparseMap, na: usize) -> Vec<usize> {
        (0..na)
            .map(|a| {
                let mut oh = vec![0u8; na];
                oh[a] = 1;
                let p = m.predict(&oh);
                let d = argmax(&p);
                if p[d] >= 0.40 { d } else { STAY }
            })
            .collect()
    }
    fn archive_body_slot(&mut self) {
        let (na, mut seen, mut uniq) = (usize::from(self.cfg.num_actions), [false; 9], 0usize);
        let sig = Self::map_sig(&self.self_local, na);
        for &d in &sig {
            if d != STAY {
                if seen[d] {
                    return;
                }
                seen[d] = true;
                uniq += 1;
            }
        }
        if uniq < na.min(4) {
            return;
        }
        if let Some(i) = self
            .body_slots
            .iter()
            .position(|m| Self::map_sig(m, na) == sig)
        {
            self.body_slots[i] = self.self_local.clone();
        } else if self.body_slots.len() < 6 {
            self.body_slots.push(self.self_local.clone());
            self.slot_gates.push(AuthorityGate::new(2));
        }
    }
    pub fn mode(&self) -> AgencyMode {
        match (
            self.local_gate.authority() >= 0.50,
            self.ego_gate.authority() >= 0.50,
        ) {
            (true, true) => AgencyMode::Both,
            (true, false) => AgencyMode::LocalBody,
            (false, true) => AgencyMode::EgoMotion,
            (false, false) => AgencyMode::Unknown,
        }
    }
    #[inline]
    fn pad_get(&self, buf: &[f32], x: i32, y: i32) -> f32 {
        let (bx, by) = (x + BELIEF_MARGIN_I32, y + BELIEF_MARGIN_I32);
        if bx < 0 || by < 0 || bx >= self.pw as i32 || by >= self.ph as i32 {
            0.0
        } else {
            buf[by as usize * self.pw + bx as usize]
        }
    }
    fn pad_peak(&self, buf: &[f32]) -> Option<(i32, i32, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in buf.iter().enumerate() {
            if v > 1e-4 && best.is_none_or(|(_, bv)| v > bv) {
                best = Some((i, v));
            }
        }
        best.map(|(i, v)| {
            (
                (i % self.pw) as i32 - BELIEF_MARGIN_I32,
                (i / self.pw) as i32 - BELIEF_MARGIN_I32,
                v,
            )
        })
    }
    pub fn pre_belief_at(&self, x: i32, y: i32) -> f32 {
        self.pad_get(&self.pre_belief, x, y)
    }
    pub fn belief_peak(&self) -> Option<(i32, i32, f32)> {
        self.pad_peak(&self.belief)
    }

    pub fn query_local(&self, action: u16) -> Result<([f32; 9], (i32, i32), f32), CoreError> {
        if action >= self.cfg.num_actions {
            return Err(CoreError::InvalidAction {
                action,
                num_actions: self.cfg.num_actions,
            });
        }
        let mut oh = vec![0u8; usize::from(self.cfg.num_actions)];
        oh[usize::from(action)] = 1;
        let p = self.self_local.predict(&oh);
        let d = argmax(&p);
        Ok((
            p,
            if p[d] >= 0.35 { DIRS[d] } else { (0, 0) },
            top2_conf(&p),
        ))
    }
    pub fn query_ego(&self, action: u16) -> Result<([f32; 9], (i8, i8), f32), CoreError> {
        if action >= self.cfg.num_actions {
            return Err(CoreError::InvalidAction {
                action,
                num_actions: self.cfg.num_actions,
            });
        }
        let mut oh = vec![0u8; usize::from(self.cfg.num_actions)];
        oh[usize::from(action)] = 1;
        let p = self.ego_self.predict(&oh);
        let d = argmax(&p);
        Ok((
            p,
            if p[d] >= 0.35 {
                (DIRS[d].0 as i8, DIRS[d].1 as i8)
            } else {
                (0, 0)
            },
            top2_conf(&p),
        ))
    }

    fn clear_transient(&mut self) {
        self.has_prev1 = false;
        self.has_prev2 = false;
        self.prev_shift_dir = STAY;
        self.last_act = None;
        self.key_streak = 0;
        self.stale_peak = 0;
        self.vis_conf = 0.0;
        self.occluded = false;
        self.last_anchor = None;
        self.vel_x.fill(0);
        self.vel_y.fill(0);
        self.vel_age.fill(255);
        self.on_age.fill(255);
        self.off_age.fill(255);
        self.prev_onsets.clear();
        self.belief.fill(0.0);
        self.pre_belief.fill(0.0);
    }
    pub fn missing(&mut self) {
        self.mc.clear_continuity();
        self.clear_transient();
        self.missing_ticks += 1;
    }
    pub fn reconnect(&mut self, opening: SensoryInput<'_>) -> Result<(), CoreError> {
        self.mc.reconnect(opening)?;
        self.clear_transient();
        self.prev1.copy_from_slice(opening.cells);
        self.has_prev1 = true;
        Ok(())
    }

    #[inline]
    fn slow_inert_match(&self, idx: usize, d: usize) -> bool {
        let va = self.vel_age[idx];
        if !(3..=48).contains(&va) {
            return false;
        }
        let (dx, dy) = DIRS[d];
        (dx != 0 && dx as i8 == self.vel_x[idx]) || (dy != 0 && dy as i8 == self.vel_y[idx])
    }

    pub fn cardinal_dir(&self, action: u16) -> Option<(i32, i32)> {
        let (p, _, _) = self.query_local(action).ok()?;
        let d = argmax(&p);
        (d != STAY && p[d] >= 0.40 && DIRS[d].0.abs() + DIRS[d].1.abs() == 1).then_some(DIRS[d])
    }
    pub fn step(
        &mut self,
        frame: Option<SensoryInput<'_>>,
        prev_action: Option<u16>,
        learn: bool,
    ) -> Result<AgencyStep, CoreError> {
        if let Some(a) = prev_action
            && a >= self.cfg.num_actions
        {
            return Err(CoreError::InvalidAction {
                action: a,
                num_actions: self.cfg.num_actions,
            });
        }
        self.tick += 1;
        let Some(frame) = frame else {
            self.missing();
            return Ok(self.receipt((0, 0), (0, 0), 0.0));
        };
        let mco = self
            .mc
            .observe_ed(frame, self.cfg.use_motion_comp, self.cfg.use_event_driven)?;
        let (w, h, (gx, gy)) = (
            usize::from(self.cfg.width),
            usize::from(self.cfg.height),
            mco.shift,
        );
        match prev_action {
            Some(a) if self.last_act == Some(a) => {
                self.key_streak = self.key_streak.saturating_add(1)
            }
            Some(a) => {
                self.last_act = Some(a);
                self.key_streak = 1;
            }
            None => {
                self.last_act = None;
                self.key_streak = 0;
            }
        }
        let clean_a = if self.key_streak >= u16::from(self.cfg.base_hold.min(3)) {
            prev_action
        } else {
            None
        };
        let mut pred_ego = (0i8, 0i8);

        // 1. Global shift dual pathway (first-person off-screen ego-motion vs jitter / auto-scroll).
        if mco.transition_valid {
            let gd = dir_idx(i32::from(gx), i32::from(gy));
            let mut psoh = [0u8; 9];
            psoh[self.prev_shift_dir] = 1;
            let ew_p = self.ego_world.predict(&psoh);
            let wd = argmax(&ew_p);
            let w_pred = if ew_p[wd] >= 0.35 {
                wd
            } else {
                self.prev_shift_dir
            };
            let ew_alt = if w_pred == gd { 0.0f32 } else { 1.0 };
            if let Some(a) = clean_a {
                let mut aoh = vec![0u8; usize::from(self.cfg.num_actions)];
                aoh[usize::from(a)] = 1;
                let es_p = self.ego_self.predict(&aoh);
                let pd = argmax(&es_p);
                if es_p[pd] >= 0.35 {
                    pred_ego = (DIRS[pd].0 as i8, DIRS[pd].1 as i8);
                }
                let (es_err, conf) = (
                    if pd == gd && es_p[gd] >= 0.35 {
                        0.0
                    } else {
                        1.0
                    },
                    top2_conf(&es_p),
                );
                if learn {
                    self.ego_gate.observe(
                        self.tick,
                        es_err,
                        ew_alt,
                        conf,
                        es_err > 0.5,
                        Some(brier_of(conf, es_err)),
                    );
                    self.ego_self.update(&aoh, gd, 0.22);
                    self.action_updates += 1;
                }
            }
            if learn {
                self.ego_world.update(&psoh, gd, 0.50);
            }
            self.prev_shift_dir = gd;
        }
        if !self.has_prev1 {
            self.prev1.copy_from_slice(frame.cells);
            self.has_prev1 = true;
            return Ok(self.receipt((gx, gy), pred_ego, 0.0));
        }
        if gx != 0 || gy != 0 {
            self.warp(gx, gy);
        }
        let curr = frame.cells;
        let (mut cur_onsets, mut cur_offsets) = (Vec::new(), Vec::new());
        if self.cfg.use_event_driven {
            for i in 0..w * h {
                let (c, p) = (curr[i], self.prev1[i]);
                if c == 1 && p == 0 {
                    self.on_age[i] = 0;
                    cur_onsets.push(i);
                } else {
                    self.on_age[i] = self.on_age[i].saturating_add(1);
                }
                if c == 0 && p == 1 {
                    self.off_age[i] = 0;
                    cur_offsets.push(i);
                } else {
                    self.off_age[i] = self.off_age[i].saturating_add(1);
                }
            }
        } else {
            for i in 0..w * h {
                self.on_age[i] = if curr[i] == 1 && self.prev1[i] == 0 {
                    0
                } else {
                    self.on_age[i].saturating_add(1)
                };
                self.off_age[i] = if curr[i] == 0 && self.prev1[i] == 1 {
                    0
                } else {
                    self.off_age[i].saturating_add(1)
                };
            }
        }
        if !self.has_prev2 {
            self.prev2.copy_from_slice(&self.prev1);
            self.prev1.copy_from_slice(curr);
            if self.cfg.use_event_driven {
                self.prev_onsets = cur_onsets;
            }
            self.has_prev2 = true;
            return Ok(self.receipt((gx, gy), pred_ego, 0.0));
        }

        // 2. Read-only action kernel K(a) & pre-observation belief transport (uniform across all `base_hold`).
        let (hold_scale, attn_damp) = (
            1.0 / f32::from(self.cfg.base_hold).sqrt(),
            1.0 - 0.80 * self.local_gate.authority() * self.vis_conf,
        );
        let (ps_vec, k_dir, ps_conf) = if let Some(a) = clean_a {
            let mut aoh = vec![0u8; usize::from(self.cfg.num_actions)];
            aoh[usize::from(a)] = 1;
            let p = self.self_local.predict(&aoh);
            let (d, pc) = (argmax(&p), top2_conf(&p));
            (
                Some((aoh, p)),
                if p[d] >= 0.40 && d != STAY {
                    DIRS[d]
                } else {
                    (0, 0)
                },
                pc,
            )
        } else {
            (None, (0, 0), 0.0)
        };
        let prior_peak = self.belief_peak();
        let has_recent_on = (0..w * h).any(|i| self.on_age[i] <= EDGE_WIN);
        let peak_left = prior_peak.is_some_and(|(px, py, _)| {
            px < 0
                || py < 0
                || px >= w as i32
                || py >= h as i32
                || self.occluded
                || curr[py as usize * w + px as usize] == 0
                || self.edge_shifted_near(curr, px, py, k_dir)
        });
        if self.cfg.use_transport && k_dir != (0, 0) && peak_left {
            self.transport_belief(curr, k_dir.0, k_dir.1);
        } else if self.cfg.use_transport
            && !self.occluded
            && let Some((px, py, _)) = prior_peak
            && px >= 0
            && py >= 0
            && px < w as i32
            && py < h as i32
            && curr[py as usize * w + px as usize] == 0
        {
            let (pi, mut cd, mut cn) = (py as usize * w + px as usize, (0i32, 0i32), 0u8);
            for &(ox, oy) in &CARD4 {
                let (nx, ny) = (px + ox, py + oy);
                if nx >= 0 && ny >= 0 && nx < w as i32 && ny < h as i32 {
                    let ni = ny as usize * w + nx as usize;
                    if self.prev1[ni] == 1 && curr[ni] == 1 {
                        cd = (ox, oy);
                        cn += 1;
                    }
                }
            }
            let shift_c = if cn == 1 {
                cd
            } else if self.vel_age[pi] <= 48 && (self.vel_x[pi] != 0 || self.vel_y[pi] != 0) {
                let (vx, vy) = (i32::from(self.vel_x[pi]), i32::from(self.vel_y[pi]));
                let (nx, ny) = (px + vx, py + vy);
                if nx >= 0
                    && ny >= 0
                    && nx < w as i32
                    && ny < h as i32
                    && curr[ny as usize * w + nx as usize] == 1
                {
                    (vx, vy)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            if shift_c != (0, 0) {
                self.transport_belief(curr, shift_c.0, shift_c.1);
            }
        }
        self.pre_belief.copy_from_slice(&self.belief);

        // 3. Shared-weight local 3x3 dual pathway (`world_local` vs `self_local`) + slow local velocity trace.
        let mut pre_at_onset = 0.0f32;
        if self.cfg.use_event_driven {
            for &i in &cur_onsets {
                pre_at_onset = pre_at_onset.max(self.pre_belief_at((i % w) as i32, (i / w) as i32));
            }
        } else {
            for i in 0..w * h {
                if curr[i] == 1 && self.prev1[i] == 0 {
                    pre_at_onset =
                        pre_at_onset.max(self.pre_belief_at((i % w) as i32, (i / w) as i32));
                }
            }
        }
        let (mut gate_sample, mut seed_cand, mut any_pos_vis) =
            (None::<(f32, f32, f32, f32)>, None::<(i32, i32, f32)>, false);
        let (mut surp_cnt, mut surp_obs) = (0u32, None::<(usize, i32, i32)>);
        let mut vel_writes: Vec<(usize, i8, i8)> = Vec::new();
        let dense_pass = !self.cfg.use_event_driven
            || (learn && (self.tick <= 256 || self.tick.is_multiple_of(16)));
        let active_ev: Vec<usize> = if dense_pass {
            Vec::new()
        } else {
            let mut v = cur_offsets.clone();
            if learn && gx == 0 && gy == 0 {
                v.extend_from_slice(&self.prev_onsets);
            } else if learn {
                for i in 0..w * h {
                    if self.prev1[i] == 1 && curr[i] == 1 && self.prev2[i] == 0 {
                        v.push(i);
                    }
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        };
        let iter_n = if dense_pass { w * h } else { active_ev.len() };
        for idx_k in 0..iter_n {
            let pi = if dense_pass { idx_k } else { active_ev[idx_k] };
            let (x, y) = ((pi % w) as i32, (pi / w) as i32);
            if self.prev1[pi] == 0 {
                continue;
            }
            if curr[pi] == 1 {
                if learn
                    && (self.prev2[pi] == 0 || self.tick <= 256 || self.tick.is_multiple_of(16))
                {
                    let (wf, _) = self.world_feat(x, y);
                    if self.prev2[pi] == 0 || self.world_local.predict(&wf)[STAY] < 0.95 {
                        self.world_local.update(&wf, STAY, 0.45);
                    }
                }
                continue;
            }
            let (wf, inert) = self.world_feat(x, y);
            let pw = self.world_local.predict(&wf);
            let (mut onsets, mut n_on, mut rigid_trail) =
                ([(0usize, 0i32, 0i32); 8], 0usize, false);
            for &(ox, oy) in &NBR8 {
                let (nx, ny) = (x + ox, y + oy);
                if nx >= 0
                    && ny >= 0
                    && nx < w as i32
                    && ny < h as i32
                    && curr[ny as usize * w + nx as usize] == 1
                    && self.prev1[ny as usize * w + nx as usize] == 0
                {
                    onsets[n_on] = (dir_idx(ox, oy), nx, ny);
                    n_on += 1;
                }
            }
            if n_on == 0 && has_recent_on {
                let (mut cont, mut nc) = ([(0usize, 0i32, 0i32); 8], 0usize);
                for &(ox, oy) in &CARD4 {
                    let (nx, ny) = (x + ox, y + oy);
                    if nx >= 0
                        && ny >= 0
                        && nx < w as i32
                        && ny < h as i32
                        && curr[ny as usize * w + nx as usize] == 1
                        && self.prev1[ny as usize * w + nx as usize] == 1
                        && self.has_aligned_edge(curr, x, y, ox, oy, true)
                    {
                        cont[nc] = (dir_idx(ox, oy), nx, ny);
                        nc += 1;
                    }
                }
                if nc == 1 {
                    onsets[0] = cont[0];
                    n_on = 1;
                    rigid_trail = true;
                }
            }
            if n_on == 0 {
                continue;
            }

            let prior_p = prior_peak.map_or(0.0, |(bx, by, bv)| {
                if (bx == x && by == y)
                    || (rigid_trail && (bx - x).abs() <= 2 && (by - y).abs() <= 2)
                {
                    bv
                } else {
                    0.0
                }
            });
            let wd = argmax(&pw);
            let has_slow_inert = (3..=48).contains(&self.vel_age[pi])
                && (self.vel_x[pi] != 0 || self.vel_y[pi] != 0);
            for &(d, nx, ny) in &onsets[..n_on] {
                let ew = if let Some(id) = inert {
                    if d == id { 0.0f32 } else { 1.0 }
                } else if pw[wd] >= 0.35 {
                    if d == wd { 0.0 } else { 1.0 }
                } else if has_slow_inert {
                    if self.slow_inert_match(pi, d) {
                        0.0
                    } else {
                        1.0
                    }
                } else if d == STAY {
                    0.0
                } else {
                    1.0
                };
                if let Some((_, ref ps)) = ps_vec {
                    let es = if argmax(ps) == d && ps[d] >= 0.40 {
                        0.0
                    } else {
                        1.0
                    };
                    let (delta, bi) = (
                        ew - es,
                        (ny as usize + BELIEF_MARGIN) * self.pw + (nx as usize + BELIEF_MARGIN),
                    );
                    if delta > 0.25 && seed_cand.is_none_or(|(_, _, bs)| ps[d] > bs) {
                        seed_cand = Some((nx, ny, ps[d]));
                    }
                    if es < 0.5
                        && (self.pre_belief[bi] > 0.08
                            || prior_p > 0.08
                            || (delta > 0.25 && self.pre_belief_at(x, y) > 0.08))
                    {
                        self.belief[bi] =
                            (self.belief[bi] + if delta > 0.25 { 0.85 } else { 0.45 }).min(2.0);
                        any_pos_vis = true;
                    } else if delta < -0.25 {
                        self.belief[bi] *= 0.05;
                    }
                    let gsc = prior_p + self.pre_belief_at(nx, ny);
                    if n_on == 1
                        && !(k_dir == (0, 0) && ew < 0.5)
                        && prior_p > 0.10
                        && gate_sample.is_none_or(|(bp, _, _, _)| gsc > bp)
                    {
                        gate_sample = Some((gsc, es, ew, ps_conf));
                    }
                }
            }
            if n_on == 1 {
                let (d, nx, ny) = onsets[0];
                let (dx, dy) = DIRS[d];
                let (nvx, nvy) = (
                    if dx != 0 { dx as i8 } else { self.vel_x[pi] },
                    if dy != 0 { dy as i8 } else { self.vel_y[pi] },
                );
                vel_writes.push((ny as usize * w + nx as usize, nvx, nvy));
                if rigid_trail {
                    for s in 1..=4 {
                        let (rx, ry) = (nx + dx * s, ny + dy * s);
                        if rx < 0
                            || ry < 0
                            || rx >= w as i32
                            || ry >= h as i32
                            || curr[ry as usize * w + rx as usize] == 0
                        {
                            break;
                        }
                        vel_writes.push((ry as usize * w + rx as usize, nvx, nvy));
                    }
                }
                if learn {
                    let is_inert = inert == Some(d) || self.slow_inert_match(pi, d);
                    let ew_surp = (1.0 - pw[d]).min(if is_inert { 0.0 } else { 1.0 });
                    let blr = 0.35 * hold_scale;
                    let dw = if !self.occluded
                        && !prior_peak
                            .is_some_and(|(px, py, _)| (px - x).abs() + (py - y).abs() <= 2)
                    {
                        attn_damp
                    } else {
                        1.0
                    };
                    if let Some((ref aoh, _)) = ps_vec
                        && ew_surp > 0.45
                    {
                        surp_cnt += 1;
                        surp_obs = Some((d, nx, ny));
                        self.self_local.update(aoh, d, blr * dw * ew_surp);
                        self.action_updates += 1;
                    }
                    self.world_local.update(&wf, d, 0.55);
                }
            }
        }
        // Multi-pixel rigid body leading edge (verified by aligned recent trailing offset <= EDGE_WIN
        // AND directional coherence so dense multi-directional white TV static cannot cherry-pick a win).
        let lead_n = if self.cfg.use_event_driven {
            cur_onsets.len()
        } else {
            w * h
        };
        let mut lead_hits: Vec<(
            usize,
            i32,
            i32,
            i32,
            i32,
            usize,
            f32,
            Option<(i32, i32, f32)>,
        )> = Vec::new();
        let (mut all_lead_dirs, mut near_lead_dirs) = (0u8, 0u8);
        for idx_k in 0..lead_n {
            let i = if self.cfg.use_event_driven {
                cur_onsets[idx_k]
            } else {
                idx_k
            };
            if !self.cfg.use_event_driven && (curr[i] != 1 || self.prev1[i] != 0) {
                continue;
            }
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            for (ci, &(ox, oy)) in CARD4.iter().enumerate() {
                let (bx, by) = (x - ox, y - oy);
                if bx >= 0 && by >= 0 && bx < w as i32 && by < h as i32 {
                    let b_idx = by as usize * w + bx as usize;
                    if self.prev1[b_idx] == 1
                        && curr[b_idx] == 1
                        && self.has_aligned_edge(curr, x, y, -ox, -oy, false)
                    {
                        let d = dir_idx(ox, oy);
                        let slow_m = self.slow_inert_match(b_idx, d);
                        let ew = if slow_m { 0.0f32 } else { 1.0 };
                        let near_rad = 2 * self.res_scale();
                        let near = prior_peak
                            .filter(|&(px, py, _)| (px - bx).abs() + (py - by).abs() <= near_rad);
                        if ew > 0.5 {
                            all_lead_dirs |= 1u8 << ci;
                            if near.is_some() {
                                near_lead_dirs |= 1u8 << ci;
                            }
                        }
                        lead_hits.push((i, x, y, ox, oy, d, ew, near));
                    }
                }
            }
        }
        let lead_coherent = all_lead_dirs != 0b1111;
        let near_coherent =
            (near_lead_dirs & 0b0011) != 0b0011 && (near_lead_dirs & 0b1100) != 0b1100;
        for (i, x, y, ox, oy, d, ew, near) in lead_hits {
            let b_idx = (y - oy) as usize * w + (x - ox) as usize;
            if lead_coherent && let Some((ref aoh, ref ps)) = ps_vec {
                let es = if argmax(ps) == d && ps[d] >= 0.40 {
                    0.0
                } else {
                    1.0
                };
                if es < 0.5 {
                    if ew > 0.5 && seed_cand.is_none_or(|(_, _, bs)| ps[d] > bs) {
                        seed_cand = Some((x, y, ps[d]));
                    }
                    if near.is_some() && near_coherent {
                        self.belief[(y as usize + BELIEF_MARGIN) * self.pw
                            + (x as usize + BELIEF_MARGIN)] += 0.60;
                        any_pos_vis = true;
                    }
                }
                if near_coherent
                    && !(k_dir == (0, 0) && ew < 0.5)
                    && let Some((_, _, pv)) = near
                    && gate_sample.is_none_or(|(bp, _, _, _)| pv > bp)
                {
                    gate_sample = Some((pv, es, ew, ps_conf));
                }
                let llr = (0.25 * hold_scale)
                    * if !self.occluded && near.is_none() {
                        attn_damp
                    } else {
                        1.0
                    };
                if learn && ew > 0.5 && (near.is_none() || near_coherent) {
                    self.self_local.update(aoh, d, llr);
                    self.action_updates += 1;
                }
            }
            let (nvx, nvy) = (
                if ox != 0 { ox as i8 } else { self.vel_x[b_idx] },
                if oy != 0 { oy as i8 } else { self.vel_y[b_idx] },
            );
            vel_writes.push((i, nvx, nvy));
        }
        for i in 0..w * h {
            if curr[i] == 1 {
                self.vel_age[i] = self.vel_age[i].saturating_add(1);
            } else {
                self.vel_x[i] = 0;
                self.vel_y[i] = 0;
                self.vel_age[i] = 255;
            }
        }
        for (idx, vx, vy) in vel_writes {
            if curr[idx] == 1 {
                self.vel_x[idx] = vx;
                self.vel_y[idx] = vy;
                self.vel_age[idx] = 0;
            }
        }

        // 4. Suppress visibly empty interior cells ONLY (preserve off-screen margin & opaque occluders!).
        for y in 0..h {
            let r = (y + BELIEF_MARGIN) * self.pw + BELIEF_MARGIN;
            for x in 0..w {
                if curr[y * w + x] == 0 {
                    self.belief[r + x] = 0.0;
                }
            }
        }
        let open_ahead = k_dir != (0, 0)
            && self.belief_peak().is_some_and(|(px, py, _)| {
                let (nx, ny) = (px + k_dir.0, py + k_dir.1);
                nx >= 0
                    && ny >= 0
                    && nx < w as i32
                    && ny < h as i32
                    && curr[ny as usize * w + nx as usize] == 0
            });
        let ray_lim = 4 * self.res_scale();
        let ray_open = k_dir != (0, 0)
            && self.belief_peak().is_some_and(|(mut cx, mut cy, _)| {
                let (po, qo) = (-k_dir.1, k_dir.0);
                for s in 1..=ray_lim {
                    cx += k_dir.0;
                    cy += k_dir.1;
                    if cx < 0 || cy < 0 || cx >= w as i32 || cy >= h as i32 {
                        return false;
                    }
                    let ci = cy as usize * w + cx as usize;
                    if curr[ci] == 0 {
                        return true;
                    }
                    if s == 1
                        && [(po, qo), (-po, -qo)].iter().any(|&(ox, oy)| {
                            let (qx, qy) = (cx + ox, cy + oy);
                            qx >= 0
                                && qy >= 0
                                && qx < w as i32
                                && qy < h as i32
                                && curr[qy as usize * w + qx as usize] == 1
                                && self.prev1[qy as usize * w + qx as usize] == 1
                        })
                    {
                        return false;
                    }
                }
                false
            });
        if any_pos_vis {
            self.stale_peak = 0;
        } else if !self.occluded && ray_open {
            self.stale_peak = self.stale_peak.saturating_add(1);
        }
        let bmax = self.belief.iter().copied().fold(0.0f32, f32::max);
        let stale_lim = 16u16 * u16::from(self.cfg.base_hold.min(4));
        let allow_reanchor = bmax < 0.08
            || (self.occluded && self.vis_conf < 0.35)
            || (!self.occluded && self.stale_peak >= stale_lim);
        if allow_reanchor
            && let Some((sx, sy, sc)) = seed_cand
            && sc >= if bmax < 0.08 { 0.45 } else { 0.65 }
        {
            if learn
                && bmax >= 0.08
                && self.stale_peak >= stale_lim
                && self.last_anchor.is_some_and(|(lx, ly)| {
                    (lx - sx).abs() + (ly - sy).abs() > 3 * self.res_scale()
                })
            {
                self.local_gate.reset_for_transfer();
            }
            self.belief.fill(0.0);
            self.belief[(sy as usize + BELIEF_MARGIN) * self.pw + (sx as usize + BELIEF_MARGIN)] =
                1.0;
            self.occluded = false;
            self.vis_conf = 0.5;
            self.stale_peak = 0;
            self.last_anchor = Some((sx, sy));
        } else if bmax < 0.08 {
            self.vis_conf *= 0.85;
            if self.vis_conf < 0.02 {
                self.occluded = false;
            }
        } else {
            let sum: f32 = self.belief.iter().sum();
            if sum > 1e-6 {
                for v in &mut self.belief {
                    *v /= sum;
                }
            }
            if let Some((px, py, _)) = self.belief_peak() {
                if px < 0 || py < 0 || px >= w as i32 || py >= h as i32 {
                    self.occluded = true;
                    self.vis_conf *= 0.90;
                } else if any_pos_vis
                    || (self.occluded
                        && self.prev1[py as usize * w + px as usize] == 0
                        && curr[py as usize * w + px as usize] == 1)
                {
                    self.occluded = false;
                    self.vis_conf = (self.vis_conf * 0.5 + 0.5).min(1.0);
                    self.last_anchor = Some((px, py));
                } else if peak_left
                    && self.prev1[py as usize * w + px as usize] == 1
                    && curr[py as usize * w + px as usize] == 1
                    && !self.edge_shifted_near(curr, px, py, k_dir)
                    && CARD4
                        .iter()
                        .filter(|&&(ox, oy)| {
                            let (nx, ny) = (px + ox, py + oy);
                            nx >= 0
                                && ny >= 0
                                && nx < w as i32
                                && ny < h as i32
                                && self.prev1[ny as usize * w + nx as usize] == 1
                                && curr[ny as usize * w + nx as usize] == 1
                        })
                        .count()
                        >= 2
                {
                    self.occluded = true;
                    self.vis_conf *= 0.90;
                }
            }
        }
        if learn {
            if !any_pos_vis
                && !self.occluded
                && self.local_gate.authority() >= 0.30
                && let Some((ref aoh, _)) = ps_vec
                && self.belief_peak().is_some_and(|(px, py, _)| {
                    px >= 0
                        && py >= 0
                        && px < w as i32
                        && py < h as i32
                        && curr[py as usize * w + px as usize] == 1
                        && (k_dir == (0, 0) || ray_open)
                })
            {
                self.self_local.update(aoh, STAY, 0.018 * hold_scale);
                self.action_updates += 1;
            }
            if let Some((_, es, ew, conf)) = gate_sample {
                self.local_gate.observe(
                    self.tick,
                    es,
                    ew,
                    conf,
                    es > 0.5,
                    Some(brier_of(conf, es)),
                );
            } else if !self.occluded && open_ahead && self.stale_peak >= stale_lim {
                self.local_gate.observe(
                    self.tick,
                    1.0,
                    0.0,
                    ps_conf,
                    true,
                    Some(brier_of(ps_conf, 1.0)),
                );
            } else if !self.occluded && self.belief_peak().is_none() && prev_action.is_some() {
                self.local_gate
                    .decay_absent(0.92f32.powf(1.0 / f32::from(self.cfg.base_hold)));
            }
            if self.cfg.use_body_slots {
                if surp_cnt == 1
                    && let (Some((aoh, ps)), Some((sd, snx, sny))) = (&ps_vec, surp_obs)
                {
                    let cur_es = if argmax(ps) == sd && ps[sd] >= 0.40 {
                        0.0f32
                    } else {
                        1.0
                    };
                    self.cur_err_ema = 0.72 * self.cur_err_ema + 0.28 * cur_es;
                    if self.cur_err_ema >= 0.35 && !self.slots_armed {
                        for g in &mut self.slot_gates {
                            g.reset_for_transfer();
                        }
                        self.slots_armed = true;
                    } else if self.cur_err_ema < 0.08 {
                        self.slots_armed = false;
                    }
                    if self.slots_armed && !self.body_slots.is_empty() {
                        let (na, mut best_r) =
                            (usize::from(self.cfg.num_actions), None::<(usize, f32)>);
                        let cur_sig = Self::map_sig(&self.self_local, na);
                        for (si, (sm, sg)) in self
                            .body_slots
                            .iter()
                            .zip(self.slot_gates.iter_mut())
                            .enumerate()
                        {
                            let sp = sm.predict(aoh);
                            let (d_s, c_s) = (argmax(&sp), top2_conf(&sp));
                            let es = if d_s == sd && sp[d_s] >= 0.40 {
                                0.0
                            } else {
                                1.0
                            };
                            sg.observe(
                                self.tick,
                                es,
                                cur_es,
                                c_s,
                                es > 0.5,
                                Some(brier_of(c_s, es)),
                            );
                            let sa = sg.authority();
                            if sa >= 0.35
                                && sg.expected_err() < 0.20
                                && Self::map_sig(sm, na) != cur_sig
                                && best_r.is_none_or(|(_, ba)| sa > ba)
                            {
                                best_r = Some((si, sa));
                            }
                        }
                        if let Some((si, _)) = best_r {
                            self.self_local = self.body_slots[si].clone();
                            self.cur_err_ema = 0.0;
                            self.slots_armed = false;
                            self.belief.fill(0.0);
                            self.belief[(sny as usize + BELIEF_MARGIN) * self.pw
                                + (snx as usize + BELIEF_MARGIN)] = 1.0;
                            self.occluded = false;
                            self.vis_conf = 0.75;
                            self.stale_peak = 0;
                            self.last_anchor = Some((snx, sny));
                        }
                    }
                }
                if self.local_gate.authority() >= 0.80 && self.cur_err_ema < 0.06 && any_pos_vis {
                    self.archive_body_slot();
                }
            }
        }
        self.prev2.copy_from_slice(&self.prev1);
        self.prev1.copy_from_slice(curr);
        if self.cfg.use_event_driven {
            self.prev_onsets = cur_onsets;
        }
        Ok(self.receipt((gx, gy), pred_ego, pre_at_onset))
    }

    #[inline]
    fn res_scale(&self) -> i32 {
        if self.cfg.width > 24 || self.cfg.height > 24 {
            (i32::from(self.cfg.width.max(self.cfg.height)) / 16).max(1)
        } else {
            1
        }
    }
    fn receipt(&self, gs: (i8, i8), pe: (i8, i8), pre_on: f32) -> AgencyStep {
        let pk = self.belief_peak();
        AgencyStep {
            tick: self.tick,
            global_shift: gs,
            pred_ego_shift: pe,
            exafferent_shift: (gs.0 - pe.0, gs.1 - pe.1),
            ego_auth: self.ego_gate.authority(),
            local_auth: self.local_gate.authority(),
            vis_conf: self.vis_conf,
            occluded: self.occluded,
            mode: self.mode(),
            peak_pos: pk.map(|(x, y, _)| (x, y)),
            peak_val: pk.map_or(0.0, |(_, _, v)| v),
            pre_belief_at_onset: pre_on,
        }
    }
    fn world_feat(&self, x: i32, y: i32) -> ([u8; 17], Option<usize>) {
        let (w, h, mut f) = (
            i32::from(self.cfg.width),
            i32::from(self.cfg.height),
            [0u8; 17],
        );
        let was = self.prev2[y as usize * w as usize + x as usize] == 1;
        f[STAY] = u8::from(was);
        let (mut sc, mut sd) = (0u8, (0i32, 0i32));
        for (k, &(ox, oy)) in NBR8.iter().enumerate() {
            let (nx, ny) = (x + ox, y + oy);
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                f[9 + k] = 1;
                continue;
            }
            let ni = ny as usize * w as usize + nx as usize;
            if self.prev2[ni] == 1 && self.prev1[ni] == 0 {
                f[dir_idx(ox, oy)] = 1;
                sc += 1;
                sd = (ox, oy);
            }
            if self.prev1[ni] == 1 && self.prev2[ni] == 1 {
                f[9 + k] = 1;
            }
        }
        (
            f,
            if !was && sc == 1 {
                Some(dir_idx(-sd.0, -sd.1))
            } else if was && sc == 0 {
                Some(STAY)
            } else {
                None
            },
        )
    }
    fn has_aligned_edge(
        &self,
        curr: &[u8],
        x: i32,
        y: i32,
        ox: i32,
        oy: i32,
        want_onset: bool,
    ) -> bool {
        let (w, h) = (i32::from(self.cfg.width), i32::from(self.cfg.height));
        let lim = 5 * self.res_scale();
        for s in 1..=lim {
            let (nx, ny) = (x + ox * s, y + oy * s);
            if nx < 0 || ny < 0 || nx >= w || ny >= h {
                return false;
            }
            let i = ny as usize * w as usize + nx as usize;
            if want_onset {
                if self.on_age[i] <= EDGE_WIN && curr[i] == 1 {
                    return true;
                }
                if self.prev1[i] == 0 {
                    return false;
                }
            } else {
                if self.off_age[i] <= EDGE_WIN && curr[i] == 0 {
                    return true;
                }
                if curr[i] == 0 {
                    return false;
                }
            }
        }
        false
    }
    fn edge_shifted_near(&self, curr: &[u8], x: i32, y: i32, kd: (i32, i32)) -> bool {
        if kd == (0, 0) {
            return false;
        }
        let (w, h) = (i32::from(self.cfg.width), i32::from(self.cfg.height));
        let lim = 3 * self.res_scale();
        for dir in [1, -1] {
            for s in 1..=lim {
                let (nx, ny) = (x + kd.0 * s * dir, y + kd.1 * s * dir);
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    break;
                }
                let i = ny as usize * w as usize + nx as usize;
                if curr[i] == 1 && self.prev1[i] == 0 {
                    return true;
                }
                if curr[i] == 0 {
                    break;
                }
            }
        }
        false
    }
    fn transport_belief(&mut self, curr: &[u8], dx: i32, dy: i32) {
        let (m, w, h, mut next) = (
            BELIEF_MARGIN as i32,
            i32::from(self.cfg.width),
            i32::from(self.cfg.height),
            vec![0.0f32; self.pw * self.ph],
        );
        let iv = |px: i32, py: i32| px >= m && py >= m && px < m + w && py < m + h;
        for by in 0..self.ph as i32 {
            for bx in 0..self.pw as i32 {
                let v = self.belief[by as usize * self.pw + bx as usize];
                if v <= 1e-5 {
                    continue;
                }
                let (mut tx, mut ty) = (
                    (bx + dx).clamp(0, self.pw as i32 - 1),
                    (by + dy).clamp(0, self.ph as i32 - 1),
                );
                if iv(bx, by)
                    && !iv(tx, ty)
                    && curr[(by - m) as usize * w as usize + (bx - m) as usize] == 1
                {
                    tx = bx;
                    ty = by;
                }
                let (ti, tv) = (ty as usize * self.pw + tx as usize, iv(tx, ty));
                next[ti] += v * 0.88;
                for (ox, oy) in CARD4 {
                    let (sx, sy) = (
                        (tx + ox).clamp(0, self.pw as i32 - 1),
                        (ty + oy).clamp(0, self.ph as i32 - 1),
                    );
                    if iv(sx, sy) == tv {
                        next[sy as usize * self.pw + sx as usize] += v * 0.03;
                    } else {
                        next[ti] += v * 0.03;
                    }
                }
            }
        }
        self.belief = next;
    }
    fn warp(&mut self, gx: i8, gy: i8) {
        let (w, h, dx, dy) = (
            usize::from(self.cfg.width),
            usize::from(self.cfg.height),
            i32::from(gx),
            i32::from(gy),
        );
        let n = w * h;
        let (mut p1, mut p2, mut nb) =
            (vec![0u8; n], vec![0u8; n], vec![0.0f32; self.pw * self.ph]);
        let (mut vx, mut vy, mut va, mut oa, mut fa) = (
            vec![0i8; n],
            vec![0i8; n],
            vec![255u8; n],
            vec![255u8; n],
            vec![255u8; n],
        );
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            let (sx, sy) = (x as i32 - dx, y as i32 - dy);
            if sx >= 0 && sy >= 0 && sx < w as i32 && sy < h as i32 {
                let (di, si) = (y * w + x, sy as usize * w + sx as usize);
                p1[di] = self.prev1[si];
                p2[di] = self.prev2[si];
                vx[di] = self.vel_x[si];
                vy[di] = self.vel_y[si];
                va[di] = self.vel_age[si];
                oa[di] = self.on_age[si];
                fa[di] = self.off_age[si];
            }
        }
        for (y, x) in (0..self.ph).flat_map(|y| (0..self.pw).map(move |x| (y, x))) {
            let (sx, sy) = (x as i32 - dx, y as i32 - dy);
            if sx >= 0 && sy >= 0 && sx < self.pw as i32 && sy < self.ph as i32 {
                nb[y * self.pw + x] = self.belief[sy as usize * self.pw + sx as usize];
            }
        }
        self.prev1 = p1;
        self.prev2 = p2;
        self.belief = nb;
        self.vel_x = vx;
        self.vel_y = vy;
        self.vel_age = va;
        self.on_age = oa;
        self.off_age = fa;
        if let Some((lx, ly)) = self.last_anchor {
            self.last_anchor = Some((lx + dx, ly + dy));
        }
    }
    pub fn save_bytes(&self) -> Result<Vec<u8>, CoreError> {
        serde_json::to_vec(self).map_err(|e| CoreError::Serialization(e.to_string()))
    }
    pub fn load_bytes(bytes: &[u8]) -> Result<Self, CoreError> {
        let a: Self =
            serde_json::from_slice(bytes).map_err(|e| CoreError::Serialization(e.to_string()))?;
        a.cfg.validate()?;
        Ok(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_action_assemblies_zero_crosstalk() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut m = SparseMap::new_disjoint(16, 8, 5140, mode);
            let (mut x0, mut x2) = ([0u8; 16], [0u8; 16]);
            x0[0] = 1;
            x2[2] = 1;
            for _ in 0..40 {
                m.update(&x0, 5, 0.35);
                m.update(&x2, 3, 0.35);
            }
            for b in (0..16).filter(|&i| i != 0 && i != 2) {
                let mut xb = [0u8; 16];
                xb[b] = 1;
                assert!(m.predict(&xb).iter().all(|&v| v == 0.0));
            }
        }
    }
    #[test]
    fn read_only_query_missing_and_actionless_invariants() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut rf = ReafferenceField::new(AgencyConfig::new(10, 8, 4, 42, mode)).unwrap();
            let mut f = vec![0u8; 80];
            f[3 * 10 + 4] = 1;
            rf.reconnect(SensoryInput::new(10, 8, &f)).unwrap();
            for t in 0..20usize {
                f.fill(0);
                f[(2 + (t % 4)) * 10 + (2 + ((t * 3) % 6))] = 1;
                rf.step(Some(SensoryInput::new(10, 8, &f)), None, true)
                    .unwrap();
            }
            assert_eq!(rf.action_updates, 0);
            let snap = rf.save_bytes().unwrap();
            for c in 0..4 {
                let _ = rf.query_local(c).unwrap();
                let _ = rf.query_ego(c).unwrap();
            }
            assert!(rf.query_local(4).is_err() && rf.save_bytes().unwrap() == snap);
            let mut cp = ReafferenceField::load_bytes(&snap).unwrap();
            for t in 0..10usize {
                let inp = if t == 4 {
                    None
                } else {
                    f.fill(0);
                    f[4 * 10 + (1 + t % 7)] = 1;
                    Some(SensoryInput::new(10, 8, &f))
                };
                assert_eq!(
                    rf.step(inp, Some((t % 4) as u16), true).unwrap(),
                    cp.step(inp, Some((t % 4) as u16), true).unwrap()
                );
            }
            assert_eq!(
                (rf.missing_ticks, rf.save_bytes().unwrap()),
                (1, cp.save_bytes().unwrap())
            );
        }
    }
    #[test]
    fn body_slots_actionless_readonly_checkpoint_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut cfg = AgencyConfig::new(10, 8, 4, 7240, mode);
            cfg.use_body_slots = true;
            let mut rf = ReafferenceField::new(cfg).unwrap();
            let mut f = vec![0u8; 80];
            f[3 * 10 + 4] = 1;
            rf.reconnect(SensoryInput::new(10, 8, &f)).unwrap();
            for t in 0..16usize {
                f.fill(0);
                f[(2 + (t % 4)) * 10 + (3 + (t % 4))] = 1;
                rf.step(Some(SensoryInput::new(10, 8, &f)), None, true)
                    .unwrap();
            }
            assert_eq!((rf.action_updates, rf.body_slots_len()), (0, 0));
            let (mut x, mut y, mut pa, mut st) = (4i32, 4i32, None, 12345u64);
            for _ in 0..160usize {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let a = ((st >> 32) % 4) as u16;
                let (dx, dy) = match a {
                    0 => (0, -1),
                    1 => (1, 0),
                    2 => (0, 1),
                    _ => (-1, 0),
                };
                f.fill(0);
                f[y as usize * 10 + x as usize] = 1;
                rf.step(Some(SensoryInput::new(10, 8, &f)), pa, true)
                    .unwrap();
                x = (x + dx).clamp(1, 8);
                y = (y + dy).clamp(1, 6);
                pa = Some(a);
            }
            assert_eq!(rf.body_slots_len(), 1);
            let snap = rf.save_bytes().unwrap();
            let mut cp = ReafferenceField::load_bytes(&snap).unwrap();
            for a in 0..4 {
                let _ = rf.query_local(a).unwrap();
            }
            assert_eq!(rf.save_bytes().unwrap(), snap);
            for t in 0..10usize {
                f.fill(0);
                f[(2 + (t % 5)) * 10 + (2 + (t % 6))] = 1;
                assert_eq!(
                    rf.step(
                        Some(SensoryInput::new(10, 8, &f)),
                        Some((t % 4) as u16),
                        true
                    )
                    .unwrap(),
                    cp.step(
                        Some(SensoryInput::new(10, 8, &f)),
                        Some((t % 4) as u16),
                        true
                    )
                    .unwrap()
                );
            }
            assert_eq!(rf.save_bytes().unwrap(), cp.save_bytes().unwrap());
        }
    }

    #[test]
    fn white_noise_tv_static_silence_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            for seed in [7447u64, 7450, 7451] {
                let mut ac = AgencyConfig::new(10, 6, 4, seed + 0x503, mode);
                ac.use_body_slots = true;
                ac.use_event_driven = true;
                let mut rf = ReafferenceField::new(ac).unwrap();
                let (mut rn, mut nb) = (seed ^ 0x503, vec![0u8; 60]);
                for t in 0..240usize {
                    for v in &mut nb {
                        rn = rn
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        *v = ((rn >> 32) & 1) as u8;
                    }
                    let fr = SensoryInput::new(10, 6, &nb);
                    rn = rn
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let a = ((rn >> 32) % 4) as u16;
                    if t == 0 {
                        rf.reconnect(fr).unwrap();
                    }
                    rf.step(Some(fr), Some(a), true).unwrap();
                }
                assert!(
                    rf.local_gate.authority() <= 0.05 && rf.ego_gate.authority() <= 0.05,
                    "mode={mode:?} seed={seed} local_auth={:.3}(w={},l={}) ego_auth={:.3}(w={},l={})",
                    rf.local_gate.authority(),
                    rf.local_gate.wins,
                    rf.local_gate.losses,
                    rf.ego_gate.authority(),
                    rf.ego_gate.wins,
                    rf.ego_gate.losses
                );
            }
        }
    }
}
