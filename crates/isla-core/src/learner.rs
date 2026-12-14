//! Hypothesis discovery engine (`HypothesisLearner`) and dual-use `MetacognitiveLearner`
//! (world predictor + functional self predicting `P(high_conf_error | phi)`).

use crate::expr::{bit, next_u32};
use crate::gate::{EvidenceGate, brier_loss};
use serde::{Deserialize, Serialize};

const RECENT_CAP: usize = 80;
const MAX_SHADOWS: usize = 3;
const SHADOW_TTL: u64 = 480;
const SHADOW_DIST_TTL: u64 = 64;
const SHADOW_MIN_OBS: u64 = 16;
const LEAF_GAMMA: f32 = 0.96;
const PROMOTE_AUTH: f32 = 0.30;
const MIN_GAIN: f32 = 0.02;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LeafStats {
    pub y_sum: f32,
    pub n_eff: f32,
    pub brier_ema: f32,
}

impl LeafStats {
    pub fn new() -> Self {
        Self {
            brier_ema: 0.25,
            ..Default::default()
        }
    }
    pub fn sample_conf(&self) -> f32 {
        (self.n_eff / (self.n_eff + 4.0)).clamp(0.0, 1.0)
    }
    pub fn predict(&self) -> (f32, f32) {
        let p = ((self.y_sum + 0.5) / (self.n_eff + 1.0)).clamp(0.0, 1.0);
        let conf = ((self.n_eff / (self.n_eff + 3.0)) * (2.0 * p - 1.0).abs()).clamp(0.0, 1.0);
        (p, conf)
    }
    pub fn update(&mut self, y: f32) {
        let yc = y.clamp(0.0, 1.0);
        let a = (1.0 / (self.n_eff + 1.0)).max(0.05);
        self.brier_ema += a * (brier_loss(self.predict().0, yc) - self.brier_ema);
        self.y_sum = self.y_sum * LEAF_GAMMA + yc;
        self.n_eff = self.n_eff * LEAF_GAMMA + 1.0;
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ShadowCandidate {
    f1: usize,
    f2: Option<usize>,
    cells: Vec<LeafStats>,
    gate: EvidenceGate,
    obs: u64,
}

impl ShadowCandidate {
    fn new(f1: usize, f2: Option<usize>) -> Self {
        let n = if f2.is_some() { 4 } else { 2 };
        Self {
            f1,
            f2,
            cells: vec![LeafStats::new(); n],
            gate: EvidenceGate::new(),
            obs: 0,
        }
    }
    fn matches(&self, f1: usize, f2: Option<usize>) -> bool {
        (self.f1 == f1 && self.f2 == f2)
            || (f2.is_some() && self.f2 == Some(f1) && Some(self.f1) == f2)
    }
    fn idx(&self, xs: &[u8]) -> usize {
        let b1 = bit(xs, self.f1) as usize;
        self.f2.map_or(b1, |b| (b1 << 1) | bit(xs, b) as usize)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct LeafState {
    stats: LeafStats,
    hce_streak: u32,
    recent: Vec<(u64, Vec<u8>, f32)>,
    shadows: Vec<ShadowCandidate>,
    since_propose: u32,
    stalled_rounds: u32,
}

impl LeafState {
    fn from_stats(stats: LeafStats) -> TreeNode {
        TreeNode::Leaf(Self {
            stats,
            ..Default::default()
        })
    }
    fn frontier_preds(&self, xs: &[u8], path: &[usize], check_dims: usize) -> Vec<f32> {
        let (p0, c0) = self.stats.predict();
        let mut ps = vec![p0];
        for sh in &self.shadows {
            if sh.obs >= 8 && sh.gate.retractions == 0 {
                ps.push(sh.cells[sh.idx(xs)].predict().0);
            }
        }
        if p0 >= 0.65 && c0 >= 0.45 && self.recent.len() >= 8 {
            let d = self.recent[0].1.len().min(check_dims);
            let violated = (0..d).any(|f| {
                !path.contains(&f) && {
                    let v0 = bit(&self.recent[0].1, f);
                    bit(xs, f) != v0 && self.recent.iter().all(|(_, r, _)| bit(r, f) == v0)
                }
            });
            if violated {
                ps.push(0.0);
            }
        }
        ps
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct SplitNode {
    feature: usize,
    left: TreeNode,
    right: TreeNode,
    parent_mirror: LeafStats,
    gate: EvidenceGate,
}

impl SplitNode {
    fn child(&self, xs: &[u8]) -> &TreeNode {
        if bit(xs, self.feature) == 0 {
            &self.left
        } else {
            &self.right
        }
    }
    fn child_mut(&mut self, xs: &[u8]) -> &mut TreeNode {
        if bit(xs, self.feature) == 0 {
            &mut self.left
        } else {
            &mut self.right
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum TreeNode {
    Leaf(LeafState),
    Split(Box<SplitNode>),
}

impl TreeNode {
    fn predict_stats(&self, xs: &[u8]) -> (f32, f32, f32) {
        match self {
            Self::Leaf(l) => {
                let (p, c) = l.stats.predict();
                (p, c, l.stats.sample_conf())
            }
            Self::Split(s) => s.child(xs).predict_stats(xs),
        }
    }
    fn frontier_preds(&self, xs: &[u8], path: &mut Vec<usize>, check_dims: usize) -> Vec<f32> {
        match self {
            Self::Leaf(l) => l.frontier_preds(xs, path, check_dims),
            Self::Split(s) => {
                path.push(s.feature);
                let out = s.child(xs).frontier_preds(xs, path, check_dims);
                path.pop();
                out
            }
        }
    }
    fn count_splits(&self) -> usize {
        match self {
            Self::Leaf(_) => 0,
            Self::Split(s) => 1 + s.left.count_splits() + s.right.count_splits(),
        }
    }
    fn collect_features(&self, out: &mut Vec<usize>) {
        if let Self::Split(s) = self {
            if !out.contains(&s.feature) {
                out.push(s.feature);
            }
            s.left.collect_features(out);
            s.right.collect_features(out);
        }
    }
    fn collect_rules(&self, p: &mut Vec<(usize, u8)>, out: &mut Vec<(Vec<(usize, u8)>, f32, f32)>) {
        match self {
            Self::Leaf(l) => {
                let (pr, c) = l.stats.predict();
                out.push((p.clone(), pr, c));
            }
            Self::Split(s) => {
                for (v, ch) in [(0u8, &s.left), (1u8, &s.right)] {
                    p.push((s.feature, v));
                    ch.collect_rules(p, out);
                    p.pop();
                }
            }
        }
    }
    fn purge_shadows(&mut self, feats: &[usize]) {
        let hit = |f: usize| feats.contains(&f);
        match self {
            Self::Leaf(l) => l.shadows.retain(|s| !hit(s.f1) && !s.f2.is_some_and(hit)),
            Self::Split(s) => {
                s.left.purge_shadows(feats);
                s.right.purge_shadows(feats);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearnerConfig {
    pub max_depth: usize,
    pub seed: u64,
}

impl LearnerConfig {
    pub fn new(seed: u64) -> Self {
        Self { max_depth: 4, seed }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct LearnerMeta {
    max_depth: usize,
    rng: u64,
    promotions: u64,
    merges: u64,
    need_con: bool,
    tick: u64,
    feat_epoch: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HypothesisLearner {
    root: TreeNode,
    meta: LearnerMeta,
}

impl HypothesisLearner {
    pub fn new(cfg: LearnerConfig) -> Self {
        Self {
            root: LeafState::from_stats(LeafStats::new()),
            meta: LearnerMeta {
                max_depth: cfg.max_depth,
                rng: cfg.seed ^ 0x51a7_2002,
                ..Default::default()
            },
        }
    }
    pub fn invalidate_features(&mut self, feats: &[usize]) {
        if feats.is_empty() {
            return;
        }
        let next_valid = self.meta.tick.saturating_add(1);
        for &f in feats {
            if f >= self.meta.feat_epoch.len() {
                self.meta.feat_epoch.resize(f + 1, 0);
            }
            self.meta.feat_epoch[f] = next_valid;
        }
        self.root.purge_shadows(feats);
    }
    pub fn stats(&self) -> (u64, u64) {
        (self.meta.promotions, self.meta.merges)
    }
    pub fn needs_concept_rotation(&self) -> bool {
        self.meta.need_con
    }
    pub fn predict(&self, xs: &[u8]) -> (f32, f32) {
        let (p, c, _) = self.root.predict_stats(xs);
        (p, c)
    }
    pub fn predict_support(&self, xs: &[u8]) -> (f32, f32, f32) {
        self.root.predict_stats(xs)
    }
    pub fn active_splits(&self) -> usize {
        self.root.count_splits()
    }
    pub fn is_mature(&self) -> bool {
        matches!(
            &self.root,
            TreeNode::Split(s) if s.gate.authority() >= 0.50 && s.gate.brier_ema() <= 0.15
        )
    }
    pub fn frontier_predictions(&self, xs: &[u8], check_dims: usize) -> Vec<f32> {
        self.root.frontier_preds(xs, &mut Vec::new(), check_dims)
    }
    pub fn used_features(&self) -> Vec<usize> {
        let mut out = Vec::new();
        self.root.collect_features(&mut out);
        out
    }
    pub fn rules(&self) -> Vec<(Vec<(usize, u8)>, f32, f32)> {
        let mut out = Vec::new();
        self.root.collect_rules(&mut Vec::new(), &mut out);
        out
    }
    pub fn observe(&mut self, xs: &[u8], y: f32, learn: bool) -> (f32, f32, bool) {
        self.observe_guarded(xs, y, learn, false)
    }

    pub fn observe_guarded(
        &mut self,
        xs: &[u8],
        y: f32,
        learn: bool,
        shield: bool,
    ) -> (f32, f32, bool) {
        let yc = y.clamp(0.0, 1.0);
        let (pred, conf) = self.predict(xs);
        let hce = conf >= 0.45 && (pred - yc).abs() >= 0.45;
        let (root, meta) = (&mut self.root, &mut self.meta);
        if learn {
            meta.tick = meta.tick.saturating_add(1);
            meta.need_con = false;
            Self::step_node(root, meta, (xs, yc, shield), &mut Vec::new());
        }
        (pred, conf, hce)
    }

    fn step_node(
        node: &mut TreeNode,
        meta: &mut LearnerMeta,
        obs: (&[u8], f32, bool),
        path: &mut Vec<usize>,
    ) {
        let (xs, y, shield) = obs;
        if let TreeNode::Split(s) = node {
            let (p_sub, c_sub, _) = s.child(xs).predict_stats(xs);
            if !shield {
                let pm = s.parent_mirror.predict().0;
                let wrong = (p_sub >= 0.5) != (y >= 0.5);
                s.gate
                    .observe(brier_loss(p_sub, y), brier_loss(pm, y), c_sub, wrong);
                s.parent_mirror.update(y);
            }
            let worse = s.gate.brier_ema() > s.parent_mirror.brier_ema + 0.04;
            let tied = s.gate.brier_ema() >= s.parent_mirror.brier_ema - 0.015;
            let redundant = matches!(
                (&s.left, &s.right),
                (TreeNode::Leaf(l), TreeNode::Leaf(r))
                    if l.stats.n_eff >= 6.0 && r.stats.n_eff >= 6.0 && (l.stats.predict().0 - r.stats.predict().0).abs() < 0.14
            );
            if (s.gate.retractions >= 1 && s.gate.authority() < 0.20 && worse)
                || (redundant && tied)
            {
                *node = LeafState::from_stats(s.parent_mirror.clone());
                meta.merges += 1;
                return;
            }
            path.push(s.feature);
            Self::step_node(s.child_mut(xs), meta, obs, path);
            path.pop();
            return;
        }
        if let TreeNode::Leaf(leaf) = node
            && let Some((sh, pm)) = Self::step_leaf(leaf, meta, obs, path)
        {
            *node = Self::materialize(sh, pm);
            meta.promotions += 1;
        }
    }

    fn step_leaf(
        leaf: &mut LeafState,
        meta: &mut LearnerMeta,
        obs: (&[u8], f32, bool),
        path: &[usize],
    ) -> Option<(ShadowCandidate, LeafStats)> {
        let (xs, y, shield) = obs;
        let (pred_p, conf_p) = leaf.stats.predict();
        let err_p = brier_loss(pred_p, y);
        let is_hce = conf_p >= 0.45 && (pred_p - y).abs() >= 0.45;
        leaf.hce_streak = u32::from(is_hce && !shield) * (leaf.hce_streak + 1);
        let mut best: Option<(usize, f32)> = None;
        for (si, sh) in leaf.shadows.iter_mut().enumerate() {
            let (warmup, ci) = ((sh.cells.len() as u64) * 2, sh.idx(xs));
            if sh.obs >= warmup {
                let (ps, cs) = sh.cells[ci].predict();
                let wrong = (ps >= 0.5) != (y >= 0.5);
                sh.gate.observe(brier_loss(ps, y), err_p, cs, wrong);
            }
            sh.obs += 1;
            sh.cells[ci].update(y);
            let auth = sh.gate.authority();
            let ok = sh.gate.brier_ema() + 0.02 < sh.gate.alt_brier_ema() || shield;
            if sh.obs >= SHADOW_MIN_OBS + warmup
                && auth >= PROMOTE_AUTH
                && ok
                && best.is_none_or(|(_, ba)| auth > ba)
            {
                best = Some((si, auth));
            }
        }
        if !shield {
            leaf.stats.update(y);
            if leaf.hce_streak >= 6 && leaf.shadows.is_empty() {
                leaf.stats.y_sum *= 0.45;
                leaf.stats.n_eff *= 0.45;
                leaf.hce_streak = 0;
            }
        }
        if leaf.recent.len() >= RECENT_CAP {
            leaf.recent.remove(0);
        }
        leaf.recent.push((meta.tick, xs.to_vec(), y - pred_p));
        leaf.since_propose += 1;
        if let Some((si, _)) = best {
            return Some((leaf.shadows.swap_remove(si), leaf.stats.clone()));
        }
        leaf.shadows.retain(|sh| {
            sh.obs < SHADOW_TTL
                && sh.gate.distinguishable < SHADOW_DIST_TTL
                && sh.gate.retractions == 0
        });
        let due = ((is_hce || shield) && leaf.since_propose >= 4)
            || (leaf.stats.brier_ema >= 0.035 && leaf.since_propose >= 12);
        if path.len() < meta.max_depth
            && leaf.recent.len() >= 12
            && leaf.shadows.len() < MAX_SHADOWS
            && due
        {
            leaf.since_propose = 0;
            if let Some((f1, f2)) = Self::nominate(&leaf.recent, path, meta) {
                leaf.stalled_rounds = 0;
                if !leaf.shadows.iter().any(|s| s.matches(f1, f2)) {
                    leaf.shadows.push(ShadowCandidate::new(f1, f2));
                }
            } else if leaf.stats.brier_ema >= 0.10 {
                leaf.stalled_rounds += 1;
                if leaf.stalled_rounds >= 2 {
                    meta.need_con = true;
                    leaf.stalled_rounds = 0;
                }
            }
        }
        None
    }

    fn materialize(sh: ShadowCandidate, pm: LeafStats) -> TreeNode {
        let mut cs = sh.cells.into_iter();
        let sp = |f, l, r, p, g| {
            TreeNode::Split(Box::new(SplitNode {
                feature: f,
                left: l,
                right: r,
                parent_mirror: p,
                gate: g,
            }))
        };
        let (a0, a1) = (cs.next().unwrap(), cs.next().unwrap());
        let Some(f2) = sh.f2 else {
            return sp(
                sh.f1,
                LeafState::from_stats(a0),
                LeafState::from_stats(a1),
                pm,
                sh.gate,
            );
        };
        let (b0, b1) = (cs.next().unwrap(), cs.next().unwrap());
        let mk = |x: LeafStats, y: LeafStats| {
            let m = LeafStats {
                y_sum: x.y_sum + y.y_sum,
                n_eff: x.n_eff + y.n_eff,
                brier_ema: 0.25,
            };
            sp(
                f2,
                LeafState::from_stats(x),
                LeafState::from_stats(y),
                m,
                EvidenceGate::new(),
            )
        };
        sp(sh.f1, mk(a0, a1), mk(b0, b1), pm, sh.gate)
    }

    fn nominate(
        recent: &[(u64, Vec<u8>, f32)],
        path: &[usize],
        meta: &mut LearnerMeta,
    ) -> Option<(usize, Option<usize>)> {
        let (d, n) = (recent.first()?.1.len(), recent.len() as f32);
        if d == 0 || recent.len() < 12 {
            return None;
        }
        let mean_r = recent.iter().map(|(_, _, r)| *r).sum::<f32>() / n;
        let tot_var = recent
            .iter()
            .map(|(_, _, r)| (*r - mean_r).powi(2))
            .sum::<f32>()
            / n;
        if tot_var < 0.015 {
            return None;
        }
        let ep = |f: usize| meta.feat_epoch.get(f).copied().unwrap_or(0);
        let (mut active, mut best_1) = (Vec::new(), None::<(usize, f32)>);
        for f in (0..d).filter(|f| !path.contains(f)) {
            let ef = ep(f);
            let (mut cnt, mut sum, mut sq) = ([0.0f32; 2], [0.0f32; 2], 0.0f32);
            for (rt, x, r) in recent {
                if *rt >= ef {
                    let b = bit(x, f) as usize;
                    cnt[b] += 1.0;
                    sum[b] += *r;
                    sq += r * r;
                }
            }
            let nf = cnt[0] + cnt[1];
            let mf = (sum[0] + sum[1]) / nf.max(1.0);
            if nf < 12.0 || cnt[0] < 3.0 || cnt[1] < 3.0 || sq / nf - mf * mf < 0.015 {
                continue;
            }
            active.push(f);
            let g1 = (cnt[0] * cnt[1] / (nf * nf)) * (sum[1] / cnt[1] - sum[0] / cnt[0]).powi(2);
            if best_1.is_none_or(|(_, bg)| g1 > bg) {
                best_1 = Some((f, g1));
            }
        }
        let g1_max = best_1.map_or(0.0, |(_, g)| g);
        let mut best_2: Option<(usize, usize, f32)> = None;
        if path.len() + 2 <= meta.max_depth && active.len() >= 2 && g1_max < tot_var * 0.75 {
            while active.len() > 36 {
                active.swap_remove(next_u32(&mut meta.rng) as usize % active.len());
            }
            for (i, &f1) in active.iter().enumerate() {
                for &f2 in &active[(i + 1)..] {
                    let ep12 = ep(f1).max(ep(f2));
                    let (mut cnt, mut sum, mut sq) = ([0.0f32; 4], [0.0f32; 4], 0.0f32);
                    for (rt, x, r) in recent {
                        if *rt >= ep12 {
                            let c = ((bit(x, f1) as usize) << 1) | bit(x, f2) as usize;
                            cnt[c] += 1.0;
                            sum[c] += *r;
                            sq += r * r;
                        }
                    }
                    let n12: f32 = cnt.iter().sum();
                    let mean12: f32 = sum.iter().sum::<f32>() / n12.max(1.0);
                    if n12 < 12.0
                        || cnt.iter().filter(|&&c| c >= 2.0).count() < 3
                        || sq / n12 - mean12 * mean12 < 0.015
                    {
                        continue;
                    }
                    let exp_ss: f32 = (0..4)
                        .filter(|&c| cnt[c] > 0.0)
                        .map(|c| sum[c] * sum[c] / cnt[c])
                        .sum();
                    let g2 = (exp_ss / n12 - mean12 * mean12).max(0.0);
                    if best_2.is_none_or(|(_, _, bg)| g2 > bg) {
                        best_2 = Some((f1, f2, g2));
                    }
                }
            }
        }
        if let Some((f1, f2, g2)) = best_2
            && g2 >= MIN_GAIN
            && g2 > g1_max + 0.045
        {
            return Some((f1, Some(f2)));
        }
        best_1
            .filter(|&(_, g)| g >= MIN_GAIN)
            .map(|(f, _)| (f, None))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetaPrediction {
    pub pred: f32,
    pub conf: f32,
    pub p_self_error: f32,
    pub self_error_conf: f32,
    pub suspended: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct PriorSnapshot {
    model: HypothesisLearner,
    age: u64,
    world_err_ema: f32,
    prior_err_ema: f32,
}

/// Dual-use metacognitive learner: runs ONE `HypothesisLearner` on world outcomes `Y_t`, a
/// SECOND instance on high-confidence errors `E_t` ("functional self"), and at most ONE bounded
/// immutable `PriorSnapshot` so `self_err` can localize partial failures against a stable reference.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetacognitiveLearner {
    world: HypothesisLearner,
    self_err: HypothesisLearner,
    self_cfg: LearnerConfig,
    prior: Option<PriorSnapshot>,
}

impl MetacognitiveLearner {
    pub fn new(cfg: LearnerConfig) -> Self {
        let self_cfg = LearnerConfig {
            seed: cfg.seed ^ 0x5e1f_0001,
            ..cfg
        };
        Self {
            world: HypothesisLearner::new(cfg),
            self_err: HypothesisLearner::new(self_cfg),
            self_cfg,
            prior: None,
        }
    }
    pub fn has_prior(&self) -> bool {
        self.prior.is_some()
    }
    pub fn active_splits(&self) -> usize {
        self.world.active_splits()
    }
    pub fn self_splits(&self) -> usize {
        self.self_err.active_splits()
    }
    pub fn stats(&self) -> (u64, u64) {
        self.world.stats()
    }
    pub fn needs_concept_rotation(&self) -> bool {
        self.world.needs_concept_rotation()
    }
    pub fn rules(&self) -> Vec<(Vec<(usize, u8)>, f32, f32)> {
        self.world.rules()
    }
    pub fn frontier_predictions(&self, xs: &[u8], check_dims: usize) -> Vec<f32> {
        self.world.frontier_predictions(xs, check_dims)
    }
    pub fn world_used_features(&self) -> Vec<usize> {
        self.world.used_features()
    }
    pub fn predict(&self, xs: &[u8]) -> MetaPrediction {
        let (pw, cw) = self.world.predict(xs);
        let (p_err, _, supp) = self.self_err.predict_support(xs);
        let has_split = self.self_err.active_splits() >= 1;
        let mk = |pred, conf, suspended| MetaPrediction {
            pred,
            conf,
            p_self_error: p_err,
            self_error_conf: supp,
            suspended,
        };
        if let Some(pr) = &self.prior {
            let (pp, cp) = pr.model.predict(xs);
            if has_split && supp >= 0.50 && p_err < 0.25 && (cw < 0.60 || cp > cw + 0.10) {
                return mk(pp, cp, false);
            }
            let broken = has_split && supp >= 0.50 && p_err >= 0.35;
            let fixed = self.world.active_splits() >= 1 && cw >= 0.55 && (pw - pp).abs() >= 0.35;
            return mk(pw, cw, broken && !fixed);
        }
        mk(pw, cw, has_split && p_err >= 0.35 && supp >= 0.55)
    }
    pub fn observe(&mut self, xs: &[u8], y: f32, learn: bool) -> (MetaPrediction, bool) {
        let yc = y.clamp(0.0, 1.0);
        let pre = self.predict(xs);
        let (pw, cw) = self.world.predict(xs);
        if learn
            && self.prior.is_none()
            && cw >= 0.65
            && (pw - yc).abs() >= 0.45
            && self.world.is_mature()
        {
            self.prior = Some(PriorSnapshot {
                model: self.world.clone(),
                age: 0,
                world_err_ema: 0.25,
                prior_err_ema: 0.25,
            });
            self.self_err = HypothesisLearner::new(self.self_cfg);
        }
        let shield = self.prior.is_none() && pre.suspended;
        let (_, _, hce) = self.world.observe_guarded(xs, yc, learn, shield);
        let (ep, ec) = self
            .prior
            .as_ref()
            .map_or((pre.pred, pre.conf), |p| p.model.predict(xs));
        let err = f32::from(ec >= 0.45 && (ep - yc).abs() >= 0.45);
        let _ = self.self_err.observe(xs, err, learn);
        if learn && let Some(pr) = &mut self.prior {
            pr.age = pr.age.saturating_add(1);
            let a = (1.0 / pr.age as f32).max(0.05);
            pr.world_err_ema += a * (brier_loss(pw, yc) - pr.world_err_ema);
            pr.prior_err_ema += a * (brier_loss(ep, yc) - pr.prior_err_ema);
            let (we, pe) = (pr.world_err_ema, pr.prior_err_ema);
            let better = we <= pe - 0.04 || (we < 0.14 && we <= pe + 0.02);
            let overtaken = pr.age >= 48 && self.world.is_mature() && better;
            let dead = pr.age >= 80 && self.self_err.active_splits() == 0 && pe >= 0.30;
            if overtaken || dead {
                self.prior = None;
                self.self_err = HypothesisLearner::new(self.self_cfg);
            }
        }
        (pre, hce)
    }
    pub fn invalidate_features(&mut self, feats: &[usize]) {
        self.world.invalidate_features(feats);
        self.self_err.invalidate_features(feats);
        let hit = |p: &PriorSnapshot| p.model.used_features().iter().any(|f| feats.contains(f));
        if self.prior.as_ref().is_some_and(hit) {
            self.prior = None;
            self.self_err = HypothesisLearner::new(self.self_cfg);
        }
    }
    pub fn used_features(&self) -> Vec<usize> {
        let mut used = self.world.used_features();
        used.extend(self.self_err.used_features());
        if let Some(pr) = &self.prior {
            used.extend(pr.model.used_features());
        }
        used
    }
}
