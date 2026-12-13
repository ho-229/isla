//! Unified anonymous `FeaturePool` (observations + action lags) and Tier-1 think-only `ConceptPool`.

use serde::{Deserialize, Serialize};

pub fn next_u32(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

pub fn bit(xs: &[u8], i: usize) -> u8 {
    u8::from(xs.get(i).copied().unwrap_or(0) != 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConceptExpr {
    Xor(usize, usize),
}

impl ConceptExpr {
    pub fn eval(self, base: &[u8]) -> u8 {
        let Self::Xor(a, b) = self;
        u8::from(bit(base, a) != bit(base, b))
    }
}

/// Tier-1 (`Think`) bounded concept reservoir with zero direct prediction or action effect.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConceptPool {
    slots: Vec<Option<(ConceptExpr, bool, u64)>>,
    rng: u64,
}

impl ConceptPool {
    pub fn new(max_slots: usize, seed: u64) -> Self {
        Self {
            slots: vec![None; max_slots],
            rng: seed ^ 0xc0ce_9001,
        }
    }
    pub fn pinned_count(&self) -> usize {
        self.slots.iter().flatten().filter(|c| c.1).count()
    }
    pub fn eval_into(&self, base: &[u8], out: &mut Vec<u8>) {
        for s in &self.slots {
            out.push(s.map_or(0, |(e, _, _)| e.eval(base)));
        }
    }
    pub fn sync_pins(&mut self, base_dim: usize, used: &[usize]) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if let Some(c) = s {
                c.1 = used.contains(&(base_dim + i));
            }
        }
    }

    pub fn rotate_candidate(&mut self, tick: u64, cands: &[usize]) -> Option<usize> {
        if self.slots.is_empty() || cands.len() < 2 {
            return None;
        }
        let target = self.slots.iter().position(Option::is_none).or_else(|| {
            self.slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.filter(|c| !c.1).map(|c| (i, c.2)))
                .min_by_key(|&(_, t)| t)
                .map(|(i, _)| i)
        })?;
        for _ in 0..24 {
            let a0 = cands[next_u32(&mut self.rng) as usize % cands.len()];
            let b0 = cands[next_u32(&mut self.rng) as usize % cands.len()];
            if a0 == b0 {
                continue;
            }
            let expr = ConceptExpr::Xor(a0.min(b0), a0.max(b0));
            if !self.slots.iter().flatten().any(|&(e, _, _)| e == expr) {
                self.slots[target] = Some((expr, false, tick));
                return Some(target);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureConfig {
    pub raw_dim: usize,
    pub num_actions: usize,
    pub lag_steps: usize,
    pub max_concepts: usize,
    pub seed: u64,
}

/// Builds anonymous `[obs | action_lags | concepts]` without domain labels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeaturePool {
    cfg: FeatureConfig,
    action_history: Vec<Option<u16>>,
    concepts: ConceptPool,
}

impl FeaturePool {
    pub fn new(cfg: FeatureConfig) -> Self {
        Self {
            action_history: vec![None; cfg.lag_steps],
            concepts: ConceptPool::new(cfg.max_concepts, cfg.seed),
            cfg,
        }
    }
    pub fn base_dim(&self) -> usize {
        self.cfg.raw_dim + self.cfg.lag_steps * self.cfg.num_actions
    }
    pub fn pinned_concepts(&self) -> usize {
        self.concepts.pinned_count()
    }
    pub fn sync_concepts(&mut self, tick: u64, used: &[usize], rotate: bool) {
        self.concepts.sync_pins(self.base_dim(), used);
        if rotate {
            let cands: Vec<usize> = (0..self.cfg.raw_dim).collect();
            self.concepts.rotate_candidate(tick, &cands);
        }
    }
    pub fn clear_continuity(&mut self) {
        self.action_history.fill(None);
    }
    pub fn advance(&mut self, executed_action: Option<u16>) {
        if self.cfg.lag_steps > 0 {
            self.action_history.rotate_right(1);
            self.action_history[0] = executed_action;
        }
    }
    pub fn encode(&self, obs: &[u8], current_action: Option<u16>) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.base_dim() + self.cfg.max_concepts);
        out.extend((0..self.cfg.raw_dim).map(|i| bit(obs, i)));
        for lag in 0..self.cfg.lag_steps {
            let act = match (current_action, lag) {
                (Some(_), 0) => current_action,
                (Some(_), k) => self.action_history[k - 1],
                (None, k) => self.action_history[k],
            };
            out.extend((0..self.cfg.num_actions).map(|a| u8::from(act == Some(a as u16))));
        }
        let base = out.clone();
        self.concepts.eval_into(&base, &mut out);
        out
    }
}
