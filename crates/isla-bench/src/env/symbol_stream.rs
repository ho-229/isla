//! Pure non-2D discrete symbolic stream world (`S4`: ZERO pixels, ZERO 2D coordinates).
//!
//! A 6-state cyclic symbolic topic graph (`0..6`) with:
//! - 4 discrete symbolic actions (`+1`, `-1`, `+2`, `-2`, abruptly remapped to `+2`, `-2`, `-1`, `+1` in Phase 2);
//! - 2 active topic anchors (one positive utility, one negative utility; flipped in Phase 2)
//!   represented purely by 12-bit topological ring-offset relations and 16-bit anonymous content;
//! - 1 per-tick random chaotic spam entity (`id = 999`) + 1 chaotic spam `SymbolCall` speaker
//!   (symbolic Noisy-TV distractors verifying zero false control authority).

use isla_core::SymbolCall;
use isla_core::relation::EntityObs;

pub const SPAM_ENTITY_ID: u32 = 999;
pub const SPAM_SPEAKER_ID: u16 = 7;

fn nu(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

fn pat16(bits: &[usize]) -> Vec<u8> {
    let mut v = vec![0u8; 16];
    for &b in bits {
        v[b] = 1;
    }
    v
}

/// Pure discrete topological relation code on a 6-node cyclic topic ring (12 bits, ZERO 2D!).
pub fn mk_topic_rel(target: usize, cur: usize) -> Vec<u8> {
    let off = (target + 6 - (cur % 6)) % 6; // 0, +1, +2, +3, -2(4), -1(5)
    let dist = off.min(6 - off);
    let mut rel = vec![0u8; 12];
    rel[off] = 1;
    rel[6] = u8::from(dist == 0);
    rel[7] = u8::from(dist == 1);
    rel[8] = u8::from(dist == 2);
    rel[9] = u8::from(dist == 3);
    rel[10] = u8::from(off == 1 || off == 2);
    rel[11] = u8::from(off == 4 || off == 5);
    rel
}

#[derive(Clone, Debug)]
pub struct SymbolStreamEnv {
    cur: usize,
    pos_anchor: (u32, usize, Vec<u8>),
    neg_anchor: (u32, usize, Vec<u8>),
    next_id: u32,
    action_deltas: [i32; 4],
    valence_flipped: bool,
    rng: u64,
    vocab_size: u16,
    spam_content: Vec<u8>,
    spam_rel: Vec<u8>,
    spam_call: SymbolCall,
}

impl SymbolStreamEnv {
    pub fn new(seed: u64, vocab_size: u16) -> Self {
        let mut rng = seed ^ 0x5454_9999;
        let cur = (nu(&mut rng) % 6) as usize;
        let pos_node = (cur + 2) % 6;
        let neg_node = (cur + 4) % 6;
        let c_pos = pat16(&[0, 1, 2, 3]);
        let c_neg = pat16(&[8, 9, 10, 11]);
        let mut env = Self {
            cur,
            pos_anchor: (1, pos_node, c_pos),
            neg_anchor: (2, neg_node, c_neg),
            next_id: 3,
            action_deltas: [1, -1, 2, -2],
            valence_flipped: false,
            rng,
            vocab_size: vocab_size.max(2),
            spam_content: vec![0u8; 16],
            spam_rel: vec![0u8; 12],
            spam_call: SymbolCall::single(SPAM_SPEAKER_ID, 0),
        };
        env.refresh_spam();
        env
    }

    fn refresh_spam(&mut self) {
        for b in &mut self.spam_content {
            *b = (nu(&mut self.rng) & 1) as u8;
        }
        for b in &mut self.spam_rel {
            *b = (nu(&mut self.rng) & 1) as u8;
        }
        let sym = (nu(&mut self.rng) % u32::from(self.vocab_size)) as u16;
        self.spam_call = SymbolCall::single(SPAM_SPEAKER_ID, sym);
    }

    fn spawn_node(&mut self, avoid_a: usize, avoid_b: usize) -> usize {
        for _ in 0..32 {
            let n = (nu(&mut self.rng) % 6) as usize;
            if n != avoid_a && n != avoid_b {
                return n;
            }
        }
        (0..6)
            .find(|&n| n != avoid_a && n != avoid_b)
            .unwrap_or((avoid_a + 1) % 6)
    }

    /// Abrupt Phase 2 regime shift: permute all 4 symbolic topic operators (`+1/-1/+2/-2 -> +2/-2/-1/+1`)
    /// so neither direction nor step-distance is preserved, AND flip anchor valences!
    pub fn trigger_regime_shift(&mut self) {
        self.action_deltas = [2, -2, -1, 1];
        self.valence_flipped = !self.valence_flipped;
    }

    pub fn spam_call(&self) -> SymbolCall {
        self.spam_call
    }

    pub fn obs(&self) -> Vec<EntityObs> {
        vec![
            EntityObs {
                id: self.pos_anchor.0,
                content: self.pos_anchor.2.clone(),
                rel: mk_topic_rel(self.pos_anchor.1, self.cur),
            },
            EntityObs {
                id: self.neg_anchor.0,
                content: self.neg_anchor.2.clone(),
                rel: mk_topic_rel(self.neg_anchor.1, self.cur),
            },
            EntityObs {
                id: SPAM_ENTITY_ID,
                content: self.spam_content.clone(),
                rel: self.spam_rel.clone(),
            },
        ]
    }

    /// Execute one discrete symbolic action (`0..4`), returning `(utility, effort)`.
    pub fn step(&mut self, action: u16) -> (f32, f32) {
        let d = self.action_deltas[usize::from(action) % 4];
        self.cur = ((self.cur as i32 + d).rem_euclid(6)) as usize;
        let effort = 0.02f32;
        let mut utility = 0.0f32;
        if self.cur == self.pos_anchor.1 {
            utility = if self.valence_flipped { -1.0 } else { 1.0 };
            let nid = self.next_id;
            self.next_id += 1;
            let nnode = self.spawn_node(self.cur, self.neg_anchor.1);
            self.pos_anchor.0 = nid;
            self.pos_anchor.1 = nnode;
        } else if self.cur == self.neg_anchor.1 {
            utility = if self.valence_flipped { 1.0 } else { -1.0 };
            let nid = self.next_id;
            self.next_id += 1;
            let nnode = self.spawn_node(self.cur, self.pos_anchor.1);
            self.neg_anchor.0 = nid;
            self.neg_anchor.1 = nnode;
        }
        self.refresh_spam();
        (utility, effort)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use isla_core::relation::{RelConfig, RelGraph};
    use isla_core::{Mode, SymbolConfig};

    #[test]
    fn symbol_stream_s4_dev_smoke_both_modes() {
        for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
            let mut env = SymbolStreamEnv::new(9914, 8);
            let cfg = RelConfig::new(16, 12, 4, 9914, mode)
                .with_symbol(SymbolConfig::new(8).with_max_speakers(4));
            let mut g = RelGraph::new(cfg).unwrap();
            let mut rng = 9914u64 ^ 0x4444;
            let obs0 = env.obs();
            g.reconnect_with_symbol(&obs0, None, Some(env.spam_call()))
                .unwrap();

            let (mut pa, mut u, mut eff) = (None::<u16>, 0.0f32, 0.0f32);
            let mut p1_net = 0.0f64;
            let mut spam_peak_auth = 0.0f32;
            let track_spam = |gr: &RelGraph, peak: &mut f32| {
                let cur = gr.symbol_spam_auth(SPAM_SPEAKER_ID);
                if cur > *peak {
                    *peak = cur;
                }
            };
            for t in 0..360usize {
                let obs = env.obs();
                g.step_with_symbol(
                    Some(&obs),
                    None,
                    None,
                    None,
                    Some(env.spam_call()),
                    pa,
                    u,
                    eff,
                    true,
                )
                .unwrap();
                track_spam(&g, &mut spam_peak_auth);
                let eps = if t < 80 { 25 } else { 5 };
                let a = if (nu(&mut rng) % 100) < eps {
                    (nu(&mut rng) % 4) as u16
                } else {
                    g.query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                };
                let (nu_u, nu_e) = env.step(a);
                if t >= 180 {
                    p1_net += f64::from(nu_u - nu_e);
                }
                pa = Some(a);
                u = nu_u;
                eff = nu_e;
            }
            let mut sw_before = 0u64;
            env.trigger_regime_shift();
            let mut p2_net = 0.0f64;
            for t in 0..480usize {
                let obs = env.obs();
                g.step_with_symbol(
                    Some(&obs),
                    None,
                    None,
                    None,
                    Some(env.spam_call()),
                    pa,
                    u,
                    eff,
                    true,
                )
                .unwrap();
                if t == 0 {
                    sw_before = g.slot_switches();
                }
                track_spam(&g, &mut spam_peak_auth);
                let a = if (nu(&mut rng) % 100) < 5 {
                    (nu(&mut rng) % 4) as u16
                } else {
                    g.query_plan(&obs)
                        .unwrap()
                        .map_or((nu(&mut rng) % 4) as u16, |p| p.best_action)
                };
                let (nu_u, nu_e) = env.step(a);
                if t >= 240 {
                    p2_net += f64::from(nu_u - nu_e);
                }
                pa = Some(a);
                u = nu_u;
                eff = nu_e;
            }
            let sw = g.slot_switches().saturating_sub(sw_before);
            assert!(
                p1_net > 10.0 && p2_net > 10.0 && sw >= 1,
                "S4 dev smoke failed in {mode:?}: p1_net={p1_net:.2} p2_net={p2_net:.2} sw={sw} rel_auth={}",
                g.rel_max_auth()
            );
            assert!(
                spam_peak_auth <= 0.05 && g.is_entity_chaotic(SPAM_ENTITY_ID),
                "S4 spam wall failed in {mode:?}: spam_peak_auth={spam_peak_auth:.3} chaotic={}",
                g.is_entity_chaotic(SPAM_ENTITY_ID)
            );
        }
    }
}
