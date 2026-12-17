//! Reversible episode-start mode calibrator (`InitModeModel` + ephemeral `InitModeRuntime`).
//!
//! Splits persistent learned calibration (`init_q`, EMA probe losses, lock state, and episode-level
//! `SurpriseMonitor`) from ephemeral runtime probes so `model_bytes()` stays strictly invariant
//! across frozen execution while supporting acute shift detection and fast recalibration (`R5c`).

use super::evidence::SurpriseMonitor;
use super::mode_graph::{ModeGraph, TransInput};
use serde::{Deserialize, Serialize};

const INIT_LOSS_GAMMA: f64 = 0.94;

/// Persistent learned episode-start mode calibration state (stored inside `RelationModel`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct InitModeModel {
    init_q: u8,
    init_loss: Vec<f64>,
    init_cal_eps: u32,
    init_locked: bool,
    #[serde(default)]
    init_recalibrating: bool,
    #[serde(default)]
    init_bad_eps: u8,
    #[serde(default)]
    init_ep_surprise: SurpriseMonitor,
    has_episodes: bool,
}

/// Ephemeral per-episode probe cursors and loss accumulators (stored inside `RelationRuntime`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct InitModeRuntime {
    init_probes: Vec<(u8, f64, u32)>,
    probe_valid: bool,
    #[serde(default)]
    ep_loss_sum: f64,
    #[serde(default)]
    ep_loss_cnt: u32,
}

impl InitModeRuntime {
    pub(crate) fn clear(&mut self) {
        self.init_probes.clear();
        self.probe_valid = false;
        self.ep_loss_sum = 0.0;
        self.ep_loss_cnt = 0;
    }

    pub(crate) fn probe_count(&self) -> usize {
        self.init_probes.len()
    }

    pub(crate) fn observe_step_loss(&mut self, main_loss: f64) {
        self.ep_loss_sum += main_loss;
        self.ep_loss_cnt = self.ep_loss_cnt.saturating_add(1);
    }

    pub(crate) fn step_probes(&mut self, graph: &ModeGraph, tin: &TransInput<'_>) {
        if self.probe_valid && self.init_probes.len() == graph.len() {
            for (pq, _, _) in &mut self.init_probes {
                *pq = graph.step(*pq, tin);
            }
        }
    }

    pub(crate) fn accumulate_probes<F>(&mut self, ns: usize, mut loss_for_q: F)
    where
        F: FnMut(u8) -> f64,
    {
        if self.probe_valid && self.init_probes.len() == ns {
            for (pq, sum_l, cnt) in &mut self.init_probes {
                *sum_l += loss_for_q(*pq);
                *cnt += 1;
            }
        }
    }
}

impl InitModeModel {
    pub(crate) fn new() -> Self {
        Self {
            init_q: 0,
            init_loss: vec![0.0],
            init_cal_eps: 0,
            init_locked: false,
            init_recalibrating: false,
            init_bad_eps: 0,
            init_ep_surprise: SurpriseMonitor::new(),
            has_episodes: false,
        }
    }

    pub(crate) fn init_q(&self) -> u8 {
        self.init_q
    }

    pub(crate) fn is_first_probe_episode(&self, rt: &InitModeRuntime) -> bool {
        !self.init_locked && self.init_cal_eps == 0 && rt.probe_valid
    }

    pub(crate) fn has_episodes(&self) -> bool {
        self.has_episodes
    }

    pub(crate) fn reset_for_fork(&mut self, ns: usize, rt: &mut InitModeRuntime) {
        self.init_q = 0;
        self.init_loss = vec![0.0; ns];
        self.init_cal_eps = 0;
        self.init_locked = false;
        self.init_recalibrating = false;
        self.init_bad_eps = 0;
        self.init_ep_surprise = SurpriseMonitor::new();
        rt.clear();
    }

    pub(crate) fn reset_for_split(&mut self, new_ns: usize, rt: &mut InitModeRuntime) {
        self.init_q = self.init_q.min((new_ns - 1) as u8);
        self.init_loss = vec![0.0; new_ns];
        self.init_cal_eps = 0;
        self.init_locked = false;
        self.init_recalibrating = false;
        self.init_bad_eps = 0;
        self.init_ep_surprise = SurpriseMonitor::new();
        rt.clear();
    }

    pub(crate) fn remap_after_quotient(
        &mut self,
        kept: &[usize],
        cls: &[u8],
        new_k: usize,
        rt: &mut InitModeRuntime,
    ) {
        self.init_loss = kept.iter().map(|&r| self.init_loss[r]).collect();
        self.init_cal_eps = 0;
        self.init_locked = false;
        self.init_recalibrating = false;
        self.init_bad_eps = 0;
        self.init_ep_surprise = SurpriseMonitor::new();
        self.init_q = cls
            .get(self.init_q as usize)
            .copied()
            .unwrap_or(0)
            .min((new_k - 1) as u8);
        rt.clear();
    }

    /// Settle finished episode's `init_q` surprise/probe calibration and prepare fresh probes for
    /// the next episode; returns the starting mode `cur_q` for the new episode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_episode_end(
        &mut self,
        rt: &mut InitModeRuntime,
        ns: usize,
        binary: bool,
        any_validated: bool,
        all_validated: bool,
        scale_var: f64,
    ) -> u8 {
        self.has_episodes = true;
        if self.init_locked && all_validated && rt.ep_loss_cnt > 0 && ns >= 2 {
            let ep_avg = rt.ep_loss_sum / f64::from(rt.ep_loss_cnt);
            let shifted = if binary {
                let ref_mse = self.init_ep_surprise.healthy_mse.max(0.01);
                if ep_avg > 0.30 && ep_avg > 6.0 * ref_mse {
                    self.init_bad_eps = self.init_bad_eps.saturating_add(1);
                } else {
                    self.init_bad_eps = 0;
                }
                self.init_bad_eps >= 2 || self.init_ep_surprise.observe_binary(ep_avg)
            } else {
                self.init_ep_surprise.observe(ep_avg, scale_var)
            };
            if shifted {
                self.init_locked = false;
                self.init_recalibrating = true;
                self.init_bad_eps = 0;
                self.init_cal_eps = 0;
                self.init_loss.fill(0.0);
                self.init_ep_surprise.reset_after_revoke();
            }
        } else if any_validated && !self.init_locked && rt.probe_valid && rt.init_probes.len() == ns
        {
            let mut updated = false;
            for (s, &(_, sum_l, cnt)) in rt.init_probes.iter().enumerate() {
                if cnt > 0 {
                    let avg = sum_l / f64::from(cnt);
                    self.init_loss[s] =
                        INIT_LOSS_GAMMA * self.init_loss[s] + (1.0 - INIT_LOSS_GAMMA) * avg;
                    updated = true;
                }
            }
            if updated {
                self.init_cal_eps = self.init_cal_eps.saturating_add(1);
                let mut order: Vec<usize> = (0..self.init_loss.len()).collect();
                order.sort_by(|&a, &b| self.init_loss[a].total_cmp(&self.init_loss[b]));
                let min_switch_eps = if !binary {
                    1
                } else if self.init_recalibrating {
                    4
                } else {
                    8
                };
                if self.init_cal_eps >= min_switch_eps {
                    let cur_i = (self.init_q as usize).min(self.init_loss.len() - 1);
                    let best_i = order[0];
                    let allow_switch = if best_i == cur_i {
                        false
                    } else if !binary && self.init_cal_eps < 4 {
                        self.init_loss[best_i] < 0.25 * self.init_loss[cur_i]
                    } else if self.init_recalibrating {
                        all_validated && self.init_loss[best_i] < 0.35 * self.init_loss[cur_i]
                    } else {
                        self.init_loss[best_i] < 0.70 * self.init_loss[cur_i]
                    };
                    if allow_switch {
                        self.init_q = best_i as u8;
                    }
                }
                if self.init_cal_eps >= 35
                    && order.len() >= 2
                    && self.init_loss[order[1]] > 0.05
                    && self.init_loss[order[0]] < 0.15 * self.init_loss[order[1]]
                {
                    self.init_locked = true;
                    self.init_recalibrating = false;
                    self.init_bad_eps = 0;
                    let healthy = self.init_loss[self.init_q as usize].max(0.01);
                    self.init_ep_surprise = SurpriseMonitor {
                        n_healthy: 20,
                        healthy_mse: healthy,
                        cusum: 0.0,
                        revocations: self.init_ep_surprise.revocations,
                    };
                }
            }
        }
        let start_q = self.init_q.min((ns - 1) as u8);
        rt.init_probes = (0..ns as u8).map(|s| (s, 0.0, 0)).collect();
        rt.probe_valid = ns >= 2 && !self.init_locked;
        rt.ep_loss_sum = 0.0;
        rt.ep_loss_cnt = 0;
        start_q
    }
}
