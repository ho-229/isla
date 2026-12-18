//! Post-12.1 feedback diagnostic. See docs/SPEC.md. Forks run only in the lab.

use crate::dynamics::{rng_f64, rng_sign};
use isla_core::{DynAgent, DynConfig};

const PERIOD: usize = 4096;
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];
const SEEDS: usize = 24;
const WORLDS: [char; 3] = ['P', 'M', 'I'];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Outcome,
    Base,
    Noise,
    Older,
    Stop,
    Tab,
}
use Arm::*;
const ARMS: [Arm; 6] = [Outcome, Base, Noise, Older, Stop, Tab];

struct Frame {
    obs: [f64; 4],
    forced: Option<usize>,
    hit: [bool; 2],
}

// Draw all innovations before running any policy. A fork never advances a shared RNG.
fn trace(seed: u64, order: [usize; 3]) -> Vec<Frame> {
    let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut hidden = rng_f64(&mut rng) < 0.5;
    (0..=3 * PERIOD)
        .map(|t| {
            let world = WORLDS[order[(t / PERIOD).min(2)]];
            hidden ^= (world == 'M') ^ (rng_f64(&mut rng) < 0.01);
            let hit = if world == 'I' {
                [!hidden; 2]
            } else {
                [!hidden, hidden]
            };
            let obs = std::array::from_fn(|_| rng_sign(&mut rng));
            let forced = (rng_f64(&mut rng) < 0.05).then(|| usize::from(rng_sign(&mut rng) > 0.0));
            Frame { obs, forced, hit }
        })
        .collect()
}

#[derive(Clone)]
struct Player {
    arm: Arm,
    graph: Option<DynAgent>,
    table: [[f64; 2]; 4],
    previous: usize,
    paid: f64,
}

impl Player {
    fn new(arm: Arm, seed: u64, mut obs: [f64; 4]) -> Self {
        let graph = (arm != Tab).then(|| {
            let d = if matches!(arm, Noise | Older) { 4 } else { 3 };
            let mut cfg = DynConfig::new(d, 2, seed);
            cfg.observe_outcome = matches!(arm, Outcome | Stop);
            let mut agent = DynAgent::new(cfg);
            if arm == Older {
                obs[3] = 0.0;
            }
            agent.step_observe(&obs[..d], None);
            agent
        });
        Self {
            arm,
            graph,
            table: [[0.5; 2]; 4],
            previous: 0,
            paid: 0.0,
        }
    }

    fn context(&self) -> usize {
        2 * self.previous + usize::from(self.paid > 0.5)
    }

    fn greedy(&self) -> usize {
        if let Some(agent) = &self.graph {
            agent.query_action().unwrap_or(0)
        } else {
            let q = self.table[self.context()];
            usize::from(q[1] > q[0])
        }
    }

    fn observe(&mut self, act: usize, paid: f64, mut next: [f64; 4], learn: bool) {
        if let Some(agent) = &mut self.graph {
            if self.arm == Older {
                next[3] = self.paid;
            }
            let d = agent.config().obs_dim;
            agent.step_transition(act, paid, &next[..d], false, learn);
        } else if learn {
            let i = self.context();
            self.table[i][act] += 0.1 * (paid - self.table[i][act]);
        }
        self.previous = act;
        self.paid = paid;
    }
}

// Exact fifths of a payoff. Only the scalar for the executed action reaches the player.
fn execute(player: &mut Player, frames: &[Frame], act: usize, learn: bool) -> usize {
    let paid = 4 * usize::from(frames[0].hit[act]) + usize::from(player.previous == act);
    player.observe(act, paid as f64 / 5.0, frames[1].obs, learn);
    paid
}

#[derive(Default)]
struct Score {
    paid: usize,
    steps: usize,
    changes: usize,
    forks: [usize; 2],
    switches: [usize; 2],
    kept_both: usize,
    future: [usize; 3],
}

impl Score {
    fn response(&self, high: usize) -> f64 {
        self.switches[high] as f64 / self.forks[high] as f64
    }

    fn retention(&self) -> f64 {
        2.0 * self.kept_both as f64 / self.forks.iter().sum::<usize>() as f64
    }

    fn probe(&mut self, live: &Player, frames: &[Frame], learn: bool, inert: bool) {
        let mut both = true;
        for assigned in 0..2 {
            let mut fork = live.clone();
            let paid = execute(&mut fork, frames, assigned, learn);
            let high = usize::from(paid >= 4);
            let switch = fork.greedy() != assigned;
            self.forks[high] += 1;
            self.switches[high] += usize::from(switch);
            both &= !switch;
            if inert {
                for (total, hold) in self.future.iter_mut().zip([0, 1, 32]) {
                    let mut branch = fork.clone();
                    for t in 1..=32 {
                        let act = if t <= hold { assigned } else { branch.greedy() };
                        *total += execute(&mut branch, &frames[t..], act, learn);
                    }
                }
            }
        }
        self.kept_both += usize::from(both);
    }
}

#[derive(Default)]
struct Summary {
    first: usize,
    later: [Score; 3],
    wins: usize,
}

fn play(arm: Arm, seed: u64, order: [usize; 3], frames: &[Frame], out: &mut Summary) -> usize {
    let mut player = Player::new(arm, seed, frames[0].obs);
    let mut later = 0;
    for t in 0..3 * PERIOD {
        let learn = arm != Stop || t < PERIOD;
        let act = frames[t].forced.unwrap_or_else(|| player.greedy());
        if t < PERIOD {
            out.first += execute(&mut player, &frames[t..], act, learn);
            continue;
        }
        let w = order[t / PERIOD];
        let score = &mut out.later[w];
        if t % PERIOD >= PERIOD - 512 && t.is_multiple_of(64) {
            score.probe(&player, &frames[t..], learn, WORLDS[w] == 'I');
        }
        score.changes += usize::from(act != player.previous);
        let paid = execute(&mut player, &frames[t..], act, learn);
        score.steps += 1;
        score.paid += paid;
        later += paid;
    }
    later
}

pub fn run() {
    let mut sums: [Summary; 6] = std::array::from_fn(|_| Summary::default());
    let denom = (5 * ORDERS.len() * PERIOD * 2) as f64;
    println!("Diagnostic only. Paid utility in periods 2 and 3, paired differences vs Outcome");
    println!("seed Outcome Outcome-Base Outcome-Noise Outcome-Older Outcome-Stop Outcome-Tab");
    for seed in 685000..685000 + SEEDS as u64 {
        let mut paid = [0; 6];
        for order in ORDERS {
            let frames = trace(seed, order);
            for (i, arm) in ARMS.into_iter().enumerate() {
                paid[i] += play(arm, seed, order, &frames, &mut sums[i]);
            }
        }
        print!("{seed} {:.6}", paid[0] as f64 / denom);
        for i in 1..ARMS.len() {
            sums[i].wins += usize::from(paid[0] > paid[i]);
            print!(" {:+.6}", (paid[0] as f64 - paid[i] as f64) / denom);
        }
        println!();
    }

    let mean =
        |s: &Summary| s.later.iter().map(|w| w.paid).sum::<usize>() as f64 / (denom * SEEDS as f64);
    let mut transfer = true;
    for (arm, s) in ARMS.into_iter().zip(&sums) {
        let diff = mean(&sums[0]) - mean(s);
        let first = 2.0 * s.first as f64 / (denom * SEEDS as f64);
        print!("{arm:?} first={first:.6} later={:.6}", mean(s));
        if arm != Outcome {
            print!(" Outcome_delta={diff:+.6} wins={}/{}", s.wins, SEEDS);
            if arm != Tab {
                transfer &= diff >= 0.02 && s.wins >= 16;
            }
        }
        println!();
        for (w, v) in WORLDS.into_iter().zip(&s.later) {
            let utility = v.paid as f64 / (5 * v.steps) as f64;
            let change = v.changes as f64 / v.steps as f64;
            println!(
                "  {w} paid={utility:.6} switch={change:.6} fork_low={:.6} fork_high={:.6} keep_both={:.6} ({}/{})",
                v.response(0),
                v.response(1),
                v.retention(),
                v.kept_both,
                v.forks.iter().sum::<usize>() / 2
            );
        }
        let inert = &s.later[2];
        let [free, one, hold] = inert
            .future
            .map(|v| v as f64 / (5 * inert.forks.iter().sum::<usize>()) as f64);
        println!(
            "  I next32 free={free:.6} one-free={:+.6} hold-free={:+.6}",
            one - free,
            hold - free
        );
    }
    let [p, m, i] = &sums[0].later;
    let strong = transfer
        && p.response(0) - p.response(1) >= 0.25
        && m.response(1) - m.response(0) >= 0.25
        && i.retention() > 0.5;
    println!("Diagnostic transfer={transfer} strong={strong}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use isla_core::save_bytes;

    #[test]
    fn one_extra_step_can_only_postpone_the_same_cost() {
        // With equal payoffs and a fixed preference for 0, one of the two assignments
        // pays a single switch either immediately or one tick later.
        let frames: Vec<_> = (0..34)
            .map(|_| Frame {
                obs: [1.0; 4],
                hit: [false; 2],
                forced: Some(1),
            })
            .collect();
        let player = Player::new(Tab, 684003, frames[0].obs);
        let mut score = Score::default();
        score.probe(&player, &frames, false, true);
        assert_eq!(score.forks, [2, 0]);
        assert_eq!(score.switches, [1, 0]);
        assert_eq!(score.kept_both, 0);
        assert_eq!(score.future, [63, 63, 64]);
    }

    #[test]
    fn forks_do_not_change_live_state_or_the_shared_schedule() {
        let frames = trace(684004, [0, 1, 2]);
        let other = trace(684004, [2, 1, 0]);
        let mut player = Player::new(Outcome, 684004, frames[0].obs);
        for t in 0..2 * PERIOD {
            assert_eq!(frames[t].obs, other[t].obs);
            assert_eq!(frames[t].forced, other[t].forced);
            let act = frames[t].forced.unwrap_or_else(|| player.greedy());
            execute(&mut player, &frames[t..], act, true);
        }
        let before = save_bytes(&player.graph).unwrap();
        let mut score = Score::default();
        score.probe(&player, &frames[2 * PERIOD..], true, true);
        assert_eq!(save_bytes(&player.graph).unwrap(), before);
        assert!(score.future[2] >= score.future[0].max(score.future[1]));
    }
}
