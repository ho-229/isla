//! Single unified CLI for `isla-bench`: `info | verify | bench [--ticks N] | stage1 | stage2`.

mod env;
mod stage1;
mod stage2;
mod stage3;
mod stage32;
mod stage33;
mod stage34;
mod stage35;
mod stage36;
mod stage37;
mod stage38;
mod stage39;
mod stage40;
mod stage41;
mod stage50;
mod stage51;
mod stage52;
mod stage53;
mod stage60;
mod stage61;
mod stage62;
mod stage63;
mod stage63b;
mod stage64;
mod stage65;
mod stage70;
mod stage71;
mod stage71h;
mod stage80;
mod stage80v2;
mod stage80v3;
mod stage90;

use env::arcade::{ArcadeWorld, CourtKind};
use env::grid::{ActionMap, GridLayout, GridProbe};
use env::{Environment, RETINA_LEN};
use isla_core::{Agent, CoreConfig, StepInput};
use std::time::Instant;

fn verify_loop<E: Environment + Clone>(label: &str, mut world: E, seed: u64, ticks: usize) -> Result<(), String> {
    let cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    let mut agent = Agent::new(cfg).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(RETINA_LEN);
    agent
        .reconnect(world.sensory_view(&mut buf))
        .map_err(|e| e.to_string())?;

    let split = ticks / 2;
    let mut prev_action: Option<u16> = None;
    let mut utility = 0.0f32;
    let mut effort = 0.0f32;
    let mut shadow: Option<(Agent, E, Option<u16>, f32, f32)> = None;

    for t in 0..ticks {
        if t == split {
            let bytes = agent.save_bytes().map_err(|e| e.to_string())?;
            let restored = Agent::load_bytes(&bytes).map_err(|e| e.to_string())?;
            shadow = Some((restored, world.clone(), prev_action, utility, effort));
        }
        let is_missing = t == split + 17;
        // Read-only query invariance check periodically.
        if t % 64 == 0 {
            let before = agent.save_bytes().map_err(|e| e.to_string())?;
            for c in 0..world.num_actions() {
                agent.query(c).map_err(|e| e.to_string())?;
                agent.query_disagreement(c).map_err(|e| e.to_string())?;
            }
            if agent.save_bytes().map_err(|e| e.to_string())? != before {
                return Err(format!("{label}: query mutated agent state at tick {t}"));
            }
        }
        let frame = if is_missing {
            None
        } else {
            Some(world.sensory_view(&mut buf))
        };
        let (act, stats) = agent
            .step(
                StepInput {
                    frame,
                    prev_action,
                    utility,
                    effort,
                },
                true,
            )
            .map_err(|e| e.to_string())?;
        let receipt = world.step(act)?;
        if receipt.accepted_key != act {
            return Err(format!("{label}: efference mismatch at tick {t}"));
        }
        prev_action = if is_missing { None } else { Some(receipt.accepted_key) };
        utility = receipt.utility;
        effort = receipt.effort;

        if let Some((ref mut s_agent, ref mut s_world, ref mut s_prev, ref mut s_u, ref mut s_e)) = shadow {
            let mut s_buf = Vec::with_capacity(RETINA_LEN);
            let s_frame = if is_missing {
                None
            } else {
                Some(s_world.sensory_view(&mut s_buf))
            };
            let (s_act, s_stats) = s_agent
                .step(
                    StepInput {
                        frame: s_frame,
                        prev_action: *s_prev,
                        utility: *s_u,
                        effort: *s_e,
                    },
                    true,
                )
                .map_err(|e| e.to_string())?;
            if s_act != act || s_stats != stats {
                return Err(format!("{label}: restored continuation diverged at tick {t}"));
            }
            let s_rec = s_world.step(s_act)?;
            *s_prev = if is_missing { None } else { Some(s_rec.accepted_key) };
            *s_u = s_rec.utility;
            *s_e = s_rec.effort;
        }
    }

    if let Some((s_agent, _, _, _, _)) = shadow
        && s_agent.save_bytes().map_err(|e| e.to_string())? != agent.save_bytes().map_err(|e| e.to_string())?
    {
        return Err(format!("{label}: final checkpoint bytes differ after mid-run restore"));
    }
    Ok(())
}

fn run_verify() -> Result<(), String> {
    for kind in CourtKind::ALL {
        verify_loop(kind.label(), ArcadeWorld::new(kind, false, 2340), 2340, 256)?;
        let mut rev = ArcadeWorld::new(kind, true, 2341);
        rev.set_reversed(true);
        verify_loop(kind.label(), rev, 2341, 256)?;
    }
    for layout in [GridLayout::PillarsA, GridLayout::BarB] {
        for map in [ActionMap::Identity, ActionMap::Rotate90, ActionMap::Reverse180] {
            let mut g = GridProbe::new(GridLayout::PillarsA, 2340);
            g.set_layout(layout);
            g.set_action_map(map);
            verify_loop(layout.label(), g, 2340, 256)?;
        }
    }
    // Also verify domain-agnostic SparseGraph mid-block save/load & read-only query invariance.
    for mode in [isla_core::graph::Mode::SpikingBinary, isla_core::graph::Mode::SparseScalar] {
        let cfg = isla_core::graph::GraphConfig::new(8, 2, 2340, mode);
        let mut g = isla_core::graph::SparseGraph::new(cfg).map_err(|e| e.to_string())?;
        g.reconnect(&[1, 0, 0, 0, 1, 1, 1, 1]).map_err(|e| e.to_string())?;
        for t in 0..45usize {
            let mut obs = [0u8; 8];
            obs[(t + 1) % 4] = 1;
            obs[4..8].copy_from_slice(&[1, 1, 0, 1]);
            g.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, true)
                .map_err(|e| e.to_string())?;
        }
        let snap = g.save_bytes().map_err(|e| e.to_string())?;
        g.query_depth(0, 3).map_err(|e| e.to_string())?;
        g.query_depth(1, 3).map_err(|e| e.to_string())?;
        if g.save_bytes().map_err(|e| e.to_string())? != snap {
            return Err(format!("graph query_depth mutated state in {mode:?}"));
        }
        let mut g2 = isla_core::graph::SparseGraph::load_bytes(&snap).map_err(|e| e.to_string())?;
        for t in 45..100usize {
            let mut obs = [0u8; 8];
            obs[(t + 1) % 4] = 1;
            obs[4..8].copy_from_slice(&[1, 0, 0, 1]);
            let o1 = g.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, t % 3 != 0).map_err(|e| e.to_string())?;
            let o2 = g2.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, t % 3 != 0).map_err(|e| e.to_string())?;
            if o1 != o2 {
                return Err(format!("graph restore diverged at tick {t} in {mode:?}"));
            }
        }
    }
    println!("VERIFY_OK envs=14 graph_modes=2 (4 arcade courts x 2 polarities + 2 grid layouts x 3 action maps + SparseGraph)");
    Ok(())
}

fn bench_env<E: Environment>(mut world: E, ticks: usize, seed: u64) -> Result<(), String> {
    let cfg = CoreConfig::new(world.width(), world.height(), world.num_actions(), seed);
    let mut agent = Agent::new(cfg).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; usize::from(world.width()) * usize::from(world.height())];
    agent
        .reconnect(world.sensory_view(&mut buf))
        .map_err(|e| e.to_string())?;

    let mut prev_action = None;
    let mut utility = 0.0f32;
    let mut effort = 0.0f32;
    let mut total_spikes = 0u64;
    let mut pos_events = 0u64;
    let mut neg_events = 0u64;

    let t0 = Instant::now();
    for _ in 0..ticks {
        world.render_into(&mut buf);
        let frame = isla_core::SensoryInput::new(world.width(), world.height(), &buf);
        let (act, stats) = agent
            .step(
                StepInput {
                    frame: Some(frame),
                    prev_action,
                    utility,
                    effort,
                },
                true,
            )
            .map_err(|e| e.to_string())?;
        total_spikes += u64::from(stats.onset_spikes + stats.offset_spikes);
        let rec = world.step(act)?;
        prev_action = Some(rec.accepted_key);
        utility = rec.utility;
        effort = rec.effort;
        pos_events += u64::from(rec.meta.positive_event);
        neg_events += u64::from(rec.meta.negative_event);
    }
    let dt = t0.elapsed().as_secs_f64();
    let tps = (ticks as f64) / dt.max(1e-9);
    let mean_spikes = (total_spikes as f64) / (ticks as f64);
    println!(
        "{:<16} ticks={:<7} actions={} elapsed={:.4}s throughput={:>10.0} ticks/s ({:.2} us/tick) mean_spikes={:.2} pos={} neg={} trunc={}",
        world.name(),
        ticks,
        world.num_actions(),
        dt,
        tps,
        1e6 / tps.max(1e-9),
        mean_spikes,
        pos_events,
        neg_events,
        agent.event_layer().truncated_shifts,
    );
    Ok(())
}

fn run_bench(ticks: usize) -> Result<(), String> {
    bench_env(ArcadeWorld::new(CourtKind::WallSide, false, 2340), ticks, 2340)?;
    bench_env(ArcadeWorld::new(CourtKind::BricksSide, false, 2340), ticks, 2340)?;
    bench_env(ArcadeWorld::new(CourtKind::BricksBottom, false, 2340), ticks, 2340)?;
    bench_env(GridProbe::new(GridLayout::PillarsA, 2340), ticks, 2340)?;
    bench_env(GridProbe::new(GridLayout::BarB, 2340), ticks, 2340)?;
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") | None => {
            println!("isla v0.2 (2-crate workspace: isla-core + isla-bench)");
            println!("commands: info | verify | bench [--ticks N] | stage1..stage64 [--out PATH] [--threads N]");
            println!("arcade courts: wall-side, wall-bottom, bricks-side, bricks-bottom (3 actions, native polarity)");
            println!("grid probe:    grid-pillars-a, grid-bar-b (4 actions, identity/rotate90/reverse180)");
            Ok(())
        }
        Some("verify") => run_verify(),
        Some("bench") => {
            let mut ticks = 65_536usize;
            if args.len() == 3 && args[1] == "--ticks" {
                ticks = args[2]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ticks value: {}", args[2]))?;
            } else if args.len() != 1 {
                return Err("usage: isla-bench bench [--ticks N]".into());
            }
            run_bench(ticks)
        }
        Some(cmd @ ("stage1" | "stage2" | "stage3" | "stage32" | "stage33" | "stage34" | "stage35" | "stage36" | "stage37" | "stage38" | "stage39" | "stage40" | "stage41" | "stage50" | "stage51" | "stage52" | "stage53" | "stage60" | "stage61" | "stage62" | "stage63" | "stage63b" | "stage64" | "stage65" | "stage70" | "stage71" | "stage71h" | "stage80" | "stage80-v2" | "stage80-v3" | "stage90")) => {
            let mut out: Option<String> = None;
            let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" if i + 1 < args.len() => {
                        out = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--threads" if i + 1 < args.len() => {
                        threads = args[i + 1]
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --threads value: {}", args[i + 1]))?
                            .max(1);
                        i += 2;
                    }
                    other => return Err(format!("unexpected {cmd} arg `{other}`")),
                }
            }
            match cmd {
                "stage1" => stage1::run_stage1(out.as_deref(), threads),
                "stage2" => stage2::run_stage2(out.as_deref(), threads),
                "stage3" => stage3::run_stage3(out.as_deref(), threads),
                "stage32" => stage32::run_stage32(out.as_deref(), threads),
                "stage33" => stage33::run_stage33(out.as_deref(), threads),
                "stage34" => stage34::run_stage34(out.as_deref(), threads),
                "stage35" => stage35::run_stage35(out.as_deref(), threads),
                "stage36" => stage36::run_stage36(out.as_deref(), threads),
                "stage37" => stage37::run_stage37(out.as_deref(), threads),
                "stage38" => stage38::run_stage38(out.as_deref(), threads),
                "stage39" => stage39::run_stage39(out.as_deref(), threads),
                "stage40" => stage40::run_stage40(out.as_deref(), threads),
                "stage41" => stage41::run_stage41(out.as_deref(), threads),
                "stage50" => stage50::run_stage50(out.as_deref(), threads),
                "stage51" => stage51::run_stage51(out.as_deref(), threads),
                "stage52" => stage52::run_stage52(out.as_deref(), threads),
                "stage53" => stage53::run_stage53(out.as_deref(), threads),
                "stage60" => stage60::run_stage60(out.as_deref(), threads),
                "stage61" => stage61::run_stage61(out.as_deref(), threads),
                "stage62" => stage62::run_stage62(out.as_deref(), threads),
                "stage63" => stage63::run_stage63(out.as_deref(), threads),
                "stage63b" => stage63b::run_stage63b(out.as_deref(), threads),
                "stage64" => stage64::run_stage64(out.as_deref(), threads),
                "stage65" => stage65::run_stage65(out.as_deref(), threads),
                "stage70" => stage70::run_stage70(out.as_deref(), threads),
                "stage71" => stage71::run_stage71(out.as_deref(), threads),
                "stage71h" => stage71h::run_stage71h(out.as_deref(), threads),
                "stage80" => stage80::run_stage80(out.as_deref(), threads),
                "stage80-v2" => stage80v2::run_stage80_v2(out.as_deref(), threads),
                "stage80-v3" => stage80v3::run_stage80_v3(out.as_deref(), threads),
                _ => stage90::run_stage90(out.as_deref(), threads),
            }
        }
        Some(other) => Err(format!("unknown subcommand `{other}` (expected info | verify | bench | stage1..stage71)")),
    }
}
