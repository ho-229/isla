//! Unified CLI for `isla-bench`: `info | verify | regress | sandbox | relgraph`.
//!
//! Historical stage 1..9 scripts are preserved verbatim on branch `archive/stages-1-to-9`.

#[allow(dead_code)]
mod env;
mod regress;
mod relgraph;
mod sandbox;

use env::arcade::{ArcadeWorld, CourtKind};
use env::async_grid::{AsyncShapeGrid, ShapePair};
use env::grid::{ActionMap, GridLayout, GridProbe};
use env::sandbox::SandboxWorld;
use env::{Environment, RETINA_LEN};
use isla_core::graph::{GraphConfig, Mode, SparseGraph};
use isla_embodied::{EmbodiedAgent, PlayerConfig, StepInput};

fn verify_loop<E: Environment + Clone>(label: &str, mut world: E, seed: u64, ticks: usize) -> Result<(), String> {
    let cfg = PlayerConfig::new(world.width(), world.height(), world.num_actions(), seed);
    let mut agent = EmbodiedAgent::new(cfg).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(RETINA_LEN);
    agent.reconnect(world.sensory_view(&mut buf)).map_err(|e| e.to_string())?;

    let split = ticks / 2;
    let mut prev_action: Option<u16> = None;
    let mut utility = 0.0f32;
    let mut effort = 0.0f32;
    let mut shadow: Option<(EmbodiedAgent, E, Option<u16>, f32, f32)> = None;

    for t in 0..ticks {
        if t == split {
            let bytes = agent.save_bytes().map_err(|e| e.to_string())?;
            let restored = EmbodiedAgent::load_bytes(&bytes).map_err(|e| e.to_string())?;
            shadow = Some((restored, world.clone(), prev_action, utility, effort));
        }
        let is_missing = t == split + 17;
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
        let frame = if is_missing { None } else { Some(world.sensory_view(&mut buf)) };
        let (act, stats) = agent
            .step(StepInput { frame, prev_action, utility, effort }, true)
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
            let s_frame = if is_missing { None } else { Some(s_world.sensory_view(&mut s_buf)) };
            let (s_act, s_stats) = s_agent
                .step(StepInput { frame: s_frame, prev_action: *s_prev, utility: *s_u, effort: *s_e }, true)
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
    verify_loop("async-shape-saccade", AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, true, 2340), 2340, 256)?;
    verify_loop("continuous-sandbox", SandboxWorld::new(9900), 9900, 256)?;
    {
        let mut w = SandboxWorld::new(9910);
        let cfg = PlayerConfig::new(w.width(), w.height(), w.num_actions(), 9910).with_rel_graph(true);
        let mut ag = EmbodiedAgent::new(cfg).map_err(|e| e.to_string())?;
        let mut buf = Vec::with_capacity(RETINA_LEN);
        ag.reconnect(w.sensory_view(&mut buf)).map_err(|e| e.to_string())?;
        let (mut pa, mut u, mut e) = (None, 0.0f32, 0.0f32);
        for t in 0..128usize {
            let fr = w.sensory_view(&mut buf);
            let (a, _) = ag.step(StepInput { frame: Some(fr), prev_action: pa, utility: u, effort: e }, true).map_err(|err| err.to_string())?;
            if t == 64 {
                let snap = ag.save_bytes().map_err(|err| err.to_string())?;
                ag.query_rel_plan().map_err(|err| err.to_string())?;
                if ag.save_bytes().map_err(|err| err.to_string())? != snap {
                    return Err("relgraph-sandbox: query_rel_plan mutated agent state".into());
                }
            }
            let r = w.step(a)?;
            pa = Some(r.accepted_key); u = r.utility; e = r.effort;
        }
    }
    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let cfg = GraphConfig::new(8, 2, 2340, mode);
        let mut g = SparseGraph::new(cfg).map_err(|e| e.to_string())?;
        g.reconnect(&[1, 0, 0, 0, 1, 1, 1, 1]).map_err(|e| e.to_string())?;
        for t in 0..45usize {
            let mut obs = [0u8; 8];
            obs[(t + 1) % 4] = 1;
            obs[4..8].copy_from_slice(&[1, 1, 0, 1]);
            g.step(Some(&obs), Some((t % 2) as u16), 0.0, 0.0, true).map_err(|e| e.to_string())?;
        }
        let snap = g.save_bytes().map_err(|e| e.to_string())?;
        g.query_depth(0, 3).map_err(|e| e.to_string())?;
        g.query_depth(1, 3).map_err(|e| e.to_string())?;
        if g.save_bytes().map_err(|e| e.to_string())? != snap {
            return Err(format!("graph query_depth mutated state in {mode:?}"));
        }
        let mut g2 = SparseGraph::load_bytes(&snap).map_err(|e| e.to_string())?;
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
    println!("VERIFY_OK envs=16 graph_modes=2 (4 arcade courts x 2 polarities + 2 grid layouts x 3 maps + async-saccade + continuous-sandbox + SparseGraph)");
    Ok(())
}

fn parse_out_threads(args: &[String]) -> Result<(Option<String>, usize), String> {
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
            other => return Err(format!("unexpected arg `{other}`")),
        }
    }
    Ok((out, threads))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") | None => {
            println!("isla v0.2 (3-crate workspace: isla-core + isla-embodied + isla-bench)");
            println!("  isla-core:     domain-agnostic sparse event-driven graph & cognitive primitives (0 2D coupling)");
            println!("  isla-embodied: 2D visual/motor frontend + single unified default EmbodiedAgent");
            println!("  isla-bench:    canonical regression suite + continuous-life sandbox + relgraph suite");
            println!("commands: info | verify | regress [--out PATH] [--threads N] | sandbox [--out PATH] [--threads N] | relgraph [--out PATH] [--threads N]");
            Ok(())
        }
        Some("verify") => run_verify(),
        Some("regress") => {
            let (out, threads) = parse_out_threads(&args)?;
            regress::run_regress(out.as_deref(), threads)
        }
        Some("sandbox") => {
            let (out, threads) = parse_out_threads(&args)?;
            sandbox::run_sandbox(out.as_deref(), threads)
        }
        Some("relgraph") => {
            let (out, threads) = parse_out_threads(&args)?;
            relgraph::run_relgraph(out.as_deref(), threads)
        }
        Some(other) => Err(format!("unknown subcommand `{other}` (expected info | verify | regress | sandbox | relgraph)")),
    }
}
