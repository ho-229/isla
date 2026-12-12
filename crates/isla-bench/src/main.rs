//! Unified CLI for `isla-bench`: `info | verify | relgraph | audit | symbol`.
//!
//! Historical `unification-v1` dual-track code (`Planner2D`, `SparseGraph`, `regress`, `sandbox`)
//! is preserved verbatim on branch `archive/unification-v1-dual` (and stages 1..9 on `archive/stages-1-to-9`).

#[allow(dead_code)]
mod audit;
mod causal_probes;
#[allow(dead_code)]
mod common;
mod embodied_chain;
#[allow(dead_code)]
mod env;
mod gate_study;
mod relgraph;
mod symbol_bench;

use env::arcade::{ArcadeWorld, CourtKind};
use env::async_grid::{AsyncShapeGrid, ShapePair};
use env::grid::{ActionMap, GridLayout, GridProbe};
use env::sandbox::SandboxWorld;
use env::{Environment, RETINA_LEN};
use isla_core::relation::{EntityObs, RelConfig, RelGraph};
use isla_core::{Mode, SymbolCall, SymbolConfig};
use isla_embodied::{EmbodiedAgent, PlayerConfig, StepInput};

fn verify_loop<E: Environment + Clone>(
    label: &str,
    mut world: E,
    seed: u64,
    ticks: usize,
) -> Result<(), String> {
    let cfg = PlayerConfig::new(world.width(), world.height(), world.num_actions(), seed);
    let mut agent = EmbodiedAgent::new(cfg).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(RETINA_LEN);
    agent
        .reconnect(world.sensory_view(&mut buf))
        .map_err(|e| e.to_string())?;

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
            agent.query_rel_plan().map_err(|e| e.to_string())?;
            agent.query_rel_curiosity().map_err(|e| e.to_string())?;
            if agent.save_bytes().map_err(|e| e.to_string())? != before {
                return Err(format!(
                    "{label}: query_rel_plan/curiosity mutated agent state at tick {t}"
                ));
            }
        }
        let frame = if is_missing {
            None
        } else {
            Some(world.sensory_view(&mut buf))
        };
        let (act, stats) = agent
            .step(StepInput::new(frame, prev_action, utility, effort), true)
            .map_err(|e| e.to_string())?;
        let receipt = world.step(act)?;
        if receipt.accepted_key != act {
            return Err(format!("{label}: efference mismatch at tick {t}"));
        }
        prev_action = if is_missing {
            None
        } else {
            Some(receipt.accepted_key)
        };
        utility = receipt.utility;
        effort = receipt.effort;

        if let Some((ref mut s_agent, ref mut s_world, ref mut s_prev, ref mut s_u, ref mut s_e)) =
            shadow
        {
            let mut s_buf = Vec::with_capacity(RETINA_LEN);
            let s_frame = if is_missing {
                None
            } else {
                Some(s_world.sensory_view(&mut s_buf))
            };
            let (s_act, s_stats) = s_agent
                .step(StepInput::new(s_frame, *s_prev, *s_u, *s_e), true)
                .map_err(|e| e.to_string())?;
            if s_act != act || s_stats != stats {
                return Err(format!(
                    "{label}: restored continuation diverged at tick {t}"
                ));
            }
            let s_rec = s_world.step(s_act)?;
            *s_prev = if is_missing {
                None
            } else {
                Some(s_rec.accepted_key)
            };
            *s_u = s_rec.utility;
            *s_e = s_rec.effort;
        }
    }

    if let Some((s_agent, _, _, _, _)) = shadow
        && s_agent.save_bytes().map_err(|e| e.to_string())?
            != agent.save_bytes().map_err(|e| e.to_string())?
    {
        return Err(format!(
            "{label}: final checkpoint bytes differ after mid-run restore"
        ));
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
        for map in [
            ActionMap::Identity,
            ActionMap::Rotate90,
            ActionMap::Reverse180,
        ] {
            let mut g = GridProbe::new(GridLayout::PillarsA, 2340);
            g.reconfigure(layout, map);
            verify_loop(layout.label(), g, 2340, 256)?;
        }
    }
    verify_loop(
        "async-shape-saccade",
        AsyncShapeGrid::new(ShapePair::BarPair, ActionMap::Identity, false, true, 2340),
        2340,
        256,
    )?;
    verify_loop("continuous-sandbox", SandboxWorld::new(9900), 9900, 256)?;

    for mode in [Mode::SpikingBinary, Mode::SparseScalar] {
        let cfg = RelConfig::new(8, 8, 4, 2340, mode).with_event_driven(true);
        let mut g = RelGraph::new(cfg).map_err(|e| e.to_string())?;
        let mk = |t: usize| -> Vec<EntityObs> {
            let mut c = vec![0u8; 8];
            let mut r = vec![0u8; 8];
            c[t % 4] = 1;
            c[4 + (t % 2)] = 1;
            r[(t / 2) % 4] = 1;
            r[4 + (t % 4)] = 1;
            vec![EntityObs {
                id: 1,
                content: c,
                rel: r,
            }]
        };
        for t in 0..45usize {
            let ents = mk(t);
            g.step(
                Some(&ents),
                None,
                (t > 0).then_some((t % 4) as u16),
                if t % 15 == 14 { 1.0 } else { 0.0 },
                0.0,
                true,
            )
            .map_err(|e| e.to_string())?;
        }
        let snap = g.save_bytes().map_err(|e| e.to_string())?;
        let probe = mk(45);
        g.query_plan(&probe).map_err(|e| e.to_string())?;
        g.query_curiosity(&probe).map_err(|e| e.to_string())?;
        if g.save_bytes().map_err(|e| e.to_string())? != snap {
            return Err(format!("RelGraph query mutated state in {mode:?}"));
        }
        let mut g2 = RelGraph::load_bytes(&snap).map_err(|e| e.to_string())?;
        for t in 45..100usize {
            let ents = mk(t);
            let o1 = g
                .step(
                    Some(&ents),
                    None,
                    Some((t % 4) as u16),
                    0.0,
                    0.0,
                    t % 3 != 0,
                )
                .map_err(|e| e.to_string())?;
            let o2 = g2
                .step(
                    Some(&ents),
                    None,
                    Some((t % 4) as u16),
                    0.0,
                    0.0,
                    t % 3 != 0,
                )
                .map_err(|e| e.to_string())?;
            if o1 != o2 {
                return Err(format!("RelGraph restore diverged at tick {t} in {mode:?}"));
            }
        }
        // Verify SymbolCortex RO readout & checkpoint continuation in both modes.
        let scfg = RelConfig::new(8, 8, 4, 2341, mode)
            .with_symbol(SymbolConfig::new(6).with_comm_actions(0, 4))
            .with_event_driven(true);
        let mut sg = RelGraph::new(scfg).map_err(|e| e.to_string())?;
        for t in 0..30usize {
            let ents = mk(t);
            let call = Some(SymbolCall::composed(0, (t % 2) as u16, 2 + (t % 2) as u16));
            sg.step_with_symbol(
                Some(&ents),
                None,
                None,
                None,
                call,
                (t > 0).then_some((t % 4) as u16),
                if t % 10 == 9 { 1.0 } else { 0.0 },
                0.01,
                true,
            )
            .map_err(|e| e.to_string())?;
        }
        let ssnap = sg.save_bytes().map_err(|e| e.to_string())?;
        let sprobe = mk(30);
        sg.query_symbol_readout(&sprobe)
            .map_err(|e| e.to_string())?;
        sg.query_plan(&sprobe).map_err(|e| e.to_string())?;
        if sg.save_bytes().map_err(|e| e.to_string())? != ssnap {
            return Err(format!("RelGraph+Symbol query mutated state in {mode:?}"));
        }
        let mut sg2 = RelGraph::load_bytes(&ssnap).map_err(|e| e.to_string())?;
        for t in 30..60usize {
            let ents = mk(t);
            let call = Some(SymbolCall::single(0, (t % 4) as u16));
            let o1 = sg
                .step_with_symbol(
                    Some(&ents),
                    None,
                    None,
                    None,
                    call,
                    Some((t % 4) as u16),
                    0.0,
                    0.01,
                    t % 2 == 0,
                )
                .map_err(|e| e.to_string())?;
            let o2 = sg2
                .step_with_symbol(
                    Some(&ents),
                    None,
                    None,
                    None,
                    call,
                    Some((t % 4) as u16),
                    0.0,
                    0.01,
                    t % 2 == 0,
                )
                .map_err(|e| e.to_string())?;
            if o1 != o2 {
                return Err(format!(
                    "RelGraph+Symbol restore diverged at tick {t} in {mode:?}"
                ));
            }
        }
    }
    println!(
        "VERIFY_OK envs=16 relgraph_modes=2 symbol_modes=2 (4 arcade courts x 2 polarities + 2 grid layouts x 3 maps + async-saccade + continuous-sandbox + RelGraph + SymbolCortex)"
    );
    Ok(())
}

fn parse_out_threads(args: &[String]) -> Result<(Option<String>, usize), String> {
    let mut out: Option<String> = None;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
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
            println!("isla v0.2 (research prototype: isla-core + isla-embodied + isla-bench)");
            println!(
                "  isla-core:     domain-agnostic sparse spiking RelGraph + optional SymbolCortex (no 2D coupling)"
            );
            println!(
                "  isla-embodied: 2D MotionCompLayer + ReafferenceField + VisualFrontend + EmbodiedAgent"
            );
            println!(
                "  isla-bench:    verify | relgraph (RG1..RG10) | audit (A1..A5) | symbol (S1..S5) | gate-study | causal-probes | embodied-chain"
            );
            println!(
                "commands: info | verify | relgraph|audit|symbol|gate-study|causal-probes|embodied-chain [--out PATH] [--threads N]"
            );
            Ok(())
        }
        Some("verify") => run_verify(),
        Some("relgraph") => {
            let (out, threads) = parse_out_threads(&args)?;
            relgraph::run_relgraph(out.as_deref(), threads)
        }
        Some("audit") => {
            let (out, threads) = parse_out_threads(&args)?;
            audit::run_audit(out.as_deref(), threads)
        }
        Some("symbol") => {
            let (out, threads) = parse_out_threads(&args)?;
            symbol_bench::run_symbol_suite(out.as_deref(), threads)
        }
        Some("gate-study") => {
            let (out, threads) = parse_out_threads(&args)?;
            gate_study::run_gate_study(out.as_deref(), threads)
        }
        Some("causal-probes") => {
            let (out, threads) = parse_out_threads(&args)?;
            causal_probes::run_causal_probes(out.as_deref(), threads)
        }
        Some("embodied-chain") => {
            let (out, threads) = parse_out_threads(&args)?;
            embodied_chain::run_embodied_chain(out.as_deref(), threads)
        }
        Some(other) => Err(format!(
            "unknown subcommand `{other}` (expected info | verify | relgraph | audit | symbol | gate-study | causal-probes | embodied-chain)"
        )),
    }
}
