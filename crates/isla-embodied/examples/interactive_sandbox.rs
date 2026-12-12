//! Interactive 2D Binary-Retina Sandbox for ISLA (`isla-embodied` + `isla-core`).
//!
//! Run interactively:
//!   cargo run --release -p isla-embodied --example interactive_sandbox
//!
//! Run a quick non-interactive 4-stage showcase (foraging -> reversal -> remap -> frozen check):
//!   cargo run --release -p isla-embodied --example interactive_sandbox -- --demo
//!
//! Strictly obeys the ISLA learning boundary: `EmbodiedAgent` receives ONLY the anonymous
//! `16x12` binary pixel slice (`0`/`1`), the executed `prev_action`, scalar `utility`/`effort`,
//! and optional anonymous `SymbolCall` — never coordinates, shapes, or regime-shift signals.

use isla_embodied::{
    EmbodiedAgent, Mode, PlayerConfig, SensoryInput, StepInput, SymbolCall, SymbolConfig,
};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

const W: usize = 16;
const H: usize = 12;

/// Distinct 2D pixel shapes (relative `(dx, dy)` offsets from anchor).
const SHAPES: [&[(i32, i32)]; 4] = [
    &[(0, 0), (1, 0)],                 // horizontal 2x1 bar
    &[(0, 0), (0, 1)],                 // vertical 1x2 bar
    &[(0, 0), (1, 0), (0, 1), (1, 1)], // 2x2 block
    &[(0, 0), (1, 0), (0, 1)],         // 3-pixel L-shape
];

fn next_u32(rng: &mut u64) -> u32 {
    *rng = rng
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*rng >> 32) as u32
}

#[derive(Clone)]
struct MiniSandbox {
    rng: u64,
    sx: i32,
    sy: i32,
    fx: i32,
    fy: i32,
    px: i32,
    py: i32,
    shape_pair: usize, // 0 => (bar_h, bar_v), 1 => (block_2x2, L_shape)
    reversed: bool,    // false => food=+1, poison=-1; true => swapped
    remap_rot: usize,  // silent cyclic permutation of the 4 cardinal actions
    camera_shake: bool,
    cam_x: i32,
    cam_y: i32,
    food_hits: u64,
    poison_hits: u64,
    recent: VecDeque<i8>,
}

impl MiniSandbox {
    fn new(seed: u64) -> Self {
        let mut s = Self {
            rng: seed ^ 0x51a7_c0de,
            sx: 3,
            sy: 6,
            fx: 11,
            fy: 3,
            px: 11,
            py: 8,
            shape_pair: 0,
            reversed: false,
            remap_rot: 0,
            camera_shake: false,
            cam_x: 0,
            cam_y: 0,
            food_hits: 0,
            poison_hits: 0,
            recent: VecDeque::with_capacity(120),
        };
        s.respawn_item(true);
        s.respawn_item(false);
        s
    }

    fn food_shape(&self) -> &'static [(i32, i32)] {
        SHAPES[(self.shape_pair * 2) % SHAPES.len()]
    }

    fn poison_shape(&self) -> &'static [(i32, i32)] {
        SHAPES[(self.shape_pair * 2 + 1) % SHAPES.len()]
    }

    fn item_cells(x: i32, y: i32, shape: &[(i32, i32)]) -> Vec<(i32, i32)> {
        shape.iter().map(|&(dx, dy)| (x + dx, y + dy)).collect()
    }

    fn respawn_item(&mut self, is_food: bool) {
        let shape = if is_food {
            self.food_shape()
        } else {
            self.poison_shape()
        };
        let other = if is_food {
            Self::item_cells(self.px, self.py, self.poison_shape())
        } else {
            Self::item_cells(self.fx, self.fy, self.food_shape())
        };
        for _ in 0..80 {
            let x = 2 + (next_u32(&mut self.rng) % (W as u32 - 5)) as i32;
            let y = 2 + (next_u32(&mut self.rng) % (H as u32 - 5)) as i32;
            let cells = Self::item_cells(x, y, shape);
            let far_self = cells
                .iter()
                .all(|&(cx, cy)| (cx - self.sx).abs() + (cy - self.sy).abs() >= 3);
            let far_other = cells.iter().all(|&(cx, cy)| {
                other
                    .iter()
                    .all(|&(ox, oy)| (cx - ox).abs() + (cy - oy).abs() >= 2)
            });
            if far_self && far_other {
                if is_food {
                    (self.fx, self.fy) = (x, y);
                } else {
                    (self.px, self.py) = (x, y);
                }
                return;
            }
        }
    }

    /// Render anonymous binary retina (`0`/`1`) with optional integer camera shift.
    fn render_retina(&self, out: &mut [u8]) {
        out.fill(0);
        let mut paint = |wx: i32, wy: i32| {
            let rx = wx + self.cam_x;
            let ry = wy + self.cam_y;
            if rx >= 0 && rx < W as i32 && ry >= 0 && ry < H as i32 {
                out[ry as usize * W + rx as usize] = 1;
            }
        };
        paint(self.sx, self.sy);
        for &(dx, dy) in self.food_shape() {
            paint(self.fx + dx, self.fy + dy);
        }
        for &(dx, dy) in self.poison_shape() {
            paint(self.px + dx, self.py + dy);
        }
    }

    /// Render human-only semantic overlay (`@`=self, `+`=positive, `X`=negative) for display.
    fn render_human(&self) -> Vec<char> {
        let mut grid = vec!['.'; W * H];
        let mut paint = |wx: i32, wy: i32, ch: char| {
            let rx = wx + self.cam_x;
            let ry = wy + self.cam_y;
            if rx >= 0 && rx < W as i32 && ry >= 0 && ry < H as i32 {
                grid[ry as usize * W + rx as usize] = ch;
            }
        };
        let (f_ch, p_ch) = if self.reversed {
            ('X', '+')
        } else {
            ('+', 'X')
        };
        for &(dx, dy) in self.food_shape() {
            paint(self.fx + dx, self.fy + dy, f_ch);
        }
        for &(dx, dy) in self.poison_shape() {
            paint(self.px + dx, self.py + dy, p_ch);
        }
        paint(self.sx, self.sy, '@');
        grid
    }

    /// Execute one physical step; returns `(utility, effort)`.
    fn step(&mut self, action: u16) -> (f32, f32) {
        let eff_a = (usize::from(action) + self.remap_rot) % 4;
        let (dx, dy) = match eff_a {
            0 => (0, -1), // up
            1 => (0, 1),  // down
            2 => (-1, 0), // left
            _ => (1, 0),  // right
        };
        self.sx = (self.sx + dx).clamp(1, W as i32 - 2);
        self.sy = (self.sy + dy).clamp(1, H as i32 - 2);

        if self.camera_shake {
            let gx = (next_u32(&mut self.rng) % 3) as i32 - 1;
            let gy = (next_u32(&mut self.rng) % 3) as i32 - 1;
            self.cam_x = (self.cam_x + gx).clamp(-1, 1);
            self.cam_y = (self.cam_y + gy).clamp(-1, 1);
        } else {
            self.cam_x = 0;
            self.cam_y = 0;
        }

        let hit_f = Self::item_cells(self.fx, self.fy, self.food_shape())
            .iter()
            .any(|&(cx, cy)| cx == self.sx && cy == self.sy);
        let hit_p = Self::item_cells(self.px, self.py, self.poison_shape())
            .iter()
            .any(|&(cx, cy)| cx == self.sx && cy == self.sy);

        let mut u = 0.0f32;
        if hit_f {
            u = if self.reversed { -1.0 } else { 1.0 };
            self.respawn_item(true);
        } else if hit_p {
            u = if self.reversed { 1.0 } else { -1.0 };
            self.respawn_item(false);
        }
        if u > 0.0 {
            self.food_hits += 1;
            self.recent.push_back(1);
        } else if u < 0.0 {
            self.poison_hits += 1;
            self.recent.push_back(-1);
        }
        while self.recent.len() > 20 {
            self.recent.pop_front();
        }
        (u, 0.01)
    }

    fn recent_balance(&self) -> (usize, usize) {
        let pos = self.recent.iter().filter(|&&v| v > 0).count();
        let neg = self.recent.iter().filter(|&&v| v < 0).count();
        (pos, neg)
    }

    fn toggle_reversal(&mut self) -> bool {
        self.reversed = !self.reversed;
        self.reversed
    }

    fn rotate_motor_remap(&mut self) -> usize {
        self.remap_rot = (self.remap_rot + 1) % 4;
        self.remap_rot
    }

    fn swap_shapes(&mut self) -> &'static str {
        self.shape_pair = (self.shape_pair + 1) % 2;
        let f_cells = Self::item_cells(self.fx, self.fy, self.food_shape());
        let p_cells = Self::item_cells(self.px, self.py, self.poison_shape());
        let f_touch_self = f_cells
            .iter()
            .any(|&(cx, cy)| (cx - self.sx).abs() + (cy - self.sy).abs() <= 1);
        let p_touch_self = p_cells
            .iter()
            .any(|&(cx, cy)| (cx - self.sx).abs() + (cy - self.sy).abs() <= 1);
        let fp_touch = f_cells.iter().any(|&(fx, fy)| {
            p_cells
                .iter()
                .any(|&(px, py)| (fx - px).abs() + (fy - py).abs() <= 1)
        });
        if f_touch_self {
            self.respawn_item(true);
        }
        if p_touch_self || fp_touch {
            self.respawn_item(false);
        }
        if self.shape_pair == 0 {
            "bars"
        } else {
            "block+L"
        }
    }

    fn toggle_camera_shake(&mut self) -> bool {
        self.camera_shake = !self.camera_shake;
        self.camera_shake
    }

    fn world_summary(&self, sym_cue: Option<SymbolCall>) -> String {
        format!(
            "World: shapes={} | valence={} | remap_rot={} | shake={} | sym={:?}",
            if self.shape_pair == 0 {
                "bars"
            } else {
                "block+L"
            },
            if self.reversed { "REVERSED" } else { "normal" },
            self.remap_rot,
            if self.camera_shake { "ON" } else { "off" },
            sym_cue.map(|c| c.primary)
        )
    }

    fn hits(&self) -> (u64, u64) {
        (self.food_hits, self.poison_hits)
    }
}

fn act_name(a: u16) -> &'static str {
    match a {
        0 => "k0",
        1 => "k1",
        2 => "k2",
        3 => "k3",
        _ => "k?",
    }
}

fn render_screen(
    env: &MiniSandbox,
    ag: &EmbodiedAgent,
    retina: &[u8],
    last_act: Option<u16>,
    last_u: f32,
    learn: bool,
    sym_cue: Option<SymbolCall>,
    frozen_fp: Option<&[u8]>,
) {
    let human = env.render_human();
    let tel = ag.telemetry();
    let plan = ag.query_rel_plan().ok().flatten();
    let (r_pos, r_neg) = env.recent_balance();
    let (food_hits, poison_hits) = env.hits();
    let drift_note = match frozen_fp {
        Some(fp0) => {
            let same = ag.core_fingerprint_bytes().is_ok_and(|fp| fp == fp0);
            if same {
                "FROZEN (0 drift)"
            } else {
                "FROZEN (DRIFT!)"
            }
        }
        None => "LEARNING (online)",
    };

    println!();
    println!(
        "=== ISLA Interactive Sandbox | tick={} | {} | mode={:?} ===",
        ag.tick(),
        drift_note,
        tel.mode
    );
    println!("{}", env.world_summary(sym_cue));
    println!("  Human view (@=self +=pos X=neg)       Anonymous binary retina -> ISLA");
    for y in 0..H {
        print!("  |");
        for x in 0..W {
            print!("{}", human[y * W + x]);
        }
        print!("|          |");
        for x in 0..W {
            print!("{}", if retina[y * W + x] != 0 { '#' } else { '.' });
        }
        println!("|");
    }
    println!(
        "  Frontend: body_auth={:.2} self_id={:?} | Core: rel_auth={:.2} slot={}/{} switches={} epistemic={:.2}",
        tel.body_auth,
        tel.self_id,
        tel.rel_auth,
        tel.active_slot,
        tel.num_slots,
        tel.slot_switches,
        tel.epistemic_drive
    );
    println!(
        "  Action: last={} u={:+.1} | plan={} | hits: +{} / -{} (last 20: +{} / -{}) | learn={}",
        last_act.map_or("--", act_name),
        last_u,
        plan.as_ref().map_or_else(
            || "none (exploring)".to_string(),
            |p| format!("{} (auth={:.2})", act_name(p.best_action), p.authority)
        ),
        food_hits,
        poison_hits,
        r_pos,
        r_neg,
        learn
    );
    if let Ok(Some(sr)) = ag.query_symbol_readout() {
        println!(
            "  SymbolReadout (read-only): ground_auth={:.2} dir_auth={:.2} ctx_auth={:.2} active_call={:?}",
            sr.ground_auth, sr.directive_auth, sr.call_ctx_auth, sr.active_call
        );
    }
}

fn step_n(
    n: usize,
    env: &mut MiniSandbox,
    ag: &mut EmbodiedAgent,
    retina: &mut [u8],
    pa: &mut Option<u16>,
    u: &mut f32,
    eff: &mut f32,
    learn: bool,
    sym_cue: Option<SymbolCall>,
    animate_ms: u64,
    frozen_fp: Option<&[u8]>,
) {
    for _ in 0..n {
        env.render_retina(retina);
        let inp = StepInput::new(
            Some(SensoryInput::new(W as u16, H as u16, retina)),
            *pa,
            *u,
            *eff,
        )
        .with_symbol(sym_cue);
        let (act, _) = ag.step(inp, learn).expect("EmbodiedAgent::step failed");
        let (nu, ne) = env.step(act);
        *pa = Some(act);
        *u = nu;
        *eff = ne;
        if animate_ms > 0 {
            print!("\x1B[2J\x1B[H");
            env.render_retina(retina);
            render_screen(env, ag, retina, *pa, *u, learn, sym_cue, frozen_fp);
            let _ = io::stdout().flush();
            thread::sleep(Duration::from_millis(animate_ms));
        }
    }
    env.render_retina(retina);
}

fn print_help() {
    println!("Commands:");
    println!("  <Enter> | s [N]  Step 1 (or N, e.g. 's 200') ticks");
    println!("  w [N]            Watch N ticks animated (default 40 ticks)");
    println!("  r                Flip valence (food <-> poison reversal)");
    println!("  m                Silent motor remap (rotate 4 cardinal keys)");
    println!("  n                Swap novel 2D object shapes (bars <-> block+L)");
    println!("  c                Toggle random camera shake ([-1, 1]^2)");
    println!("  f                Toggle frozen mode (learn=false) + zero-drift check");
    println!("  x                Inject 3-tick missing-frame blackout");
    println!("  k 0|1|off        Attach anonymous SymbolCall(speaker=0, sym=0|1) or off");
    println!("  h | q            Help / quit");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let demo_mode = args.iter().any(|a| a == "--demo");
    let mode = if args.iter().any(|a| a == "--scalar") {
        Mode::SparseScalar
    } else {
        Mode::SpikingBinary
    };
    let seed = args
        .windows(2)
        .find(|w| w[0] == "--seed")
        .and_then(|w| w[1].parse::<u64>().ok())
        .unwrap_or(9910);

    let cfg = PlayerConfig::new(W as u16, H as u16, 4, seed)
        .with_mode(mode)
        .with_symbol(SymbolConfig::new(4));
    let mut ag = EmbodiedAgent::new(cfg).expect("EmbodiedAgent::new failed");
    let mut env = MiniSandbox::new(seed);
    let mut retina = vec![0u8; W * H];
    env.render_retina(&mut retina);
    ag.reconnect(SensoryInput::new(W as u16, H as u16, &retina))
        .expect("reconnect failed");

    let (mut pa, mut u, mut eff) = (None::<u16>, 0.0f32, 0.0f32);
    let mut learn = true;
    let mut sym_cue: Option<SymbolCall> = None;
    let mut frozen_fp: Option<Vec<u8>> = None;

    if demo_mode {
        println!(">> [Stage 1] Online self-discovery & foraging (500 ticks)...");
        step_n(
            500,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            true,
            None,
            0,
            None,
        );
        render_screen(&env, &ag, &retina, pa, u, true, None, None);

        println!("\n>> [Stage 2] Silent valence reversal (food <-> poison, 300 ticks)...");
        env.toggle_reversal();
        step_n(
            300,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            true,
            None,
            0,
            None,
        );
        render_screen(&env, &ag, &retina, pa, u, true, None, None);

        println!("\n>> [Stage 3] Silent motor remap (rotate 4 keys, 400 ticks)...");
        env.rotate_motor_remap();
        step_n(
            400,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            true,
            None,
            0,
            None,
        );
        render_screen(&env, &ag, &retina, pa, u, true, None, None);

        println!("\n>> [Stage 4] Frozen learn=false verification (80 ticks)...");
        let fp0 = ag.core_fingerprint_bytes().expect("fp0");
        step_n(
            80,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            false,
            None,
            0,
            Some(&fp0),
        );
        render_screen(&env, &ag, &retina, pa, u, false, None, Some(&fp0));
        assert_eq!(
            ag.core_fingerprint_bytes().expect("fp1"),
            fp0,
            "frozen drift detected"
        );
        println!("\nDEMO_OK");
        return;
    }

    print_help();
    render_screen(
        &env,
        &ag,
        &retina,
        pa,
        u,
        learn,
        sym_cue,
        frozen_fp.as_deref(),
    );

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\nisla> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.first().copied() {
            None => {
                step_n(
                    1,
                    &mut env,
                    &mut ag,
                    &mut retina,
                    &mut pa,
                    &mut u,
                    &mut eff,
                    learn,
                    sym_cue,
                    0,
                    frozen_fp.as_deref(),
                );
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("s") => {
                let n = parts
                    .get(1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    .max(1);
                step_n(
                    n,
                    &mut env,
                    &mut ag,
                    &mut retina,
                    &mut pa,
                    &mut u,
                    &mut eff,
                    learn,
                    sym_cue,
                    0,
                    frozen_fp.as_deref(),
                );
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("w") => {
                let n = parts
                    .get(1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(40)
                    .max(1);
                step_n(
                    n,
                    &mut env,
                    &mut ag,
                    &mut retina,
                    &mut pa,
                    &mut u,
                    &mut eff,
                    learn,
                    sym_cue,
                    45,
                    frozen_fp.as_deref(),
                );
            }
            Some("r") => {
                let rev = env.toggle_reversal();
                println!("Toggled valence reversal -> reversed={rev}");
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("m") => {
                let rot = env.rotate_motor_remap();
                println!("Applied silent motor remap -> remap_rot={rot}");
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("n") => {
                let label = env.swap_shapes();
                println!("Swapped object shapes -> {label}");
                env.render_retina(&mut retina);
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("c") => {
                let shake = env.toggle_camera_shake();
                println!("Toggled camera shake -> {shake}");
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("f") => {
                learn = !learn;
                frozen_fp = if learn {
                    None
                } else {
                    Some(ag.core_fingerprint_bytes().expect("fp"))
                };
                println!("Toggled learn -> {learn}");
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("x") => {
                for _ in 0..3 {
                    let _ = ag
                        .step(StepInput::new(None, pa, 0.0, 0.0), learn)
                        .expect("missing step");
                    pa = None;
                    u = 0.0;
                    eff = 0.0;
                }
                println!("Injected 3-tick missing-frame blackout (continuity cleared).");
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("k") => {
                sym_cue = match parts.get(1).copied() {
                    Some("0") => Some(SymbolCall::single(0, 0)),
                    Some("1") => Some(SymbolCall::single(0, 1)),
                    _ => None,
                };
                println!("Set anonymous symbol cue -> {sym_cue:?}");
                render_screen(
                    &env,
                    &ag,
                    &retina,
                    pa,
                    u,
                    learn,
                    sym_cue,
                    frozen_fp.as_deref(),
                );
            }
            Some("h") | Some("?") => print_help(),
            Some("q") | Some("quit") | Some("exit") => break,
            Some(other) => println!("Unknown command '{other}'. Type 'h' for help."),
        }
    }
}
