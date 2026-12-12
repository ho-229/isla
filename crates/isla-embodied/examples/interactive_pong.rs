//! Interactive Inertial Pong Example for ISLA (`isla-embodied` + `isla-core`).
//!
//! Run interactively (16x9 default, or pass --hires for 32x18):
//!   cargo run --release -p isla-embodied --example interactive_pong
//!   cargo run --release -p isla-embodied --example interactive_pong -- --hires
//!
//! Run a non-interactive automated showcase (warm-up -> scoring -> polarity flip -> frozen check):
//!   cargo run --release -p isla-embodied --example interactive_pong -- --demo
//!
//! Strictly obeys the ISLA learning boundary: `EmbodiedAgent` receives ONLY the anonymous
//! binary retina slice (`0`/`1`), executed `prev_action`, scalar `utility`, and `effort`
//! — never ball/paddle coordinates, velocities, or polarity-flip signals.

use isla_embodied::{EmbodiedAgent, Mode, PlayerConfig, SensoryInput, StepInput};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

const DEPTH: f32 = 1280.0;
const SPAN: f32 = 720.0;
const RADIUS: f32 = 11.0;
const PADDLE_DEPTH: f32 = 56.0;
const PADDLE_HALF: f32 = 60.0;
const FACE: f32 = PADDLE_DEPTH + 18.0 + RADIUS;
const DT: f32 = 1.0 / 120.0;
const RAW_W: usize = 32;
const RAW_H: usize = 18;

#[derive(Clone, Copy, Default)]
struct Drive {
    value: f32,
    sustain: u8,
    hold: u8,
}

impl Drive {
    fn apply(&mut self, key: u16, polarity: i8) -> f32 {
        let command = (f32::from(key) - 1.0) * f32::from(polarity);
        if command != 0.0 {
            let previous = self.value.signum();
            if previous != 0.0 && command.signum() != previous && self.hold > 0 {
                self.hold -= 1;
                let braking = self.value * 0.78 + command * 0.18;
                self.value = if previous > 0.0 {
                    braking.clamp(0.0, 1.0)
                } else {
                    braking.clamp(-1.0, 0.0)
                };
            } else {
                self.hold = 2;
                self.sustain = 3;
                self.value = (self.value * 0.9 + command * 0.72).clamp(-1.0, 1.0);
            }
        } else if self.sustain > 0 {
            self.sustain -= 1;
            self.value = (self.value * 0.96).clamp(-1.0, 1.0);
        } else {
            self.value = (self.value * 0.86).clamp(-1.0, 1.0);
        }
        if self.value.abs() < 0.02 {
            self.value = 0.0;
            self.hold = 0;
        }
        self.value
    }
}

#[derive(Clone, Copy)]
enum Contact {
    Wall(usize),
    Paddle,
    Miss,
}

struct MiniPong {
    w: usize,
    h: usize,
    polarity: i8,
    ball: [f32; 2],     // [depth, transverse]
    velocity: [f32; 2], // [v_depth, v_transverse]
    paddle: f32,        // transverse center in [PADDLE_HALF, SPAN - PADDLE_HALF]
    drive: Drive,
    rng: u64,
    hits: u64,
    misses: u64,
    recent: VecDeque<bool>,
}

impl MiniPong {
    fn new(w: usize, h: usize, seed: u64) -> Self {
        let mut p = Self {
            w,
            h,
            polarity: 1,
            ball: [0.0; 2],
            velocity: [0.0; 2],
            paddle: SPAN / 2.0,
            drive: Drive::default(),
            rng: seed.max(1),
            hits: 0,
            misses: 0,
            recent: VecDeque::with_capacity(24),
        };
        p.new_serve();
        p
    }

    fn random_unit(&mut self) -> f32 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng >> 40) as f32 / (1_u32 << 24) as f32 * 2.0 - 1.0
    }

    fn new_serve(&mut self) {
        self.paddle = SPAN / 2.0;
        self.ball = [DEPTH / 2.0, SPAN / 2.0 + self.random_unit() * SPAN * 0.18];
        let transverse = 90.0 + self.random_unit().abs() * 130.0;
        self.velocity = [
            -420.0,
            if self.random_unit() >= 0.0 {
                transverse
            } else {
                -transverse
            },
        ];
    }

    fn screen(depth: f32, transverse: f32) -> [f64; 2] {
        [
            f64::from(transverse) / f64::from(SPAN),
            1.0 - f64::from(depth) / f64::from(DEPTH),
        ]
    }

    fn collision(&self, delta: [f32; 2]) -> Option<(f32, Contact)> {
        let mut best: Option<(f32, Contact)> = None;
        let mut offer = |time: f32, event: Contact| {
            if (0.0..=1.0).contains(&time) && best.is_none_or(|(t, _)| time < t) {
                best = Some((time, event));
            }
        };
        if delta[1] != 0.0 {
            let edge = if delta[1] < 0.0 {
                RADIUS
            } else {
                SPAN - RADIUS
            };
            offer((edge - self.ball[1]) / delta[1], Contact::Wall(1));
        }
        if delta[0] > 0.0 {
            offer((DEPTH - RADIUS - self.ball[0]) / delta[0], Contact::Wall(0));
        } else if delta[0] < 0.0 {
            let time = (FACE - self.ball[0]) / delta[0];
            let crossing = self.ball[1] + time * delta[1];
            if (crossing - self.paddle).abs() <= PADDLE_HALF + RADIUS {
                offer(time, Contact::Paddle);
            }
            offer((RADIUS - self.ball[0]) / delta[0], Contact::Miss);
        }
        best
    }

    fn step(&mut self, key: u16) -> (f32, f32) {
        let force = self.drive.apply(key, self.polarity);
        self.paddle = (self.paddle + force * 520.0 * DT).clamp(PADDLE_HALF, SPAN - PADDLE_HALF);
        let mut utility = 0.0f32;
        let mut remaining = DT;
        for _ in 0..4 {
            let delta = [self.velocity[0] * remaining, self.velocity[1] * remaining];
            let contact = self.collision(delta);
            let frac = contact.map_or(1.0, |(t, _)| t);
            self.ball[0] += delta[0] * frac;
            self.ball[1] += delta[1] * frac;
            let Some((_, event)) = contact else { break };
            remaining *= 1.0 - frac;
            match event {
                Contact::Wall(axis) => self.velocity[axis] = -self.velocity[axis],
                Contact::Paddle => {
                    utility = 0.55;
                    self.hits += 1;
                    self.recent.push_back(true);
                    let offset = ((self.ball[1] - self.paddle) / PADDLE_HALF).clamp(-1.0, 1.0);
                    let speed =
                        (self.velocity[0].hypot(self.velocity[1]).max(320.0) + 200.0).min(5000.0);
                    self.velocity = [speed * (1.0 - 0.30 * offset.abs()), speed * 0.62 * offset];
                }
                Contact::Miss => {
                    utility = -0.65;
                    self.misses += 1;
                    self.recent.push_back(false);
                    self.new_serve();
                    break;
                }
            }
            if remaining == 0.0 {
                break;
            }
        }
        while self.recent.len() > 20 {
            self.recent.pop_front();
        }
        let effort = 0.002 * force.abs();
        (utility, effort)
    }

    /// Render anonymous binary retina (`0`/`1`), matching `ArcadeWorld` (`WallBottom`).
    fn render_retina(&self, out: &mut [u8]) {
        out.fill(0);
        if self.w == 16 && self.h == 9 {
            // Exact 32x18 -> 16x9 downsample matching `ArcadeWorld::render_into`.
            let mut raw = [0.0f64; RAW_W * RAW_H];
            let site = |p: [f64; 2]| ((p[0] * 31.0).round() as i32, (p[1] * 17.0).round() as i32);
            let mut paint = |x: i32, y: i32, v: f64| {
                if (0..RAW_W as i32).contains(&x) && (0..RAW_H as i32).contains(&y) {
                    raw[RAW_W * y as usize + x as usize] = v;
                }
            };
            let (px, py) = site(Self::screen(PADDLE_DEPTH, self.paddle));
            for offset in -3..=3 {
                paint(px + offset, py, 0.82);
            }
            let (bx, by) = site(Self::screen(self.ball[0], self.ball[1]));
            for (dx, dy) in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                paint(bx + dx, by + dy, 1.0);
            }
            for ry in 0..9 {
                let r0 = ry * 2 * RAW_W;
                let r1 = (ry * 2 + 1) * RAW_W;
                for rx in 0..16 {
                    let x0 = rx * 2;
                    let sum = raw[r0 + x0] + raw[r0 + x0 + 1] + raw[r1 + x0] + raw[r1 + x0 + 1];
                    out[ry * 16 + rx] = u8::from(sum >= 0.5);
                }
            }
        } else {
            // Arbitrary resolution rendering matching `ArcadeWorld::render_into_res`.
            let (wf, hf) = (self.w as f64, self.h as f64);
            let mut paint_box = |cx: i32, cy: i32, hx: i32, hy: i32| {
                for y in (cy - hy).max(0)..=(cy + hy).min(self.h as i32 - 1) {
                    for x in (cx - hx).max(0)..=(cx + hx).min(self.w as i32 - 1) {
                        out[y as usize * self.w + x as usize] = 1;
                    }
                }
            };
            let pc = Self::screen(PADDLE_DEPTH, self.paddle);
            let (px, py) = (
                (pc[0] * (wf - 1.0)).round() as i32,
                (pc[1] * (hf - 1.0)).round() as i32,
            );
            let hx = ((f64::from(PADDLE_HALF) / f64::from(SPAN)) * wf)
                .round()
                .max(1.0) as i32;
            let hy = (self.h as i32 / 18).max(0);
            paint_box(px, py, hx, hy);
            let bc = Self::screen(self.ball[0], self.ball[1]);
            let (bx, by) = (
                (bc[0] * (wf - 1.0)).round() as i32,
                (bc[1] * (hf - 1.0)).round() as i32,
            );
            let br = ((self.w.max(self.h) as i32) / 32).max(1);
            paint_box(bx, by, br, br);
        }
    }

    /// Human-only semantic overlay (`=` paddle, `o` ball) for display.
    fn render_human(&self) -> Vec<char> {
        let mut grid = vec!['.'; self.w * self.h];
        let (wf, hf) = (self.w as f64, self.h as f64);
        let mut paint_box = |cx: i32, cy: i32, hx: i32, hy: i32, ch: char| {
            for y in (cy - hy).max(0)..=(cy + hy).min(self.h as i32 - 1) {
                for x in (cx - hx).max(0)..=(cx + hx).min(self.w as i32 - 1) {
                    grid[y as usize * self.w + x as usize] = ch;
                }
            }
        };
        let pc = Self::screen(PADDLE_DEPTH, self.paddle);
        let (px, py) = (
            (pc[0] * (wf - 1.0)).round() as i32,
            (pc[1] * (hf - 1.0)).round() as i32,
        );
        let hx = ((f64::from(PADDLE_HALF) / f64::from(SPAN)) * wf)
            .round()
            .max(1.0) as i32;
        paint_box(px, py, hx, 0, '=');
        let bc = Self::screen(self.ball[0], self.ball[1]);
        let (bx, by) = (
            (bc[0] * (wf - 1.0)).round() as i32,
            (bc[1] * (hf - 1.0)).round() as i32,
        );
        paint_box(bx, by, 0, 0, 'o');
        grid
    }

    fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            self.hits as f64 / tot as f64
        }
    }

    fn recent_hit_rate(&self) -> (usize, usize, f64) {
        let h = self.recent.iter().filter(|&&b| b).count();
        let n = self.recent.len();
        (h, n, if n == 0 { 0.0 } else { h as f64 / n as f64 })
    }

    fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.recent.clear();
    }

    fn dims(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    fn flip_polarity(&mut self) -> i8 {
        self.polarity = -self.polarity;
        self.polarity
    }

    fn court_summary(&self) -> String {
        let (rh, rn, rr) = self.recent_hit_rate();
        format!(
            "Court: wall-bottom | polarity={} | hits={} misses={} (r2={:.3}; last {}: {}/{} = {:.3})",
            if self.polarity > 0 {
                "+1 (normal)"
            } else {
                "-1 (REVERSED)"
            },
            self.hits,
            self.misses,
            self.hit_rate(),
            rn,
            rh,
            rn,
            rr
        )
    }
}

fn key_name(k: u16) -> &'static str {
    match k {
        0 => "k0(L)",
        1 => "k1(stay)",
        2 => "k2(R)",
        _ => "k?",
    }
}

fn render_screen(
    env: &MiniPong,
    ag: &EmbodiedAgent,
    retina: &[u8],
    last_act: Option<u16>,
    last_u: f32,
    learn: bool,
    frozen_fp: Option<&[u8]>,
) {
    let human = env.render_human();
    let (w, h) = env.dims();
    let tel = ag.telemetry();
    let plan = ag.query_rel_plan().ok().flatten();
    let drift_note = match frozen_fp {
        Some(fp0) => {
            if ag.core_fingerprint_bytes().is_ok_and(|fp| fp == fp0) {
                "FROZEN (0 drift)"
            } else {
                "FROZEN (DRIFT!)"
            }
        }
        None => "LEARNING (online)",
    };

    println!();
    println!(
        "=== ISLA Interactive Pong ({}x{}) | tick={} | {} | mode={:?} ===",
        w,
        h,
        ag.tick(),
        drift_note,
        tel.mode
    );
    println!("{}", env.court_summary());
    let pad = " ".repeat(w.saturating_sub(14) + 6);
    println!("  Human (=paddle o=ball){pad}Anonymous binary retina -> ISLA");
    for y in 0..h {
        print!("  |");
        for x in 0..w {
            print!("{}", human[y * w + x]);
        }
        print!("|      |");
        for x in 0..w {
            print!("{}", if retina[y * w + x] != 0 { '#' } else { '.' });
        }
        println!("|");
    }
    println!(
        "  Frontend: body_auth={:.2} self_id={:?} | Core: rel_auth={:.2} world_auth={:.2} slot={}/{} switches={}",
        tel.body_auth,
        tel.self_id,
        tel.rel_auth,
        tel.world_auth,
        tel.active_slot,
        tel.num_slots,
        tel.slot_switches
    );
    println!(
        "  Action: last={} u={:+.2} | plan={} | epistemic={:.2} | learn={}",
        last_act.map_or("--", key_name),
        last_u,
        plan.as_ref().map_or_else(
            || "none (exploring)".to_string(),
            |p| format!("{} (auth={:.2})", key_name(p.best_action), p.authority)
        ),
        tel.epistemic_drive,
        learn
    );
}

fn step_n(
    n: usize,
    env: &mut MiniPong,
    ag: &mut EmbodiedAgent,
    retina: &mut [u8],
    pa: &mut Option<u16>,
    u: &mut f32,
    eff: &mut f32,
    learn: bool,
    animate_ms: u64,
    frozen_fp: Option<&[u8]>,
) {
    let (w, h) = env.dims();
    for i in 0..n {
        env.render_retina(retina);
        let inp = StepInput::new(
            Some(SensoryInput::new(w as u16, h as u16, retina)),
            *pa,
            *u,
            *eff,
        );
        let (act, _) = ag.step(inp, learn).expect("EmbodiedAgent::step failed");
        let (nu, ne) = env.step(act);
        *pa = Some(act);
        *u = nu;
        *eff = ne;
        if animate_ms > 0 && (i % 2 == 0 || i + 1 == n) {
            print!("\x1B[2J\x1B[H");
            env.render_retina(retina);
            render_screen(env, ag, retina, *pa, *u, learn, frozen_fp);
            let _ = io::stdout().flush();
            thread::sleep(Duration::from_millis(animate_ms));
        }
    }
    env.render_retina(retina);
}

fn print_help() {
    println!("Commands:");
    println!("  <Enter> | s [N]  Step 1 (or N, e.g. 's 4000') ticks");
    println!("  w [N]            Watch N ticks animated live (default 180 ticks)");
    println!("  p                Silent paddle polarity reversal (+1 <-> -1)");
    println!("  f                Toggle frozen mode (learn=false) + zero-drift check");
    println!("  x                Inject 6-tick missing-frame blackout");
    println!("  z                Reset hit/miss counters (keep learned brain)");
    println!("  h | q            Help / quit");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let demo_mode = args.iter().any(|a| a == "--demo");
    let hires = args.iter().any(|a| a == "--hires");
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

    let (w, h) = if hires {
        (32usize, 18usize)
    } else {
        (16usize, 9usize)
    };
    let cfg = PlayerConfig::new(w as u16, h as u16, 3, seed)
        .with_hold(6)
        .with_mode(mode);
    let mut ag = EmbodiedAgent::new(cfg).expect("EmbodiedAgent::new failed");
    let mut env = MiniPong::new(w, h, seed);
    let mut retina = vec![0u8; w * h];
    env.render_retina(&mut retina);
    ag.reconnect(SensoryInput::new(w as u16, h as u16, &retina))
        .expect("reconnect failed");

    let (mut pa, mut u, mut eff) = (None::<u16>, 0.0f32, 0.0f32);
    let mut learn = true;
    let mut frozen_fp: Option<Vec<u8>> = None;

    if demo_mode {
        println!(">> [Stage 1] Online self-discovery & Pong training (8,000 ticks)...");
        step_n(
            8_000,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            true,
            0,
            None,
        );
        render_screen(&env, &ag, &retina, pa, u, true, None);

        println!("\n>> [Stage 2] Post-warmup Pong scoring (8,000 ticks, counters reset)...");
        env.reset_stats();
        step_n(
            8_000,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            true,
            0,
            None,
        );
        render_screen(&env, &ag, &retina, pa, u, true, None);

        println!("\n>> [Stage 3] Silent paddle polarity flip (+1 -> -1, 6,000 ticks)...");
        env.flip_polarity();
        env.reset_stats();
        step_n(
            6_000,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            true,
            0,
            None,
        );
        render_screen(&env, &ag, &retina, pa, u, true, None);

        println!("\n>> [Stage 4] Frozen learn=false verification (240 ticks)...");
        let fp0 = ag.core_fingerprint_bytes().expect("fp0");
        step_n(
            240,
            &mut env,
            &mut ag,
            &mut retina,
            &mut pa,
            &mut u,
            &mut eff,
            false,
            0,
            Some(&fp0),
        );
        render_screen(&env, &ag, &retina, pa, u, false, Some(&fp0));
        assert_eq!(
            ag.core_fingerprint_bytes().expect("fp1"),
            fp0,
            "frozen drift detected"
        );
        println!("\nPONG_DEMO_OK");
        return;
    }

    print_help();
    render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\npong> ");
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
                    0,
                    frozen_fp.as_deref(),
                );
                render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());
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
                    0,
                    frozen_fp.as_deref(),
                );
                render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());
            }
            Some("w") => {
                let n = parts
                    .get(1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(180)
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
                    25,
                    frozen_fp.as_deref(),
                );
            }
            Some("p") => {
                let pol = env.flip_polarity();
                println!("Flipped paddle polarity -> {pol}");
                render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());
            }
            Some("f") => {
                learn = !learn;
                frozen_fp = if learn {
                    None
                } else {
                    Some(ag.core_fingerprint_bytes().expect("fp"))
                };
                println!("Toggled learn -> {learn}");
                render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());
            }
            Some("x") => {
                for _ in 0..6 {
                    let _ = ag
                        .step(StepInput::new(None, pa, 0.0, 0.0), learn)
                        .expect("missing step");
                    pa = None;
                    u = 0.0;
                    eff = 0.0;
                }
                println!("Injected 6-tick missing-frame blackout (continuity cleared).");
                render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());
            }
            Some("z") => {
                env.reset_stats();
                println!("Reset hit/miss counters.");
                render_screen(&env, &ag, &retina, pa, u, learn, frozen_fp.as_deref());
            }
            Some("h") | Some("?") => print_help(),
            Some("q") | Some("quit") | Some("exit") => break,
            Some(other) => println!("Unknown command '{other}'. Type 'h' for help."),
        }
    }
}
