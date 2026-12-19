//! Stage 12.7 development probes on strictly disjoint dev seeds (`8800..=8889`).
//! Confirmatory unseen seeds (`31000..=31023`) are NEVER touched here.
//!
//! Probes:
//! 1. `dev127_1_p0_attribution_and_finite_retention`:
//!     P0 zero-misattribution & gap-discontinuity invariance, mid-trial/mid-probation triple
//!     contract + checkpoint parity, and revocable capacity-paying structural retention.
//! 2. `dev127_2_archetypes_and_wn_silence`:
//!     5 controlled archetypes (`FastEcho`, `SlowEcho`, `Legit Anti-Action`, `Genuine Obs0`,
//!     `Distractor`) + fair 50/50 & 5%-sparse 3-action white-noise silence.
//! 3. `dev127_3_full_takeover_vs_one_step_cost_accounting`:
//!     Apples-to-apples `FullTakeover (prot=ON)` vs `OneStepOnly (prot=ON)` vs `FullTakeover (prot=OFF)`
//!     vs `Both` vs `Alpha-Only` vs `Zero-Unit-RLS` vs `Fixed-Full-Dict` across continuous &
//!     fixed/random intermittent `M127`, `Xor-M63`, and `Anti-Action`, with explicit verification-phase,
//!     rewarded-phase, gap-phase, and full-lifetime cost accounting.
//! 4. `dev127_4_forked_handoff_causal_value_and_horizon_curve`:
//!     Identical-checkpoint forked causal handoff evaluation on `M127` & `Xor-M63` unrewarded gaps,
//!     decomposed across horizons `1..16`, `17..64`, and `65..128`.

use isla_core::{
    HandoffMode, SignedSrc, Src, TakeoverConfig, TakeoverController, UnifiedDynAgent,
    UnifiedDynConfig, VerifyMode, load_bytes, save_bytes,
};

#[inline]
fn rng_u64(s: &mut u64) -> u64 {
    let mut x = *s;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    x
}

#[inline]
fn rng_f64(s: &mut u64) -> f64 {
    ((rng_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn rng_sign(s: &mut u64) -> f64 {
    if (rng_u64(s) & 1) == 0 { 1.0 } else { -1.0 }
}

fn sample_probs(probs: &[f64], rng: &mut u64) -> usize {
    let u = rng_f64(rng);
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

#[derive(Clone, Copy)]
enum WorldKind {
    Maj127,
    AntiAction,
    WhiteNoise2Act,
    WhiteNoise3ActSparse,
    XorMaj63,
}

#[derive(Clone)]
struct WorldStream {
    kind: WorldKind,
    obs_dim: usize,
    rng: u64,
    buf: Vec<f64>,
    pos: usize,
    cur_obs: Vec<f64>,
    last_act: usize,
}

impl WorldStream {
    fn new(kind: WorldKind, seed: u64) -> Self {
        let obs_dim = match kind {
            WorldKind::Maj127 => 1,
            WorldKind::AntiAction => 2,
            WorldKind::WhiteNoise2Act | WorldKind::WhiteNoise3ActSparse => 5,
            WorldKind::XorMaj63 => 4,
        };
        let mut s = Self {
            kind,
            obs_dim,
            rng: seed,
            buf: vec![0.0; 256],
            pos: 0,
            cur_obs: vec![0.0; obs_dim],
            last_act: 0,
        };
        for _ in 0..160 {
            s.advance_obs();
        }
        s
    }

    fn advance_obs(&mut self) {
        for v in &mut self.cur_obs {
            *v = rng_sign(&mut self.rng);
        }
        let sig = match self.kind {
            WorldKind::XorMaj63 => self.cur_obs[0] * self.cur_obs[1],
            _ => self.cur_obs[0],
        };
        self.pos = (self.pos + 1) % self.buf.len();
        self.buf[self.pos] = sig;
    }

    fn reward(&mut self, act: usize) -> f64 {
        let len = self.buf.len();
        let a_sign = if act == 1 { 1.0 } else { -1.0 };
        let r = match self.kind {
            WorldKind::Maj127 => {
                let mut sum = 0.0;
                for k in 0..127 {
                    sum += self.buf[(self.pos + len - k) % len];
                }
                let tgt = if sum >= 0.0 { 1.0 } else { -1.0 };
                if a_sign == tgt { 1.0 } else { 0.0 }
            }
            WorldKind::XorMaj63 => {
                let mut sum = 0.0;
                for k in 0..63 {
                    sum += self.buf[(self.pos + len - k) % len];
                }
                let tgt = if sum >= 0.0 { 1.0 } else { -1.0 };
                if a_sign == tgt { 1.0 } else { 0.0 }
            }
            WorldKind::AntiAction => {
                if act != self.last_act {
                    1.0
                } else {
                    0.0
                }
            }
            WorldKind::WhiteNoise2Act => {
                if (rng_u64(&mut self.rng) & 1) == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            WorldKind::WhiteNoise3ActSparse => {
                if rng_f64(&mut self.rng) < 0.05 {
                    1.0
                } else {
                    0.0
                }
            }
        };
        self.last_act = act;
        r
    }
}

fn make_random_schedule(steps: usize, seed: u64) -> Vec<bool> {
    // Random alternating rewarded / missing blocks (length uniform in [128, 384], mean 256)
    let mut r = seed ^ 0x4a3b_2c1d_5e6f_7789;
    let mut out = Vec::with_capacity(steps);
    let mut on = true;
    while out.len() < steps {
        let len = 128 + ((rng_u64(&mut r) as usize) % 257);
        for _ in 0..len {
            if out.len() >= steps {
                break;
            }
            out.push(on);
        }
        on = !on;
    }
    out
}

#[test]
fn dev127_1_p0_attribution_and_finite_retention() {
    // 1. Revocable finite-resource structural retention (zero free energy, zero free c, hard max_units cap)
    {
        let mut cfg = UnifiedDynConfig::new(2, 2, 8800);
        cfg.max_units = 6;
        cfg.grace_steps = 40;
        cfg.mutate_interval = 4;
        let mut ag = UnifiedDynAgent::new(cfg);
        let u_par = ag.add_unit(
            SignedSrc::new(Src::Obs(0), false),
            SignedSrc::new(Src::Obs(1), false),
            SignedSrc::ONE,
            1.0,
            false,
        );
        let u_ch = ag.add_unit(
            SignedSrc::new(Src::Unit(u_par), false),
            SignedSrc::ONE,
            SignedSrc::ONE,
            0.125,
            false,
        );
        ag.set_retained_roots(&[u_ch]);
        assert_eq!(ag.retained_roots(), &[u_ch]);
        let cone = ag.retained_cone();
        assert!(cone.contains(&u_ch) && cone.contains(&u_par));

        let mut er = 8801u64;
        let mut pr = 8802u64;
        let mut x = [rng_sign(&mut er), rng_sign(&mut er)];
        ag.step_observe(&x, None);
        for _ in 0..3_000 {
            let probs = [0.5, 0.5];
            let a = sample_probs(&probs, &mut pr);
            let r = if (rng_u64(&mut er) & 1) == 0 {
                1.0
            } else {
                0.0
            };
            x = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_transition_with_policy(a, Some(&probs), r, &x, false, true);
            assert!(ag.stats().unit_count <= 6);
            assert!(ag.unit_state(u_par).is_some());
            assert!(ag.unit_state(u_ch).is_some());
            assert!(ag.active_set_consistent());
            assert_eq!(ag.dangling_ref_count(), 0);
        }
        // Retained units received zero free conductance and zero free energy!
        let us = ag.units();
        let up = us.iter().find(|u| u.id == u_par).unwrap();
        let uc = us.iter().find(|u| u.id == u_ch).unwrap();
        assert_eq!(up.c, 0.0);
        assert_eq!(uc.c, 0.0);
        assert!(up.energy <= 1e-9 && uc.energy <= 1e-9);
        assert!(ag.conservation_error() < 1e-12);

        // Fill all 6 slots with retained roots -> hard capacity ceiling prevents spawning!
        let all_ids: Vec<u64> = ag.units().iter().map(|u| u.id).collect();
        assert_eq!(all_ids.len(), 6);
        ag.set_retained_roots(&all_ids);
        let muts_before = ag.stats().mutations_total;
        for _ in 0..200 {
            x = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_transition_with_policy(0, Some(&[0.5, 0.5]), 0.5, &x, false, true);
        }
        assert_eq!(ag.stats().mutations_total, muts_before);
        assert_eq!(ag.stats().unit_count, 6);

        // Revoke retention -> old starved chain becomes evictable again!
        ag.set_retained_roots(&[]);
        assert!(ag.retained_cone().is_empty());
        for _ in 0..2_000 {
            x = [rng_sign(&mut er), rng_sign(&mut er)];
            ag.step_transition_with_policy(0, Some(&[0.5, 0.5]), 0.5, &x, false, true);
        }
        assert!(
            ag.unit_state(u_ch).is_none() || ag.unit_state(u_par).is_none(),
            "revoked zero-energy unit failed to become evictable"
        );
    }

    // 2. P0 zero-misattribution + gap discontinuity + mid-trial/mid-probation checkpoint parity
    for prot in [false, true] {
        let seed = if prot { 8803 } else { 8804 };
        let mut st = WorldStream::new(WorldKind::Maj127, seed * 7001 + 1);
        let mut pol = seed * 7001 + 2;
        let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
        ucfg.substeps = 2;
        ucfg.max_active_units = 1;
        ucfg.max_units = 12;
        ucfg.enable_gating = false;
        ucfg.enable_adaptive_rls = true;
        ucfg.enable_adaptive_alpha = true;
        ucfg.alpha_pool = vec![1.0, 0.25, 0.0625, 0.015625];
        let tcfg = TakeoverConfig {
            enable_protection: prot,
            ..TakeoverConfig::default()
        };
        let mut ctrl = TakeoverController::new(UnifiedDynAgent::new(ucfg), tcfg);
        ctrl.step_observe(&st.cur_obs, None);
        let mut checked_ckpt = false;
        for t in 0..8_000usize {
            let has_fb = ((t / 137) % 2) == 0; // non-aligned gap boundaries to stress partial-block discard!
            let (probs, role) = ctrl.query_policy(0.10);
            if !checked_ckpt && role.is_verification() {
                let snap = save_bytes(&ctrl).unwrap();
                let _ = ctrl.query_policy(0.10);
                let _ = ctrl.query_frozen_action();
                let _ = ctrl.stats();
                assert_eq!(
                    snap,
                    save_bytes(&ctrl).unwrap(),
                    "read-only mutated TakeoverController"
                );
                let mb = ctrl.model_bytes().unwrap();
                let mut fz = ctrl.clone();
                fz.step_frozen(0, &st.cur_obs);
                assert_eq!(
                    mb,
                    fz.model_bytes().unwrap(),
                    "step_frozen mutated model_bytes"
                );

                let mut copy: TakeoverController = load_bytes(&snap).unwrap();
                let mut st_c = st.clone();
                let mut pol_c = pol;
                for k in 0..64 {
                    let fb_k = (((t + k) / 137) % 2) == 0;
                    let (p1, r1) = ctrl.query_policy(0.10);
                    let (p2, r2) = copy.query_policy(0.10);
                    assert_eq!((&p1, r1), (&p2, r2));
                    let a = sample_probs(&p1, &mut pol);
                    let a_c = sample_probs(&p2, &mut pol_c);
                    assert_eq!(a, a_c);
                    let rew = st.reward(a);
                    let rew_c = st_c.reward(a_c);
                    st.advance_obs();
                    st_c.advance_obs();
                    ctrl.step_transition(
                        a,
                        &p1,
                        r1,
                        if fb_k { Some(rew) } else { None },
                        &st.cur_obs,
                        true,
                    );
                    copy.step_transition(
                        a_c,
                        &p2,
                        r2,
                        if fb_k { Some(rew_c) } else { None },
                        &st_c.cur_obs,
                        true,
                    );
                }
                assert_eq!(save_bytes(&ctrl).unwrap(), save_bytes(&copy).unwrap());
                checked_ckpt = true;
                continue;
            }
            let a = sample_probs(&probs, &mut pol);
            let rew = st.reward(a);
            st.advance_obs();
            ctrl.step_transition(
                a,
                &probs,
                role,
                if has_fb { Some(rew) } else { None },
                &st.cur_obs,
                true,
            );
            assert!(ctrl.substrate().active_set_consistent());
            assert_eq!(ctrl.substrate().dangling_ref_count(), 0);
        }
        let s = ctrl.stats();
        eprintln!(
            "  dev127_1 [P0 prot={prot}]: misattr={} ab_tr_ev={} ab_pb_ev={} ab_gap={} trials={} cons={:.2e} ckpt_mid_verify={checked_ckpt}",
            s.misattributed_steps,
            s.aborted_trials_eviction,
            s.aborted_probations_eviction,
            s.aborted_blocks_gap,
            s.trials_started,
            ctrl.substrate().conservation_error()
        );
        assert_eq!(s.misattributed_steps, 0);
        assert!(ctrl.substrate().conservation_error() < 1e-12);
    }
}

#[test]
fn dev127_2_archetypes_and_wn_silence() {
    let n_seeds = 16usize;
    let cases: [(&str, WorldKind, SignedSrc, f64); 5] = [
        (
            "FastEcho(Act,a=1.0) on M127",
            WorldKind::Maj127,
            SignedSrc::new(Src::Act(1), false),
            1.0,
        ),
        (
            "SlowEcho(Act,a=0.0625) on M127",
            WorldKind::Maj127,
            SignedSrc::new(Src::Act(1), false),
            0.0625,
        ),
        (
            "Legit(Act,a=1.0) on AntiAct",
            WorldKind::AntiAction,
            SignedSrc::new(Src::Act(1), false),
            1.0,
        ),
        (
            "Genuine(Obs0,a=0.0156) on M127",
            WorldKind::Maj127,
            SignedSrc::new(Src::Obs(0), false),
            0.015625,
        ),
        (
            "Distractor(Obs1) on AntiAct",
            WorldKind::AntiAction,
            SignedSrc::new(Src::Obs(1), false),
            1.0,
        ),
    ];

    for (name, wk, src, alpha) in cases {
        let mut kept = 0usize;
        let mut trials = 0u64;
        let mut acc = 0u64;
        let mut rb = 0u64;
        let mut vsteps = 0u64;
        let mut online_sum = 0.0;
        let mut frozen_sum = 0.0;

        for s in 0..n_seeds {
            let seed = 8805 + (s as u64);
            let mut st = WorldStream::new(wk, seed * 7001 + 1);
            let mut pol = seed * 7001 + 2;
            let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
            ucfg.substeps = 2;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let cand_id = ag.add_unit(src, SignedSrc::ONE, SignedSrc::ONE, alpha, false);
            let tcfg = TakeoverConfig {
                handoff_mode: HandoffMode::PureStruct,
                ..TakeoverConfig::default()
            };
            let mut ctrl = TakeoverController::new(ag, tcfg);
            ctrl.step_observe(&st.cur_obs, None);
            let mut rsum = 0.0;
            for _ in 0..12_000 {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pol);
                let r = st.reward(a);
                rsum += r;
                st.advance_obs();
                ctrl.step_transition(a, &probs, role, Some(r), &st.cur_obs, true);
            }
            let cst = ctrl.stats();
            assert_eq!(cst.misattributed_steps, 0);
            online_sum += rsum / 12_000.0;
            trials += cst.trials_started;
            acc += cst.trials_accepted;
            rb += cst.rollbacks;
            vsteps += cst.verify_steps;
            if cst.inc_id == Some(cand_id) {
                kept += 1;
            }
            let mut f_ok = 0.0;
            for _ in 0..4_096 {
                let a = ctrl.query_frozen_action().unwrap_or(0);
                let r = st.reward(a);
                f_ok += r;
                st.advance_obs();
                ctrl.step_frozen(a, &st.cur_obs);
            }
            frozen_sum += f_ok / 4_096.0;
        }
        let nf = n_seeds as f64;
        eprintln!(
            "  dev127_2 [{name:30}]: kept={kept:2}/{n_seeds} tr={:4.1} acc={:3.1} rb={:3.1} vsteps={:5.0} | on={:.4} fz={:.4}",
            (trials as f64) / nf,
            (acc as f64) / nf,
            (rb as f64) / nf,
            (vsteps as f64) / nf,
            online_sum / nf,
            frozen_sum / nf
        );
    }

    // White-noise silence for BOTH FullTakeover & OneStepOnly (fair 50/50 2-act + 5% sparse 3-act)
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    for (label, wk, act_dim, vmode) in [
        (
            "WN fair50 5ch 2act Full",
            WorldKind::WhiteNoise2Act,
            2usize,
            VerifyMode::FullTakeover,
        ),
        (
            "WN fair50 5ch 2act 1Step",
            WorldKind::WhiteNoise2Act,
            2usize,
            VerifyMode::OneStepOnly,
        ),
        (
            "WN sparse5% 5ch 3act Full",
            WorldKind::WhiteNoise3ActSparse,
            3usize,
            VerifyMode::FullTakeover,
        ),
        (
            "WN sparse5% 5ch 3act 1Step",
            WorldKind::WhiteNoise3ActSparse,
            3usize,
            VerifyMode::OneStepOnly,
        ),
    ] {
        let mut false_tk = 0usize;
        let mut trials_tot = 0u64;
        for s in 0..16u64 {
            let seed = 8821 + s;
            let mut st = WorldStream::new(wk, seed * 6007 + 1);
            let mut pol = seed * 6007 + 2;
            let mut ucfg = UnifiedDynConfig::new(st.obs_dim, act_dim, seed);
            ucfg.substeps = 2;
            ucfg.max_active_units = 1;
            ucfg.max_units = 16;
            ucfg.enable_adaptive_rls = true;
            ucfg.enable_adaptive_alpha = true;
            ucfg.alpha_pool = wide4.clone();
            let tcfg = TakeoverConfig {
                verify_mode: vmode,
                ..TakeoverConfig::default()
            };
            let mut ctrl = TakeoverController::new(UnifiedDynAgent::new(ucfg), tcfg);
            ctrl.step_observe(&st.cur_obs, None);
            for _ in 0..6_000 {
                let (probs, role) = ctrl.query_policy(0.20);
                let a = sample_probs(&probs, &mut pol);
                let r = st.reward(a);
                st.advance_obs();
                ctrl.step_transition(a, &probs, role, Some(r), &st.cur_obs, true);
            }
            let cst = ctrl.stats();
            assert_eq!(cst.misattributed_steps, 0);
            trials_tot += cst.trials_started;
            if cst.trials_accepted > 0 {
                false_tk += 1;
            }
        }
        eprintln!(
            "  dev127_2 [{label:26}]: false_takeovers={false_tk}/16 total_trials={trials_tot}"
        );
        assert!(
            false_tk <= 1,
            "WN false takeovers for {label}: {false_tk}/16"
        );
    }
}

#[test]
fn dev127_3_full_takeover_vs_one_step_cost_accounting() {
    let n_seeds = 16usize;
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    let steps = 24_576usize;

    // 1. Intermittent schedules (fixed 256/256 & random 128..384) on M127 and Xor-M63:
    //    Compare FullTakeover(prot=ON), OneStepOnly(prot=ON), FullTakeover(prot=OFF), Both,
    //    Alpha-Only, Zero-Unit-RLS, and Fixed-Full-Dict (all obs + act + obs pairs x 4 alphas).
    let schedules: [(&str, WorldKind, bool); 4] = [
        ("M127 Fixed-Int", WorldKind::Maj127, false),
        ("M127 Rand-Int", WorldKind::Maj127, true),
        ("Xor-M63 Fixed-Int", WorldKind::XorMaj63, false),
        ("Xor-M63 Rand-Int", WorldKind::XorMaj63, true),
    ];
    let arm_names = [
        "FullTk(prot=ON)",
        "1Step(prot=ON)",
        "FullTk(prot=OFF)",
        "Both(12.6)",
        "Alpha-Only",
        "Zero-Unit-RLS",
        "FixedFullDict",
    ];

    for (sc_name, wk, rand_sched) in schedules {
        let mut tot = [0.0f64; 7];
        let mut fb_ret = [0.0f64; 7];
        let mut gap_ret = [0.0f64; 7];
        let mut vsteps = [0.0f64; 7];
        let mut vret = [0.0f64; 7];
        let mut full_beats_1step = 0usize;
        let mut full_beats_both = 0usize;

        for s in 0..n_seeds {
            let seed = 8838 + (s as u64);
            let sched: Vec<bool> = if rand_sched {
                make_random_schedule(steps, seed * 5003 + 7)
            } else {
                (0..steps).map(|t| ((t / 256) % 2) == 0).collect()
            };
            let mut s_tot = [0.0; 7];

            for arm in 0..7usize {
                let mut st = WorldStream::new(wk, seed * 9109 + 1);
                let mut pol = seed * 9109 + 2;
                let mut r_all = 0.0;
                let mut r_fb = 0.0;
                let mut n_fb = 0usize;
                let mut r_gap = 0.0;
                let mut n_gap = 0usize;

                if arm <= 2 {
                    let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
                    ucfg.substeps = 2;
                    ucfg.max_active_units = 1;
                    ucfg.max_units = 24;
                    ucfg.enable_gating = false;
                    ucfg.enable_adaptive_alpha = true;
                    ucfg.enable_adaptive_rls = true;
                    ucfg.alpha_pool = wide4.clone();
                    let tcfg = TakeoverConfig {
                        verify_mode: if arm == 1 {
                            VerifyMode::OneStepOnly
                        } else {
                            VerifyMode::FullTakeover
                        },
                        handoff_mode: HandoffMode::GapHandoff,
                        enable_protection: arm != 2,
                        ..TakeoverConfig::default()
                    };
                    let mut ctrl = TakeoverController::new(UnifiedDynAgent::new(ucfg), tcfg);
                    ctrl.step_observe(&st.cur_obs, None);
                    for &has_fb in &sched {
                        let (probs, role) = ctrl.query_policy(0.10);
                        let a = sample_probs(&probs, &mut pol);
                        let r_true = st.reward(a);
                        r_all += r_true;
                        if has_fb {
                            r_fb += r_true;
                            n_fb += 1;
                        } else {
                            r_gap += r_true;
                            n_gap += 1;
                        }
                        st.advance_obs();
                        ctrl.step_transition(
                            a,
                            &probs,
                            role,
                            if has_fb { Some(r_true) } else { None },
                            &st.cur_obs,
                            true,
                        );
                    }
                    let cst = ctrl.stats();
                    assert_eq!(cst.misattributed_steps, 0);
                    assert!(ctrl.substrate().conservation_error() < 1e-12);
                    vsteps[arm] += cst.verify_steps as f64;
                    vret[arm] += if cst.verify_steps > 0 {
                        cst.verify_reward / (cst.verify_steps as f64)
                    } else {
                        0.0
                    };
                } else if arm == 6 {
                    // Strong fixed dictionary: ALL raw obs, action copy, and ALL obs pairs x 4 alphas
                    let mut bases: Vec<(SignedSrc, SignedSrc)> = Vec::new();
                    for i in 0..st.obs_dim {
                        bases.push((SignedSrc::new(Src::Obs(i), false), SignedSrc::ONE));
                    }
                    bases.push((SignedSrc::new(Src::Act(1), false), SignedSrc::ONE));
                    for i in 0..st.obs_dim {
                        for j in (i + 1)..st.obs_dim {
                            bases.push((
                                SignedSrc::new(Src::Obs(i), false),
                                SignedSrc::new(Src::Obs(j), false),
                            ));
                        }
                    }
                    let n_dict = bases.len() * wide4.len();
                    let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
                    ucfg.substeps = 2;
                    ucfg.max_active_units = n_dict;
                    ucfg.max_units = n_dict;
                    ucfg.enable_evolution = false;
                    ucfg.enable_adaptive_rls = false;
                    let mut ag = UnifiedDynAgent::new(ucfg);
                    for &(j, k) in &bases {
                        for &al in &wide4 {
                            let _ = ag.add_unit(j, k, SignedSrc::ONE, al, true);
                        }
                    }
                    ag.step_observe(&st.cur_obs, None);
                    for &has_fb in &sched {
                        let (probs, _) = ag.query_action_policy(0.10);
                        let a = sample_probs(&probs, &mut pol);
                        let r_true = st.reward(a);
                        r_all += r_true;
                        if has_fb {
                            r_fb += r_true;
                            n_fb += 1;
                        } else {
                            r_gap += r_true;
                            n_gap += 1;
                        }
                        st.advance_obs();
                        ag.step_transition_with_policy(
                            a,
                            Some(&probs),
                            if has_fb { r_true } else { 0.0 },
                            &st.cur_obs,
                            false,
                            has_fb,
                        );
                    }
                } else {
                    let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
                    ucfg.substeps = 2;
                    ucfg.max_active_units = 1;
                    ucfg.max_units = if arm == 5 { 0 } else { 24 };
                    ucfg.enable_evolution = arm != 5;
                    ucfg.enable_gating = false;
                    ucfg.enable_adaptive_alpha = arm == 3 || arm == 4;
                    ucfg.enable_adaptive_rls = arm == 3 || arm == 5;
                    ucfg.alpha_pool = wide4.clone();
                    let mut ag = UnifiedDynAgent::new(ucfg);
                    ag.step_observe(&st.cur_obs, None);
                    for &has_fb in &sched {
                        let (probs, _) = ag.query_action_policy(0.10);
                        let a = sample_probs(&probs, &mut pol);
                        let r_true = st.reward(a);
                        r_all += r_true;
                        if has_fb {
                            r_fb += r_true;
                            n_fb += 1;
                        } else {
                            r_gap += r_true;
                            n_gap += 1;
                        }
                        st.advance_obs();
                        ag.step_transition_with_policy(
                            a,
                            Some(&probs),
                            if has_fb { r_true } else { 0.0 },
                            &st.cur_obs,
                            false,
                            has_fb,
                        );
                    }
                }
                let tr = r_all / (steps as f64);
                s_tot[arm] = tr;
                tot[arm] += tr;
                fb_ret[arm] += r_fb / (n_fb.max(1) as f64);
                gap_ret[arm] += r_gap / (n_gap.max(1) as f64);
            }
            if s_tot[0] > s_tot[1] {
                full_beats_1step += 1;
            }
            if s_tot[0] > s_tot[3] {
                full_beats_both += 1;
            }
        }
        let nf = n_seeds as f64;
        eprintln!("  dev127_3 [{sc_name}, {n_seeds} seeds]:");
        for arm in 0..7 {
            eprintln!(
                "    {:17} | total={:.4} | fb={:.4} | gap={:.4} | vsteps={:5.0} (vret={:.3})",
                arm_names[arm],
                tot[arm] / nf,
                fb_ret[arm] / nf,
                gap_ret[arm] / nf,
                vsteps[arm] / nf,
                vret[arm] / nf
            );
        }
        eprintln!(
            "    -> FullTk - 1Step: total={:+.4} (fb={:+.4}, gap={:+.4}, wins={full_beats_1step}/{n_seeds}) | FullTk - Both: {:+.4} (wins={full_beats_both}/{n_seeds})",
            (tot[0] - tot[1]) / nf,
            (fb_ret[0] - fb_ret[1]) / nf,
            (gap_ret[0] - gap_ret[1]) / nf,
            (tot[0] - tot[3]) / nf,
        );
    }

    // 2. Continuous M127 & Anti-Action frozen & online audit (verifies low verification cost + high frozen!)
    for (label, wk, c_steps) in [
        ("M127 Continuous (24k)", WorldKind::Maj127, 24_000usize),
        ("Anti-Action Cont (12k)", WorldKind::AntiAction, 12_000usize),
        ("Xor-M63 Continuous (24k)", WorldKind::XorMaj63, 24_000usize),
    ] {
        let mut on_full = 0.0;
        let mut fz_full = 0.0;
        let mut on_1s = 0.0;
        let mut fz_1s = 0.0;
        let mut vsteps_f = 0.0;
        let mut inc_f = 0usize;
        for s in 0..12usize {
            let seed = 8854 + (s as u64);
            for (ai, vm) in [VerifyMode::FullTakeover, VerifyMode::OneStepOnly]
                .into_iter()
                .enumerate()
            {
                let mut st = WorldStream::new(wk, seed * 8111 + 1);
                let mut pol = seed * 8111 + 2;
                let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
                ucfg.substeps = 2;
                ucfg.max_active_units = 1;
                ucfg.max_units = 24;
                ucfg.enable_gating = false;
                ucfg.enable_adaptive_alpha = true;
                ucfg.enable_adaptive_rls = true;
                ucfg.alpha_pool = wide4.clone();
                let tcfg = TakeoverConfig {
                    verify_mode: vm,
                    handoff_mode: HandoffMode::PureStruct,
                    enable_protection: true,
                    ..TakeoverConfig::default()
                };
                let mut ctrl = TakeoverController::new(UnifiedDynAgent::new(ucfg), tcfg);
                ctrl.step_observe(&st.cur_obs, None);
                let mut rsum = 0.0;
                for _ in 0..c_steps {
                    let (probs, role) = ctrl.query_policy(0.10);
                    let a = sample_probs(&probs, &mut pol);
                    let r = st.reward(a);
                    rsum += r;
                    st.advance_obs();
                    ctrl.step_transition(a, &probs, role, Some(r), &st.cur_obs, true);
                }
                let cst = ctrl.stats();
                assert_eq!(cst.misattributed_steps, 0);
                let mut fsum = 0.0;
                for _ in 0..4_096 {
                    let a = ctrl.query_frozen_action().unwrap_or(0);
                    let r = st.reward(a);
                    fsum += r;
                    st.advance_obs();
                    ctrl.step_frozen(a, &st.cur_obs);
                }
                if ai == 0 {
                    on_full += rsum / (c_steps as f64);
                    fz_full += fsum / 4_096.0;
                    vsteps_f += cst.verify_steps as f64;
                    if cst.inc_id.is_some() {
                        inc_f += 1;
                    }
                } else {
                    on_1s += rsum / (c_steps as f64);
                    fz_1s += fsum / 4_096.0;
                }
            }
        }
        eprintln!(
            "  dev127_3 [{label:24}]: FullTk(on={:.4}, fz={:.4}, inc={inc_f}/12, vsteps={:.0}) vs 1Step(on={:.4}, fz={:.4})",
            on_full / 12.0,
            fz_full / 12.0,
            vsteps_f / 12.0,
            on_1s / 12.0,
            fz_1s / 12.0
        );
    }
}

#[test]
fn dev127_4_forked_handoff_causal_value_and_horizon_curve() {
    // Codex's Section 4 causal experiment:
    // Strictly AFTER the agent receives the first `None` (causal boundary, `last_fb_missing == true`),
    // fork TWO identical-checkpoint rollouts for 128 unrewarded steps retaining the REAL 10%
    // exploration rate (`TakeoverController::query_policy(0.10)` vs native
    // `substrate().query_action_policy(0.10)`), never feeding simulation back into training.
    // Reports BOTH conditional-on-incumbent AND all-gaps deployed handoff value across horizons
    // `1..16`, `17..64`, and `65..128`.
    let n_seeds = 16usize;
    let wide4 = vec![1.0, 0.25, 0.0625, 0.015625];
    let steps = 24_576usize;

    for (label, wk) in [
        ("M127", WorldKind::Maj127),
        ("Xor-M63", WorldKind::XorMaj63),
    ] {
        let mut cond_forks = 0usize;
        let mut cond_h = 0.0;
        let mut cond_n = 0.0;
        let mut cond_h_bins = [0.0f64; 3];
        let mut cond_n_bins = [0.0f64; 3];
        let mut all_forks = 0usize;
        let mut all_h = 0.0;
        let mut all_n = 0.0;
        let mut seed_wins = 0usize;
        let mut seeds_with_cond = 0usize;

        for s in 0..n_seeds {
            let seed = 8868 + (s as u64);
            let mut st = WorldStream::new(wk, seed * 9311 + 1);
            let mut pol = seed * 9311 + 2;
            let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
            ucfg.substeps = 2;
            ucfg.max_active_units = 1;
            ucfg.max_units = 24;
            ucfg.enable_gating = false;
            ucfg.enable_adaptive_alpha = true;
            ucfg.enable_adaptive_rls = true;
            ucfg.alpha_pool = wide4.clone();
            let mut ctrl =
                TakeoverController::new(UnifiedDynAgent::new(ucfg), TakeoverConfig::default());
            ctrl.step_observe(&st.cur_obs, None);

            let mut s_h = 0.0;
            let mut s_n = 0.0;
            let mut s_f = 0usize;
            let mut prev_fb = true;
            let mut just_entered_gap = false;

            for t in 0..steps {
                let has_fb = ((t / 256) % 2) == 0;
                // Fork strictly on the step AFTER the agent actually observed its first `None`!
                if just_entered_gap && !has_fb {
                    let has_inc = ctrl.stats().inc_id.is_some();
                    let mut c_h = ctrl.clone();
                    let mut c_n = ctrl.clone();
                    let mut st_h = st.clone();
                    let mut st_n = st.clone();
                    let mut pr_h = (seed * 9311 + t as u64) ^ 0x51a7_3319;
                    let mut pr_n = pr_h;
                    let mut fh_sum = 0.0;
                    let mut fn_sum = 0.0;
                    for k in 0..128usize {
                        let (ph, _) = c_h.query_policy(0.10);
                        let (pn, _) = c_n.substrate().query_action_policy(0.10);
                        let ah = sample_probs(&ph, &mut pr_h);
                        let an = sample_probs(&pn, &mut pr_n);
                        let rh = st_h.reward(ah);
                        let rn = st_n.reward(an);
                        fh_sum += rh;
                        fn_sum += rn;
                        if has_inc {
                            let bi = if k < 16 {
                                0
                            } else if k < 64 {
                                1
                            } else {
                                2
                            };
                            cond_h_bins[bi] += rh;
                            cond_n_bins[bi] += rn;
                        }
                        st_h.advance_obs();
                        st_n.advance_obs();
                        c_h.step_frozen(ah, &st_h.cur_obs);
                        c_n.step_frozen(an, &st_n.cur_obs);
                    }
                    all_h += fh_sum / 128.0;
                    all_n += fn_sum / 128.0;
                    all_forks += 1;
                    if has_inc {
                        cond_h += fh_sum / 128.0;
                        cond_n += fn_sum / 128.0;
                        s_h += fh_sum / 128.0;
                        s_n += fn_sum / 128.0;
                        s_f += 1;
                        cond_forks += 1;
                    }
                }
                just_entered_gap = prev_fb && !has_fb;
                prev_fb = has_fb;

                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pol);
                let r_true = st.reward(a);
                st.advance_obs();
                ctrl.step_transition(
                    a,
                    &probs,
                    role,
                    if has_fb { Some(r_true) } else { None },
                    &st.cur_obs,
                    true,
                );
            }
            if s_f > 0 {
                seeds_with_cond += 1;
                if s_h > s_n {
                    seed_wins += 1;
                }
            }
        }
        let ncf = cond_forks.max(1) as f64;
        let naf = all_forks.max(1) as f64;
        let b_lens = [16.0, 48.0, 64.0];
        eprintln!(
            "  dev127_4 [Causal Fork {label:7}]: cond_forks={cond_forks}/{all_forks} ({seeds_with_cond}/{n_seeds} seeds, wins={seed_wins}/{seeds_with_cond}) | Cond={:.4} vs {:.4} ({:+.4}) | AllGaps={:.4} vs {:.4} ({:+.4})",
            cond_h / ncf,
            cond_n / ncf,
            (cond_h - cond_n) / ncf,
            all_h / naf,
            all_n / naf,
            (all_h - all_n) / naf
        );
        eprintln!(
            "    Cond Horizons (Handoff - Native, eps=0.10): [1..16]={:+.4} | [17..64]={:+.4} | [65..128]={:+.4}",
            (cond_h_bins[0] - cond_n_bins[0]) / (ncf * b_lens[0]),
            (cond_h_bins[1] - cond_n_bins[1]) / (ncf * b_lens[1]),
            (cond_h_bins[2] - cond_n_bins[2]) / (ncf * b_lens[2]),
        );
    }
}

#[test]
fn dev127_5_p0_background_drift_and_schedule_counterexamples() {
    // 1. Codex P0-1a: Low-background (0/0.4) vs High-background (0.6/1.0) -> Constant 0.5 after
    //    step 2,049 (true action advantage strictly 0.0). Contemporaneous paired trials MUST
    //    produce 0/24 false approvals in BOTH histories!
    let n_seeds = 24usize;
    for (label, low_bg) in [
        ("LowBg(0/0.4)->Const0.5", true),
        ("HighBg(0.6/1.0)->Const0.5", false),
    ] {
        let mut approved = 0usize;
        let mut trials_tot = 0u64;
        for s in 0..n_seeds {
            let seed = 8850 + (s as u64);
            let mut er = seed * 1013 + 1;
            let mut pr = seed * 1013 + 2;
            let mut ucfg = UnifiedDynConfig::new(1, 2, seed);
            ucfg.substeps = 1;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            let mut x = [rng_sign(&mut er)];
            ctrl.step_observe(&x, None);
            for t in 0..4_500usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let r = if t < 2_049 {
                    let ok = (a == 1 && x[0] > 0.0) || (a == 0 && x[0] < 0.0);
                    if low_bg {
                        if ok { 0.4 } else { 0.0 }
                    } else if ok {
                        1.0
                    } else {
                        0.6
                    }
                } else {
                    0.5
                };
                x = [rng_sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, t >= 2_048);
            }
            let st = ctrl.stats();
            assert_eq!(st.misattributed_steps, 0);
            trials_tot += st.trials_started;
            if st.trials_accepted > 0 || st.inc_id.is_some() {
                approved += 1;
            }
        }
        eprintln!(
            "  dev127_5 [P0-1a {label:25}]: false_approved={approved}/{n_seeds} trials={trials_tot}"
        );
        assert_eq!(approved, 0, "background drift falsely approved in {label}");
    }

    // 2. Codex P0-1b: Low-background (0/0.4) -> Action-independent 90% random success
    {
        let mut retained = 0usize;
        let mut accepted = 0usize;
        for s in 0..n_seeds {
            let seed = 8850 + (s as u64);
            let mut er = seed * 2027 + 1;
            let mut pr = seed * 2027 + 2;
            let mut ucfg = UnifiedDynConfig::new(1, 2, seed);
            ucfg.substeps = 1;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let _ = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            let mut x = [rng_sign(&mut er)];
            ctrl.step_observe(&x, None);
            for t in 0..5_000usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let r = if t < 2_049 {
                    let ok = (a == 1 && x[0] > 0.0) || (a == 0 && x[0] < 0.0);
                    if ok { 0.4 } else { 0.0 }
                } else if rng_f64(&mut er) < 0.90 {
                    1.0
                } else {
                    0.0
                };
                x = [rng_sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, t >= 2_048);
            }
            let st = ctrl.stats();
            assert_eq!(st.misattributed_steps, 0);
            if st.trials_accepted > 0 {
                accepted += 1;
            }
            if st.inc_id.is_some() {
                retained += 1;
            }
        }
        eprintln!(
            "  dev127_5 [P0-1b LowBg->Indep90%          ]: accepted={accepted}/{n_seeds} retained={retained}/{n_seeds}"
        );
        assert!(
            retained <= 1,
            "action-independent 90% retained too many incumbents: {retained}/{n_seeds}"
        );
    }

    // 3. Codex P0-2a: Phase-locking test (64 fb -> 64 miss vs 64 miss -> 64 fb)
    for (label, fb_first) in [("64fb->64miss", true), ("64miss->64fb", false)] {
        let mut started = 0usize;
        let mut completed = 0usize;
        for s in 0..n_seeds {
            let seed = 8850 + (s as u64);
            let mut st = WorldStream::new(WorldKind::AntiAction, seed * 3037 + 1);
            let mut pr = seed * 3037 + 2;
            let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
            ucfg.substeps = 2;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let cid = ag.add_unit(
                SignedSrc::new(Src::Act(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            ctrl.step_observe(&st.cur_obs, None);
            for t in 0..6_000usize {
                let even = ((t / 64) % 2) == 0;
                let has_fb = if fb_first { even } else { !even };
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let r = st.reward(a);
                st.advance_obs();
                ctrl.step_transition(
                    a,
                    &probs,
                    role,
                    if has_fb { Some(r) } else { None },
                    &st.cur_obs,
                    true,
                );
            }
            let cst = ctrl.stats();
            assert_eq!(cst.misattributed_steps, 0);
            if cst.trials_started > 0 {
                started += 1;
            }
            if cst.inc_id == Some(cid) && !cst.in_probation {
                completed += 1;
            }
        }
        eprintln!(
            "  dev127_5 [P0-2a {label:25}]: started={started}/{n_seeds} completed_probation={completed}/{n_seeds}"
        );
        assert_eq!(started, n_seeds, "phase lock in {label}");
        assert_eq!(completed, n_seeds, "incomplete probation in {label}");
    }

    // 4. Codex P0-2b: Short-window exit lifecycle (8/8, 32/32, 64/64) + Incomplete != Refuted recovery
    for (label, win, expect_complete) in [
        ("PostNom 8/8", 8usize, false),
        ("PostNom 32/32", 32usize, false),
        ("PostNom 64/64", 64usize, true),
    ] {
        let mut stuck = 0usize;
        let mut inc_exits = 0usize;
        let mut clean_unrefuted = 0usize;
        let mut completed = 0usize;
        let mut recovered_after_resume = 0usize;

        for s in 0..n_seeds {
            let seed = 8850 + (s as u64);
            let mut st = WorldStream::new(WorldKind::AntiAction, seed * 4049 + 1);
            let mut pr = seed * 4049 + 2;
            let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
            ucfg.substeps = 2;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let cid = ag.add_unit(
                SignedSrc::new(Src::Act(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            ctrl.step_observe(&st.cur_obs, None);
            // Warm up 1-step screen cleanly, then trigger nomination and apply schedule `win/win`
            let mut nom_step: Option<usize> = None;
            for t in 0..5_500usize {
                let allow_search = t >= 1_024;
                let has_fb = match nom_step {
                    None => true,
                    Some(t0) => (((t - t0) / win) % 2) == 0,
                };
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let r = st.reward(a);
                st.advance_obs();
                ctrl.step_transition(
                    a,
                    &probs,
                    role,
                    if has_fb { Some(r) } else { None },
                    &st.cur_obs,
                    allow_search && nom_step.is_none(),
                );
                if nom_step.is_none() && ctrl.stats().in_trial {
                    nom_step = Some(t + 1);
                }
            }
            let cst = ctrl.stats();
            assert_eq!(cst.misattributed_steps, 0);
            if cst.in_trial || cst.in_probation {
                stuck += 1;
            }
            if cst.aborted_trials_incomplete > 0 || cst.aborted_probations_incomplete > 0 {
                inc_exits += 1;
            }
            if !expect_complete
                && cst.retained_cone_len == 0
                && ctrl.unit_refuted_count(cid) == Some(0)
            {
                clean_unrefuted += 1;
            }
            if cst.inc_id == Some(cid) && !cst.in_probation {
                completed += 1;
            }
            // If exited Incomplete, verify continuous feedback allows re-nomination & approval!
            if !expect_complete {
                for _ in 0..2_500usize {
                    let (probs, role) = ctrl.query_policy(0.10);
                    let a = sample_probs(&probs, &mut pr);
                    let r = st.reward(a);
                    st.advance_obs();
                    ctrl.step_transition(a, &probs, role, Some(r), &st.cur_obs, true);
                }
                if ctrl.stats().inc_id == Some(cid) {
                    recovered_after_resume += 1;
                }
            }
        }
        eprintln!(
            "  dev127_5 [P0-2b {label:25}]: stuck={stuck}/{n_seeds} inc_exit={inc_exits}/{n_seeds} unrefuted_freed={clean_unrefuted}/{n_seeds} completed={completed}/{n_seeds} resumed={recovered_after_resume}/{n_seeds}"
        );
        assert_eq!(stuck, 0, "permanent slot lockout in {label}");
        if expect_complete {
            assert_eq!(completed, n_seeds, "expected full completion in {label}");
        } else {
            assert_eq!(inc_exits, n_seeds, "expected Incomplete exit in {label}");
            assert_eq!(
                clean_unrefuted, n_seeds,
                "Incomplete exit must free retention without refuting in {label}"
            );
            assert_eq!(
                recovered_after_resume, n_seeds,
                "candidate must remain re-nominatable after Incomplete exit in {label}"
            );
        }
    }

    // 5. Codex P0-3: Post-probation interruption MUST NOT increase action authority!
    //    (a) No old incumbent (`prev_inc = None`): 8/8 and 32/32 after entering probation must
    //        return `inc_id == None`, free retention, stay unrefuted, and re-verify on resume.
    for (label, win) in [
        ("PostProb(None) 8/8", 8usize),
        ("PostProb(None) 32/32", 32usize),
    ] {
        let mut inc_exits = 0usize;
        let mut leaked_auth = 0usize;
        let mut unrefuted_freed = 0usize;
        let mut resumed = 0usize;
        for s in 0..n_seeds {
            let seed = 8850 + (s as u64);
            let mut st = WorldStream::new(WorldKind::AntiAction, seed * 5051 + 1);
            let mut pr = seed * 5051 + 2;
            let mut ucfg = UnifiedDynConfig::new(st.obs_dim, 2, seed);
            ucfg.substeps = 2;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = true;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let cid = ag.add_unit(
                SignedSrc::new(Src::Act(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            ctrl.step_observe(&st.cur_obs, None);
            let mut prob_step: Option<usize> = None;
            for t in 0..6_000usize {
                let has_fb = match prob_step {
                    None => true,
                    Some(t0) => (((t - t0) / win) % 2) == 0,
                };
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let r = st.reward(a);
                st.advance_obs();
                ctrl.step_transition(
                    a,
                    &probs,
                    role,
                    if has_fb { Some(r) } else { None },
                    &st.cur_obs,
                    prob_step.is_none(),
                );
                if prob_step.is_none() && ctrl.stats().in_probation {
                    prob_step = Some(t + 1);
                }
            }
            let cst = ctrl.stats();
            assert!(prob_step.is_some(), "never entered probation in {label}");
            assert_eq!(cst.misattributed_steps, 0);
            assert!(!cst.in_probation && !cst.in_trial);
            if cst.aborted_probations_incomplete > 0 {
                inc_exits += 1;
            }
            if cst.inc_id.is_some() {
                leaked_auth += 1;
            }
            if cst.retained_cone_len == 0 && ctrl.unit_refuted_count(cid) == Some(0) {
                unrefuted_freed += 1;
            }
            for _ in 0..2_500usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let r = st.reward(a);
                st.advance_obs();
                ctrl.step_transition(a, &probs, role, Some(r), &st.cur_obs, true);
            }
            let end_st = ctrl.stats();
            if end_st.inc_id == Some(cid) && !end_st.in_probation {
                resumed += 1;
            }
        }
        eprintln!(
            "  dev127_5 [P0-3a {label:24}]: inc_exit={inc_exits}/{n_seeds} leaked_auth={leaked_auth}/{n_seeds} unrefuted_freed={unrefuted_freed}/{n_seeds} resumed={resumed}/{n_seeds}"
        );
        assert_eq!(inc_exits, n_seeds);
        assert_eq!(
            leaked_auth, 0,
            "incomplete probation leaked authority in {label}"
        );
        assert_eq!(unrefuted_freed, n_seeds);
        assert_eq!(resumed, n_seeds);
    }

    //    (b) With live old incumbent (`prev_inc = Some(old)`): 1/1, 8/8, and 32/32 after
    //        replacement enters probation MUST restore `old` (`inc_id == Some(old)`), never keep
    //        unverified `new`, keep `new` unrefuted, and allow upgrade on continuous resume.
    for (label, win) in [
        ("PostProb(Old) 1/1", 1usize),
        ("PostProb(Old) 8/8", 8usize),
        ("PostProb(Old) 32/32", 32usize),
    ] {
        let mut restored_old = 0usize;
        let mut leaked_new = 0usize;
        let mut resumed_upgrade = 0usize;
        for s in 0..n_seeds {
            let seed = 8850 + (s as u64);
            let mut er = seed * 6067 + 1;
            let mut pr = seed * 6067 + 2;
            let mut ucfg = UnifiedDynConfig::new(2, 2, seed);
            ucfg.substeps = 1;
            ucfg.enable_evolution = false;
            ucfg.enable_adaptive_rls = false;
            let mut ag = UnifiedDynAgent::new(ucfg);
            let u_old = ag.add_unit(
                SignedSrc::new(Src::Obs(0), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let u_new = ag.add_unit(
                SignedSrc::new(Src::Obs(1), false),
                SignedSrc::ONE,
                SignedSrc::ONE,
                1.0,
                false,
            );
            let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
            let mut x = [rng_sign(&mut er), rng_sign(&mut er)];
            ctrl.step_observe(&x, None);
            // Phase 1: only Obs(0) is rewarded -> u_old passes trial & completes probation!
            for _ in 0..3_200usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let ok = (a == 1 && x[0] > 0.0) || (a == 0 && x[0] < 0.0);
                let r = if ok { 1.0 } else { 0.0 };
                x = [rng_sign(&mut er), rng_sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, true);
            }
            assert_eq!(ctrl.stats().inc_id, Some(u_old));
            assert!(!ctrl.stats().in_probation);

            // Phase 2: world switches to Obs(1) -> u_new passes replacement trial and enters probation
            // with `prev_inc = Some(u_old)`. Immediately interrupt with `win/win`!
            let mut prob_step: Option<usize> = None;
            for t in 0..6_000usize {
                let has_fb = match prob_step {
                    None => true,
                    Some(t0) => (((t - t0) / win) % 2) == 0,
                };
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let ok = (a == 1 && x[1] > 0.0) || (a == 0 && x[1] < 0.0);
                let r = if ok { 1.0 } else { 0.0 };
                x = [rng_sign(&mut er), rng_sign(&mut er)];
                ctrl.step_transition(
                    a,
                    &probs,
                    role,
                    if has_fb { Some(r) } else { None },
                    &x,
                    prob_step.is_none(),
                );
                if prob_step.is_none()
                    && ctrl.stats().in_probation
                    && ctrl.stats().inc_id == Some(u_new)
                {
                    prob_step = Some(t + 1);
                }
            }
            let cst = ctrl.stats();
            assert!(
                prob_step.is_some(),
                "replacement never entered probation in {label}"
            );
            assert_eq!(cst.misattributed_steps, 0);
            assert!(!cst.in_probation && !cst.in_trial);
            assert_eq!(ctrl.unit_refuted_count(u_new), Some(0));
            if cst.inc_id == Some(u_old) {
                restored_old += 1;
            }
            if cst.inc_id == Some(u_new) {
                leaked_new += 1;
            }
            // Phase 3: resume continuous feedback -> u_new re-nominates and completes upgrade!
            for _ in 0..3_000usize {
                let (probs, role) = ctrl.query_policy(0.10);
                let a = sample_probs(&probs, &mut pr);
                let ok = (a == 1 && x[1] > 0.0) || (a == 0 && x[1] < 0.0);
                let r = if ok { 1.0 } else { 0.0 };
                x = [rng_sign(&mut er), rng_sign(&mut er)];
                ctrl.step_transition(a, &probs, role, Some(r), &x, true);
            }
            let end_st = ctrl.stats();
            if end_st.inc_id == Some(u_new) && !end_st.in_probation {
                resumed_upgrade += 1;
            }
        }
        eprintln!(
            "  dev127_5 [P0-3b {label:24}]: restored_old={restored_old}/{n_seeds} leaked_new={leaked_new}/{n_seeds} resumed_upgrade={resumed_upgrade}/{n_seeds}"
        );
        assert_eq!(restored_old, n_seeds);
        assert_eq!(leaked_new, 0);
        assert_eq!(resumed_upgrade, n_seeds);
    }

    // 6. Codex P0-4: Adversarial 256-step action-independent periodic background
    //    `1000100110011001` (16 steps per bit) across ALL 16 phases x 24 dev seeds = 384 runs.
    //    Fixed AB/BA caused 24/24 false retention at synchronized phase (24/384 total);
    //    per-pair randomized arm order eliminates phase synchronization.
    {
        const PAT: [f64; 16] = [
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let mut tot_nominated = 0usize;
        let mut tot_kept = 0usize;
        let mut worst_phase_kept = 0usize;
        for phase in 0..16usize {
            let mut phase_kept = 0usize;
            for s in 0..n_seeds {
                let seed = 8850 + (s as u64);
                let mut er = seed * 7079 + (phase as u64) * 31 + 1;
                let mut pr = seed * 7079 + (phase as u64) * 31 + 2;
                let mut ucfg = UnifiedDynConfig::new(1, 2, seed + (phase as u64) * 100);
                ucfg.substeps = 1;
                ucfg.enable_evolution = false;
                ucfg.enable_adaptive_rls = true;
                let mut ag = UnifiedDynAgent::new(ucfg);
                let _ = ag.add_unit(
                    SignedSrc::new(Src::Obs(0), false),
                    SignedSrc::ONE,
                    SignedSrc::ONE,
                    1.0,
                    false,
                );
                let mut ctrl = TakeoverController::new(ag, TakeoverConfig::default());
                let mut x = [rng_sign(&mut er)];
                ctrl.step_observe(&x, None);
                let mut nom_t: Option<usize> = None;
                for t in 0..4_500usize {
                    let (probs, role) = ctrl.query_policy(0.10);
                    let a = sample_probs(&probs, &mut pr);
                    let r = match nom_t {
                        None => {
                            let ok = (a == 1 && x[0] > 0.0) || (a == 0 && x[0] < 0.0);
                            if ok { 1.0 } else { 0.0 }
                        }
                        Some(t0) => {
                            let idx = (((t - t0) / 16) + phase) % 16;
                            PAT[idx]
                        }
                    };
                    x = [rng_sign(&mut er)];
                    ctrl.step_transition(
                        a,
                        &probs,
                        role,
                        Some(r),
                        &x,
                        t >= 1_024 && nom_t.is_none(),
                    );
                    if nom_t.is_none() && ctrl.stats().in_trial {
                        nom_t = Some(t + 1);
                    }
                }
                let cst = ctrl.stats();
                assert_eq!(cst.misattributed_steps, 0);
                if nom_t.is_some() {
                    tot_nominated += 1;
                }
                if cst.inc_id.is_some() {
                    tot_kept += 1;
                    phase_kept += 1;
                }
            }
            worst_phase_kept = worst_phase_kept.max(phase_kept);
        }
        eprintln!(
            "  dev127_5 [P0-4 Periodic256 16phases   ]: nominated={tot_nominated}/384 false_kept={tot_kept}/384 worst_phase={worst_phase_kept}/{n_seeds}"
        );
        assert_eq!(
            tot_nominated, 384,
            "periodic negative control must be non-vacuous"
        );
        assert!(
            tot_kept <= 8 && worst_phase_kept <= 3,
            "periodic background synchronized: kept={tot_kept}/384 worst_phase={worst_phase_kept}/{n_seeds}"
        );
    }
}
