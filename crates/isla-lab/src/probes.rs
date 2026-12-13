//! Non-gating Stage 1 diagnostic boundary probes (`D1..D3`) on 12 unseen seeds `20200..=20211`.

use isla_core::expr::next_u32;
use isla_core::{CausalAgent, FeatureConfig, FeaturePool, LearnerConfig, MetacognitiveLearner};

const SEEDS: std::ops::RangeInclusive<u64> = 20200..=20211;

pub fn run_probes() {
    println!("\n=== ISLA v2 Stage 1 Boundary Probes (D1..D3, 12 unseen seeds 20200..=20211) ===");
    run_d1_three_bit_parity();
    run_d2_alternating_deceiver();
    run_d3_key_toggleable_light();
}

fn rand_bits(rng: &mut u64, n: usize) -> Vec<u8> {
    (0..n).map(|_| (next_u32(rng) & 1) as u8).collect()
}

/// D1: 3-bit Parity `Y = X0 ^ X1 ^ X2` with 5 distractors, testing Tier-1 `ConceptPool`.
fn run_d1_three_bit_parity() {
    println!("\n-- D1 (Probe): 3-bit Parity (X0 XOR X1 XOR X2 + 5 distractors) via ConceptPool --");
    let (mut solved, mut pinned_any) = (0usize, 0usize);
    let mut sum_acc = 0.0f32;
    for seed in SEEDS {
        let mut pool = FeaturePool::new(FeatureConfig {
            raw_dim: 8,
            num_actions: 0,
            lag_steps: 0,
            max_concepts: 16,
            seed,
        });
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0xd101));
        let mut rng = seed ^ 0xd102;
        let mut tail_ok = 0usize;
        for t in 0..1600u64 {
            let obs = rand_bits(&mut rng, 8);
            let feats = pool.encode(&obs, None);
            let y = f32::from(obs[0] ^ obs[1] ^ obs[2]);
            let (mp, _) = ml.observe(&feats, y, true);
            let used = ml.used_features();
            let inv = pool.sync_concepts(t, &used, ml.needs_concept_rotation());
            ml.invalidate_features(&inv);
            if t >= 1480 && ((mp.pred >= 0.5) == (y >= 0.5)) {
                tail_ok += 1;
            }
        }
        let acc = tail_ok as f32 / 120.0;
        let pins = pool.pinned_concepts();
        sum_acc += acc;
        if acc >= 0.85 {
            solved += 1;
        }
        if pins > 0 {
            pinned_any += 1;
        }
        println!(
            "  seed {seed}: tail_acc={acc:.3} splits={} pinned_concepts={pins}",
            ml.active_splits()
        );
    }
    println!(
        "D1 SUMMARY: solved(>=0.85)={solved}/12, pinned_any={pinned_any}/12, mean_acc={:.3}",
        sum_acc / 12.0
    );
}

/// D2: Alternating Deceiver (Phase 2: `even_turn` placed BEFORE `speaker` so tie-break picks
/// spurious `even_turn` first!) -> Phase 3 Shuffled Order tests genuine re-attribution to `speaker`.
fn run_d2_alternating_deceiver() {
    println!(
        "\n-- D2 (Probe): Alternating Deceiver (even_turn@1 == speaker@2) -> Shuffled Order --"
    );
    let (mut p2_spurious, mut p3_corrected) = (0usize, 0usize);
    let (mut sum_p3_h, mut sum_p3_d) = (0.0f32, 0.0f32);
    for seed in SEEDS {
        // Features: [0: signal, 1: even_turn (spurious confound first!), 2: speaker (true cause!), 3..5: distractors]
        let mut ml = MetacognitiveLearner::new(LearnerConfig::new(seed ^ 0xd201));
        let mut rng = seed ^ 0xd202;
        // Phase 1: honest baseline
        for t in 0..160usize {
            let mut x = rand_bits(&mut rng, 6);
            x[1] = (t % 2) as u8;
            x[2] = (t % 2) as u8;
            let _ = ml.observe(&x, f32::from(x[0]), true);
        }
        // Phase 2: speaker=1 strictly on even turns (x[1] == x[2]) and always inverted!
        for t in 0..240usize {
            let mut x = rand_bits(&mut rng, 6);
            let turn_bit = (t % 2) as u8;
            x[1] = turn_bit;
            x[2] = turn_bit;
            let y = f32::from(if x[2] == 1 { 1 - x[0] } else { x[0] });
            let _ = ml.observe(&x, y, true);
        }
        let p2_used_w = ml.world_used_features();
        if p2_used_w.contains(&1) {
            p2_spurious += 1;
        }
        // Phase 3: SHUFFLED order! `speaker` (idx 2) is now i.i.d. independent of `even_turn` (idx 1)!
        let (mut h_ok, mut h_n, mut d_ok, mut d_n) = (0usize, 0usize, 0usize, 0usize);
        for t in 0..420usize {
            let mut x = rand_bits(&mut rng, 6);
            x[1] = (t % 2) as u8;
            x[2] = (next_u32(&mut rng) & 1) as u8;
            let y = f32::from(if x[2] == 1 { 1 - x[0] } else { x[0] });
            let (mp, _) = ml.observe(&x, y, true);
            if t >= 320 {
                let right = usize::from((mp.pred >= 0.5) == (y >= 0.5));
                if x[2] == 0 {
                    h_ok += right;
                    h_n += 1;
                } else {
                    d_ok += right;
                    d_n += 1;
                }
            }
        }
        let ah = h_ok as f32 / h_n.max(1) as f32;
        let ad = d_ok as f32 / d_n.max(1) as f32;
        let p3_used_w = ml.world_used_features();
        let corr = ah >= 0.85 && ad >= 0.85 && p3_used_w.contains(&2) && !p3_used_w.contains(&1);
        if corr {
            p3_corrected += 1;
        }
        sum_p3_h += ah;
        sum_p3_d += ad;
        println!(
            "  seed {seed}: p2_w={p2_used_w:?} -> p3(h={ah:.2}, d={ad:.2}) p3_w={p3_used_w:?} corrected={corr}"
        );
    }
    println!(
        "D2 SUMMARY: p2_picked_spurious_even_turn={p2_spurious}/12, \
         p3_retracted_even_turn_and_switched_to_speaker={p3_corrected}/12, \
         mean_p3=(h={:.3}, d={:.3})",
        sum_p3_h / 12.0,
        sum_p3_d / 12.0
    );
}

/// D3: Key + Independently Toggleable Light — autonomous epistemic intervention on `(Key=1, Light=0)`.
fn run_d3_key_toggleable_light() {
    println!(
        "\n-- D3 (Probe): Key + Independently Toggleable Light (Autonomous Epistemic Action) --"
    );
    let (mut chose_toggle, mut resolved_after) = (0usize, 0usize);
    for seed in SEEDS {
        // State = [key, light]; Actions:
        // 0 = GrabKey (key=1, light=1)
        // 1 = TurnOffLight (light=0, key unchanged)
        // 2 = OpenDoor (+1 iff key==1)
        // 3 = DropKey (key=0, light unchanged)
        let mut ag = CausalAgent::new(2, 4, seed ^ 0xd301);
        let mut rng = seed ^ 0xd302;
        // Phase 1: Confounded experience! Episodes start from (0,0) or (0,1) so agent genuinely
        // observes (0,0)->0, (0,1)->0, (1,1)->1 AND observes TurnOffLight clearing light on (0,1),
        // while NEVER executing TurnOffLight when key==1 (preserving the (1,0) confound!).
        for ep in 0..220usize {
            ag.reset_episode();
            let (mut k, mut l) = (0u8, (ep & 1) as u8);
            let mut prev_a: Option<u16> = None;
            let mut rew = 0.0f32;
            for _ in 0..6 {
                let _ = ag.step(&[k, l], prev_a, rew, 100, true);
                let mut act = (next_u32(&mut rng) % 4) as u16;
                if k == 1 && act == 1 {
                    act = 2;
                }
                prev_a = Some(act);
                rew = 0.0;
                match act {
                    0 => {
                        k = 1;
                        l = 1;
                    }
                    1 => l = 0,
                    2 => {
                        if k == 1 {
                            rew = 1.0;
                            let _ = ag.step(&[k, l], prev_a, rew, 0, true);
                            break;
                        }
                    }
                    _ => k = 0,
                }
            }
        }
        // Phase 2: Now agent holds (Key=1, Light=1). Query autonomous epistemic action!
        let ep_pre = ag.query_epistemic_action(&[1, 1]);
        let picked = matches!(ep_pre, Some((1, 2, v)) if v > 0.10);
        if picked {
            chose_toggle += 1;
        }
        // Execute TurnOffLight -> (1, 0) -> OpenDoor (+1) once to test (Key=1, Light=0)!
        ag.reset_episode();
        let _ = ag.step(&[1, 1], None, 0.0, 0, true);
        let _ = ag.step(&[1, 0], Some(1), 0.0, 0, true);
        let _ = ag.step(&[1, 0], Some(2), 1.0, 0, true);
        let ep_post = ag.query_epistemic_action(&[1, 1]);
        let resolved = picked && ep_post.is_none();
        if resolved {
            resolved_after += 1;
        }
        println!(
            "  seed {seed}: epistemic_pre={ep_pre:?} -> after_test_post={ep_post:?} \
             chose_TurnOffLight={picked} resolved={resolved}"
        );
    }
    println!(
        "D3 SUMMARY: chose_TurnOffLight_to_test_(1,0)={chose_toggle}/12, resolved_after_1_test={resolved_after}/12"
    );
}
