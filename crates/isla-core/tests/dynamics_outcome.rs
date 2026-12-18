//! Development checks for the optional previous-outcome source.

use isla_core::{DynAgent, DynConfig, SignedSrc, Src, load_bytes, save_bytes};

#[test]
fn outcome_follows_execution_and_expires_on_missing_or_terminal_input() {
    let mut cfg = DynConfig::new(0, 2, 684000);
    cfg.observe_outcome = true;
    cfg.enable_evolution = false;
    let mut a = DynAgent::new(cfg);
    let one = SignedSrc::ONE;
    let paid = SignedSrc::new(Src::Outcome, false);
    let id = a.add_unit(paid, one, one, 1.0);
    let product = a.add_unit(paid, SignedSrc::new(Src::Act(1), false), one, 1.0);
    let gate = a.add_unit(one, one, paid, 1.0);
    let frozen = a.model_bytes().unwrap();
    assert_eq!(a.unit_state(id), Some(0.0));
    a.step_transition(0, 0.5, &[], false, false);
    assert_eq!(a.unit_state(id), Some(0.5));
    assert_eq!(a.unit_state(product), Some(-0.5));
    assert_eq!(a.unit_state(gate), Some(0.75));
    a.step_transition(1, -3.0, &[], false, false);
    assert_eq!(a.unit_state(id), Some(-1.0));
    assert_eq!(a.unit_state(product), Some(-1.0));
    assert_eq!(a.unit_state(gate), Some(0.75));
    a.step_observe(&[], Some(1));
    assert_eq!(a.unit_state(id), Some(0.0));
    assert_eq!(a.model_bytes().unwrap(), frozen);
    for learn in [false, true] {
        a.step_transition(1, 2.0, &[], false, learn);
        assert_eq!(a.unit_state(id), Some(1.0));
        a.step_transition(0, -0.9, &[], true, learn);
        assert_eq!(a.unit_state(id), Some(0.0));
        a.step_observe(&[], None);
        assert_eq!(a.unit_state(id), Some(0.0));
    }
}

#[test]
fn default_checkpoint_keeps_the_legacy_shape() {
    let old = DynAgent::new(DynConfig::new(1, 2, 684001));
    let data = save_bytes(&old).unwrap();
    assert!(
        !std::str::from_utf8(&data)
            .unwrap()
            .contains("observe_outcome")
    );
    let restored: DynAgent = load_bytes(&data).unwrap();
    assert!(!restored.config().observe_outcome);
    assert_eq!(save_bytes(&restored).unwrap(), data);
}

#[test]
fn sampled_outcome_matches_an_appended_observation_and_resumes_exactly() {
    let mut cfg = DynConfig::new(1, 2, 684002);
    cfg.observe_outcome = true;
    let mut native = DynAgent::new(cfg);
    let mut extra = DynAgent::new(DynConfig::new(2, 2, 684002));
    native.step_observe(&[1.0], None);
    extra.step_observe(&[1.0, 0.0], None);
    let mut copy: Option<DynAgent> = None;
    let mut sampled = false;
    for t in 0..1600 {
        let act = (t / 3) % 2;
        let reward = [0.0, 0.2, 0.8, 1.0, -0.5][t % 5];
        let obs = if t % 7 < 3 { -1.0 } else { 1.0 };
        let learn = t % 11 != 0;
        assert_eq!(native.query_q_values(), extra.query_q_values());
        native.step_transition(act, reward, &[obs], false, learn);
        extra.step_transition(act, reward, &[obs, reward], false, learn);
        if let Some(a) = &mut copy {
            a.step_transition(act, reward, &[obs], false, learn);
        }
        if t == 777 {
            let bytes = save_bytes(&native).unwrap();
            let _ = native.query_action();
            let _ = native.query_q_values();
            assert_eq!(save_bytes(&native).unwrap(), bytes);
            copy = Some(load_bytes(&bytes).unwrap());
        }
        for (a, b) in native.units().iter().zip(extra.units()) {
            sampled |= [a.j, a.k, a.l].iter().any(|s| s.src == Src::Outcome);
            assert_eq!((a.id, a.state, a.authorized), (b.id, b.state, b.authorized));
        }
    }
    assert!(sampled);
    assert_eq!(
        save_bytes(&native).unwrap(),
        save_bytes(&copy.unwrap()).unwrap()
    );
}
