//! Forgetting working memory by activation.

use super::*;
use crate::forgetting::Forgetting;
use crate::tests::signed;
use PredicateRole::*;

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

/// Rain decides the umbrella; Radio is linked to nothing the goal needs.
fn engine(id: &NodeIdentity) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    e.compile_skill(signed(
        id,
        "dry",
        vec![bin("GoalDry", Goal), bin("Rain", Context), bin("Umbrella", Action)],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0],
    ))
    .unwrap();
    e.compile_skill(signed(id, "music", vec![bin("Radio", Context), bin("Volume", Context)], vec![1.0; 4])).unwrap();
    e.push_goal("GoalDry");
    e.set_evidence("Rain", 1).unwrap();
    e.set_evidence("Radio", 1).unwrap();
    e.set_evidence("Volume", 1).unwrap();
    e
}

#[test]
fn unused_working_memory_fades_and_is_forgotten() {
    let id = NodeIdentity::generate();
    // Off by default: nothing is forgotten.
    let mut e = engine(&id);
    for _ in 0..80 {
        assert!(e.cognitive_cycle().forgotten.is_empty());
    }
    assert_eq!(e.working_memory().len(), 3);

    let mut e = engine(&id);
    e.forgetting = Some(Forgetting { keep: vec!["Volume".into()], ..Forgetting::default() });
    let mut forgotten_at = None;
    for cycle in 1..=80 {
        let out = e.cognitive_cycle();
        if out.forgotten == ["Radio"] {
            forgotten_at = Some(cycle);
        } else {
            assert!(out.forgotten.is_empty(), "cycle {cycle}: {:?}", out.forgotten);
        }
        if cycle == 10 {
            // Used lately, Rain is more active than Radio, set at the same time.
            assert!(e.wm_activation("Rain").unwrap() > e.wm_activation("Radio").unwrap());
        }
    }
    // Radio, set once and never tested, went after about 54 cycles; Rain, which the decision
    // reads every cycle, stays; Volume is kept by name.
    let at = forgotten_at.expect("Radio was forgotten");
    assert!((50..60).contains(&at), "forgotten at {at}");
    let wm = e.working_memory();
    assert!(
        wm.contains(&("Rain".into(), 1)) && wm.contains(&("Volume".into(), 1)) && !wm.iter().any(|(a, _)| a == "Radio")
    );
    assert!(e.wm_activation("Radio").is_none());
    // The episodes from before still hold it.
    assert!(e.episodic.episodes.iter().any(|ep| ep.state.contains(&("Radio".into(), 1))));
    // Setting it again brings it back, freshly active.
    e.set_evidence("Radio", 1).unwrap();
    assert!(e.cognitive_cycle().forgotten.is_empty());
    assert!(e.wm_activation("Radio").unwrap() > -1.0);
}

#[test]
fn multi_valued_working_memory_fades_and_is_forgotten_too() {
    let id = NodeIdentity::generate();
    let mut e = engine(&id);
    e.register_predicate(&PredicateSchema { name: "Seen".into(), domain_size: 3, role: Context }).unwrap();
    let multi = PredicateOptions { unique: false, ..PredicateOptions::default() };
    e.set_predicate_options("Seen", multi).unwrap();
    e.set_evidence_values("Seen", &[0, 2]).unwrap();
    assert!(e.wm_activation("Seen").is_some(), "a set of values is in working memory");
    e.forgetting = Some(Forgetting { keep: vec!["Volume".into(), "Radio".into()], ..Forgetting::default() });
    let mut forgotten_at = None;
    for cycle in 1..=80 {
        if e.cognitive_cycle().forgotten.contains(&"Seen".to_string()) {
            forgotten_at = Some(cycle);
        }
    }
    let at = forgotten_at.expect("the multi-valued element was forgotten");
    assert!((50..60).contains(&at), "forgotten at {at}");
    assert!(!e.working_memory().iter().any(|(a, _)| a == "Seen"));
    assert!(e.wm_activation("Seen").is_none());
}
