//! Eligibility traces and hierarchical credit for decomposed operators.

use super::*;
use crate::tests::signed;
use PredicateRole::*;

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

/// G at stage 0 calls for A, at stage 1 for B; only finishing (B) is rewarded.
fn staged(id: &NodeIdentity) -> SigmaEngine {
    let mut engine = SigmaEngine::new();
    let at = |stage_one: bool| {
        let mut t = vec![1.0; 8];
        t[if stage_one { 7 } else { 5 }] = 10.0;
        t
    };
    engine
        .compile_skill(signed(id, "a", vec![bin("G", Goal), bin("Stage", Context), bin("A", Action)], at(false)))
        .unwrap();
    engine
        .compile_skill(signed(id, "b", vec![bin("G", Goal), bin("Stage", Context), bin("B", Action)], at(true)))
        .unwrap();
    engine
}

/// One episode: A at stage 0, B at stage 1, rewarded, then a terminal cycle.
fn episode(engine: &mut SigmaEngine) {
    engine.goal_stack = vec!["G".into()];
    engine.set_evidence("Stage", 0).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("A"));
    engine.set_evidence("Stage", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("B"));
    engine.reinforce_factors(1.0);
    engine.goal_stack.clear();
    engine.cognitive_cycle();
}

#[test]
fn eligibility_traces_credit_earlier_decisions_at_once() {
    let id = NodeIdentity::generate();
    let s0 = "G|Stage=0";
    // Without traces (Soar-RL's default), one episode teaches A nothing yet: when A was backed
    // up, B had no utility to pass back.
    let mut plain = staged(&id);
    episode(&mut plain);
    assert_eq!(plain.models.utility("A", s0), 0.0);
    assert!(plain.eligibility_traces().is_empty());
    // With traces, the reward for B reaches A in the same episode.
    let mut traced = staged(&id);
    traced.td_lambda = 0.9;
    episode(&mut traced);
    let qa = traced.models.utility("A", s0);
    assert!(qa > 0.01, "Q(s0, A) = {qa}");
    assert!(qa < traced.models.utility("B", "G|Stage=1"));
    // The terminal state ends the episode, and its traces with it.
    assert!(traced.eligibility_traces().is_empty());
    // Mid-episode, the decisions so far are eligible, the older less so.
    traced.goal_stack = vec!["G".into()];
    traced.set_evidence("Stage", 0).unwrap();
    traced.cognitive_cycle();
    traced.set_evidence("Stage", 1).unwrap();
    traced.cognitive_cycle();
    traced.cognitive_cycle();
    let e: Vec<f32> = traced.eligibility_traces().iter().map(|t| t.eligibility).collect();
    assert!(e.len() == 2 && e[0] < e[1], "{e:?}");
    traced.clear_eligibility();
    assert!(traced.eligibility_traces().is_empty());
}

/// Breakfast needs MakeCoffee, decomposed into Boil then Brew (see `tests_operators`).
fn breakfast(id: &NodeIdentity) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for skill in [
        signed(
            id,
            "breakfast",
            vec![bin("GoalBreakfast", Goal), bin("CoffeeMade", Goal), bin("MakeCoffee", Action)],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 0.1],
        ),
        signed(
            id,
            "coffee-needs-water",
            vec![bin("CoffeeMade", Goal), bin("WaterHot", Subgoal)],
            vec![1.0, 1.0, 1.0, 10.0],
        ),
        signed(id, "boil", vec![bin("WaterHot", Subgoal), bin("Boil", Action)], vec![1.0, 4.0, 1.0, 0.1]),
        signed(
            id,
            "brew",
            vec![bin("CoffeeMade", Goal), bin("WaterHot", Subgoal), bin("Brew", Action)],
            vec![1.0, 0.1, 1.0, 1.0, 1.0, 0.1, 1.0, 10.0],
        ),
    ] {
        e.compile_skill(skill).unwrap();
    }
    e.decompose_operator("MakeCoffee", "CoffeeMade").unwrap();
    e.push_goal("GoalBreakfast");
    e
}

#[test]
fn a_decomposed_operator_is_credited_for_its_whole_duration() {
    let id = NodeIdentity::generate();
    let mut e = breakfast(&id);
    let start = e.state_key();
    assert_eq!(e.cognitive_cycle().selected_action.as_deref(), Some("MakeCoffee"));
    let mut completed = false;
    for _ in 0..4 {
        let out = e.cognitive_cycle();
        if out.completed_operators == ["MakeCoffee"] {
            completed = true;
            break;
        }
        for a in e.take_motor_commands() {
            if a == "Boil" {
                e.set_evidence("WaterHot", 1).unwrap();
            }
            if a == "Brew" {
                e.set_evidence("CoffeeMade", 1).unwrap();
                e.reinforce_factors(1.0); // the coffee is good
            }
        }
        // While it runs, the reward it has earned so far is on its frame.
        if let Some(f) = e.operator_stack().first() {
            assert!(f.reward >= 0.0);
        }
    }
    assert!(completed);
    // MakeCoffee was credited once, at its end, with the reward its sub-operators earned
    // (discounted by the cycles it took); Brew learned its own utility too.
    let q = e.models.utility("MakeCoffee", &start);
    assert!(q > 0.05, "Q(start, MakeCoffee) = {q}");
    assert!(q < 0.3 * 1.0, "discounted over its duration: {q}");
    assert!(e.models.utilities.keys().any(|(a, _)| a == "Brew"));
}
