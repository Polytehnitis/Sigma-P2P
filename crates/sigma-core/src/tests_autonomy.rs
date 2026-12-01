//! Explaining surprises and making goals from them, as MIDCA's goal-driven autonomy does.

use super::*;
use crate::autonomy::{Autonomy, Cause, ExplanationPattern};
use crate::storage::FactorStore;
use PredicateRole::*;

fn engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for g in ["GoalExtinguish", "GoalLight"] {
        e.register_predicate(&PredicateSchema::binary(g, Goal)).unwrap();
    }
    for c in ["Fire", "Smoke", "Door", "Wind", "Rain"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
        e.set_evidence(c, 0).unwrap();
    }
    e.register_predicate(&PredicateSchema::binary("TurnOnLight", Action)).unwrap();
    e.declare_action_schema(ActionSchema::new("TurnOnLight", &[], &[("GoalLight", 1)])).unwrap();
    e.set_evidence("GoalLight", 0).unwrap();
    e
}

#[test]
fn a_declared_explanation_makes_the_goals_it_calls_for() {
    let mut e = engine();
    e.add_explanation_pattern(ExplanationPattern::new("arson", ("Fire", 1), &["GoalExtinguish"]).when("Smoke", 1))
        .unwrap();
    assert!(e.cognitive_cycle().discrepancies.is_empty(), "nothing to compare with yet");
    assert!(e.cognitive_cycle().discrepancies.is_empty(), "nothing changed");
    // Fire with no smoke: not what the pattern explains.
    e.set_evidence("Fire", 1).unwrap();
    let out = e.cognitive_cycle();
    assert_eq!(out.discrepancies.len(), 1);
    assert_eq!(out.discrepancies[0].cause, Cause::Unexplained);
    assert!(e.goal_stack.is_empty());
    // Out, then back with smoke: arson, and Sigma takes on putting it out.
    e.set_evidence("Fire", 0).unwrap();
    e.cognitive_cycle();
    e.set_evidence("Fire", 1).unwrap();
    e.set_evidence("Smoke", 1).unwrap();
    let out = e.cognitive_cycle();
    let d = out.discrepancies.iter().find(|d| d.atom == "Fire").unwrap();
    assert_eq!((d.was, d.now, d.surprise), (Some(0), 1, 1.0));
    assert_eq!(d.cause, Cause::Pattern("arson".into()));
    assert_eq!(d.goals, ["GoalExtinguish"]);
    assert_eq!(out.goal_stack, ["GoalExtinguish"], "acted on in the same cycle");
}

#[test]
fn an_undone_goal_is_taken_on_again_but_an_expected_change_is_no_discrepancy() {
    let mut e = engine();
    e.autonomy.maintain_goals = true;
    e.cognitive_cycle();
    e.push_goal("GoalLight");
    let out = e.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some("TurnOnLight"));
    e.take_motor_commands();
    e.set_evidence("GoalLight", 1).unwrap();
    // The light came on as the action said it would.
    let out = e.cognitive_cycle();
    assert!(out.discrepancies.is_empty(), "{:?}", out.discrepancies);
    assert!(e.goal_stack.is_empty());
    // Someone turns it off: the achieved goal is undone, and Sigma turns it on again.
    e.set_evidence("GoalLight", 0).unwrap();
    let out = e.cognitive_cycle();
    let d = &out.discrepancies[0];
    assert!(d.undid_goal);
    assert_eq!(d.goals, ["GoalLight"]);
    assert_eq!(out.selected_action.as_deref(), Some("TurnOnLight"));
    // Unless maintaining goals is off (the default): then it is only reported.
    e.take_motor_commands();
    e.set_evidence("GoalLight", 1).unwrap();
    e.cognitive_cycle();
    e.autonomy.maintain_goals = false;
    e.set_evidence("GoalLight", 0).unwrap();
    let out = e.cognitive_cycle();
    assert!(out.discrepancies[0].undid_goal && out.discrepancies[0].goals.is_empty());
    assert!(e.goal_stack.is_empty());
}

#[test]
fn a_change_seen_twice_is_explained_by_what_always_held_before_it() {
    let mut e = engine();
    e.cognitive_cycle();
    let mut causes = Vec::new();
    for rain in [1, 0, 1] {
        e.set_evidence("Wind", 1).unwrap();
        e.set_evidence("Rain", rain).unwrap();
        e.cognitive_cycle();
        e.set_evidence("Door", 1).unwrap();
        let out = e.cognitive_cycle();
        causes.push(out.discrepancies.iter().find(|d| d.atom == "Door").unwrap().cause.clone());
        e.set_evidence("Door", 0).unwrap();
        e.set_evidence("Wind", 0).unwrap();
        e.cognitive_cycle();
    }
    assert_eq!(causes[0], Cause::Unexplained);
    // The rain differed; the wind held both times.
    assert_eq!(causes[1], Cause::Precursor(vec![("Wind".into(), 1)]));
    assert_eq!(causes[2], causes[1]);
}

#[test]
fn autonomy_can_be_turned_off_and_is_kept_on_the_device() {
    let mut e = engine();
    e.add_explanation_pattern(ExplanationPattern::new("arson", ("Fire", 1), &["GoalExtinguish"])).unwrap();
    e.autonomy.enabled = false;
    e.cognitive_cycle();
    e.set_evidence("Fire", 1).unwrap();
    assert!(e.cognitive_cycle().discrepancies.is_empty());
    assert!(e.goal_stack.is_empty());
    // Bad patterns are refused.
    assert!(e.add_explanation_pattern(ExplanationPattern::new("", ("Fire", 1), &[])).is_err());
    let dir = std::env::temp_dir().join(format!("sigma-autonomy-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = FactorStore::open(dir.join("sigma_memory.redb")).unwrap();
    store.save_memories(&e).unwrap();
    let mut again = SigmaEngine::new();
    store.restore_engine(&mut again).unwrap();
    assert_eq!(again.autonomy.patterns(), e.autonomy.patterns());
    assert!(!again.autonomy.enabled);
    assert_eq!(Autonomy::decode(b"garbage"), Autonomy::default());
}
