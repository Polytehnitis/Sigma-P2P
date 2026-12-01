//! Memory of failed choices: failure contexts, as ICARUS keeps them.

use super::*;
use crate::failures::FailureMemory;
use PredicateRole::*;

fn facts(f: &[(&str, usize)]) -> Vec<(String, usize)> {
    f.iter().map(|(a, x)| (a.to_string(), *x)).collect()
}

/// Writing a note, where typing has always worked before: the planner prefers it to dictation.
fn note_engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    e.register_predicate(&PredicateSchema::binary("GoalNote", Goal)).unwrap();
    for c in ["EditorOpen", "NoteTyped", "MicOn"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
        e.set_evidence(c, 0).unwrap();
    }
    let mut typing = ActionSchema::new("TypeNote", &[("EditorOpen", 1)], &[("NoteTyped", 1)]);
    typing.trials = 10;
    typing.successes = 10;
    for s in [
        ActionSchema::new("OpenEditor", &[], &[("EditorOpen", 1)]),
        typing,
        ActionSchema::new("TurnOnMic", &[], &[("MicOn", 1)]),
        ActionSchema::new("DictateNote", &[("EditorOpen", 1), ("MicOn", 1)], &[("NoteTyped", 1)]),
        ActionSchema::new("SaveNote", &[("EditorOpen", 1), ("NoteTyped", 1)], &[("GoalNote", 1)]),
    ] {
        e.register_predicate(&PredicateSchema::binary(&s.action, Action)).unwrap();
        e.declare_action_schema(s).unwrap();
    }
    e
}

/// The world: each action does what its schema says, unless it is in `fails`.
fn act(e: &mut SigmaEngine, fails: &[&str]) -> Vec<String> {
    let taken = e.take_motor_commands();
    for a in &taken {
        if !fails.contains(&a.as_str()) {
            for (atom, x) in e.schemas.get(a).unwrap().effects.clone() {
                e.set_evidence(&atom, x).unwrap();
            }
        }
    }
    taken
}

#[test]
fn a_context_rules_an_action_out_after_the_tolerated_failures() {
    let mut m = FailureMemory::default();
    let when = facts(&[("EditorOpen", 1), ("NoteTyped", 0)]);
    assert!(m.record("GoalNote", "TypeNote", when.clone()).is_none(), "retried once");
    let state = [("EditorOpen".to_string(), 1)].into_iter().collect();
    let goals = ["GoalNote".to_string()];
    assert!(m.ruling_out(&goals, "TypeNote", &state).is_none());
    // A second failure in a situation the context describes (with more facts) counts too.
    let more = facts(&[("EditorOpen", 1), ("NoteTyped", 0), ("Sunny", 1)]);
    let c = m.record("GoalNote", "TypeNote", more).expect("ruled out now");
    assert_eq!((c.failures, c.when.len()), (2, 2), "the least specific context is kept");
    assert_eq!(m.contexts().len(), 1);
    assert!(m.ruling_out(&goals, "TypeNote", &state).is_some());
    // Not in another situation, for another action, or for a goal that is not stacked.
    assert!(m.ruling_out(&goals, "TypeNote", &Default::default()).is_none());
    assert!(m.ruling_out(&goals, "SaveNote", &state).is_none());
    assert!(m.ruling_out(&["GoalOther".to_string()], "TypeNote", &state).is_none());
    // Failures belong to their problem.
    m.forget_goals(&[]);
    assert!(m.is_empty());
}

#[test]
fn an_action_that_keeps_failing_is_not_chosen_again_for_that_goal() {
    let mut e = note_engine();
    e.push_goal("GoalNote");
    let mut taken = Vec::new();
    let mut ruled_out = Vec::new();
    for _ in 0..10 {
        let out = e.cognitive_cycle();
        ruled_out.extend(out.ruled_out.iter().map(|c| (c.goal.clone(), c.action.clone())));
        taken.extend(act(&mut e, &["TypeNote"]));
        if e.goal_stack.is_empty() {
            break;
        }
    }
    // Typing is tried twice, then the keyboard is given up on and the note dictated.
    assert_eq!(taken, ["OpenEditor", "TypeNote", "TypeNote", "TurnOnMic", "DictateNote", "SaveNote"]);
    assert_eq!(ruled_out, [("GoalNote".to_string(), "TypeNote".to_string())]);
    // Without the failure memory typing would still be the cheaper step.
    assert!(e.schemas.get("TypeNote").unwrap().reliability() > 0.5);
    assert!(e.goal_stack.is_empty(), "the goal was achieved");
    e.cognitive_cycle();
    assert!(e.failures.is_empty(), "forgotten with their goal");
}

#[test]
fn a_ruled_out_action_is_still_planned_where_it_did_not_fail() {
    let mut e = note_engine();
    e.push_goal("GoalNote");
    e.set_evidence("EditorOpen", 1).unwrap();
    e.failures.record("GoalNote", "TypeNote", facts(&[("EditorOpen", 1), ("NoteTyped", 0)]));
    e.failures.record("GoalNote", "TypeNote", facts(&[("EditorOpen", 1), ("NoteTyped", 0), ("MicOn", 0)]));
    let p = e.plan_for(&[("GoalNote", 1)]).unwrap();
    assert_eq!(p.actions(), ["TurnOnMic", "DictateNote", "SaveNote"]);
    // A tolerance of 3 lets it be tried once more.
    e.failures.tolerance = 3;
    assert_eq!(e.plan_for(&[("GoalNote", 1)]).unwrap().actions(), ["TypeNote", "SaveNote"]);
    // Once the goal is gone, so are its failures.
    e.failures.tolerance = 2;
    e.goal_stack.clear();
    e.cognitive_cycle();
    assert!(e.failures.is_empty());
}
