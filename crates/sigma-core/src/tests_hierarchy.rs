//! Nested skills learned from solved plans, as ICARUS learns hierarchical skills.

use super::*;
use crate::hierarchy::{regress, SkillHierarchy};
use crate::storage::FactorStore;
use PredicateRole::*;

fn facts(f: &[(&str, usize)]) -> Vec<(String, usize)> {
    f.iter().map(|(a, x)| (a.to_string(), *x)).collect()
}

/// Writing a note (open the editor, type, save) and sharing it (send a saved note).
fn engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for g in ["GoalNote", "GoalShare"] {
        e.register_predicate(&PredicateSchema::binary(g, Goal)).unwrap();
    }
    for c in ["EditorOpen", "NoteTyped"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
    }
    for s in [
        ActionSchema::new("OpenEditor", &[], &[("EditorOpen", 1)]),
        ActionSchema::new("TypeNote", &[("EditorOpen", 1)], &[("NoteTyped", 1)]),
        ActionSchema::new("SaveNote", &[("EditorOpen", 1), ("NoteTyped", 1)], &[("GoalNote", 1)]),
        ActionSchema::new("SendNote", &[("GoalNote", 1)], &[("GoalShare", 1)]),
    ] {
        e.register_predicate(&PredicateSchema::binary(&s.action, Action)).unwrap();
        e.declare_action_schema(s).unwrap();
    }
    reset(&mut e);
    e
}

fn reset(e: &mut SigmaEngine) {
    for c in ["EditorOpen", "NoteTyped", "GoalNote", "GoalShare"] {
        e.set_evidence(c, 0).unwrap();
    }
}

/// Runs cycles until the goal stack empties; returns the actions taken and the skills learned.
fn run(e: &mut SigmaEngine) -> (Vec<String>, Vec<String>) {
    let (mut taken, mut learned) = (Vec::new(), Vec::new());
    for _ in 0..16 {
        let out = e.cognitive_cycle();
        learned.extend(out.learned_skills);
        for a in e.take_motor_commands() {
            for (atom, x) in e.schemas.get(&a).unwrap().effects.clone() {
                e.set_evidence(&atom, x).unwrap();
            }
            taken.push(a);
        }
        if e.goal_stack.is_empty() {
            break;
        }
    }
    (taken, learned)
}

#[test]
fn regression_keeps_what_no_earlier_step_brings_about() {
    let a = ActionSchema::new("OpenEditor", &[("PcOn", 1)], &[("EditorOpen", 1)]);
    let b = ActionSchema::new("TypeNote", &[("EditorOpen", 1), ("KeyboardOk", 1)], &[("NoteTyped", 1)]);
    let (pre, eff) = regress(&[&a, &b]).unwrap();
    assert_eq!(pre, facts(&[("KeyboardOk", 1), ("PcOn", 1)]));
    assert_eq!(eff, facts(&[("EditorOpen", 1), ("NoteTyped", 1)]));
}

#[test]
fn a_solved_plan_becomes_a_skill_that_bigger_plans_nest() {
    let mut e = engine();
    e.push_goal("GoalNote");
    let (taken, learned) = run(&mut e);
    assert_eq!(taken, ["OpenEditor", "TypeNote", "SaveNote"]);
    assert_eq!(learned, ["achieve.GoalNote"]);
    let note = e.learned_skills().get("achieve.GoalNote").unwrap().clone();
    assert_eq!(note.steps, ["OpenEditor", "TypeNote", "SaveNote"]);
    assert!(note.preconditions.is_empty(), "its own steps bring about all it needs");
    assert_eq!(note.effects, facts(&[("EditorOpen", 1), ("GoalNote", 1), ("NoteTyped", 1)]));
    let schema = e.schemas.get("achieve.GoalNote").unwrap();
    assert_eq!((schema.preconditions.clone(), schema.effects.clone()), (note.preconditions, note.effects));

    // Sharing a note: the plan takes the learned skill as one step, which is carried out in
    // a substate whose own plan is the note's steps; then the sharing plan goes on.
    reset(&mut e);
    e.push_goal("GoalShare");
    let out = e.cognitive_cycle();
    assert_eq!(out.plan.as_ref().unwrap().steps, ["achieve.GoalNote", "SendNote"]);
    assert_eq!(out.selected_action.as_deref(), Some("achieve.GoalNote"));
    assert_eq!(e.goal_stack, ["GoalShare", "GoalNote"], "the step's goal is stacked");
    let (taken, learned) = run(&mut e);
    assert_eq!(taken, ["OpenEditor", "TypeNote", "SaveNote", "SendNote"]);
    assert_eq!(learned, ["achieve.GoalShare"], "{learned:?}");
    let share = e.learned_skills().get("achieve.GoalShare").unwrap();
    assert_eq!(share.steps, ["achieve.GoalNote", "SendNote"]);
    assert_eq!(e.learned_skills().get("achieve.GoalNote").unwrap().solved, 2);
    assert_eq!(
        e.skill_tree("achieve.GoalShare").unwrap(),
        "achieve.GoalShare\n  achieve.GoalNote\n    OpenEditor\n    TypeNote\n    SaveNote\n  SendNote\n"
    );
    assert!(e.skill_tree("SendNote").is_none(), "not a learned skill");

    // Forgotten, the action is a plain one again.
    assert!(e.forget_learned_skill("achieve.GoalShare"));
    assert!(e.schemas.get("achieve.GoalShare").is_none());
    assert_eq!(e.learned_skills().len(), 1);
}

#[test]
fn one_step_plans_teach_nothing() {
    let mut e = engine();
    e.set_evidence("GoalNote", 1).unwrap();
    e.push_goal("GoalShare");
    let (taken, learned) = run(&mut e);
    assert_eq!(taken, ["SendNote"]);
    assert!(learned.is_empty() && e.learned_skills().is_empty());
}

#[test]
fn learned_skills_are_kept_on_the_device() {
    let mut e = engine();
    e.push_goal("GoalNote");
    run(&mut e);
    let dir = std::env::temp_dir().join(format!("sigma-hierarchy-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = FactorStore::open(dir.join("sigma_memory.redb")).unwrap();
    store.save_memories(&e).unwrap();
    let mut again = SigmaEngine::new();
    store.restore_engine(&mut again).unwrap();
    assert_eq!(again.learned_skills(), e.learned_skills());
    assert!(again.schemas.get("achieve.GoalNote").is_some());
    // The restored skill is an operator for its goal again.
    again.register_predicate(&PredicateSchema::binary("SendNote", Action)).unwrap();
    again.push_goal("GoalShare");
    again.set_evidence("GoalNote", 0).unwrap();
    assert_eq!(again.plan_for(&[("GoalShare", 1)]).unwrap().actions(), ["achieve.GoalNote", "SendNote"]);
    // Garbage reads as nothing.
    assert!(SkillHierarchy::decode(b"garbage").is_empty());
}
