//! Open-ended planning: schemas, search, execution with replanning, and chunking.

use super::*;
use crate::planner::{plan, ActionSchemas, State};
use PredicateRole::*;

fn state(facts: &[(&str, usize)]) -> State {
    facts.iter().filter(|f| f.1 != 0).map(|(a, x)| (a.to_string(), *x)).collect()
}

/// Writing a note: open the editor, type (or dictate, with the microphone on), then save.
fn note_schemas() -> Vec<ActionSchema> {
    vec![
        ActionSchema::new("OpenEditor", &[], &[("EditorOpen", 1)]),
        ActionSchema::new("CloseEditor", &[("EditorOpen", 1)], &[("EditorOpen", 0)]),
        ActionSchema::new("TypeNote", &[("EditorOpen", 1)], &[("NoteTyped", 1)]),
        ActionSchema::new("TurnOnMic", &[], &[("MicOn", 1)]),
        ActionSchema::new("DictateNote", &[("EditorOpen", 1), ("MicOn", 1)], &[("NoteTyped", 1)]),
        ActionSchema::new("SaveNote", &[("EditorOpen", 1), ("NoteTyped", 1)], &[("GoalNote", 1)]),
    ]
}

fn note_engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    e.register_predicate(&PredicateSchema::binary("GoalNote", Goal)).unwrap();
    for c in ["EditorOpen", "NoteTyped", "MicOn"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
        e.set_evidence(c, 0).unwrap();
    }
    for s in note_schemas() {
        e.register_predicate(&PredicateSchema::binary(&s.action, Action)).unwrap();
        e.declare_action_schema(s).unwrap();
    }
    e
}

/// The world the note engine acts in: each action does what its schema says, unless `fails`.
fn act(e: &mut SigmaEngine, fails: &[&str]) -> Vec<String> {
    let taken = e.take_motor_commands();
    for a in &taken {
        if fails.contains(&a.as_str()) {
            continue;
        }
        let effects = e.schemas.get(a).unwrap().effects.clone();
        for (atom, x) in effects {
            e.set_evidence(&atom, x).unwrap();
        }
    }
    taken
}

#[test]
fn a_planner_combines_actions_that_no_skill_links() {
    let schemas = note_schemas();
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let goal = [("GoalNote".to_string(), 1)];
    let p = plan(&refs, &State::new(), &goal).unwrap();
    assert_eq!(p.actions(), ["OpenEditor", "TypeNote", "SaveNote"]);
    assert_eq!(p.cost, 3.0);
    // From where things stand: the editor is already open.
    let p = plan(&refs, &state(&[("EditorOpen", 1)]), &goal).unwrap();
    assert_eq!(p.actions(), ["TypeNote", "SaveNote"]);
    // A goal that already holds needs no step; one nothing achieves has no plan.
    assert!(plan(&refs, &state(&[("GoalNote", 1)]), &goal).unwrap().steps.is_empty());
    assert!(plan(&refs, &State::new(), &[("Moon".to_string(), 1)]).is_none());
    // Without typing, the planner finds another way: the microphone, then dictation.
    let no_typing: Vec<&ActionSchema> = refs.iter().copied().filter(|s| s.action != "TypeNote").collect();
    let p = plan(&no_typing, &State::new(), &goal).unwrap();
    assert_eq!(p.steps.len(), 4);
    assert_eq!(p.actions().last(), Some(&"SaveNote"));
    let first_two: std::collections::HashSet<&str> = p.actions()[..2].iter().copied().collect();
    assert_eq!(first_two, ["OpenEditor", "TurnOnMic"].into_iter().collect());
    assert_eq!(p.actions()[2], "DictateNote");
}

#[test]
fn a_less_reliable_action_costs_more() {
    let mut schemas = note_schemas();
    // Typing has failed most times it was tried; dictating is the cheaper way now.
    let typing = schemas.iter_mut().find(|s| s.action == "TypeNote").unwrap();
    typing.trials = 8;
    typing.successes = 1;
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let p = plan(&refs, &state(&[("EditorOpen", 1)]), &[("GoalNote".to_string(), 1)]).unwrap();
    assert_eq!(p.actions(), ["TurnOnMic", "DictateNote", "SaveNote"]);
}

#[test]
fn schemas_are_learned_from_what_actions_change() {
    let mut s = ActionSchemas::default();
    // Nothing changed: nothing to learn.
    s.observe("Mount", &state(&[("NasOn", 1)]), &state(&[("NasOn", 1)]));
    assert!(s.is_empty());
    // The first time, everything that held is a candidate precondition.
    s.observe("Mount", &state(&[("NasOn", 1), ("Sunny", 1)]), &state(&[("NasOn", 1), ("Sunny", 1), ("Mounted", 1)]));
    let m = s.get("Mount").unwrap();
    assert_eq!(m.preconditions, [("NasOn".to_string(), 1), ("Sunny".to_string(), 1)]);
    assert_eq!(m.effects, [("Mounted".to_string(), 1)]);
    // It worked again on a cloudy day: the weather is not needed.
    s.observe("Mount", &state(&[("NasOn", 1)]), &state(&[("NasOn", 1), ("Mounted", 1)]));
    let m = s.get("Mount").unwrap();
    assert_eq!(m.preconditions, [("NasOn".to_string(), 1)]);
    assert_eq!((m.trials, m.successes), (2, 2));
    // With the NAS off nothing happened: explained by the precondition, not a failure.
    s.observe("Mount", &State::new(), &State::new());
    assert_eq!(s.get("Mount").unwrap().trials, 2);
    // With the NAS on and nothing happening, it is a failure.
    s.observe("Mount", &state(&[("NasOn", 1)]), &state(&[("NasOn", 1)]));
    let m = s.get("Mount").unwrap();
    assert_eq!((m.trials, m.successes), (3, 2));
    assert!(m.reliability() < 1.0);
    // A change that came along once but not in most of the times it worked is not the
    // action's doing; one undone once by something else (an app that crashed) still is.
    s.observe("Wave", &State::new(), &state(&[("Waved", 1), ("Noise", 1)]));
    s.observe("Wave", &State::new(), &state(&[("Waved", 1)]));
    assert_eq!(s.get("Wave").unwrap().effects.len(), 2, "one time each: undecided");
    s.observe("Wave", &State::new(), &state(&[("Waved", 1)]));
    assert_eq!(s.get("Wave").unwrap().effects, [("Waved".to_string(), 1)]);
    s.observe("Wave", &State::new(), &state(&[("Noise", 1)]));
    assert_eq!(s.get("Wave").unwrap().effects, [("Waved".to_string(), 1)], "3 of 4 times");
    // Stored and read back; garbage reads as nothing.
    assert_eq!(ActionSchemas::decode(&postcard::to_allocvec(&s).unwrap()), s);
    assert!(ActionSchemas::decode(b"garbage").is_empty());
}

#[test]
fn a_none_impasse_is_settled_by_a_plan_and_the_plan_becomes_chunks() {
    let id = NodeIdentity::generate();
    let mut e = note_engine();
    e.chunk_author = Some(id);
    e.push_goal("GoalNote");
    let mut taken = Vec::new();
    let mut chunks = Vec::new();
    for _ in 0..6 {
        let out = e.cognitive_cycle();
        chunks.extend(out.plan_chunks.iter().map(|c| c.skill_name.clone()));
        if let Some(p) = &out.plan {
            assert_eq!(p.goal, "GoalNote");
            assert_eq!(p.steps, ["OpenEditor", "TypeNote", "SaveNote"]);
            let d = out.decision_impasse.as_ref().unwrap();
            assert_eq!((d.kind, d.resolved), (ImpasseKind::None, true));
        }
        taken.extend(act(&mut e, &[]));
    }
    assert_eq!(taken, ["OpenEditor", "TypeNote", "SaveNote"]);
    assert!(e.goal_stack.is_empty(), "the goal was achieved");
    assert_eq!(chunks.len(), 3, "one chunk per step: {chunks:?}");
    assert!(e.active_plan().is_none());

    // Next time the chunks decide each step at once: no impasse and no plan.
    for c in ["EditorOpen", "NoteTyped", "MicOn", "GoalNote"] {
        e.set_evidence(c, 0).unwrap();
    }
    e.clear_evidence("GoalNote");
    e.push_goal("GoalNote");
    let mut again = Vec::new();
    for _ in 0..4 {
        let out = e.cognitive_cycle();
        if out.selected_action.is_some() {
            assert!(out.decision_impasse.is_none(), "{:?}", out.decision_impasse);
            assert!(out.plan.is_none());
        }
        again.extend(act(&mut e, &[]));
        if e.goal_stack.is_empty() {
            break;
        }
    }
    assert_eq!(again, ["OpenEditor", "TypeNote", "SaveNote"]);
}

#[test]
fn a_failed_step_is_replanned() {
    let mut e = note_engine();
    e.push_goal("GoalNote");
    let out = e.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some("OpenEditor"));
    assert!(out.plan.as_ref().unwrap().planned);
    // The editor did not open: typing cannot follow, so Sigma plans again from here.
    act(&mut e, &["OpenEditor"]);
    let out = e.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some("OpenEditor"));
    assert!(out.plan.as_ref().unwrap().planned);
    act(&mut e, &[]);
    // This time it opened: the plan goes on without searching again.
    let out = e.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some("TypeNote"));
    let report = out.plan.unwrap();
    assert!(!report.planned);
    assert_eq!(report.step, 1);
}

#[test]
fn plans_respect_preferences_and_find_another_way() {
    let mut e = note_engine();
    e.add_preference(Preference::new("TypeNote", PreferenceKind::Reject)).unwrap();
    e.push_goal("GoalNote");
    let mut taken = Vec::new();
    for _ in 0..6 {
        e.cognitive_cycle();
        taken.extend(act(&mut e, &[]));
    }
    assert!(!taken.contains(&"TypeNote".to_string()));
    assert!(taken.contains(&"DictateNote".to_string()));
    assert_eq!(taken.last().map(String::as_str), Some("SaveNote"));
    assert!(e.goal_stack.is_empty());
}

#[test]
fn planning_can_be_turned_off() {
    let mut e = note_engine();
    e.planning = Planning::Off;
    e.push_goal("GoalNote");
    let out = e.cognitive_cycle();
    assert!(out.plan.is_none());
    assert_eq!(out.selected_action, None);
}

#[test]
fn schemas_learned_while_acting_are_planned_with() {
    // No schema is declared: Sigma watches what its actions do, then plans with that.
    let mut e = SigmaEngine::new();
    e.register_predicate(&PredicateSchema::binary("GoalLit", Goal)).unwrap();
    for c in ["PowerOn", "LampOn"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
        e.set_evidence(c, 0).unwrap();
    }
    for a in ["SwitchPower", "PressLamp"] {
        e.register_predicate(&PredicateSchema::binary(a, Action)).unwrap();
    }
    // The world: the lamp lights only with the power on, and a lit lamp achieves the goal.
    let world = |e: &mut SigmaEngine| {
        for a in e.take_motor_commands() {
            match a.as_str() {
                "SwitchPower" => e.set_evidence("PowerOn", 1).unwrap(),
                "PressLamp" if e.planning_state().contains_key("PowerOn") => {
                    e.set_evidence("LampOn", 1).unwrap();
                    e.set_evidence("GoalLit", 1).unwrap();
                }
                _ => {}
            }
        }
    };
    // Watching each action once, as the user does them by hand.
    for (a, power) in [("SwitchPower", 0), ("PressLamp", 1)] {
        e.set_evidence("PowerOn", power).unwrap();
        e.set_evidence("LampOn", 0).unwrap();
        e.clear_evidence("GoalLit");
        let before = e.planning_state();
        e.motor.push(a.to_string());
        world(&mut e);
        e.learn_schema(a, &before);
    }
    let lamp = e.schemas.get("PressLamp").unwrap();
    assert_eq!(lamp.preconditions, [("PowerOn".to_string(), 1)]);
    assert!(lamp.effects.contains(&("GoalLit".to_string(), 1)));
    // Now from the dark, with the power off: a two-step plan, and the lamp is lit.
    e.set_evidence("PowerOn", 0).unwrap();
    e.set_evidence("LampOn", 0).unwrap();
    e.clear_evidence("GoalLit");
    e.push_goal("GoalLit");
    let mut taken = Vec::new();
    for _ in 0..4 {
        e.cognitive_cycle();
        let m = e.motor.clone();
        world(&mut e);
        taken.extend(m);
    }
    assert_eq!(taken, ["SwitchPower", "PressLamp"]);
    assert!(e.goal_stack.is_empty());
}

#[test]
fn actions_the_user_asks_for_are_learned_from() {
    let mut e = SigmaEngine::new();
    e.register_predicate(&PredicateSchema::binary("desktop.app.notepad", Context)).unwrap();
    e.set_evidence("desktop.app.notepad", 0).unwrap();
    e.take_requested_action("desktop.open(Notepad)").unwrap();
    assert_eq!(e.take_motor_commands(), ["desktop.open(Notepad)"]);
    // The next look at the screen shows Notepad in front.
    e.set_evidence("desktop.app.notepad", 1).unwrap();
    e.cognitive_cycle();
    let s = e.schemas.get("desktop.open(Notepad)").unwrap();
    assert_eq!(s.effects, [("desktop.app.notepad".to_string(), 1)]);
}
