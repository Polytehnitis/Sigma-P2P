//! Regression tests for the planner, learned skills, substates, appraisal, Theory of Mind:
//! the gaps an audit of the cognitive architecture found.

use super::*;
use crate::planner::{
    plan, plan_optimal, plan_search, plan_search_within, ActionSchemas, Bounds, Fact, Heuristic, State, MAX_PLAN_LENGTH,
};
use std::collections::BTreeSet;
use PredicateRole::*;

fn facts(f: &[(&str, usize)]) -> Vec<Fact> {
    f.iter().map(|(a, x)| (a.to_string(), *x)).collect()
}

fn schema(action: &str, pre: &[(&str, usize)], eff: &[(&str, usize)], cost: f32) -> ActionSchema {
    let mut s = ActionSchema::new(action, pre, eff);
    s.extra_cost = cost - 1.0;
    s
}

/// Two goal facts: one at a time (1.2 each), or both at once after a cheap preparation (1 +
/// 1). After the preparation the additive heuristic still counts the joint step once per
/// fact (2 > the 1 it really takes), so it overestimates.
fn shared_step() -> Vec<ActionSchema> {
    vec![
        schema("only_a", &[], &[("a", 1)], 1.2),
        schema("only_b", &[], &[("b", 1)], 1.2),
        schema("prep", &[], &[("p", 1)], 1.0),
        schema("both", &[("p", 1)], &[("a", 1), ("b", 1)], 1.0),
    ]
}

#[test]
fn the_admissible_heuristic_finds_the_cheapest_plan() {
    let schemas = shared_step();
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let goal = facts(&[("a", 1), ("b", 1)]);
    // The default (additive) heuristic is not admissible: it settles for 2.4 when 2 will do.
    let quick = plan(&refs, &State::new(), &goal).expect("a plan");
    assert!((quick.cost - 2.4).abs() < 1e-4, "{:?}", quick.actions());
    // h_max is: A* proper, the cheapest plan.
    let best = plan_optimal(&refs, &State::new(), &goal).expect("a plan");
    assert_eq!(best.actions(), ["prep", "both"]);
    assert!((best.cost - 2.0).abs() < 1e-4);
    let same = plan_search(
        &refs,
        &State::new(),
        &goal,
        &BTreeSet::new(),
        &crate::world::Dynamics::default(),
        Heuristic::Max,
        |_, _| true,
    )
    .unwrap();
    assert_eq!(same, best);
}

/// A chain of `n` unit steps from `x` to `c<n>`.
fn chain(n: usize) -> Vec<ActionSchema> {
    (1..=n)
        .map(|i| {
            let before = if i == 1 { "x".to_string() } else { format!("c{}", i - 1) };
            ActionSchema::new(&format!("step{i}"), &[(&before, 1)], &[(&format!("c{i}"), 1)])
        })
        .collect()
}

#[test]
fn a_host_can_plan_beyond_the_engines_own_bounds() {
    // Twenty steps: more than the engine's own searches take, within what a host allows.
    let schemas = chain(20);
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let start = State::from([("x".to_string(), 1)]);
    let goal = facts(&[("c20", 1)]);
    let none = crate::world::Dynamics::default();
    let search =
        |bounds| plan_search_within(&refs, &start, &goal, &BTreeSet::new(), &none, Heuristic::Max, bounds, |_, _| true);
    assert_eq!(plan(&refs, &start, &goal), None);
    assert_eq!(search(Bounds::default()), None);
    assert_eq!(search(Bounds { steps: 19, expansions: 1000 }), None);
    let p = search(Bounds { steps: 20, expansions: 1000 }).expect("a plan within 20 steps");
    assert_eq!(p.steps.len(), 20);
}

#[test]
fn an_equally_cheap_but_longer_path_does_not_prune_a_shorter_one() {
    // Two ways to `x`: six unit steps (d1..d6), or one unit step then one step of cost 5
    // (s, big). Both cost 6. From `x`, nine more steps reach the goal: only the short way
    // leaves enough of the step bound (2 + 9 = 11 <= 12; 6 + 9 = 15 > 12).
    assert_eq!(MAX_PLAN_LENGTH, 12);
    let mut schemas = vec![ActionSchema::new("d1", &[], &[("d1", 1)])];
    for i in 2..=6 {
        let pre = format!("d{}", i - 1);
        let (eff_on, eff_off) = (format!("d{i}"), pre.clone());
        let effects: Vec<(&str, usize)> =
            if i == 6 { vec![(&eff_off, 0), ("x", 1)] } else { vec![(&eff_off, 0), (&eff_on, 1)] };
        schemas.push(ActionSchema::new(&format!("d{i}"), &[(&pre, 1)], &effects));
    }
    schemas.push(ActionSchema::new("s", &[], &[("s", 1)]));
    schemas.push(schema("big", &[("s", 1)], &[("s", 0), ("x", 1)], 5.0));
    schemas.extend(chain(9));
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let goal = facts(&[("c9", 1)]);
    let p = plan(&refs, &State::new(), &goal).expect("the short way to x leaves room for the rest");
    assert_eq!(p.steps.len(), 11);
    assert_eq!(&p.actions()[..2], ["s", "big"]);
}

#[test]
fn a_proposed_schema_has_its_reliability_learned_and_a_declared_one_is_trusted() {
    let mut schemas = ActionSchemas::default();
    schemas.declare(ActionSchema::new("known", &[], &[("done", 1)])).unwrap();
    schemas.propose(ActionSchema::new("guess", &[], &[("done", 1)])).unwrap();
    assert_eq!(schemas.get("known").unwrap().reliability(), 1.0);
    assert_eq!(schemas.get("guess").unwrap().reliability(), 0.5);
    let (before, after) = (State::new(), State::from([("done".to_string(), 1)]));
    schemas.observe("guess", &before, &after);
    assert!((schemas.get("guess").unwrap().reliability() - 2.0 / 3.0).abs() < 1e-6);
    schemas.observe("guess", &before, &before);
    assert_eq!(schemas.get("guess").unwrap().reliability(), 0.5);
    // What it needs and does stays as proposed.
    assert_eq!(schemas.get("guess").unwrap().effects, facts(&[("done", 1)]));
    // A declared schema is not replaced by a guess.
    assert!(schemas.propose(ActionSchema::new("known", &[], &[("other", 1)])).is_err());
}

#[test]
fn schema_learning_state_survives_a_restart() {
    let mut s = ActionSchemas::default();
    let st = |f: &[(&str, usize)]| -> State { f.iter().map(|(a, x)| (a.to_string(), *x)).collect() };
    // Seen twice: the clock ticked the first time only, so after two more observations
    // without it, the tick drops out of the effects (it followed less than half the times).
    s.observe("print", &st(&[("on", 1)]), &st(&[("on", 1), ("printed", 1), ("tick", 1)]));
    s.observe("print", &st(&[("on", 1)]), &st(&[("on", 1), ("printed", 1)]));
    // A pop-up stopped it twice though everything it needs held.
    s.worked("print", &st(&[("on", 1)]));
    s.blocked("print", &st(&[("on", 1), ("popup", 1)]));
    s.blocked("print", &st(&[("on", 1), ("popup", 1)]));
    assert_eq!(s.blocker("print", |_| true), Some(("popup".to_string(), 0)));

    // Stored and restored, as the node does across a restart.
    let schemas = postcard::to_allocvec(&s).unwrap();
    let learning = s.learning_bytes();
    let mut restored = ActionSchemas::decode(&schemas);
    restored.load_learning(&learning);
    assert_eq!(restored.blocker("print", |_| true), Some(("popup".to_string(), 0)), "what blocks it is remembered");

    // The effect counts carry on: one more observation without the tick drops it, as it does
    // on the node that never restarted.
    let mut never = s.clone();
    for e in [&mut never, &mut restored] {
        e.observe("print", &st(&[("on", 1)]), &st(&[("on", 1), ("printed", 1)]));
    }
    assert_eq!(restored.get("print").unwrap().effects, never.get("print").unwrap().effects);
    assert_eq!(never.get("print").unwrap().effects, facts(&[("printed", 1)]), "the tick dropped out");
    // Without the learning state (as before), the counts start again from the effects: the
    // tick stays, and what blocks printing is forgotten.
    let mut forgetful = ActionSchemas::decode(&schemas);
    forgetful.observe("print", &st(&[("on", 1)]), &st(&[("on", 1), ("printed", 1)]));
    assert_ne!(forgetful.get("print").unwrap().effects, never.get("print").unwrap().effects);
    assert_eq!(forgetful.blocker("print", |_| true), None);

    // Garbage changes nothing.
    let mut g = ActionSchemas::decode(&schemas);
    g.load_learning(&[0xff; 7]);
    assert_eq!(g.blocker("print", |_| true), None);
}

#[test]
fn schema_learning_state_is_stored_with_the_schemas() {
    let dir = std::env::temp_dir().join(format!("sigma-learning-{}.redb", std::process::id()));
    let _ = std::fs::remove_file(&dir);
    let store = crate::storage::FactorStore::open(&dir).unwrap();
    let mut e = SigmaEngine::new();
    let st = |f: &[(&str, usize)]| -> State { f.iter().map(|(a, x)| (a.to_string(), *x)).collect() };
    e.schemas.observe("print", &st(&[("on", 1)]), &st(&[("on", 1), ("printed", 1)]));
    e.schemas.worked("print", &st(&[("on", 1)]));
    e.schemas.blocked("print", &st(&[("on", 1), ("popup", 1)]));
    e.schemas.blocked("print", &st(&[("on", 1), ("popup", 1)]));
    store.save_memories(&e).unwrap();
    let mut back = SigmaEngine::new();
    store.restore_engine(&mut back).unwrap();
    assert_eq!(back.schemas.blocker("print", |_| true), Some(("popup".to_string(), 0)));
    drop(store);
    let _ = std::fs::remove_file(&dir);
}

#[test]
fn the_engine_can_plan_with_the_admissible_heuristic() {
    let mut e = SigmaEngine::new();
    for c in ["a", "b", "p"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
        e.set_evidence(c, 0).unwrap();
    }
    for s in shared_step() {
        e.register_predicate(&PredicateSchema::binary(&s.action, Action)).unwrap();
        e.declare_action_schema(s).unwrap();
    }
    assert_eq!(e.plan_for(&[("a", 1), ("b", 1)]).unwrap().actions().len(), 2);
    e.heuristic = Heuristic::Max;
    assert_eq!(e.plan_for(&[("a", 1), ("b", 1)]).unwrap().actions(), ["prep", "both"]);
}

#[test]
fn regression_refuses_a_sequence_whose_step_was_undone_before_it() {
    use crate::hierarchy::regress;
    // Shutting the door, then walking through it: the second step's need was undone by the
    // first, so the sequence can never be taken as a whole (it used to need nothing of the door).
    let shut = ActionSchema::new("shut", &[("door", 1)], &[("door", 0), ("quiet", 1)]);
    let through = ActionSchema::new("through", &[("door", 1)], &[("outside", 1)]);
    assert_eq!(regress(&[&shut, &through]), None);
    // Two steps that need the same atom held two ways, with nothing changing it between.
    let dark = ActionSchema::new("develop", &[("light", 0)], &[("photo", 1)]);
    let lit = ActionSchema::new("read", &[("light", 1)], &[("read", 1)]);
    assert_eq!(regress(&[&dark, &lit]), None);
    // With a step that changes it between, it is fine, and needs the first value.
    let on = ActionSchema::new("switch_on", &[], &[("light", 1)]);
    let (pre, eff) = regress(&[&dark, &on, &lit]).unwrap();
    assert_eq!(pre, facts(&[("light", 0)]));
    assert_eq!(eff, facts(&[("light", 1), ("photo", 1), ("read", 1)]));
    // And a step that needs what an earlier one brought about adds nothing.
    let (pre, _) = regress(&[&on, &lit]).unwrap();
    assert!(pre.is_empty());
}

/// Writing a note (open the editor, type, save) and sharing it (send a saved note).
fn note_engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for g in ["GoalNote", "GoalShare"] {
        e.register_predicate(&PredicateSchema::binary(g, Goal)).unwrap();
        e.set_evidence(g, 0).unwrap();
    }
    for c in ["EditorOpen", "NoteTyped"] {
        e.register_predicate(&PredicateSchema::binary(c, Context)).unwrap();
        e.set_evidence(c, 0).unwrap();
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
    e
}

#[test]
fn a_learned_skill_costs_what_its_steps_cost() {
    let mut e = note_engine();
    let goal = e.index["GoalNote"];
    let steps = ["OpenEditor", "TypeNote", "SaveNote"].map(String::from);
    assert_eq!(e.learn_skill_from_plan(goal, &steps).as_deref(), Some("achieve.GoalNote"));
    assert_eq!(e.learned_skill_cost("achieve.GoalNote"), Some(3.0));
    assert_eq!(e.learned_skill_cost("SendNote"), None);
    // Sharing a note takes the three steps and sending: 4, whether the plan uses the skill
    // or not (it used to cost 2 through the skill, as if writing a note were one step).
    let p = e.plan_for(&[("GoalShare", 1)]).unwrap();
    assert!((p.cost - 4.0).abs() < 1e-4, "{:?} costs {}", p.actions(), p.cost);
    // A nested skill costs what its own steps cost.
    let share = e.index["GoalShare"];
    let nested = ["achieve.GoalNote", "SendNote"].map(String::from);
    assert_eq!(e.learn_skill_from_plan(share, &nested).as_deref(), Some("achieve.GoalShare"));
    assert_eq!(e.learned_skill_cost("achieve.GoalShare"), Some(4.0));
}

/// Goal G, and a Danger context that opposes action A (as in `tests_substates`).
fn conflicted_engine(id: &NodeIdentity) -> SigmaEngine {
    let bin = |n: &str, r| PredicateSchema::binary(n, r);
    let mut engine = SigmaEngine::new();
    let want = crate::tests::signed(id, "want", vec![bin("G", Goal), bin("A", Action)], vec![1.0, 1.0, 1.0, 19.0]);
    engine.compile_skill(want).unwrap();
    let danger =
        crate::tests::signed(id, "danger", vec![bin("Danger", Context), bin("A", Action)], vec![1.0, 1.0, 9.0, 1.0]);
    engine.compile_skill(danger).unwrap();
    engine.register_predicate(&bin("Clock", Context)).unwrap();
    engine.set_evidence("Danger", 1).unwrap();
    engine.set_evidence("Clock", 0).unwrap();
    engine.push_goal("G");
    engine
}

#[test]
fn a_chunk_settles_the_conflict_it_was_learned_from() {
    let id = NodeIdentity::generate();
    let mut engine = conflicted_engine(&id);
    engine.chunk_author = Some(id.clone());
    let first = engine.cognitive_cycle();
    let imp = first.decision_impasse.unwrap();
    assert_eq!((imp.kind, imp.resolved), (ImpasseKind::Conflict, true));
    assert_eq!(first.selected_action.as_deref(), Some("A"));
    assert!(first.chunk.is_some(), "the settled conflict left a chunk");
    engine.take_motor_commands();
    // Time passes (so this is not the same decision again); the danger is still there.
    engine.set_evidence("Clock", 1).unwrap();
    let second = engine.cognitive_cycle();
    // The chunk (compiled at the start of this cycle) decides at once: no conflict, no
    // substate. It used to open the same conflict again every cycle.
    assert_eq!(second.decision_impasse, None, "{:?}", second.decision_impasse);
    assert_eq!(second.selected_action.as_deref(), Some("A"));
    assert!(engine.substates().is_empty());
}

#[test]
fn imagination_predicts_any_change_a_learned_model_says_an_action_makes() {
    let id = NodeIdentity::generate();
    let bin = |n: &str, r| PredicateSchema::binary(n, r);
    let mut engine = SigmaEngine::new();
    // G holds once the door is shut. Shut and Wave are both connected to G, neither favoured.
    let door = crate::tests::signed(&id, "door", vec![bin("Door", Context), bin("G", Goal)], vec![1.0, 9.0, 9.0, 1.0]);
    engine.compile_skill(door).unwrap();
    for a in ["Shut", "Wave"] {
        let habit = crate::tests::signed(&id, a, vec![bin("G", Goal), bin(a, Action)], vec![1.0; 4]);
        engine.compile_skill(habit).unwrap();
    }
    engine.set_evidence("Door", 1).unwrap();
    // A learned transition model: Shut leaves the door shut (0), whatever it was; anything else
    // leaves it as it is. Nothing models G directly.
    engine
        .models
        .transitions
        .insert(("Shut".into(), "Door".into()), vec![0.95, 0.05, 0.05, 0.95, 0.95, 0.05, 0.9, 0.1]);
    engine.push_goal("G");
    // Looking one step ahead nothing tells them apart; looking further, imagining Shut turns
    // the door to 0, a context change (to 0) that makes G likely. It used to imagine only
    // stacked goals turning true, so the substate never settled.
    let mut picked = None;
    for _ in 0..crate::substate::MAX_HORIZON {
        let out = engine.cognitive_cycle();
        if let Some(a) = out.selected_action {
            picked = Some(a);
            break;
        }
    }
    assert_eq!(picked.as_deref(), Some("Shut"));
}

/// Goal G and two actions the goal favours alike (a tie), of which A is the better step
/// (P(G | A) = 0.5, P(G | B) = 0.25).
fn tied_engine(id: &NodeIdentity) -> SigmaEngine {
    let bin = |n: &str, r| PredicateSchema::binary(n, r);
    let mut e = SigmaEngine::new();
    let a = crate::tests::signed(id, "a", vec![bin("A", Action), bin("G", Goal)], vec![1.0, 1.0, 1.0, 3.0]);
    let b = crate::tests::signed(id, "b", vec![bin("B", Action), bin("G", Goal)], vec![3.0, 1.0, 9.0, 3.0]);
    e.compile_skill(a).unwrap();
    e.compile_skill(b).unwrap();
    e
}

#[test]
fn a_chunk_tests_the_closed_world_facts_its_result_rests_on() {
    let id = NodeIdentity::generate();
    let bin = |n: &str, r| PredicateSchema::binary(n, r);
    let mut e = tied_engine(&id);
    // With the alarm on, A makes G unlikely; with it off, A changes nothing. The alarm is a
    // closed-world predicate: not being told it is on means it is off.
    let mut alarm = vec![1.0; 8];
    alarm[6] = 9.0; // Alarm = 1, A = 1, G = 0
    e.compile_skill(crate::tests::signed(
        &id,
        "alarm",
        vec![bin("Alarm", Context), bin("A", Action), bin("G", Goal)],
        alarm,
    ))
    .unwrap();
    e.set_predicate_options("Alarm", crate::program::PredicateOptions { closed_world: true, ..Default::default() })
        .unwrap();
    e.push_goal("G");
    let out = e.cognitive_cycle();
    let imp = out.decision_impasse.clone().unwrap();
    assert_eq!((imp.kind, imp.resolved), (ImpasseKind::Tie, true));
    assert_eq!(out.selected_action.as_deref(), Some("A"));
    // A is chosen only because the alarm is off: not knowing that, B would be. So the chunk
    // tests it (it used to leave it out, and fire with the alarm on too).
    let sub = out.substate.unwrap();
    assert_eq!(sub.dependencies, ["Alarm=0"]);
    let chunk = out.chunk.unwrap();
    assert!(format!("{:?}", chunk.body).contains("\"Alarm\""), "{chunk:?}");
}

#[test]
fn tracing_a_chunk_does_not_read_a_withheld_fact_from_a_memory() {
    let id = NodeIdentity::generate();
    let bin = |n: &str, r| PredicateSchema::binary(n, r);
    let mut e = SigmaEngine::new();
    // A and B are alike as far as skills go.
    for a in ["A", "B"] {
        e.compile_skill(crate::tests::signed(&id, a, vec![bin(a, Action), bin("G", Goal)], vec![1.0, 1.0, 1.0, 3.0]))
            .unwrap();
    }
    e.compile_skill(crate::tests::signed(&id, "light", vec![bin("Light", Context), bin("G", Goal)], vec![1.0; 4]))
        .unwrap();
    e.set_evidence("Light", 1).unwrap();
    // Backed-up utilities: B has paid off whatever the situation, A a little more, but only
    // with the light on.
    e.models.q_features.insert(("B".into(), String::new()), 2.0);
    e.models.q_features.insert(("A".into(), "Light=1".into()), 2.2);
    e.push_goal("G");
    let out = e.cognitive_cycle();
    let imp = out.decision_impasse.clone().unwrap();
    assert_eq!((imp.kind, imp.resolved), (ImpasseKind::Tie, true));
    assert_eq!(out.selected_action.as_deref(), Some("A"));
    // Without the light, A's utility is gone and B is chosen: the result rests on the light.
    // It used to read A's utility from the state with the light on even while the light was
    // withheld, and leave the light out of the chunk.
    assert_eq!(out.substate.unwrap().dependencies, ["Light=1"]);
}

#[test]
fn the_emotion_is_inferred_with_what_skills_say_about_appraisals() {
    use crate::appraisal::{appraisal_schema, SURPRISED};
    use crate::mind::{Appraisal, Emotion};
    let id = NodeIdentity::generate();
    let mut e = SigmaEngine::new();
    e.register_predicate(&PredicateSchema::binary("Threat", Context)).unwrap();
    // A threat is surprising.
    let surprised = appraisal_schema(SURPRISED).unwrap();
    let skill = crate::tests::signed(
        &id,
        "threat-surprises",
        vec![PredicateSchema::binary("Threat", Context), surprised],
        vec![1.0, 1.0, 1.0, 9.0],
    );
    e.compile_skill(skill).unwrap();
    e.rebuild_memory_factors();
    // Measured alone, the cycle is a little surprising: not enough for surprise.
    let measured = Appraisal { surprise: 0.3, ..Appraisal::default() };
    e.set_evidence("Threat", 0).unwrap();
    assert_eq!(e.appraise(measured.clone(), false).emotion, Emotion::Neutral);
    // With a threat in view, what Sigma knows about threats makes it surprise. The emotion used
    // to be worked out from the measures alone, in a graph of its own.
    e.set_evidence("Threat", 1).unwrap();
    assert_eq!(e.appraise(measured, false).emotion, Emotion::Surprise);
}
