//! General action models: learned across ground actions of one name, used for new arguments.

use super::*;
use crate::lifted::{generalize, generalize_with, split_call, GeneralSchema};
use crate::planner::State;
use PredicateRole::*;

fn state(facts: &[&str]) -> State {
    facts.iter().map(|a| (a.to_string(), 1)).collect()
}

fn fact(a: &str, x: usize) -> (String, usize) {
    (a.to_string(), x)
}

#[test]
fn an_action_name_splits_into_its_name_and_arguments() {
    assert_eq!(split_call("load(memo,editor)"), Some(("load", vec!["memo", "editor"])));
    assert_eq!(split_call("go(hall, kitchen)"), Some(("go", vec!["hall", "kitchen"])));
    assert_eq!(split_call("desktop.open(Notepad)"), Some(("desktop.open", vec!["Notepad"])));
    for plain in ["SwitchPower", "f()", "(x)", "f(g(x))", "f(x"] {
        assert_eq!(split_call(plain), None, "{plain}");
    }
}

/// Schemas learned by watching `load` twice, with a different app open by chance each time.
fn watched_loads() -> ActionSchemas {
    let mut s = ActionSchemas::default();
    let before = state(&["running(editor)", "running(paint)", "fits(memo,editor)", "fits(photo,paint)"]);
    let mut after = before.clone();
    after.insert("loaded(memo)".into(), 1);
    s.observe("load(memo,editor)", &before, &after);
    let before = state(&["running(paint)", "running(mailer)", "fits(memo,editor)", "fits(photo,paint)"]);
    let mut after = before.clone();
    after.insert("loaded(photo)".into(), 1);
    s.observe("load(photo,paint)", &before, &after);
    s
}

#[test]
fn what_every_case_shares_is_what_the_action_needs() {
    let s = watched_loads();
    // Each ground schema, seen once, still holds everything that happened to be true.
    assert_eq!(s.get("load(memo,editor)").unwrap().preconditions.len(), 4);
    let general = generalize(s.iter());
    assert_eq!(general.len(), 1);
    let g = &general[0];
    assert_eq!((g.name.as_str(), g.arity), ("load", 2));
    // The app it loads into must be running and the document must fit it. Which other apps
    // were open was chance. The static facts about fixed objects held both times and stay.
    assert!(g.preconditions.contains(&fact("running(?2)", 1)));
    assert!(g.preconditions.contains(&fact("fits(?1,?2)", 1)));
    assert!(!g.preconditions.iter().any(|(a, _)| a.starts_with("running(") && !a.contains('?')));
    assert_eq!(g.effects, [fact("loaded(?1)", 1)]);
    assert_eq!((g.trials, g.successes), (2, 2));
    assert_eq!(g.groundings, ["load(memo,editor)", "load(photo,paint)"]);

    // Put to use for a document and app never seen.
    let budget = g.instantiate("load(budget,sheets)").unwrap();
    assert!(budget.preconditions.contains(&fact("running(sheets)", 1)));
    assert!(budget.preconditions.contains(&fact("fits(budget,sheets)", 1)));
    assert_eq!(budget.effects, [fact("loaded(budget)", 1)]);
    assert!(!budget.declared);
    // Another name or another number of arguments is not this action.
    assert!(g.instantiate("unload(budget,sheets)").is_none());
    assert!(g.instantiate("load(budget)").is_none());
}

#[test]
fn one_case_or_a_fixed_effect_is_not_generalized() {
    // One ground action is not enough to tell its arguments from chance.
    let mut s = ActionSchemas::default();
    s.observe("edit(memo)", &state(&["loaded(memo)"]), &state(&["loaded(memo)", "edited(memo)"]));
    assert!(generalize(s.iter()).is_empty());
    // An effect about a fixed object cannot carry over: opening Notepad brings Notepad to
    // the front, opening Paint brings Paint, and nothing is said of opening Chrome.
    s.observe("desktop.open(Notepad)", &State::new(), &state(&["desktop.app.notepad"]));
    s.observe("desktop.open(Paint)", &State::new(), &state(&["desktop.app.paint"]));
    assert!(generalize(s.iter()).is_empty());
    // Declared schemas are the host's word for one action, and not generalized either.
    let mut d = ActionSchemas::default();
    d.declare(ActionSchema::new("edit(memo)", &[("loaded(memo)", 1)], &[("edited(memo)", 1)])).unwrap();
    d.declare(ActionSchema::new("edit(note)", &[("loaded(note)", 1)], &[("edited(note)", 1)])).unwrap();
    assert!(generalize(d.iter()).is_empty());
}

#[test]
fn an_unbound_variable_has_no_instance() {
    let g = GeneralSchema {
        name: "go".into(),
        arity: 1,
        preconditions: vec![fact("at(?2)", 1)],
        effects: vec![fact("at(?1)", 1)],
        groundings: vec![],
        kind: None,
        trials: 0,
        successes: 0,
    };
    assert!(g.instantiate("go(hall)").is_none());
}

/// An office engine that knows every atom and action, and has watched `load` twice.
fn office() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for a in ["editor", "paint", "mailer", "sheets"] {
        e.register_predicate(&PredicateSchema::binary(&format!("running({a})"), Context)).unwrap();
        e.register_predicate(&PredicateSchema::binary(&format!("open({a})"), Action)).unwrap();
    }
    for (d, a) in [("memo", "editor"), ("photo", "paint"), ("budget", "sheets")] {
        e.register_predicate(&PredicateSchema::binary(&format!("fits({d},{a})"), Context)).unwrap();
        e.register_predicate(&PredicateSchema::binary(&format!("loaded({d})"), Context)).unwrap();
        e.register_predicate(&PredicateSchema::binary(&format!("load({d},{a})"), Action)).unwrap();
    }
    e.schemas = watched_loads();
    for a in ["running(editor)", "running(paint)", "running(mailer)", "running(sheets)", "loaded(budget)"] {
        e.set_evidence(a, 0).unwrap();
    }
    e.set_evidence("fits(memo,editor)", 1).unwrap();
    e.set_evidence("fits(photo,paint)", 1).unwrap();
    e.set_evidence("fits(budget,sheets)", 1).unwrap();
    // Opening an app: declared, so the plan can start it.
    for a in ["editor", "paint", "mailer", "sheets"] {
        e.declare_action_schema(ActionSchema::new(&format!("open({a})"), &[], &[(&format!("running({a})"), 1)]))
            .unwrap();
    }
    e
}

#[test]
fn sigma_plans_with_a_general_schema_for_an_action_it_never_took() {
    let e = office();
    let p = e.plan_for(&[("loaded(budget)", 1)]).expect("a plan through the general schema");
    assert_eq!(p.actions(), ["open(sheets)", "load(budget,sheets)"]);

    let mut ground = office();
    ground.ground_schemas_only = true;
    assert!(ground.plan_for(&[("loaded(budget)", 1)]).is_none(), "no schema of its own, no plan");
}

#[test]
fn a_learned_schema_takes_the_general_preconditions_and_keeps_its_effects() {
    let mut e = office();
    // load(memo,editor) was seen with paint open too; on its own it would need paint open.
    e.set_evidence("running(editor)", 1).unwrap();
    let p = e.plan_for(&[("loaded(memo)", 1)]).expect("no need to open paint");
    assert_eq!(p.actions(), ["load(memo,editor)"]);
    let mut ground = office();
    ground.ground_schemas_only = true;
    ground.set_evidence("running(editor)", 1).unwrap();
    assert_eq!(ground.plan_for(&[("loaded(memo)", 1)]).unwrap().actions(), ["open(paint)", "load(memo,editor)"]);
}

#[test]
fn a_declared_schema_is_never_overridden() {
    let mut e = office();
    // The host says loading the budget also needs the mail app, whatever was learned.
    e.declare_action_schema(ActionSchema::new(
        "load(budget,sheets)",
        &[("running(sheets)", 1), ("running(mailer)", 1)],
        &[("loaded(budget)", 1)],
    ))
    .unwrap();
    let p = e.plan_for(&[("loaded(budget)", 1)]).unwrap();
    assert_eq!(p.steps.len(), 3);
    assert!(p.actions().contains(&"open(mailer)"));
}

#[test]
fn one_case_carries_over_what_an_earlier_action_brought_about() {
    // Printing the memo was seen once: the printer had just been switched on, and the logo
    // happened to be loaded.
    let mut s = ActionSchemas::default();
    let before = state(&["on(printer)", "saved(memo)", "loaded(logo)"]);
    let mut after = before.clone();
    after.insert("printed(memo)".into(), 1);
    s.observe_after_actions("print(memo)", &before, &after, &["on(printer)".to_string()].into());
    assert!(generalize(s.iter()).is_empty(), "without knowing what was brought about, one case is not enough");
    let general = generalize_with(s.iter(), |a| s.supported(a));
    assert_eq!(general.len(), 1);
    let g = &general[0];
    assert_eq!(g.preconditions, [fact("on(printer)", 1), fact("saved(?1)", 1)], "the logo was chance");
    assert_eq!(g.effects, [fact("printed(?1)", 1)]);
    // What a single case says of a fixed object only counts when an action brought it about.
    let mut chance = ActionSchemas::default();
    chance.observe("print(memo)", &before, &after);
    let g = &generalize_with(chance.iter(), |a| chance.supported(a))[0];
    assert_eq!(g.preconditions, [fact("saved(?1)", 1)]);
}

#[test]
fn sigma_learns_from_one_demonstration_what_an_action_needs() {
    let mut e = SigmaEngine::new();
    for d in ["memo", "note"] {
        e.register_predicate(&PredicateSchema::binary(&format!("printed({d})"), Context)).unwrap();
        e.register_predicate(&PredicateSchema::binary(&format!("print({d})"), Action)).unwrap();
        e.set_evidence(&format!("printed({d})"), 0).unwrap();
    }
    e.register_predicate(&PredicateSchema::binary("on(printer)", Context)).unwrap();
    e.register_predicate(&PredicateSchema::binary("power_on(printer)", Action)).unwrap();
    e.register_predicate(&PredicateSchema::binary("tidy(desk)", Context)).unwrap();
    e.set_evidence("on(printer)", 0).unwrap();
    e.set_evidence("tidy(desk)", 1).unwrap();
    // The teacher switches the printer on, then prints the memo, once.
    let before = e.snapshot();
    e.set_evidence("on(printer)", 1).unwrap();
    e.learn_action("power_on(printer)", &before);
    let before = e.snapshot();
    e.set_evidence("printed(memo)", 1).unwrap();
    e.learn_action("print(memo)", &before);
    // Later the printer is off and the desk is a mess: printing the note needs the printer
    // on again, and not a tidy desk.
    e.set_evidence("on(printer)", 0).unwrap();
    e.set_evidence("tidy(desk)", 0).unwrap();
    let p = e.plan_for(&[("printed(note)", 1)]).expect("a plan from one demonstration");
    assert_eq!(p.actions(), ["power_on(printer)", "print(note)"]);
}
