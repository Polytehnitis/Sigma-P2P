//! Seeing while acting: what Sigma learns from what it sees right after each action.

use super::*;
use crate::desktop::{DesktopAction, Key};
use PredicateRole::*;

fn see(e: &mut SigmaEngine, facts: &[(&str, usize)]) {
    for (f, x) in facts {
        let _ = e.register_predicate(&PredicateSchema::binary(f, Context));
        e.set_evidence(f, *x).unwrap();
    }
}

fn action(e: &mut SigmaEngine, a: &str) {
    e.register_predicate(&PredicateSchema::binary(a, Action)).unwrap();
}

#[test]
fn typing_and_keys_go_to_a_named_app() {
    for (name, parsed) in [
        (
            "desktop.key_in(notepad,ctrl+s)",
            DesktopAction::KeyIn { app: "notepad".into(), keys: vec![Key::Ctrl, Key::Char('s')] },
        ),
        (
            "desktop.type_in(notepad,hello, world)",
            DesktopAction::TypeIn { app: "notepad".into(), text: "hello, world".into() },
        ),
    ] {
        let a = DesktopAction::parse(name).unwrap().unwrap();
        assert_eq!(a, parsed);
        assert_eq!(a.to_string(), name, "parsing the name gives the same action back");
        assert!(a.needs_confirmation());
    }
    assert!(DesktopAction::parse("desktop.key_in(notepad)").unwrap().is_err());
    assert!(DesktopAction::parse("desktop.type_in(,hello)").unwrap().is_err());
    assert_eq!(
        DesktopAction::parse("desktop.key_in(notepad,ctrl+s)").unwrap().unwrap().describe(),
        "press ctrl+s in notepad"
    );
}

/// A window seen for the first time after an action is something the action brought about,
/// not something that was always there.
#[test]
fn a_fact_first_seen_after_an_action_is_its_effect() {
    let mut e = SigmaEngine::new();
    action(&mut e, "desktop.open(notepad)");
    see(&mut e, &[("desktop.window(paint)", 1)]);
    let before = e.snapshot();
    see(&mut e, &[("desktop.window(notepad)", 1)]);
    e.learn_action("desktop.open(notepad)", &before);
    let s = e.schemas.get("desktop.open(notepad)").expect("a schema learned");
    assert_eq!(s.effects, vec![("desktop.window(notepad)".to_string(), 1)]);
}

/// A percept about a moment (the screen just changed) is no state for a plan.
#[test]
fn a_momentary_percept_is_not_part_of_a_plan() {
    let mut e = SigmaEngine::new();
    action(&mut e, "desktop.open(notepad)");
    see(&mut e, &[("desktop.window(notepad)", 0), ("desktop.screen_changed", 1)]);
    let options = PredicateOptions { persistent: false, ..Default::default() };
    e.set_predicate_options("desktop.screen_changed", options).unwrap();
    let before = e.snapshot();
    see(&mut e, &[("desktop.window(notepad)", 1), ("desktop.screen_changed", 1)]);
    e.learn_action("desktop.open(notepad)", &before);
    let s = e.schemas.get("desktop.open(notepad)").unwrap();
    assert!(s.preconditions.iter().chain(&s.effects).all(|(a, _)| a != "desktop.screen_changed"), "{s:?}");
}

/// Two goals that pull apart: putting Paint in front, then opening Notepad, hides Paint. The
/// goal Sigma reached is watched, and seen undone it is open again.
#[test]
fn a_goal_seen_undone_is_open_again() {
    let mut e = SigmaEngine::new();
    see(&mut e, &[("front(paint)", 0), ("window(notepad)", 0)]);
    e.push_goal("front(paint)");
    e.push_goal("window(notepad)");
    see(&mut e, &[("front(paint)", 1)]);
    assert_eq!(e.pop_satisfied_goals(), vec!["front(paint)".to_string()]);
    assert_eq!(e.goal_stack, vec!["window(notepad)".to_string()]);
    see(&mut e, &[("window(notepad)", 1), ("front(paint)", 0)]);
    assert_eq!(e.pop_satisfied_goals(), vec!["window(notepad)".to_string()]);
    assert_eq!(e.goal_stack, vec!["front(paint)".to_string()], "reached once, then undone");
    see(&mut e, &[("front(paint)", 1)]);
    e.pop_satisfied_goals();
    assert!(e.goal_stack.is_empty());
    // Once the request is done, nothing is watched any more.
    see(&mut e, &[("front(paint)", 0)]);
    e.pop_satisfied_goals();
    assert!(e.goal_stack.is_empty());
}

/// A pop-up in front stops every `open`. Once two opens fail with it there, and never with it
/// gone, Sigma plans to dismiss it first.
#[test]
fn what_blocks_an_action_is_cleared_first() {
    let mut e = SigmaEngine::new();
    for a in ["open(notepad)", "open(paint)", "open(calc)", "dismiss(popup)"] {
        action(&mut e, a);
    }
    let names = ["window(notepad)", "window(paint)", "window(calc)", "shows(popup)"];
    let state = |e: &mut SigmaEngine, on: &[&str]| {
        let facts: Vec<(&str, usize)> = names.iter().map(|n| (*n, usize::from(on.contains(n)))).collect();
        see(e, &facts);
    };
    let step = |e: &mut SigmaEngine, a: &str, from: &[&str], to: &[&str]| {
        state(e, from);
        let before = e.snapshot();
        state(e, to);
        e.learn_action(a, &before);
    };
    // Seen working.
    step(&mut e, "open(notepad)", &[], &["window(notepad)"]);
    step(&mut e, "open(paint)", &[], &["window(paint)"]);
    step(&mut e, "dismiss(popup)", &["shows(popup)"], &[]);
    state(&mut e, &["shows(popup)"]);
    let plan = |e: &SigmaEngine| e.plan_for(&[("window(calc)", 1)]).map(|p| p.steps.len());
    assert_eq!(plan(&e), Some(1), "not yet known to be in the way");
    // Seen failing with the pop-up up.
    step(&mut e, "open(notepad)", &["shows(popup)"], &["shows(popup)"]);
    step(&mut e, "open(paint)", &["shows(popup)"], &["shows(popup)"]);
    state(&mut e, &["shows(popup)"]);
    let p = e.plan_for(&[("window(calc)", 1)]).expect("a plan");
    let steps: Vec<&str> = p.steps.iter().map(|s| s.action.as_str()).collect();
    assert_eq!(steps, ["dismiss(popup)", "open(calc)"]);
    // With it gone, nothing to clear.
    state(&mut e, &[]);
    assert_eq!(plan(&e), Some(1));
}

/// A desktop action the user asked for is one Sigma then has, to plan with later.
#[test]
fn a_requested_action_becomes_one_sigma_has() {
    let mut e = SigmaEngine::new();
    e.take_requested_action("desktop.open(notepad)").unwrap();
    assert!(e.working_memory().iter().all(|(n, _)| n != "desktop.open(notepad)"));
    assert!(e.posterior("desktop.open(notepad)").is_some());
}
