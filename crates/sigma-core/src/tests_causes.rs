//! Causes and coincidences in what actions do (see [`crate::causes`]), as the engine learns
//! them by watching.

use super::*;
use PredicateRole::*;

fn see(e: &mut SigmaEngine, facts: &[(&str, usize)]) {
    for (f, x) in facts {
        let _ = e.register_predicate(&PredicateSchema::binary(f, Context));
        e.set_evidence(f, *x).unwrap();
    }
}

/// Watches `action` taken where `before` holds, leading to `after`.
fn watch(e: &mut SigmaEngine, action: &str, before: &[(&str, usize)], after: &[(&str, usize)]) {
    let _ = e.register_predicate(&PredicateSchema::binary(action, Action));
    see(e, before);
    let snapshot = e.snapshot();
    see(e, after);
    e.learn_action(action, &snapshot);
}

const CLOSED: &[(&str, usize)] =
    &[("window(notepad)", 0), ("front(notepad)", 0), ("saved(notepad)", 0), ("edited(notepad)", 0)];
const OPENED: &[(&str, usize)] =
    &[("window(notepad)", 1), ("front(notepad)", 1), ("saved(notepad)", 1), ("edited(notepad)", 0)];
/// Notepad open with unsaved changes, behind another window.
const EDITED_BEHIND: &[(&str, usize)] =
    &[("window(notepad)", 1), ("front(notepad)", 0), ("saved(notepad)", 0), ("edited(notepad)", 1)];
const EDITED_FRONT: &[(&str, usize)] =
    &[("window(notepad)", 1), ("front(notepad)", 1), ("saved(notepad)", 0), ("edited(notepad)", 1)];

/// Opening Notepad leaves a saved note when it starts it, and does nothing to unsaved changes
/// when it is open already. Sigma no longer opens it to save a note: it saves.
#[test]
fn an_effect_that_depends_on_the_situation_is_planned_with_only_there() {
    let mut e = SigmaEngine::new();
    for _ in 0..3 {
        watch(&mut e, "open(notepad)", CLOSED, OPENED);
    }
    watch(&mut e, "save(notepad)", EDITED_FRONT, OPENED);
    watch(&mut e, "save(notepad)", EDITED_BEHIND, OPENED);
    // Before: open(notepad) seems the cheaper way to a saved note.
    see(&mut e, EDITED_BEHIND);
    assert_eq!(e.plan_for(&[("saved(notepad)", 1)]).unwrap().actions(), vec!["open(notepad)"]);
    // Once seen to bring the edited window to the front without saving it.
    watch(&mut e, "open(notepad)", EDITED_BEHIND, EDITED_FRONT);
    let s = e.schemas.get("open(notepad)").unwrap();
    assert!(s.effects.contains(&("saved(notepad)".into(), 1)), "still something it does, at times: {s:?}");
    let conditions = e.schemas.conditions("open(notepad)");
    assert_eq!(conditions.get(&("saved(notepad)".into(), 1)), Some(&("edited(notepad)".into(), 0)));
    see(&mut e, EDITED_BEHIND);
    assert_eq!(e.plan_for(&[("saved(notepad)", 1)]).unwrap().actions(), vec!["save(notepad)"]);
    // Where Notepad is closed, opening it is still how to get a saved note.
    see(&mut e, CLOSED);
    assert_eq!(e.plan_for(&[("saved(notepad)", 1)]).unwrap().actions(), vec!["open(notepad)"]);
}

/// The first time WordPad was opened its window was open already, so the window opening was
/// no change. Once it keeps following, and never comes about otherwise, it is an effect.
#[test]
fn an_effect_hidden_the_first_time_is_learned_later() {
    let mut e = SigmaEngine::new();
    watch(&mut e, "open(wordpad)", &[("window(wordpad)", 1), ("front(wordpad)", 0)], &[("front(wordpad)", 1)]);
    let effect = ("window(wordpad)".to_string(), 1);
    assert!(!e.schemas.get("open(wordpad)").unwrap().effects.contains(&effect));
    for _ in 0..2 {
        // Something else, where WordPad's window could have opened and did not.
        watch(&mut e, "open(paint)", &[("window(wordpad)", 0), ("front(paint)", 0)], &[("front(paint)", 1)]);
        watch(
            &mut e,
            "open(wordpad)",
            &[("window(wordpad)", 0), ("front(wordpad)", 0)],
            &[("window(wordpad)", 1), ("front(wordpad)", 1)],
        );
    }
    assert!(e.schemas.get("open(wordpad)").unwrap().effects.contains(&effect));
}

/// A clock ticks whatever Sigma does: however often it ticked right after an action, the tick
/// is no effect of it.
#[test]
fn what_happens_whatever_sigma_does_is_no_effect() {
    let mut e = SigmaEngine::new();
    watch(&mut e, "open(paint)", &[("front(paint)", 0), ("tick(clock)", 1)], &[("front(paint)", 1)]);
    for i in 0..12 {
        let tick = i % 2;
        watch(
            &mut e,
            "type(memo)",
            &[("typed(memo)", 0), ("tick(clock)", 0)],
            &[("typed(memo)", 1), ("tick(clock)", tick)],
        );
        watch(
            &mut e,
            "open(paint)",
            &[("front(paint)", 0), ("tick(clock)", 0)],
            &[("front(paint)", 1), ("tick(clock)", tick)],
        );
    }
    let s = e.schemas.get("open(paint)").unwrap();
    assert!(!s.effects.contains(&("tick(clock)".into(), 1)), "{s:?}");
}

/// Bringing Sheets to the front takes WordPad out of it: the action did that, it is not
/// something that happens to a window on its own after a while.
#[test]
fn one_thing_taking_anothers_place_is_no_process() {
    let mut w = world::WorldModel::default();
    let state = |facts: &[&str]| -> planner::State { facts.iter().map(|f| (f.to_string(), 1)).collect() };
    for _ in 0..3 {
        let before = state(&["window(sheets)", "window(wordpad)", "front(wordpad)"]);
        let after = state(&["window(sheets)", "window(wordpad)", "front(sheets)"]);
        let not_done = w.observe("open(sheets)", &before, &after);
        assert!(!not_done.contains("front(wordpad)"), "the action's doing");
    }
    assert!(w.processes().is_empty(), "{:?}", w.processes());
}
