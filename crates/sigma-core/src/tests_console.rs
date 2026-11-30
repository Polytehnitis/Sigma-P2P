//! The interactive console and `explain`.

use super::*;
use crate::console::Console;
use crate::tests::signed;
use PredicateRole::*;

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

/// Stay dry: an umbrella when it rains, sunglasses when it does not.
fn weather(id: &NodeIdentity) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    e.compile_skill(signed(
        id,
        "umbrella-when-rain",
        vec![bin("GoalDry", Goal), bin("Rain", Context), bin("Umbrella", Action)],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 1.0, 9.0],
    ))
    .unwrap();
    e.compile_skill(signed(
        id,
        "shades-when-dry",
        vec![bin("GoalDry", Goal), bin("Rain", Context), bin("Shades", Action)],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 9.0, 1.0, 0.2],
    ))
    .unwrap();
    e.push_goal("GoalDry");
    e
}

#[test]
fn explain_splits_an_actions_belief_into_its_reasons() {
    let id = NodeIdentity::generate();
    let mut e = weather(&id);
    e.set_evidence("Rain", 1).unwrap();
    let why = e.explain("Umbrella").unwrap();
    assert_eq!(why.goal.as_deref(), Some("GoalDry"));
    assert!(why.linked && why.posterior > 0.8);
    let r = &why.reasons[0];
    assert_eq!(r.source, "umbrella-when-rain");
    assert!((r.log_odds - 9f32.ln()).abs() < 0.05, "{}", r.log_odds);
    assert!(r.reads.contains(&("Rain".into(), Some(1))) && r.reads.contains(&("GoalDry".into(), Some(1))));
    // Against: shades in the rain.
    let against = e.explain("Shades").unwrap();
    assert!(against.reasons[0].log_odds < 0.0 && against.posterior < 0.2);
    assert!(why.to_text().contains("for     umbrella-when-rain [GoalDry=1, Rain=1]"), "{}", why.to_text());
    // Preferences show up too.
    e.add_preference(Preference::new("Umbrella", PreferenceKind::Better { other: "Shades".into() })).unwrap();
    assert_eq!(e.explain("Shades").unwrap().preferences.len(), 1);
    assert!(e.explain("Rain").is_none(), "not an action");
}

#[test]
fn the_console_runs_cycles_and_inspects_the_engine() {
    let id = NodeIdentity::generate();
    let mut e = weather(&id);
    let mut c = Console::new();
    assert!(c.execute(&mut e, "help").contains("explain [ACTION]"));
    assert_eq!(c.execute(&mut e, "set Rain 1"), "Rain = 1\n");
    assert_eq!(c.execute(&mut e, "wm"), "Rain = 1\n");
    c.execute(&mut e, "watch 2");
    let out = c.execute(&mut e, "run");
    assert!(out.contains("    1: O: Umbrella"), "{out}");
    assert!(out.contains("motor: Umbrella"), "{out}");
    assert!(c.execute(&mut e, "candidates").starts_with("* Umbrella"));
    assert!(c.execute(&mut e, "explain").starts_with("Umbrella for GoalDry"));
    assert!(c.execute(&mut e, "episodes 1").contains("-> Umbrella"));
    assert!(c.execute(&mut e, "stats").contains("cycles 1  skills 2"));
    assert_eq!(c.execute(&mut e, "reward 1"), "rewarded 1\n");
    assert_eq!(c.execute(&mut e, "goals"), "GoalDry\n");
    assert_eq!(c.execute(&mut e, "pop"), "popped GoalDry\n");
    assert!(c.execute(&mut e, "run 3").contains("no goal: stopped"));
    assert!(c.execute(&mut e, "frobnicate").contains("unknown command"));
    assert!(c.execute(&mut e, "set Rain").starts_with("usage"));
    assert!(c.execute(&mut e, "set Nope 1").starts_with("error"));
}
