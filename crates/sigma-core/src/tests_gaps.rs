//! What the harder benchmark worlds asked for: general schemas over a shared resource and over
//! kinds of argument, plans over what is out of view, told knowledge in plans, and trying an
//! action never taken.

use super::*;
use crate::lifted::generalize;
use crate::planner::{plan, plan_assuming, ActionSchemas, State};
use crate::told_plans::{norm, told_relations};
use std::collections::BTreeSet;
use PredicateRole::*;

fn state(facts: &[&str]) -> State {
    facts.iter().map(|a| (a.to_string(), 1)).collect()
}

fn fact(a: &str, x: usize) -> (String, usize) {
    (a.to_string(), x)
}

#[test]
fn an_effect_on_a_shared_resource_carries_over() {
    // Picking up takes the one free hand, whatever is picked up.
    let mut s = ActionSchemas::default();
    for (t, r) in [("cup", "hall"), ("book", "study")] {
        let before = state(&[&format!("at({r})"), &format!("in({t},{r})"), "free(hands)"]);
        let after = state(&[&format!("at({r})"), &format!("holding({t})")]);
        s.observe(&format!("pick({t},{r})"), &before, &after);
    }
    let g = generalize(s.iter());
    let pick = g.iter().find(|g| g.name == "pick" && g.kind.is_none()).expect("a general pick");
    assert!(pick.preconditions.contains(&fact("free(hands)", 1)));
    assert!(pick.effects.contains(&fact("free(hands)", 0)) && pick.effects.contains(&fact("holding(?1)", 1)));
    // A fixed object alone is still not enough: opening Notepad brings Notepad to the front.
    let mut d = ActionSchemas::default();
    d.observe("desktop.open(Notepad)", &State::new(), &state(&["desktop.app.notepad"]));
    d.observe("desktop.open(Paint)", &State::new(), &state(&["desktop.app.paint"]));
    assert!(generalize(d.iter()).is_empty());
}

/// Switching on: a lamp needs plugging in, a torch charging. Plugging in and charging are
/// seen to change things, so `plugged` and `charged` are not static; `lamp` and `torch` are.
fn devices() -> ActionSchemas {
    let mut s = ActionSchemas::default();
    for (d, kind, power) in [("lamp", "lamp", "plugged"), ("desk", "lamp", "plugged"), ("torch", "torch", "charged")] {
        let k = format!("{kind}({d})");
        let p = format!("{power}({d})");
        let verb = if power == "plugged" { "plug_in" } else { "charge" };
        s.observe(&format!("{verb}({d})"), &state(&[&k]), &state(&[&k, &p]));
        s.observe(&format!("switch_on({d})"), &state(&[&k, &p]), &state(&[&k, &p, &format!("on({d})")]));
    }
    s
}

#[test]
fn an_action_that_needs_different_things_by_kind_gets_a_schema_per_kind() {
    let g = generalize(devices().iter());
    let on: Vec<_> = g.iter().filter(|g| g.name == "switch_on").collect();
    let whole = on.iter().find(|g| g.kind.is_none()).expect("the schema of every kind");
    assert!(whole.preconditions.is_empty(), "nothing every kind needs: {:?}", whole.preconditions);
    let lamp = on.iter().find(|g| g.kind == Some(fact("lamp(?1)", 1))).expect("a schema for lamps");
    assert!(lamp.preconditions.contains(&fact("plugged(?1)", 1)));
    // One torch is enough to learn what torches need of themselves.
    let torch = on.iter().find(|g| g.kind == Some(fact("torch(?1)", 1))).expect("a schema for torches");
    assert!(torch.preconditions.contains(&fact("charged(?1)", 1)));
}

#[test]
fn a_new_device_is_planned_for_by_its_kind() {
    let mut e = SigmaEngine::new();
    for d in ["lamp", "desk", "torch", "floor"] {
        for f in ["lamp", "torch", "plugged", "charged", "on"] {
            e.register_predicate(&PredicateSchema::binary(&format!("{f}({d})"), Context)).unwrap();
        }
        for a in ["plug_in", "charge", "switch_on"] {
            e.register_predicate(&PredicateSchema::binary(&format!("{a}({d})"), Action)).unwrap();
        }
    }
    e.schemas = devices();
    for f in ["plugged", "charged", "on", "torch"] {
        e.set_evidence(&format!("{f}(floor)"), 0).unwrap();
    }
    e.set_evidence("lamp(floor)", 1).unwrap();
    let p = e.plan_for(&[("on(floor)", 1)]).expect("a plan for a lamp never seen");
    assert_eq!(p.actions(), ["plug_in(floor)", "switch_on(floor)"]);
}

/// A house of three rooms in a row, with a cup somewhere: going and picking up.
fn house() -> (SigmaEngine, Vec<ActionSchema>) {
    let mut e = SigmaEngine::new();
    let rooms = ["hall", "kitchen", "study"];
    let mut schemas = Vec::new();
    for r in rooms {
        e.register_predicate(&PredicateSchema::binary(&format!("at({r})"), Context)).unwrap();
        e.register_predicate(&PredicateSchema::binary(&format!("in(cup,{r})"), Context)).unwrap();
        e.register_predicate(&PredicateSchema::binary(&format!("pick(cup,{r})"), Action)).unwrap();
        schemas.push(ActionSchema::new(
            &format!("pick(cup,{r})"),
            &[(&format!("at({r})"), 1), (&format!("in(cup,{r})"), 1)],
            &[(&format!("in(cup,{r})"), 0), ("holding(cup)", 1)],
        ));
    }
    for (a, b) in [("hall", "kitchen"), ("kitchen", "hall"), ("kitchen", "study"), ("study", "kitchen")] {
        e.register_predicate(&PredicateSchema::binary(&format!("go({a},{b})"), Action)).unwrap();
        schemas.push(ActionSchema::new(
            &format!("go({a},{b})"),
            &[(&format!("at({a})"), 1)],
            &[(&format!("at({a})"), 0), (&format!("at({b})"), 1)],
        ));
    }
    e.register_predicate(&PredicateSchema::binary("holding(cup)", Context)).unwrap();
    for s in &schemas {
        e.declare_action_schema(s.clone()).unwrap();
    }
    (e, schemas)
}

#[test]
fn what_went_out_of_view_is_still_believed() {
    let (mut e, _) = house();
    e.set_evidence("in(cup,study)", 1).unwrap();
    e.out_of_view("in(cup,study)");
    assert_eq!(e.planning_state().get("in(cup,study)"), Some(&1), "the cup is still in the study");
    // Clearing evidence is not losing sight of something: it is no longer known.
    e.set_evidence("in(cup,hall)", 1).unwrap();
    e.clear_evidence("in(cup,hall)");
    assert_eq!(e.planning_state().get("in(cup,hall)"), None);
    // A belief fades after a while.
    for _ in 0..crate::planner::BELIEF_CYCLES {
        e.cognitive_cycle();
    }
    assert_eq!(e.planning_state().get("in(cup,study)"), None);
}

#[test]
fn a_plan_may_assume_what_is_out_of_view_but_never_its_goal() {
    let (_, schemas) = house();
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let start = state(&["at(hall)"]);
    let goal = [fact("holding(cup)", 1)];
    assert!(plan(&refs, &start, &goal).is_none(), "the cup is nowhere Sigma knows of");
    let unknown: BTreeSet<String> = ["in(cup,kitchen)", "in(cup,study)"].iter().map(|s| s.to_string()).collect();
    let p = plan_assuming(&refs, &start, &goal, &unknown, |_, _| true).expect("go and look");
    assert_eq!(p.actions(), ["go(hall,kitchen)", "pick(cup,kitchen)"], "the nearest place first");
    let held: BTreeSet<String> = ["holding(cup)".to_string()].into();
    assert!(plan_assuming(&refs, &start, &goal, &held, |_, _| true).is_none(), "a goal is not assumed");
}

#[test]
fn sigma_goes_to_look_for_what_it_cannot_see() {
    let (mut e, _) = house();
    // The cup is in the study; Sigma sees only the room it is in.
    let cup = "study";
    let mut at = "hall";
    let show = |e: &mut SigmaEngine, at: &str, holding: bool| {
        for r in ["hall", "kitchen", "study"] {
            e.set_evidence(&format!("at({r})"), usize::from(r == at)).unwrap();
            if r == at {
                e.set_evidence(&format!("in(cup,{r})"), usize::from(r == cup && !holding)).unwrap();
            } else {
                e.out_of_view(&format!("in(cup,{r})"));
            }
        }
        e.set_evidence("holding(cup)", usize::from(holding)).unwrap();
    };
    let mut holding = false;
    show(&mut e, at, holding);
    e.push_goal("holding(cup)");
    for _ in 0..8 {
        if holding {
            break;
        }
        e.cognitive_cycle();
        for a in e.take_motor_commands() {
            if let Some(to) = a.strip_prefix(&format!("go({at},")).and_then(|r| r.strip_suffix(')')) {
                at = ["hall", "kitchen", "study"].into_iter().find(|r| *r == to).unwrap();
            } else if a == format!("pick(cup,{at})") && at == cup {
                holding = true;
            }
        }
        show(&mut e, at, holding);
    }
    assert!(holding, "Sigma found the cup in the study");
}

#[test]
fn told_words_are_linked_to_what_they_stand_for() {
    assert_eq!(norm("the Sheets"), "sheet");
    assert_eq!(norm("glass"), "glass");
    let mut e = SigmaEngine::new();
    for (d, a) in [("memo", "editor"), ("photo", "paint"), ("budget", "sheets")] {
        e.register_predicate(&PredicateSchema::binary(&format!("fits({d},{a})"), Context)).unwrap();
        e.tell(&format!("The {d} opens in {a}.")).unwrap();
    }
    let relations = told_relations(e.told().facts());
    assert!(relations["open in"].contains(&("budget".to_string(), "sheet".to_string())), "{relations:?}");
    // Nothing seen yet: the words stand for nothing Sigma knows.
    assert!(!e.planning_state().contains_key("fits(budget,sheets)"));
    // Seen for two documents, so "opens in" is `fits`, and what was told of the budget holds.
    e.set_evidence("fits(memo,editor)", 1).unwrap();
    e.set_evidence("fits(photo,paint)", 1).unwrap();
    assert_eq!(e.planning_state().get("fits(budget,sheets)"), Some(&1));
    // What is seen wins over what is told.
    e.set_evidence("fits(budget,sheets)", 0).unwrap();
    assert!(!e.planning_state().contains_key("fits(budget,sheets)"));
}

#[test]
fn sigma_tries_an_action_it_never_took_when_nothing_else_leads_on() {
    let mut e = SigmaEngine::new();
    for a in ["at(hall)", "at(garage)", "unlocked(hall,garage)"] {
        e.register_predicate(&PredicateSchema::binary(a, Context)).unwrap();
    }
    for a in ["go(hall,garage)", "unlock(hall,garage)", "unlock(garage,hall)"] {
        e.register_predicate(&PredicateSchema::binary(a, Action)).unwrap();
    }
    e.declare_action_schema(ActionSchema::new(
        "go(hall,garage)",
        &[("at(hall)", 1), ("unlocked(hall,garage)", 1)],
        &[("at(hall)", 0), ("at(garage)", 1)],
    ))
    .unwrap();
    let mut world = state(&["at(hall)"]);
    let show = |e: &mut SigmaEngine, w: &State| {
        for a in ["at(hall)", "at(garage)", "unlocked(hall,garage)"] {
            e.set_evidence(a, w.get(a).copied().unwrap_or(0)).unwrap();
        }
    };
    show(&mut e, &world);
    e.push_goal("at(garage)");
    let mut taken = Vec::new();
    for _ in 0..4 {
        e.cognitive_cycle();
        for a in e.take_motor_commands() {
            match a.as_str() {
                "unlock(hall,garage)" => {
                    world.insert("unlocked(hall,garage)".into(), 1);
                }
                "go(hall,garage)" if world.contains_key("unlocked(hall,garage)") => {
                    world.remove("at(hall)");
                    world.insert("at(garage)".into(), 1);
                }
                _ => {}
            }
            taken.push(a);
        }
        show(&mut e, &world);
    }
    assert_eq!(taken, ["unlock(hall,garage)", "go(hall,garage)"]);
    assert!(e.schemas.get("unlock(hall,garage)").is_some(), "and learned what unlocking does");

    // Not when told not to explore.
    let mut quiet = SigmaEngine::new();
    quiet.explore = false;
    for a in ["at(hall)", "at(garage)", "unlocked(hall,garage)"] {
        quiet.register_predicate(&PredicateSchema::binary(a, Context)).unwrap();
    }
    quiet.register_predicate(&PredicateSchema::binary("unlock(hall,garage)", Action)).unwrap();
    quiet.set_evidence("at(hall)", 1).unwrap();
    quiet.push_goal("at(garage)");
    quiet.cognitive_cycle();
    assert!(quiet.take_motor_commands().is_empty());
}

#[test]
fn sigma_tries_a_new_action_once_its_thing_is_as_far_along_as_known_actions_bring_it() {
    let mut e = SigmaEngine::new();
    let atoms = ["saved(memo)", "printed(memo)", "sent(memo)", "running(mailer)"];
    for a in atoms {
        e.register_predicate(&PredicateSchema::binary(a, Context)).unwrap();
    }
    for a in ["save(memo)", "print(memo)", "send(memo)"] {
        e.register_predicate(&PredicateSchema::binary(a, Action)).unwrap();
    }
    // Saving and printing are known; sending was never shown, and no known action sends.
    e.declare_action_schema(ActionSchema::new("save(memo)", &[], &[("saved(memo)", 1)])).unwrap();
    e.declare_action_schema(ActionSchema::new("print(memo)", &[("saved(memo)", 1)], &[("printed(memo)", 1)])).unwrap();
    let mut world = state(&["running(mailer)"]);
    let show = |e: &mut SigmaEngine, w: &State| {
        for a in atoms {
            e.set_evidence(a, w.get(a).copied().unwrap_or(0)).unwrap();
        }
    };
    show(&mut e, &world);
    e.push_goal("sent(memo)");
    let mut taken = Vec::new();
    for _ in 0..4 {
        e.cognitive_cycle();
        for a in e.take_motor_commands() {
            match a.as_str() {
                "save(memo)" => {
                    world.insert("saved(memo)".into(), 1);
                }
                "send(memo)" if world.contains_key("saved(memo)") => {
                    world.insert("sent(memo)".into(), 1);
                }
                _ => {}
            }
            taken.push(a);
        }
        show(&mut e, &world);
    }
    // Printing needs the memo saved, so sending likely does too: save first, then try.
    assert_eq!(taken, ["save(memo)", "send(memo)"]);
    assert!(e.schemas.get("send(memo)").is_some(), "and learned what sending does");
}

#[test]
fn a_near_miss_narrows_down_what_one_case_needed() {
    // Sending the memo worked once, with the memo just saved, and the mail app and the printer
    // on from the start: as far as one case tells, only the saved memo was needed.
    let mut s = ActionSchemas::default();
    let before = state(&["saved(memo)", "running(mailer)", "on(printer)"]);
    let mut after = before.clone();
    after.insert("sent(memo)".into(), 1);
    s.observe_after_actions("send(memo)", &before, &after, &["saved(memo)".to_string()].into());
    let needs =
        |s: &ActionSchemas| crate::lifted::generalize_with(s.iter(), |a| s.supported(a))[0].preconditions.clone();
    assert_eq!(needs(&s), [fact("saved(?1)", 1)]);
    // Sending the letter then did nothing, with neither on: one of the two is needed after
    // all. It tries the printer first.
    let lacked = vec![fact("on(printer)", 1), fact("running(mailer)", 1)];
    s.near_miss("send(memo)", lacked, |_| true);
    assert_eq!(needs(&s), [fact("on(printer)", 1), fact("saved(?1)", 1)]);
    // With the printer on, it still did nothing: so it is the mail app.
    s.near_miss("send(memo)", vec![fact("running(mailer)", 1)], |_| true);
    assert_eq!(needs(&s), [fact("on(printer)", 1), fact("running(mailer)", 1), fact("saved(?1)", 1)]);
}
