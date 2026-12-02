//! The world model: what everyday things are like, laws, processes, and planning with them.

use super::*;
use crate::planner::{plan_in, ActionSchema, State};
use crate::world::{self, has_property, knows, Dynamics, Law, Process, WorldModel, WAIT};
use std::collections::BTreeSet;

fn state(facts: &[&str]) -> State {
    facts.iter().map(|f| (f.to_string(), 1)).collect()
}

#[test]
fn everyday_things_have_properties_through_their_kinds() {
    // Listed in the table.
    assert_eq!(has_property("cup", "fragile"), Some(true));
    assert_eq!(has_property("milk", "liquid"), Some(true));
    assert_eq!(has_property("scissors", "sharp"), Some(true));
    // Not listed: from the nearest kind above them in WordNet.
    assert_eq!(has_property("wineglass", "fragile"), Some(true), "a wineglass is a glass");
    assert_eq!(has_property("wine", "liquid"), Some(true), "wine is a beverage");
    assert_eq!(has_property("chisel", "sharp"), Some(true), "a chisel is an edge tool");
    assert_eq!(has_property("sofa", "heavy"), Some(true), "a sofa is furniture");
    // A mug's first senses are a fool and a face; the one that is a thing to drink from counts.
    assert_eq!(has_property("mug", "fragile"), Some(true));
    // A nearer kind takes a property back.
    assert_eq!(has_property("candle", "electric"), Some(false));
    assert_eq!(has_property("lamp", "electric"), Some(true));
    // Nothing known, or nothing said.
    assert_eq!(has_property("pillow", "fragile"), None);
    assert!(world::properties("zzxq").is_empty());
    // Digits and underscores in a host's names.
    assert_eq!(has_property("cup2", "fragile"), Some(true));
    assert_eq!(has_property("light_bulb", "fragile"), Some(true));
}

#[test]
fn atoms_about_kinds_and_properties() {
    assert_eq!(knows("fragile(vase)"), Some(true));
    assert_eq!(knows("fragile(pillow)"), Some(false));
    assert_eq!(knows("container(mug)"), Some(true));
    assert_eq!(knows("lamp(lamp1)"), Some(true));
    assert_eq!(knows("animal(dog)"), Some(true));
    assert_eq!(knows("animal(kettle)"), Some(false));
    // Not about a kind or property: nothing known.
    assert_eq!(knows("loaded(memo)"), None);
    assert_eq!(knows("in(cup,kitchen)"), None);
    assert_eq!(knows("printed"), None);
}

#[test]
fn laws_are_read_and_derive_where_things_are() {
    let law = Law::parse("within(?x,?r) :- inside(?x,?c), within(?c,?r).").expect("a law");
    assert_eq!(law.head.0, "within(?x,?r)");
    assert_eq!(law.body.len(), 2);
    assert!(Law::parse("within(?x,?r) :- inside(?x,?c).").is_none(), "?r is bound by nothing");
    assert!(Law::parse("no law here").is_none());

    let d = WorldModel::default().dynamics();
    // A ring in a box in a crate in the hall is in the hall; what Sigma holds is where it is.
    let mut s = state(&["inside(ring,box)", "inside(box,crate)", "in(crate,hall)", "holding(cup)", "at(study)"]);
    d.close(&mut s);
    for f in ["within(ring,hall)", "within(box,hall)", "within(crate,hall)", "within(cup,study)"] {
        assert!(s.contains_key(f), "{f}");
    }
    // Derived facts are recomputed, not kept: the crate moves, and the ring with it.
    s.remove("in(crate,hall)");
    s.insert("in(crate,garage)".into(), 1);
    d.close(&mut s);
    assert!(s.contains_key("within(ring,garage)") && !s.contains_key("within(ring,hall)"));
    assert!(d.derived("within(x,y)") && !d.derived("inside(x,y)") && !d.derived("within(x)"));
}

fn kettle() -> Dynamics {
    let f = |a: &str| (a.to_string(), 1);
    Dynamics {
        laws: Vec::new(),
        processes: vec![Process { conditions: vec![f("on(?1)"), f("full(?1)")], effect: f("boiled(?1)"), duration: 3 }],
    }
}

#[test]
fn processes_take_their_time() {
    let d = kettle();
    let mut s = state(&["full(kettle)"]);
    // Switched on: the process starts, and boils three steps later, whatever else happens.
    let mut next = s.clone();
    next.insert("on(kettle)".into(), 1);
    s = d.advance(&s, next);
    for step in 1..=3 {
        assert!(!s.contains_key("boiled(kettle)"), "not yet after {step} steps");
        let mut next = s.clone();
        next.insert(format!("other{step}"), 1);
        s = d.advance(&s, next);
    }
    assert!(s.contains_key("boiled(kettle)"));
    // Switched off half way: it starts again from the beginning.
    let mut s = d.advance(&state(&["full(pot)"]), state(&["full(pot)", "on(pot)"]));
    s = d.advance(&s.clone(), s);
    let off = d.advance(&s, state(&["full(pot)"]));
    let mut s = d.advance(&off, state(&["full(pot)", "on(pot)"]));
    for _ in 0..2 {
        s = d.advance(&s.clone(), s);
    }
    assert!(!s.contains_key("boiled(pot)"));
    s = d.advance(&s.clone(), s);
    assert!(s.contains_key("boiled(pot)"));
}

#[test]
fn a_plan_lets_time_pass_and_does_something_else_meanwhile() {
    let d = kettle();
    let schemas = [
        ActionSchema::new("fill(kettle)", &[], &[("full(kettle)", 1)]),
        ActionSchema::new("switch_on(kettle)", &[("full(kettle)", 1)], &[("on(kettle)", 1)]),
        ActionSchema::new("add_teabag(cup)", &[], &[("teabag(cup)", 1)]),
        ActionSchema::new("pour(kettle,cup)", &[("boiled(kettle)", 1), ("teabag(cup)", 1)], &[("tea(cup)", 1)]),
        ActionSchema::new(WAIT, &[], &[]),
    ];
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let goal = [("tea(cup)".to_string(), 1)];
    let p = plan_in(&refs, &State::new(), &goal, &BTreeSet::new(), &d, |_, _| true).expect("a plan");
    // The kettle goes on before the teabag goes in, which is done while it heats.
    assert_eq!(
        p.actions(),
        ["fill(kettle)", "switch_on(kettle)", "add_teabag(cup)", WAIT, WAIT, "pour(kettle,cup)"],
        "{:?}",
        p.actions()
    );
    // Without the process, nothing boils.
    assert!(plan_in(&refs, &State::new(), &goal, &BTreeSet::new(), &Dynamics::default(), |_, _| true).is_none());
}

/// Runs the kettle: fill, switch on, then `wait` until it boils, telling `w` each step.
fn boil_once(w: &mut WorldModel, d: &Dynamics, kettle: &str) {
    let mut s = State::new();
    let step = |w: &mut WorldModel, s: &mut State, action: &str, effects: &[&str]| {
        let mut next = s.clone();
        for e in effects {
            next.insert(e.to_string(), 1);
        }
        let next = d.advance(s, next);
        let not_done = w.observe(action, s, &next);
        *s = next;
        not_done
    };
    step(w, &mut s, &format!("fill({kettle})"), &[&format!("full({kettle})")]);
    step(w, &mut s, &format!("switch_on({kettle})"), &[&format!("on({kettle})")]);
    for _ in 0..3 {
        let not_done = step(w, &mut s, WAIT, &[]);
        if s.contains_key(&format!("boiled({kettle})")) {
            assert!(not_done.contains(&format!("boiled({kettle})")), "boiling is not what waiting did");
        }
    }
    assert!(s.contains_key(&format!("boiled({kettle})")));
}

#[test]
fn processes_are_learned_by_watching_and_carry_to_new_things() {
    let truth = kettle();
    let mut w = WorldModel::default();
    boil_once(&mut w, &truth, "kettle");
    assert!(w.processes().is_empty(), "once is not enough");
    boil_once(&mut w, &truth, "kettle");
    let learned = w.processes();
    assert_eq!(learned.len(), 1, "{learned:?}");
    assert_eq!(learned[0].effect, ("boiled(?1)".to_string(), 1));
    assert_eq!(learned[0].duration, 3);
    let conditions: Vec<&str> = learned[0].conditions.iter().map(|c| c.0.as_str()).collect();
    assert_eq!(conditions, ["full(?1)", "on(?1)"]);
    // A pot boils the same way.
    let d = Dynamics { laws: Vec::new(), processes: learned };
    let mut s = d.advance(&state(&["full(pot)"]), state(&["full(pot)", "on(pot)"]));
    for _ in 0..3 {
        s = d.advance(&s.clone(), s);
    }
    assert!(s.contains_key("boiled(pot)"));
}

#[test]
fn what_an_action_does_to_its_own_arguments_is_never_a_process() {
    let mut w = WorldModel::default();
    let before = state(&["full(kettle)"]);
    let after = state(&["full(kettle)", "on(kettle)"]);
    assert!(w.observe("switch_on(kettle)", &before, &after).is_empty());
    // Nor is a change about something nothing else is known of (a clock ticks).
    assert!(w.observe("wait", &state(&["tick(clock)"]), &State::new()).is_empty());
}

/// An engine that knows the atoms and actions of a packing world, and has watched the cup and
/// the book be packed.
fn packer(world_model: bool) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    e.world.on = world_model;
    for t in ["cup", "plate", "book", "towel", "wineglass", "pillow"] {
        for f in ["wrapped", "packed"] {
            e.register_predicate(&PredicateSchema::binary(&format!("{f}({t})"), PredicateRole::Context)).unwrap();
        }
        for a in ["wrap", "pack"] {
            e.register_predicate(&PredicateSchema::binary(&format!("{a}({t})"), PredicateRole::Action)).unwrap();
        }
    }
    for t in ["cup", "plate", "wineglass"] {
        // The world's own fact, never shown.
        e.register_predicate(&PredicateSchema::binary(&format!("fragile({t})"), PredicateRole::Context)).unwrap();
    }
    let take = |e: &mut SigmaEngine, action: &str, effect: &str| {
        let before = e.snapshot();
        e.set_evidence(effect, 1).unwrap();
        e.learn_action(action, &before);
    };
    for t in ["cup", "plate", "book", "towel", "wineglass", "pillow"] {
        for f in ["wrapped", "packed"] {
            e.set_evidence(&format!("{f}({t})"), 0).unwrap();
        }
    }
    take(&mut e, "wrap(cup)", "wrapped(cup)");
    take(&mut e, "pack(cup)", "packed(cup)");
    take(&mut e, "wrap(plate)", "wrapped(plate)");
    take(&mut e, "pack(plate)", "packed(plate)");
    take(&mut e, "pack(book)", "packed(book)");
    take(&mut e, "pack(towel)", "packed(towel)");
    e
}

#[test]
fn what_things_are_like_reaches_plans() {
    // A wineglass was never seen, nor shown to be fragile: knowing it is, Sigma wraps it first.
    let e = packer(true);
    assert_eq!(e.planning_state().get("fragile(wineglass)"), Some(&1));
    let p = e.plan_for(&[("packed(wineglass)", 1)]).expect("a plan");
    assert_eq!(p.actions(), ["wrap(wineglass)", "pack(wineglass)"]);
    let p = e.plan_for(&[("packed(pillow)", 1)]).expect("a plan");
    assert_eq!(p.actions(), ["pack(pillow)"]);
    // Without the world model, the wineglass is packed as a pillow is.
    let e = packer(false);
    let p = e.plan_for(&[("packed(wineglass)", 1)]).expect("a plan");
    assert_eq!(p.actions(), ["pack(wineglass)"]);
}

#[test]
fn what_is_observed_wins_over_what_is_known() {
    let mut e = packer(true);
    e.set_evidence("fragile(wineglass)", 0).unwrap();
    assert_eq!(e.planning_state().get("fragile(wineglass)"), None);
}

#[test]
fn the_host_can_declare_laws() {
    let mut w = WorldModel::default();
    assert!(w.declare_law("lit(?l) :- on(?l), powered(?l).").is_ok());
    assert!(w.declare_law("nonsense").is_err());
    let mut s = state(&["on(lamp)", "powered(lamp)", "on(fan)"]);
    w.dynamics().close(&mut s);
    assert!(s.contains_key("lit(lamp)") && !s.contains_key("lit(fan)"));
    w.on = false;
    assert!(w.dynamics().is_empty());
}
