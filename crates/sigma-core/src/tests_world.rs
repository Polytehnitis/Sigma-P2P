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

/// Tea and toast: the kettle, and the toaster, which toasts what is in it two steps after it
/// is switched on.
fn breakfast_schemas() -> Vec<ActionSchema> {
    vec![
        ActionSchema::new("fill(kettle)", &[], &[("full(kettle)", 1)]),
        ActionSchema::new("switch_on(kettle)", &[("full(kettle)", 1)], &[("on(kettle)", 1)]),
        ActionSchema::new("add_teabag(cup)", &[], &[("teabag(cup)", 1)]),
        ActionSchema::new("pour(kettle,cup)", &[("boiled(kettle)", 1), ("teabag(cup)", 1)], &[("tea(cup)", 1)]),
        ActionSchema::new("load(bread)", &[], &[("in(bread,toaster)", 1)]),
        ActionSchema::new("switch_on(toaster)", &[], &[("on(toaster)", 1)]),
        ActionSchema::new("butter(bread)", &[("toasted(bread)", 1)], &[("buttered(bread)", 1)]),
        ActionSchema::new(WAIT, &[], &[]),
    ]
}

fn breakfast_dynamics() -> Dynamics {
    let f = |a: &str| (a.to_string(), 1);
    let mut d = kettle();
    d.processes.push(Process {
        conditions: vec![f("in(?1,toaster)"), f("on(toaster)")],
        effect: f("toasted(?1)"),
        duration: 2,
    });
    d
}

#[test]
fn what_brings_a_fact_about_without_an_action() {
    let d = breakfast_dynamics();
    let f = |a: &str| (a.to_string(), 1);
    assert_eq!(d.causes(&f("boiled(kettle)")), Some(vec![f("on(kettle)"), f("full(kettle)")]));
    assert_eq!(d.causes(&f("toasted(bagel)")), Some(vec![f("in(bagel,toaster)"), f("on(toaster)")]));
    assert_eq!(d.causes(&f("tea(cup)")), Some(Vec::new()));
    // A law that chains through something its head does not name: what it needs is unknown.
    let laws = Dynamics { laws: world::parse_laws("within(?x,?r) :- inside(?x,?c), within(?c,?r)."), ..d };
    assert_eq!(laws.causes(&f("within(ring,hall)")), None);
}

#[test]
fn two_goals_are_reached_together_while_each_waits() {
    let d = breakfast_dynamics();
    let schemas = breakfast_schemas();
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let plan = |goal: &[&str]| {
        let goal: Vec<(String, usize)> = goal.iter().map(|g| (g.to_string(), 1)).collect();
        plan_in(&refs, &State::new(), &goal, &BTreeSet::new(), &d, |_, _| true).expect("a plan")
    };
    let tea = plan(&["tea(cup)"]);
    let toast = plan(&["buttered(bread)"]);
    let both = plan(&["buttered(bread)", "tea(cup)"]);
    // The toast is made while the kettle heats: fewer steps than one after the other.
    assert!(both.steps.len() < tea.steps.len() + toast.steps.len(), "{:?}", both.actions());
    // Which steps lead to the toast, and which to the tea.
    let serves = crate::planner::serving(&both, &("buttered(bread)".to_string(), 1), &d);
    for (step, toward) in both.steps.iter().zip(&serves) {
        let for_toast = ["load(bread)", "switch_on(toaster)", "butter(bread)"].contains(&step.action.as_str());
        assert_eq!(*toward, for_toast, "{} in {:?}", step.action, both.actions());
    }
}

#[test]
fn what_the_world_model_learns_is_kept_and_reaches_paired_devices() {
    let open = || {
        let path = std::env::temp_dir().join(format!("sigma-world-{}.redb", rand::random::<u64>()));
        let store = FactorStore::open(&path).unwrap();
        let me = store.load_or_create_identity().unwrap().author_pubkey();
        (store, me, path)
    };
    let (phone, pc) = (open(), open());
    // The phone watches a kettle boil twice and is told a law.
    let mut engine = SigmaEngine::new();
    let truth = kettle();
    boil_once(&mut engine.world, &truth, "kettle");
    boil_once(&mut engine.world, &truth, "kettle");
    engine.world.declare_law("lit(?l) :- on(?l), powered(?l).").unwrap();
    let learned = engine.world.processes();
    assert_eq!(learned.len(), 1);
    phone.0.save_memories(&engine).unwrap();

    // It used to live only in the running engine: a restart forgot it.
    let mut restarted = SigmaEngine::new();
    phone.0.restore_engine(&mut restarted).unwrap();
    assert_eq!(restarted.world.processes(), learned);
    assert_eq!(restarted.world.declared_laws(), engine.world.declared_laws());

    // A paired device gets both, in a running engine and after its own restart.
    let synced = phone.0.export_sync_state().unwrap();
    assert!(synced.registers.keys().any(|k| k.starts_with(sync::keys::WORLD_PROCESS)));
    assert!(synced.registers.keys().any(|k| k.starts_with(sync::keys::WORLD_LAW)));
    let report = pc.0.merge_sync_state(phone.1, synced).unwrap();
    let mut running = SigmaEngine::new();
    pc.0.refresh_engine(&mut running, &report).unwrap();
    assert_eq!(running.world.processes(), learned);
    let mut s = state(&["on(lamp)", "powered(lamp)"]);
    running.world.dynamics().close(&mut s);
    assert!(s.contains_key("lit(lamp)"));
    let mut after_restart = SigmaEngine::new();
    pc.0.restore_engine(&mut after_restart).unwrap();
    assert_eq!(after_restart.world.processes(), learned);
    // Saving the PC's engine (which learned nothing itself) keeps what it received.
    pc.0.save_memories(&SigmaEngine::new()).unwrap();
    let mut again = SigmaEngine::new();
    pc.0.restore_engine(&mut again).unwrap();
    assert_eq!(again.world.processes(), learned);
    assert_eq!(again.world.declared_laws().len(), 1);

    // What arrives malformed is refused.
    let mut bad = engine.world.memory();
    bad.laws.push("nonsense".into());
    assert!(!bad.is_valid() && !SigmaEngine::new().world.restore(&bad));
    assert_eq!(sync::keys::world_process_effect("boiled(?1)=1"), Some(("boiled(?1)".into(), 1)));
    assert_eq!(sync::keys::world_process_effect("=1"), None);
    for (store, _, path) in [phone, pc] {
        drop(store);
        let _ = std::fs::remove_file(path);
    }
}
