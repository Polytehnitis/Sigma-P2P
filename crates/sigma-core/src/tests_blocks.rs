//! Building blocks Sigma invents from action sequences it keeps reusing.

use super::*;
use crate::blocks::{mine, unfold_name, ActionTrace, Block, BLOCK_PREFIX};
use crate::planner::{ActionSchema, State};
use crate::storage::FactorStore;
use PredicateRole::*;

const INGREDIENTS: [&str; 6] = ["carrot", "potato", "onion", "leek", "bean", "kale"];

/// How the kitchen really works: every ingredient is taken, washed, chopped and added to the
/// pot; a stew cooks once the stove is lit and its four ingredients are in the pot.
fn truth() -> Vec<ActionSchema> {
    let mut t = vec![ActionSchema::new("light(stove)", &[], &[("on(stove)", 1)])];
    for i in INGREDIENTS {
        let (held, washed, chopped, in_pot) =
            (format!("held({i})"), format!("washed({i})"), format!("chopped({i})"), format!("in({i},pot)"));
        t.push(ActionSchema::new(&format!("take({i})"), &[], &[(&held, 1)]));
        t.push(ActionSchema::new(&format!("wash({i})"), &[(&held, 1)], &[(&washed, 1)]));
        t.push(ActionSchema::new(&format!("chop({i})"), &[(&held, 1), (&washed, 1)], &[(&chopped, 1)]));
        t.push(ActionSchema::new(&format!("add({i},pot)"), &[(&held, 1), (&chopped, 1)], &[(&held, 0), (&in_pot, 1)]));
    }
    t
}

fn stew() -> ActionSchema {
    ActionSchema::new(
        "cook(stew)",
        &[("in(onion,pot)", 1), ("in(leek,pot)", 1), ("in(bean,pot)", 1), ("in(kale,pot)", 1), ("on(stove)", 1)],
        &[("cooked(stew)", 1)],
    )
}

fn atoms() -> Vec<String> {
    let mut a = vec!["on(stove)".to_string(), "cooked(stew)".to_string()];
    for i in INGREDIENTS {
        a.extend(["held", "washed", "chopped"].iter().map(|f| format!("{f}({i})")));
        a.push(format!("in({i},pot)"));
    }
    a
}

/// A kitchen Sigma knows the atoms and actions of, and nothing of what they do but the stew.
fn engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for a in atoms() {
        e.register_predicate(&PredicateSchema::binary(&a, Context)).unwrap();
    }
    for s in truth().iter().chain([&stew()]) {
        e.register_predicate(&PredicateSchema::binary(&s.action, Action)).unwrap();
    }
    e.declare_action_schema(stew()).unwrap();
    show(&mut e, &State::new());
    e
}

fn show(e: &mut SigmaEngine, world: &State) {
    for a in atoms() {
        e.set_evidence(&a, world.get(&a).copied().unwrap_or(0)).unwrap();
    }
}

/// Carries `action` out in `world` (when what it needs holds) and lets Sigma learn from it.
fn act(e: &mut SigmaEngine, world: &mut State, action: &str) {
    let all = truth();
    let s = all.iter().chain([&stew()]).find(|s| s.action == action).cloned().unwrap();
    let before = e.snapshot();
    if s.applicable(world) {
        for (atom, x) in &s.effects {
            if *x == 0 {
                world.remove(atom);
            } else {
                world.insert(atom.clone(), *x);
            }
        }
    }
    show(e, world);
    e.learn_action(action, &before);
}

/// Sigma watches the stove lit, and the routine on the carrot and on the potato; then the
/// kitchen is cleared.
fn watch_routine(e: &mut SigmaEngine) {
    let mut world = State::new();
    act(e, &mut world, "light(stove)");
    for i in ["carrot", "potato"] {
        for a in [format!("take({i})"), format!("wash({i})"), format!("chop({i})"), format!("add({i},pot)")] {
            act(e, &mut world, &a);
        }
    }
    show(e, &State::new());
}

#[test]
fn a_routine_seen_on_two_things_is_a_block_over_variables() {
    let mut e = engine();
    watch_routine(&mut e);
    let blocks = e.building_blocks();
    assert_eq!(blocks.len(), 1, "{blocks:?}");
    let b = &blocks[0];
    assert_eq!(b.to_string(), "take(?1) ; wash(?1) ; chop(?1) ; add(?1,?2)");
    assert_eq!((b.uses, b.groundings, b.variables), (2, 2, 2));
    // Its shorter parts only ever occurred inside it, so it stands for them.
    assert!(!blocks.iter().any(|b| b.steps.len() < 4));
    assert_eq!(b.instantiate(&["leek", "pot"]), ["take(leek)", "wash(leek)", "chop(leek)", "add(leek,pot)"]);
}

#[test]
fn a_block_makes_a_plan_beyond_the_planners_depth_possible() {
    let mut e = engine();
    watch_routine(&mut e);
    // The stew takes the routine four times over, on things it was never seen on: 18 steps.
    let plan = e.plan_for(&[("cooked(stew)", 1)]).expect("a plan with blocks");
    let actions = plan.actions();
    assert_eq!(actions.len(), 18, "{actions:?}");
    assert!(actions.iter().all(|a| !a.starts_with(BLOCK_PREFIX)), "blocks are unfolded before they are carried out");
    for i in ["onion", "leek", "bean", "kale"] {
        let at = actions.iter().position(|a| *a == format!("take({i})")).unwrap();
        assert_eq!(
            actions[at..at + 4],
            [format!("take({i})"), format!("wash({i})"), format!("chop({i})"), format!("add({i},pot)")]
        );
    }
    assert_eq!(actions.last(), Some(&"cook(stew)"));

    // Without blocks the same search stops at the planner's depth.
    e.building_blocks_off = true;
    assert!(e.plan_for(&[("cooked(stew)", 1)]).is_none());
}

#[test]
fn sigma_cooks_the_stew_on_its_own() {
    let mut e = engine();
    watch_routine(&mut e);
    let mut world = State::new();
    world.insert("in(carrot,pot)".into(), 1);
    world.insert("in(potato,pot)".into(), 1);
    show(&mut e, &world);
    e.push_goal("cooked(stew)");
    let all = truth();
    for _ in 0..24 {
        e.cognitive_cycle();
        for a in e.take_motor_commands() {
            if let Some(s) = all.iter().chain([&stew()]).find(|s| s.action == a) {
                if s.applicable(&world) {
                    for (atom, x) in &s.effects {
                        if *x == 0 {
                            world.remove(atom);
                        } else {
                            world.insert(atom.clone(), *x);
                        }
                    }
                }
            }
        }
        show(&mut e, &world);
        if world.contains_key("cooked(stew)") {
            break;
        }
    }
    assert!(world.contains_key("cooked(stew)"));
    assert_eq!(e.block_steps(), 16, "four routines came from the block");
}

#[test]
fn only_linked_and_general_sequences_are_blocks() {
    let mut e = engine();
    let mut world = State::new();
    // The same routine twice on the same thing is one grounding: nothing general yet. Lighting
    // the stove right after needs nothing the routine did, so it is never part of a block.
    for _ in 0..2 {
        world.clear();
        show(&mut e, &world);
        for a in ["take(carrot)", "wash(carrot)", "light(stove)"] {
            act(&mut e, &mut world, a);
        }
    }
    assert!(e.building_blocks().is_empty(), "{:?}", e.building_blocks());
    // On a second thing it is.
    world.clear();
    show(&mut e, &world);
    for a in ["take(potato)", "wash(potato)"] {
        act(&mut e, &mut world, a);
    }
    let blocks: Vec<String> = e.building_blocks().iter().map(|b| b.to_string()).collect();
    assert_eq!(blocks, ["take(?1) ; wash(?1)"]);
}

#[test]
fn an_action_that_did_nothing_breaks_the_trace() {
    let mut t = ActionTrace::default();
    t.push("take(carrot)", true);
    t.push("wash(carrot)", false);
    t.push("wash(carrot)", false);
    t.push("wash(carrot)", true);
    assert_eq!(t.iter().collect::<Vec<_>>(), [Some("take(carrot)"), None, Some("wash(carrot)")]);
    let take = ActionSchema::new("take(carrot)", &[], &[("held(carrot)", 1)]);
    let wash = ActionSchema::new("wash(carrot)", &[("held(carrot)", 1)], &[("washed(carrot)", 1)]);
    assert!(mine(&t, |a| [&take, &wash].into_iter().find(|s| s.action == a)).is_empty());
}

#[test]
fn a_block_step_stands_for_its_actions() {
    let name = format!("{BLOCK_PREFIX}take(leek) ; wash(leek)");
    assert_eq!(unfold_name(&name), Some(vec!["take(leek)", "wash(leek)"]));
    assert_eq!(unfold_name("take(leek)"), None);
}

#[test]
fn own_preconditions_win_once_the_general_ones_fall_short() {
    let mut e = engine();
    e.schemas.remove("cook(stew)");
    // Two dishes, each cooked twice: `cook(?1)` in general needs only the stove, as the
    // dishes need different ingredients.
    e.register_predicate(&PredicateSchema::binary("cook(soup)", Action)).unwrap();
    e.register_predicate(&PredicateSchema::binary("cooked(soup)", Context)).unwrap();
    let soup = ActionSchema::new("cook(soup)", &[("in(carrot,pot)", 1), ("on(stove)", 1)], &[("cooked(soup)", 1)]);
    let cook = |e: &mut SigmaEngine, world: &mut State, s: &ActionSchema| {
        let before = e.snapshot();
        if s.applicable(world) {
            world.insert(s.effects[0].0.clone(), 1);
        }
        show(e, world);
        if let Some(x) = world.get("cooked(soup)") {
            e.set_evidence("cooked(soup)", *x).unwrap();
        } else {
            e.set_evidence("cooked(soup)", 0).unwrap();
        }
        e.learn_action(&s.action, &before);
    };
    for extra in ["held(leek)", "washed(kale)"] {
        let mut world = State::from([("on(stove)".to_string(), 1), (extra.to_string(), 1)]);
        world.insert("in(carrot,pot)".into(), 1);
        show(&mut e, &world);
        cook(&mut e, &mut world, &soup);
        let mut world = State::from([("on(stove)".to_string(), 1), (extra.to_string(), 1)]);
        for i in ["onion", "leek", "bean", "kale"] {
            world.insert(format!("in({i},pot)"), 1);
        }
        show(&mut e, &world);
        cook(&mut e, &mut world, &stew());
    }
    let mut world = State::from([("on(stove)".to_string(), 1), ("in(onion,pot)".to_string(), 1)]);
    show(&mut e, &world);
    assert_eq!(e.plan_for(&[("cooked(stew)", 1)]).unwrap().actions(), ["cook(stew)"], "general: the stove is enough");
    // It does nothing: the general preconditions held, its own did not.
    cook(&mut e, &mut world, &stew());
    assert!(!world.contains_key("cooked(stew)"));
    let plan = e.plan_for(&[("cooked(stew)", 1)]);
    assert!(plan.is_none_or(|p| p.actions().len() > 1), "its own preconditions count now");
    assert!(!e.schemas.get("cook(stew)").unwrap().applicable(&world));
}

#[test]
fn the_trace_is_kept_on_the_device() {
    let mut e = engine();
    watch_routine(&mut e);
    let dir = std::env::temp_dir().join(format!("sigma-blocks-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = FactorStore::open(dir.join("sigma_memory.redb")).unwrap();
    store.save_memories(&e).unwrap();
    let mut again = SigmaEngine::new();
    store.restore_engine(&mut again).unwrap();
    assert_eq!(again.action_trace(), e.action_trace());
    assert_eq!(again.building_blocks(), e.building_blocks());
    assert!(ActionTrace::decode(b"garbage").is_empty());
}

/// A block of `names.len()` steps, each on a variable of its own but the last, which is on
/// the first step's.
fn chain_block(names: &[&str]) -> Block {
    let last = names.len() - 1;
    let steps = names.iter().enumerate().map(|(i, n)| (n.to_string(), vec![if i == last { 0 } else { i }])).collect();
    Block { steps, variables: last, uses: 2, groundings: 2 }
}

#[test]
fn grounding_a_block_is_bounded_when_no_grounding_fits() {
    use crate::blocks::{instances, MAX_BLOCK_STEPS};
    // Six steps, each of 40 actions on objects of their own. Lighting (any `a`) makes the
    // last step (any `f`, which needs the dark) impossible, so no grounding fits: every one of
    // the 40^6 sequences has to be ruled out, unless the search is bounded.
    const N: usize = 40;
    let names = ["a", "b", "c", "d", "e", "f"];
    assert_eq!(names.len(), MAX_BLOCK_STEPS);
    let block = Block {
        steps: names.iter().enumerate().map(|(i, n)| (n.to_string(), vec![i])).collect(),
        variables: 6,
        uses: 2,
        groundings: 2,
    };
    let mut schemas = Vec::new();
    for (k, n) in names.iter().enumerate() {
        for i in 0..N {
            let action = format!("{n}({n}{i})");
            let done = format!("done({n}{i})");
            schemas.push(match k {
                0 => ActionSchema::new(&action, &[], &[("lit", 1), (&done, 1)]),
                5 => ActionSchema::new(&action, &[("lit", 0)], &[(&done, 1)]),
                _ => ActionSchema::new(&action, &[], &[(&done, 1)]),
            });
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let refs: Vec<&ActionSchema> = schemas.iter().collect();
        let _ = tx.send(instances(&block, &refs).len());
    });
    let found = rx.recv_timeout(std::time::Duration::from_secs(20)).expect("grounding a block is bounded");
    assert_eq!(found, 0);
}

#[test]
fn a_block_is_still_grounded_among_many_actions_that_cannot_finish_it() {
    use crate::blocks::instances;
    // `light(?1) ; stir(?2) ; serve(?1)`: 300 lamps and 300 pots, but only the last lamp can be
    // served. Each lamp that cannot is passed over at once, so the bound on the search is not
    // spent on the 300 pots stirred after it.
    const N: usize = 300;
    let block = chain_block(&["light", "stir", "serve"]);
    let mut schemas = Vec::new();
    for i in 0..N {
        schemas.push(ActionSchema::new(&format!("light(lamp{i})"), &[], &[(&format!("lit(lamp{i})"), 1)]));
        schemas.push(ActionSchema::new(&format!("stir(pot{i})"), &[], &[(&format!("stirred(pot{i})"), 1)]));
    }
    let last = N - 1;
    schemas.push(ActionSchema::new(
        &format!("serve(lamp{last})"),
        &[(&format!("lit(lamp{last})"), 1)],
        &[("served", 1)],
    ));
    let refs: Vec<&ActionSchema> = schemas.iter().collect();
    let found = instances(&block, &refs);
    assert!(!found.is_empty());
    assert!(
        found.iter().all(|s| s.action.starts_with(&format!("{BLOCK_PREFIX}light(lamp{last}) ; stir("))
            && s.action.ends_with(&format!("serve(lamp{last})"))),
        "{:?}",
        found.iter().map(|s| &s.action).collect::<Vec<_>>()
    );
    // The step needs nothing beyond what lighting brings about.
    assert!(found[0].preconditions.is_empty(), "{:?}", found[0].preconditions);
}

#[test]
fn a_block_step_is_never_one_whose_actions_cannot_be_taken_in_turn() {
    use crate::blocks::instances;
    let one = |steps: &[(&str, Vec<usize>)]| Block {
        steps: steps.iter().map(|(n, v)| (n.to_string(), v.clone())).collect(),
        variables: 1,
        uses: 2,
        groundings: 2,
    };
    // Shutting the door undoes what walking through it needs: there is no such step.
    let shut = ActionSchema::new("shut(door)", &[("open(door)", 1)], &[("open(door)", 0), ("quiet", 1)]);
    let through = ActionSchema::new("through(door)", &[("open(door)", 1)], &[("outside", 1)]);
    assert!(instances(&one(&[("shut", vec![0]), ("through", vec![0])]), &[&shut, &through]).is_empty());
    // Developing needs the dark and reading the light, with nothing between: none either.
    let develop = ActionSchema::new("develop(film)", &[("lit(film)", 0)], &[("photo(film)", 1)]);
    let read = ActionSchema::new("read(film)", &[("lit(film)", 1)], &[("read(film)", 1)]);
    assert!(instances(&one(&[("develop", vec![0]), ("read", vec![0])]), &[&develop, &read]).is_empty());
    // With the light switched on between, there is, and it needs the dark it starts in.
    let on = ActionSchema::new("light(film)", &[], &[("lit(film)", 1)]);
    let steps =
        instances(&one(&[("develop", vec![0]), ("light", vec![0]), ("read", vec![0])]), &[&develop, &on, &read]);
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].preconditions, [("lit(film)".to_string(), 0)]);
    // It costs what its three steps cost.
    assert!((steps[0].cost() - 3.0).abs() < 1e-6, "{}", steps[0].cost());
}
