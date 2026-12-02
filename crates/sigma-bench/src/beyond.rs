//! Worlds beyond the desktop: each one asks for a part of Sigma's world model
//! ([`sigma_core::world`]) that the other worlds never need.
//!
//! * [`packing`] (physical knowledge): packing things to move house, where a fragile thing
//!   must be wrapped first, a liquid sealed and a sharp thing covered. What kind of thing each
//!   one is, is never shown. [`Split::Known`] tasks pack things no demonstration touched (a
//!   wineglass, wine, a chisel), which takes knowing what such things are like.
//! * [`moving`] (spatial knowledge): boxes that can be pushed from room to room with things
//!   inside them. [`Split::Inside`] tasks ask for things packed inside a crate, some too heavy
//!   to carry, some in a box inside the crate, to be in another room: only pushing the crate
//!   gets them there, and only knowing that what is inside a thing goes where it goes tells
//!   Sigma so.
//! * [`breakfast`] (temporal knowledge): water boils three steps after the kettle is switched
//!   on, bread toasts two steps after it goes into a toaster that is on, and Sigma is never
//!   told either. [`Split::Timed`] tasks ask for tea and buttered toast at once, which is done
//!   in time only by starting both before waiting for either.
//!
//! `cargo run -p sigma-bench --release -- --no-world-model` runs them without the world model,
//! for comparison.

use crate::domains::{fact, schema};
use crate::harder::{DOORS, ROOMS};
use crate::{Domain, Split, Task};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use sigma_core::planner::{ActionSchema, Fact, State};
use sigma_core::world::{parse_laws, Dynamics, Process, WAIT};

/// Every world of this module, in report order.
pub fn all() -> Vec<Domain> {
    vec![packing(), moving(), breakfast()]
}

/// Packing to move house. Each thing can be wrapped, sealed, covered and packed; packing a
/// fragile thing needs it wrapped, a liquid sealed, a sharp thing covered. Which things are
/// fragile, liquid or sharp holds in the world (`fragile(cup)`) and is never shown, during the
/// demonstrations or after. The demonstrations pack the seen things; [`Split::Known`] tasks
/// pack things never seen, of each kind and of none.
pub fn packing() -> Domain {
    // (thing, its kind, seen)
    let things: [(&str, Option<&str>, bool); 16] = [
        ("cup", Some("fragile"), true),
        ("plate", Some("fragile"), true),
        ("milk", Some("liquid"), true),
        ("juice", Some("liquid"), true),
        ("knife", Some("sharp"), true),
        ("scissors", Some("sharp"), true),
        ("book", None, true),
        ("towel", None, true),
        ("wineglass", Some("fragile"), false),
        ("mug", Some("fragile"), false),
        ("wine", Some("liquid"), false),
        ("beer", Some("liquid"), false),
        ("razor", Some("sharp"), false),
        ("chisel", Some("sharp"), false),
        ("pillow", None, false),
        ("sweater", None, false),
    ];
    let needs = |kind: &str| match kind {
        "fragile" => "wrapped",
        "liquid" => "sealed",
        _ => "covered",
    };
    let mut actions = Vec::new();
    let mut statics = State::new();
    let mut fluents = Vec::new();
    for (t, kind, _) in things {
        for f in ["wrapped", "sealed", "covered"] {
            let verb = match f {
                "wrapped" => "wrap",
                "sealed" => "seal",
                _ => "cover",
            };
            actions.push(schema(format!("{verb}({t})"), vec![], vec![fact(format!("{f}({t})"))]));
            fluents.push(format!("{f}({t})"));
        }
        let pre = kind.map(|k| vec![fact(format!("{}({t})", needs(k)))]).unwrap_or_default();
        actions.push(schema(format!("pack({t})"), pre, vec![fact(format!("packed({t})"))]));
        fluents.push(format!("packed({t})"));
        if let Some(k) = kind {
            statics.insert(format!("{k}({t})"), 1);
        }
    }
    let withheld = statics.keys().cloned().collect();
    let seen: Vec<&str> = things.iter().filter(|t| t.2).map(|t| t.0).collect();
    let unseen: Vec<&str> = things.iter().filter(|t| !t.2).map(|t| t.0).collect();
    let mut rng = StdRng::seed_from_u64(0x5167_9AC4);
    // A start: now and then a thing already wrapped, sealed or covered.
    let start = |rng: &mut StdRng| -> State {
        let mut s = State::new();
        for (t, _, _) in things {
            for f in ["wrapped", "sealed", "covered"] {
                if rng.gen_bool(0.1) {
                    s.insert(format!("{f}({t})"), 1);
                }
            }
        }
        s
    };
    let task = |rng: &mut StdRng, split: Split, pool: &[&str], n: usize| -> Task {
        let s = start(rng);
        let goal = pool.choose_multiple(rng, n).map(|t| fact(format!("packed({t})"))).collect();
        Task { split, start: s, goal }
    };
    // Every seen thing packed at least once, then more at random.
    let mut demos: Vec<Task> = seen
        .iter()
        .map(|t| Task { split: Split::Seen, start: start(&mut rng), goal: vec![fact(format!("packed({t})"))] })
        .collect();
    demos.extend((0..6).map(|_| task(&mut rng, Split::Seen, &seen, 1)));
    let mut tasks: Vec<Task> = (0..12).map(|_| task(&mut rng, Split::Seen, &seen, 1)).collect();
    // Each unseen thing at least once.
    tasks.extend(unseen.iter().chain(&unseen[..4]).map(|t| Task {
        split: Split::Known,
        start: start(&mut rng),
        goal: vec![fact(format!("packed({t})"))],
    }));
    tasks.extend((0..6).map(|_| task(&mut rng, Split::Longer, &unseen, 3)));
    Domain { name: "packing", actions, statics, fluents, demos, tasks, withheld, ..Domain::default() }
}

/// The light things of [`moving`], which can be carried; and its containers, which can be
/// pushed from room to room but not carried.
const LIGHT: [&str; 4] = ["cup", "book", "keys", "ball"];
const BOXES: [&str; 2] = ["box", "crate"];
/// Things that are only ever inside a container: too heavy to carry (`anvil`, `dumbbell`), or
/// small and kept in the box (`ring`).
const PACKED: [&str; 3] = ["anvil", "dumbbell", "ring"];

/// Moving things about the house of [`crate::harder`] with one hand, and boxes that can be
/// pushed through doors with everything inside them. The world's own law: a thing is
/// `within` a room when it lies there, is held there, or is inside something within it.
/// The demonstrations only use the box, and only light things; [`Split::Seen`] tasks carry a
/// light thing somewhere or put it in the box. [`Split::Inside`] tasks start with heavy or
/// small things inside the crate (the ring in the box, inside the crate) and ask for them to
/// be within another room.
pub fn moving() -> Domain {
    let all_things: Vec<&str> = LIGHT.iter().chain(&PACKED).chain(&BOXES).copied().collect();
    let mut actions = Vec::new();
    let mut statics = State::new();
    let mut fluents: Vec<String> = ROOMS.iter().map(|r| format!("at({r})")).collect();
    fluents.push("free(hand)".into());
    let door = |a: &str, b: &str| DOORS.iter().any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b));
    for a in ROOMS {
        for b in ROOMS {
            if a == b || !door(a, b) {
                continue;
            }
            statics.insert(format!("door({a},{b})"), 1);
            let at = |r: &str| fact(format!("at({r})"));
            actions.push(schema(
                format!("go({a},{b})"),
                vec![at(a), fact(format!("door({a},{b})"))],
                vec![at(b), (format!("at({a})"), 0)],
            ));
            for c in BOXES {
                actions.push(schema(
                    format!("push({c},{a},{b})"),
                    vec![at(a), fact(format!("in({c},{a})")), fact(format!("door({a},{b})"))],
                    vec![at(b), (format!("at({a})"), 0), fact(format!("in({c},{b})")), (format!("in({c},{a})"), 0)],
                ));
            }
        }
    }
    for r in ROOMS {
        for &t in &all_things {
            fluents.push(format!("in({t},{r})"));
            fluents.push(format!("within({t},{r})"));
        }
        for t in LIGHT {
            let (at, here, holding) = (fact(format!("at({r})")), format!("in({t},{r})"), format!("holding({t})"));
            actions.push(schema(
                format!("take({t},{r})"),
                vec![at.clone(), fact(here.clone()), fact("free(hand)".into())],
                vec![fact(holding.clone()), (here.clone(), 0), ("free(hand)".into(), 0)],
            ));
            actions.push(schema(
                format!("drop({t},{r})"),
                vec![at.clone(), fact(holding.clone())],
                vec![fact(here), (holding.clone(), 0), fact("free(hand)".into())],
            ));
            for c in BOXES {
                let inside = format!("inside({t},{c})");
                actions.push(schema(
                    format!("put_in({t},{c},{r})"),
                    vec![at.clone(), fact(format!("in({c},{r})")), fact(holding.clone())],
                    vec![fact(inside.clone()), (holding.clone(), 0), fact("free(hand)".into())],
                ));
                actions.push(schema(
                    format!("take_out({t},{c},{r})"),
                    vec![at.clone(), fact(format!("in({c},{r})")), fact(inside.clone()), fact("free(hand)".into())],
                    vec![fact(holding.clone()), (inside, 0), ("free(hand)".into(), 0)],
                ));
            }
        }
    }
    for t in LIGHT {
        fluents.push(format!("holding({t})"));
    }
    for t in LIGHT.iter().chain(&PACKED).chain(&["box"]) {
        for c in BOXES.iter().filter(|c| *c != t) {
            fluents.push(format!("inside({t},{c})"));
        }
    }
    let dynamics = Dynamics {
        laws: parse_laws(
            "within(?x,?r) :- in(?x,?r).\n\
             within(?x,?r) :- inside(?x,?c), within(?c,?r).\n\
             within(?x,?r) :- holding(?x), at(?r).",
        ),
        processes: Vec::new(),
    };
    let mut rng = StdRng::seed_from_u64(0x5167_B0C5);
    let start = |rng: &mut StdRng, packed: &[&str]| -> State {
        let mut s = State::new();
        s.insert(format!("at({})", ROOMS.choose(rng).expect("rooms")), 1);
        s.insert("free(hand)".into(), 1);
        for c in BOXES {
            s.insert(format!("in({c},{})", ROOMS.choose(rng).expect("rooms")), 1);
        }
        for t in LIGHT {
            if rng.gen_bool(0.25) {
                s.insert(format!("inside({t},box)"), 1);
            } else {
                s.insert(format!("in({t},{})", ROOMS.choose(rng).expect("rooms")), 1);
            }
        }
        for t in packed {
            let c = if *t == "ring" { "box" } else { "crate" };
            s.insert(format!("inside({t},{c})"), 1);
        }
        s
    };
    let room_of = |s: &State, t: &str| -> String {
        let mut s = s.clone();
        dynamics.close(&mut s);
        ROOMS.iter().find(|r| s.contains_key(&format!("within({t},{r})"))).expect("somewhere").to_string()
    };
    let elsewhere = |rng: &mut StdRng, s: &State, t: &str| -> Fact {
        let from = room_of(s, t);
        let to: Vec<&str> = ROOMS.iter().filter(|r| **r != from).copied().collect();
        fact(format!("within({t},{})", to.choose(rng).expect("another room")))
    };
    let seen_task = |rng: &mut StdRng, i: usize| -> Task {
        let s = start(rng, &[]);
        let t = LIGHT.choose(rng).expect("things");
        let goal = if i % 3 == 2 && !s.contains_key(&format!("inside({t},box)")) {
            vec![fact(format!("inside({t},box)"))]
        } else {
            vec![elsewhere(rng, &s, t)]
        };
        Task { split: Split::Seen, start: s, goal }
    };
    let demos: Vec<Task> = (0..16).map(|i| seen_task(&mut rng, i)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|i| seen_task(&mut rng, i)).collect();
    for i in 0..12 {
        let mut s = start(&mut rng, &PACKED);
        if i % 4 == 2 {
            // The box, with the ring in it, inside the crate.
            s.retain(|k, _| !k.starts_with("in(box,"));
            s.insert("inside(box,crate)".into(), 1);
        }
        let t = PACKED[i % PACKED.len()];
        let goal = vec![elsewhere(&mut rng, &s, t)];
        tasks.push(Task { split: Split::Inside, start: s, goal });
    }
    Domain { name: "moving", actions, statics, fluents, demos, tasks, dynamics, ..Domain::default() }
}

/// Making breakfast. The kettle is filled and switched on, and boils three steps later; bread
/// is put in the toaster, which is switched on, and is toast two steps later; tea is poured
/// onto a teabag in a cup once the water has boiled, and toast is buttered. Sigma can also
/// `wait`. Neither process is shown as one: Sigma only sees the water boil, or the bread
/// toast, a few steps after something else it saw. The demonstrations make tea in the cup
/// with the kettle, or toast the bread; [`Split::UnseenObjects`] tasks make tea in a mug, or
/// toast a bagel. [`Split::Timed`] tasks want tea and buttered toast at once.
pub fn breakfast() -> Domain {
    let heaters = [("kettle", true)];
    let cups = [("cup", true), ("mug", false)];
    let breads = [("bread", true), ("bagel", false)];
    let mut actions: Vec<ActionSchema> = vec![
        schema(WAIT.into(), vec![], vec![]),
        schema("switch_on(toaster)".into(), vec![], vec![fact("on(toaster)".into())]),
        schema("switch_off(toaster)".into(), vec![fact("on(toaster)".into())], vec![("on(toaster)".into(), 0)]),
    ];
    let mut fluents = vec!["on(toaster)".to_string()];
    for (k, _) in heaters {
        actions.push(schema(format!("fill({k})"), vec![], vec![fact(format!("full({k})"))]));
        actions.push(schema(
            format!("switch_on({k})"),
            vec![fact(format!("full({k})"))],
            vec![fact(format!("on({k})"))],
        ));
        actions.push(schema(format!("switch_off({k})"), vec![fact(format!("on({k})"))], vec![(format!("on({k})"), 0)]));
        for (c, _) in cups {
            actions.push(schema(
                format!("pour({k},{c})"),
                vec![fact(format!("boiled({k})")), fact(format!("teabag({c})"))],
                vec![fact(format!("tea({c})")), (format!("full({k})"), 0), (format!("boiled({k})"), 0)],
            ));
        }
        fluents.extend(["full", "on", "boiled"].map(|f| format!("{f}({k})")));
    }
    for (c, _) in cups {
        actions.push(schema(format!("add_teabag({c})"), vec![], vec![fact(format!("teabag({c})"))]));
        fluents.extend(["teabag", "tea"].map(|f| format!("{f}({c})")));
    }
    for (b, _) in breads {
        actions.push(schema(format!("load({b})"), vec![], vec![fact(format!("in({b},toaster)"))]));
        actions.push(schema(
            format!("butter({b})"),
            vec![fact(format!("toasted({b})"))],
            vec![fact(format!("buttered({b})"))],
        ));
        fluents.extend([format!("in({b},toaster)"), format!("toasted({b})"), format!("buttered({b})")]);
    }
    let f = |a: &str| (a.to_string(), 1);
    let dynamics = Dynamics {
        laws: Vec::new(),
        processes: vec![
            Process { conditions: vec![f("on(?1)"), f("full(?1)")], effect: f("boiled(?1)"), duration: 3 },
            Process { conditions: vec![f("in(?1,toaster)"), f("on(toaster)")], effect: f("toasted(?1)"), duration: 2 },
        ],
    };
    let mut rng = StdRng::seed_from_u64(0x5167_7EA5);
    let start = |rng: &mut StdRng| -> State {
        let mut s = State::new();
        for (k, _) in heaters {
            if rng.gen_bool(0.4) {
                s.insert(format!("full({k})"), 1);
            }
        }
        for (c, _) in cups {
            if rng.gen_bool(0.3) {
                s.insert(format!("teabag({c})"), 1);
            }
        }
        if rng.gen_bool(0.3) {
            s.insert("on(toaster)".into(), 1);
        }
        s
    };
    let pick = |rng: &mut StdRng, of: &[(&'static str, bool)], seen: bool| -> &'static str {
        let pool: Vec<&str> = of.iter().filter(|x| x.1 == seen).map(|x| x.0).collect();
        pool.choose(rng).copied().expect("one")
    };
    let tea = |rng: &mut StdRng, seen: bool| -> Vec<Fact> { vec![fact(format!("tea({})", pick(rng, &cups, seen)))] };
    let toast =
        |rng: &mut StdRng, seen: bool| -> Vec<Fact> { vec![fact(format!("buttered({})", pick(rng, &breads, seen)))] };
    let task = |rng: &mut StdRng, split: Split, i: usize| -> Task {
        let seen = split != Split::UnseenObjects;
        let goal = match split {
            Split::Timed => [tea(rng, true), toast(rng, true)].concat(),
            _ if i.is_multiple_of(2) => tea(rng, seen),
            _ => toast(rng, seen),
        };
        Task { split, start: start(rng), goal }
    };
    let demos: Vec<Task> = (0..12).map(|i| task(&mut rng, Split::Seen, i)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|i| task(&mut rng, Split::Seen, i)).collect();
    tasks.extend((0..12).map(|i| task(&mut rng, Split::UnseenObjects, i)));
    tasks.extend((0..6).map(|i| task(&mut rng, Split::Timed, i)));
    Domain { name: "breakfast", actions, statics: State::new(), fluents, demos, tasks, dynamics, ..Domain::default() }
}
