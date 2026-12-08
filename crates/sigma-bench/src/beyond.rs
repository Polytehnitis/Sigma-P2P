//! Worlds beyond the desktop: each one asks for a part of Sigma's world model
//! ([`sigma_core::world`]) that the other worlds never need.
//!
//! * [`packing`] (physical knowledge): packing things to move house, where some things must be
//!   wrapped first, some sealed and some covered. What each thing needs is the world's own and
//!   never shown. [`Split::Known`] tasks pack things no demonstration touched (a goblet,
//!   lemonade, a machete).
//! * [`moving`] (spatial knowledge): crates that a robot can shove from room to room with things
//!   in them. [`Split::Inside`] tasks ask for things in a crate, some too heavy to grip, some in
//!   a box in the crate, to be found in another room: only shoving the crate gets them there.
//! * [`breakfast`] (temporal knowledge): water boils three steps after the kettle is switched
//!   on, bread toasts two steps after it goes into a toaster that is on, and Sigma is never
//!   told either. [`Split::Timed`] tasks ask for tea and buttered toast at once, which is done
//!   in time only by starting both before waiting for either.
//!
//! Each world is written in its own words. None of them names a property from Sigma's table of
//! everyday things (`knowledge/world/things.txt`) or a predicate of its laws of space
//! (`knowledge/world/laws.txt`), and none hands the engine an atom it would not see anyway, so
//! a score here is what Sigma worked out, not what the benchmark lined up for its knowledge
//! files (`tests/beyond.rs` checks this).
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

/// Packing to move house. Each thing can be wrapped, sealed, covered and packed; packing some
/// things needs them wrapped first, some sealed, some covered, and some nothing. Which needs
/// what is the world's own: it is only in what `pack` needs, never a fact Sigma could see or be
/// asked about, and the world has no atom for what kind of thing anything is. The things are
/// not ones Sigma's table of everyday things lists (`knowledge/world/things.txt`): a tumbler,
/// not a glass; cider, not juice. The demonstrations pack the seen things; [`Split::Known`]
/// tasks pack things never seen, of each need and of none.
///
/// Before, this world named its hidden kinds with the table's own words (`fragile(cup)`) and
/// had the engine register every one of those atoms, so Sigma's world model only had to fill in
/// atoms the benchmark had already picked out for it. Now nothing does: what Sigma solves here
/// it has to work out from what it watched.
pub fn packing() -> Domain {
    // (thing, what packing it needs, seen)
    let things: [(&str, Option<&str>, bool); 16] = [
        ("tumbler", Some("wrapped"), true),
        ("saucer", Some("wrapped"), true),
        ("cider", Some("sealed"), true),
        ("broth", Some("sealed"), true),
        ("cleaver", Some("covered"), true),
        ("scalpel", Some("covered"), true),
        ("novel", None, true),
        ("quilt", None, true),
        ("goblet", Some("wrapped"), false),
        ("figurine", Some("wrapped"), false),
        ("lemonade", Some("sealed"), false),
        ("molasses", Some("sealed"), false),
        ("machete", Some("covered"), false),
        ("awl", Some("covered"), false),
        ("sock", None, false),
        ("mitten", None, false),
    ];
    let mut actions = Vec::new();
    let mut fluents = Vec::new();
    for (t, needs, _) in things {
        for f in ["wrapped", "sealed", "covered"] {
            let verb = match f {
                "wrapped" => "wrap",
                "sealed" => "seal",
                _ => "cover",
            };
            actions.push(schema(format!("{verb}({t})"), vec![], vec![fact(format!("{f}({t})"))]));
            fluents.push(format!("{f}({t})"));
        }
        let pre = needs.map(|n| vec![fact(format!("{n}({t})"))]).unwrap_or_default();
        actions.push(schema(format!("pack({t})"), pre, vec![fact(format!("packed({t})"))]));
        fluents.push(format!("packed({t})"));
    }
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
    Domain { name: "packing", actions, statics: State::new(), fluents, demos, tasks, ..Domain::default() }
}

/// The light things of [`moving`], which the robot can grip; and its crates, which can be
/// shoved from room to room but not lifted.
const LIGHT: [&str; 4] = ["cup", "book", "keys", "ball"];
const BOXES: [&str; 2] = ["box", "crate"];
/// Things that are only ever in a crate: too heavy to grip (`anvil`, `dumbbell`), or small and
/// kept in the box (`ring`).
const PACKED: [&str; 3] = ["anvil", "dumbbell", "ring"];

/// The world's own law of where things are, in its own words: a thing is `found` in a room
/// when it lies there, when the robot grips it there, or when it is held by something found
/// there. Nothing in it is a word of Sigma's own laws (`knowledge/world/laws.txt`), and its
/// arguments come in another order (the room first, the holder first).
const MOVING_LAWS: &str = "found(?r,?t) :- lies(?r,?t).\n\
     found(?r,?t) :- holds(?c,?t), found(?r,?c).\n\
     found(?r,?t) :- gripping(?t), robot(?r).";

/// A robot moving things about the house of [`crate::harder`]: it drives through doors
/// (`link(a,b)`), grips one light thing at a time (`gripping(t)`, `empty(gripper)`), puts it
/// down where it is (`lies(r,t)`), stows it in a crate or takes it out (`holds(c,t)`), and
/// shoves a crate through a door with everything in it. Where a thing is found
/// ([`MOVING_LAWS`]) is the world's own law, and Sigma is never told it. The demonstrations
/// only use the box, and only light things; [`Split::Seen`] tasks have a light thing found in
/// another room or stowed in the box. [`Split::Inside`] tasks start with heavy or small things
/// in the crate (the ring in the box, in the crate) and want them found in another room.
///
/// Before, this world was written in the words of Sigma's own laws of space (`within`, `in`,
/// `inside`, `holding`, `at`, the same three rules in the same order), so the law Sigma
/// started with was the world's law word for word. Now it is not, and what is in a crate going
/// where the crate goes is something Sigma would have to learn.
pub fn moving() -> Domain {
    let all_things: Vec<&str> = LIGHT.iter().chain(&PACKED).chain(&BOXES).copied().collect();
    let mut actions = Vec::new();
    let mut statics = State::new();
    let mut fluents: Vec<String> = ROOMS.iter().map(|r| format!("robot({r})")).collect();
    fluents.push("empty(gripper)".into());
    let door = |a: &str, b: &str| DOORS.iter().any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b));
    let empty = || "empty(gripper)".to_string();
    for a in ROOMS {
        for b in ROOMS {
            if a == b || !door(a, b) {
                continue;
            }
            statics.insert(format!("link({a},{b})"), 1);
            let robot = |r: &str| fact(format!("robot({r})"));
            actions.push(schema(
                format!("drive({a},{b})"),
                vec![robot(a), fact(format!("link({a},{b})"))],
                vec![robot(b), (format!("robot({a})"), 0)],
            ));
            for c in BOXES {
                actions.push(schema(
                    format!("shove({c},{a},{b})"),
                    vec![robot(a), fact(format!("lies({a},{c})")), fact(format!("link({a},{b})"))],
                    vec![
                        robot(b),
                        (format!("robot({a})"), 0),
                        fact(format!("lies({b},{c})")),
                        (format!("lies({a},{c})"), 0),
                    ],
                ));
            }
        }
    }
    for r in ROOMS {
        for &t in &all_things {
            fluents.push(format!("lies({r},{t})"));
            fluents.push(format!("found({r},{t})"));
        }
        for t in LIGHT {
            let (robot, here, gripping) =
                (fact(format!("robot({r})")), format!("lies({r},{t})"), format!("gripping({t})"));
            actions.push(schema(
                format!("grab({t},{r})"),
                vec![robot.clone(), fact(here.clone()), fact(empty())],
                vec![fact(gripping.clone()), (here.clone(), 0), (empty(), 0)],
            ));
            actions.push(schema(
                format!("release({t},{r})"),
                vec![robot.clone(), fact(gripping.clone())],
                vec![fact(here), (gripping.clone(), 0), fact(empty())],
            ));
            for c in BOXES {
                let held = format!("holds({c},{t})");
                actions.push(schema(
                    format!("stow({t},{c},{r})"),
                    vec![robot.clone(), fact(format!("lies({r},{c})")), fact(gripping.clone())],
                    vec![fact(held.clone()), (gripping.clone(), 0), fact(empty())],
                ));
                actions.push(schema(
                    format!("unstow({t},{c},{r})"),
                    vec![robot.clone(), fact(format!("lies({r},{c})")), fact(held.clone()), fact(empty())],
                    vec![fact(gripping.clone()), (held, 0), (empty(), 0)],
                ));
            }
        }
    }
    for t in LIGHT {
        fluents.push(format!("gripping({t})"));
    }
    for t in LIGHT.iter().chain(&PACKED).chain(&["box"]) {
        for c in BOXES.iter().filter(|c| *c != t) {
            fluents.push(format!("holds({c},{t})"));
        }
    }
    let dynamics = Dynamics { laws: parse_laws(MOVING_LAWS), processes: Vec::new() };
    let mut rng = StdRng::seed_from_u64(0x5167_B0C5);
    let start = |rng: &mut StdRng, packed: &[&str]| -> State {
        let mut s = State::new();
        s.insert(format!("robot({})", ROOMS.choose(rng).expect("rooms")), 1);
        s.insert(empty(), 1);
        for c in BOXES {
            s.insert(format!("lies({},{c})", ROOMS.choose(rng).expect("rooms")), 1);
        }
        for t in LIGHT {
            if rng.gen_bool(0.25) {
                s.insert(format!("holds(box,{t})"), 1);
            } else {
                s.insert(format!("lies({},{t})", ROOMS.choose(rng).expect("rooms")), 1);
            }
        }
        for t in packed {
            let c = if *t == "ring" { "box" } else { "crate" };
            s.insert(format!("holds({c},{t})"), 1);
        }
        s
    };
    let room_of = |s: &State, t: &str| -> String {
        let mut s = s.clone();
        dynamics.close(&mut s);
        ROOMS.iter().find(|r| s.contains_key(&format!("found({r},{t})"))).expect("somewhere").to_string()
    };
    let elsewhere = |rng: &mut StdRng, s: &State, t: &str| -> Fact {
        let from = room_of(s, t);
        let to: Vec<&str> = ROOMS.iter().filter(|r| **r != from).copied().collect();
        fact(format!("found({},{t})", to.choose(rng).expect("another room")))
    };
    let seen_task = |rng: &mut StdRng, i: usize| -> Task {
        let s = start(rng, &[]);
        let t = LIGHT.choose(rng).expect("things");
        let goal = if i % 3 == 2 && !s.contains_key(&format!("holds(box,{t})")) {
            vec![fact(format!("holds(box,{t})"))]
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
            // The box, with the ring in it, in the crate.
            s.retain(|k, _| !(k.starts_with("lies(") && k.ends_with(",box)")));
            s.insert("holds(crate,box)".into(), 1);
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
