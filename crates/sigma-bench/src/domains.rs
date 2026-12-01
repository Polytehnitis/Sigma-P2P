//! The benchmark's worlds. Each is built from a few kinds of action applied to every object of
//! the right kind, the way the world really works; Sigma only ever sees the ground actions and
//! facts (`load(memo,editor)`, `loaded(memo)`).

use crate::{Domain, Split, Task};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use sigma_core::planner::{ActionSchema, Fact, State};

/// Every domain, in report order.
pub fn all() -> Vec<Domain> {
    vec![office(), rooms()]
}

pub(crate) fn fact(atom: String) -> Fact {
    (atom, 1)
}

pub(crate) fn schema(action: String, pre: Vec<Fact>, eff: Vec<Fact>) -> ActionSchema {
    let pre: Vec<(&str, usize)> = pre.iter().map(|(a, x)| (a.as_str(), *x)).collect();
    let eff: Vec<(&str, usize)> = eff.iter().map(|(a, x)| (a.as_str(), *x)).collect();
    ActionSchema::new(&action, &pre, &eff)
}

pub(crate) fn state(facts: impl IntoIterator<Item = String>) -> State {
    facts.into_iter().map(|a| (a, 1)).collect()
}

/// Office work: open an app, load a document into the app it belongs to, edit, save, then print
/// it (with the printer on) or send it (with the mail app open).
///
/// The demonstrations use the editor, the paint app and the mail app, and four documents. The
/// spreadsheet app and the documents that belong to it, and two more documents for the editor
/// and paint, are never shown.
pub fn office() -> Domain {
    let apps = ["editor", "paint", "mailer", "sheets"];
    // Each document and the app it opens in; the first two of each app are seen.
    let docs = [
        ("memo", "editor", true),
        ("letter", "editor", true),
        ("essay", "editor", false),
        ("photo", "paint", true),
        ("logo", "paint", true),
        ("sketch", "paint", false),
        ("budget", "sheets", false),
        ("invoice", "sheets", false),
    ];
    let seen: Vec<&str> = docs.iter().filter(|d| d.2).map(|d| d.0).collect();
    let unseen: Vec<&str> = docs.iter().filter(|d| !d.2).map(|d| d.0).collect();

    let mut actions = vec![schema("power_on(printer)".into(), vec![], vec![fact("on(printer)".into())])];
    for a in apps {
        actions.push(schema(format!("open({a})"), vec![], vec![fact(format!("running({a})"))]));
        actions.push(schema(
            format!("close({a})"),
            vec![fact(format!("running({a})"))],
            vec![(format!("running({a})"), 0)],
        ));
    }
    for (d, _, _) in docs {
        for a in apps {
            actions.push(schema(
                format!("load({d},{a})"),
                vec![fact(format!("running({a})")), fact(format!("fits({d},{a})"))],
                vec![fact(format!("loaded({d})"))],
            ));
        }
        actions.push(schema(
            format!("edit({d})"),
            vec![fact(format!("loaded({d})"))],
            vec![fact(format!("edited({d})"))],
        ));
        actions.push(schema(
            format!("save({d})"),
            vec![fact(format!("edited({d})"))],
            vec![fact(format!("saved({d})"))],
        ));
        actions.push(schema(
            format!("print({d})"),
            vec![fact(format!("saved({d})")), fact("on(printer)".into())],
            vec![fact(format!("printed({d})"))],
        ));
        actions.push(schema(
            format!("send({d})"),
            vec![fact(format!("saved({d})")), fact("running(mailer)".into())],
            vec![fact(format!("sent({d})"))],
        ));
    }
    let statics = state(docs.iter().map(|(d, a, _)| format!("fits({d},{a})")));
    let mut fluents = vec!["on(printer)".to_string()];
    fluents.extend(apps.iter().map(|a| format!("running({a})")));
    for (d, _, _) in docs {
        for f in ["loaded", "edited", "saved", "printed", "sent"] {
            fluents.push(format!("{f}({d})"));
        }
    }

    let mut rng = StdRng::seed_from_u64(0x5167_0FF1);
    // A random start: some apps open, the printer perhaps on, and each document some way along
    // (loaded, then edited, then saved). `fresh` documents start untouched.
    let random_start = |rng: &mut StdRng, fresh: &[&str]| -> State {
        let mut s = State::new();
        for a in apps {
            if rng.gen_bool(0.35) {
                s.insert(format!("running({a})"), 1);
            }
        }
        if rng.gen_bool(0.3) {
            s.insert("on(printer)".into(), 1);
        }
        for (d, _, _) in docs {
            let progress = if fresh.contains(&d) { 0 } else { rng.gen_range(0..=3) };
            for f in ["loaded", "edited", "saved"].iter().take(progress) {
                s.insert(format!("{f}({d})"), 1);
            }
        }
        s
    };
    let goal_for = |rng: &mut StdRng, d: &str| -> Fact {
        let kind = ["saved", "printed", "sent"].choose(rng).expect("kinds");
        fact(format!("{kind}({d})"))
    };
    // Unseen documents stay untouched in every start, so nothing is ever learned from them by
    // accident; the start of a task about one leaves the rest random.
    let task = |rng: &mut StdRng, split: Split, pool: &[&str], n: usize| -> Task {
        let mut chosen: Vec<&str> = pool.choose_multiple(rng, n).copied().collect();
        chosen.sort();
        let mut fresh = unseen.clone();
        fresh.extend(&chosen);
        let start = random_start(rng, &fresh);
        let mut goal: Vec<Fact> = chosen.iter().map(|d| goal_for(rng, d)).collect();
        if split == Split::Longer {
            // Two different things to do, from untouched documents.
            goal = vec![fact(format!("printed({})", chosen[0])), fact(format!("sent({})", chosen[1]))];
        }
        Task { split, start, goal }
    };
    // Demonstrations close the spreadsheet app if it happens to be open, so it is never seen.
    let mut demos: Vec<Task> = (0..14).map(|_| task(&mut rng, Split::Seen, &seen, 1)).collect();
    for d in &mut demos {
        d.start.remove("running(sheets)");
    }
    let mut tasks: Vec<Task> = (0..12).map(|_| task(&mut rng, Split::Seen, &seen, 1)).collect();
    tasks.extend((0..12).map(|_| task(&mut rng, Split::UnseenObjects, &unseen, 1)));
    tasks.extend((0..6).map(|_| task(&mut rng, Split::Longer, &seen, 2)));
    Domain { name: "office", actions, statics, fluents, demos, tasks, ..Domain::default() }
}

/// Moving about a house and carrying things: go through a door to the next room, pick up a
/// thing in the room you are in, put it down there.
///
/// The demonstrations stay in the hall, kitchen, study and bedroom and carry the cup and the
/// book. The garage, garden, attic and cellar, the keys and the ball are never shown.
pub fn rooms() -> Domain {
    let seen_rooms = ["hall", "kitchen", "study", "bedroom"];
    let unseen_rooms = ["garage", "garden", "attic", "cellar"];
    let rooms: Vec<&str> = seen_rooms.iter().chain(&unseen_rooms).copied().collect();
    let seen_things = ["cup", "book"];
    let unseen_things = ["keys", "ball"];
    let things: Vec<&str> = seen_things.iter().chain(&unseen_things).copied().collect();
    let doors = [
        ("hall", "kitchen"),
        ("hall", "study"),
        ("study", "bedroom"),
        ("kitchen", "garden"),
        ("hall", "garage"),
        ("bedroom", "attic"),
        ("kitchen", "cellar"),
    ];
    let door = |a: &str, b: &str| doors.iter().any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b));

    let mut actions = Vec::new();
    for &a in &rooms {
        for &b in &rooms {
            if a != b {
                actions.push(schema(
                    format!("go({a},{b})"),
                    vec![fact(format!("at({a})")), fact(format!("door({a},{b})"))],
                    vec![(format!("at({a})"), 0), fact(format!("at({b})"))],
                ));
            }
        }
        for &t in &things {
            actions.push(schema(
                format!("pick({t},{a})"),
                vec![fact(format!("at({a})")), fact(format!("in({t},{a})"))],
                vec![(format!("in({t},{a})"), 0), fact(format!("holding({t})"))],
            ));
            actions.push(schema(
                format!("drop({t},{a})"),
                vec![fact(format!("at({a})")), fact(format!("holding({t})"))],
                vec![(format!("holding({t})"), 0), fact(format!("in({t},{a})"))],
            ));
        }
    }
    let mut statics = State::new();
    for &a in &rooms {
        for &b in &rooms {
            if a != b && door(a, b) {
                statics.insert(format!("door({a},{b})"), 1);
            }
        }
    }
    let mut fluents: Vec<String> = rooms.iter().map(|r| format!("at({r})")).collect();
    for &t in &things {
        fluents.push(format!("holding({t})"));
        fluents.extend(rooms.iter().map(|r| format!("in({t},{r})")));
    }

    let mut rng = StdRng::seed_from_u64(0x5167_4005);
    // A start: Sigma in one of `where_`, and each thing of `carry` in one of `where_`. Things
    // not in `carry` are nowhere, so nothing is learned about them by accident.
    let start = |rng: &mut StdRng, where_: &[&str], carry: &[&str]| -> State {
        let mut s = State::new();
        s.insert(format!("at({})", where_.choose(rng).expect("rooms")), 1);
        for t in carry {
            s.insert(format!("in({t},{})", where_.choose(rng).expect("rooms")), 1);
        }
        s
    };
    let thing_in = |s: &State, t: &str| -> Option<String> {
        s.keys().find_map(|k| k.strip_prefix(&format!("in({t},")).map(|r| r.trim_end_matches(')').to_string()))
    };
    // A goal: a thing taken to another room, or (now and then) just going somewhere.
    let carry_goal = |rng: &mut StdRng, s: &State, t: &str, where_: &[&str]| -> Fact {
        let from = thing_in(s, t);
        let to = where_.iter().filter(|r| Some(r.to_string()) != from).copied().collect::<Vec<_>>();
        fact(format!("in({t},{})", to.choose(rng).expect("another room")))
    };
    let seen_task = |rng: &mut StdRng, split: Split| -> Task {
        let s = start(rng, &seen_rooms, &seen_things);
        let goal = if rng.gen_bool(0.25) {
            let here = s.keys().find(|k| k.starts_with("at(")).cloned();
            let to: Vec<&str> = seen_rooms.iter().filter(|r| Some(format!("at({r})")) != here).copied().collect();
            vec![fact(format!("at({})", to.choose(rng).expect("a room")))]
        } else {
            let t = seen_things.choose(rng).expect("things");
            vec![carry_goal(rng, &s, t, &seen_rooms)]
        };
        Task { split, start: s, goal }
    };
    let demos: Vec<Task> = (0..14).map(|_| seen_task(&mut rng, Split::Seen)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|_| seen_task(&mut rng, Split::Seen)).collect();
    // Unseen: a thing never carried, or a room never entered, or both.
    for i in 0..12 {
        let task = match i % 3 {
            0 => {
                let t = unseen_things.choose(&mut rng).expect("things");
                let mut s = start(&mut rng, &seen_rooms, &seen_things);
                s.insert(format!("in({t},{})", seen_rooms.choose(&mut rng).expect("rooms")), 1);
                let goal = vec![carry_goal(&mut rng, &s, t, &seen_rooms)];
                Task { split: Split::UnseenObjects, start: s, goal }
            }
            1 => {
                let s = start(&mut rng, &seen_rooms, &seen_things);
                let t = seen_things.choose(&mut rng).expect("things");
                let goal = vec![fact(format!("in({t},{})", unseen_rooms.choose(&mut rng).expect("rooms")))];
                Task { split: Split::UnseenObjects, start: s, goal }
            }
            _ => {
                let s = start(&mut rng, &rooms, &things);
                let t = things.choose(&mut rng).expect("things");
                let goal = vec![carry_goal(&mut rng, &s, t, &rooms)];
                Task { split: Split::UnseenObjects, start: s, goal }
            }
        };
        tasks.push(task);
    }
    // Longer: both seen things to rooms they are not in, at once.
    for _ in 0..6 {
        let s = start(&mut rng, &seen_rooms, &seen_things);
        let goal = seen_things.iter().map(|t| carry_goal(&mut rng, &s, t, &seen_rooms)).collect();
        tasks.push(Task { split: Split::Longer, start: s, goal });
    }
    Domain { name: "rooms", actions, statics, fluents, demos, tasks, ..Domain::default() }
}
