//! Harder worlds: each one aims at one thing the first two worlds ([`crate::domains`]) do not
//! ask of Sigma, now that it solves every task there.
//!
//! * [`long`]: long plans, beyond the planner's [`MAX_PLAN_LENGTH`] steps.
//! * [`one_hand`]: a shared resource (one free hand), and plans that first undo something no
//!   demonstration undid (put the cup down before picking up the book).
//! * [`devices`]: an action that needs different things for different kinds of object
//!   (`switch_on` needs a lamp plugged in, a torch charged, a kettle plugged in and filled).
//! * [`hidden`]: partial observability: Sigma only sees what is in the room it is in.
//! * [`told`]: facts the plan needs are not shown, only told in plain English.
//! * [`noisy`]: distractors flip at random after every action, and apps crash.
//! * [`locked`]: the plan needs an action no demonstration ever took (unlocking a door).
//! * [`few`]: the office world with 3 demonstrations instead of 14.
//! * [`kitchen`]: one goal whose plan repeats a routine three or four times, on ingredients the
//!   routine was never shown on: 14 to 18 steps for a single goal.
//!
//! [`MAX_PLAN_LENGTH`]: sigma_core::planner::MAX_PLAN_LENGTH

use crate::domains::{fact, office, schema};
use crate::{Domain, Split, Task};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use sigma_core::planner::{ActionSchema, Fact, State};

/// Every harder domain, in report order.
pub fn all() -> Vec<Domain> {
    vec![long(), one_hand(), devices(), hidden(), told(), noisy(), locked(), few(), kitchen()]
}

/// The house of [`crate::domains::rooms`]: eight rooms, a tree of doors.
pub(crate) const ROOMS: [&str; 8] = ["hall", "kitchen", "study", "bedroom", "garage", "garden", "attic", "cellar"];
pub(crate) const DOORS: [(&str, &str); 7] = [
    ("hall", "kitchen"),
    ("hall", "study"),
    ("study", "bedroom"),
    ("kitchen", "garden"),
    ("hall", "garage"),
    ("bedroom", "attic"),
    ("kitchen", "cellar"),
];

fn door(a: &str, b: &str) -> bool {
    DOORS.iter().any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b))
}

/// How a house works.
struct House<'a> {
    things: &'a [&'a str],
    /// Picking up needs a free hand, and holding something takes it.
    one_hand: bool,
    /// Doors that are locked until someone holding the keys unlocks them.
    locked: &'a [(&'a str, &'a str)],
}

impl House<'_> {
    fn is_locked(&self, a: &str, b: &str) -> bool {
        self.locked.iter().any(|&(x, y)| (x, y) == (a, b) || (y, x) == (a, b))
    }

    /// The ground actions, the static facts and the fluents.
    fn build(&self) -> (Vec<ActionSchema>, State, Vec<String>) {
        let mut actions = Vec::new();
        let mut statics = State::new();
        let mut fluents: Vec<String> = ROOMS.iter().map(|r| format!("at({r})")).collect();
        let locks = !self.locked.is_empty();
        for a in ROOMS {
            for b in ROOMS {
                if a == b {
                    continue;
                }
                let mut pre = vec![fact(format!("at({a})")), fact(format!("door({a},{b})"))];
                if locks {
                    pre.push(fact(format!("unlocked({a},{b})")));
                    actions.push(schema(
                        format!("unlock({a},{b})"),
                        vec![fact(format!("at({a})")), fact(format!("door({a},{b})")), fact("holding(keys)".into())],
                        vec![fact(format!("unlocked({a},{b})")), fact(format!("unlocked({b},{a})"))],
                    ));
                }
                actions.push(schema(
                    format!("go({a},{b})"),
                    pre,
                    vec![(format!("at({a})"), 0), fact(format!("at({b})"))],
                ));
                if door(a, b) {
                    statics.insert(format!("door({a},{b})"), 1);
                    if locks {
                        if self.is_locked(a, b) {
                            fluents.push(format!("unlocked({a},{b})"));
                        } else {
                            statics.insert(format!("unlocked({a},{b})"), 1);
                        }
                    }
                }
            }
            for &t in self.things {
                let mut pick_pre = vec![fact(format!("at({a})")), fact(format!("in({t},{a})"))];
                let mut pick_eff = vec![(format!("in({t},{a})"), 0), fact(format!("holding({t})"))];
                let mut drop_eff = vec![(format!("holding({t})"), 0), fact(format!("in({t},{a})"))];
                if self.one_hand {
                    pick_pre.push(fact("free(hands)".into()));
                    pick_eff.push(("free(hands)".into(), 0));
                    drop_eff.push(fact("free(hands)".into()));
                }
                actions.push(schema(format!("pick({t},{a})"), pick_pre, pick_eff));
                actions.push(schema(
                    format!("drop({t},{a})"),
                    vec![fact(format!("at({a})")), fact(format!("holding({t})"))],
                    drop_eff,
                ));
            }
        }
        if self.one_hand {
            fluents.push("free(hands)".into());
        }
        for &t in self.things {
            fluents.push(format!("holding({t})"));
            fluents.extend(ROOMS.iter().map(|r| format!("in({t},{r})")));
        }
        (actions, statics, fluents)
    }
}

/// A start: Sigma in one of `where_`, each of `carry` in one of `where_`, hands free.
fn house_start(rng: &mut StdRng, where_: &[&str], carry: &[&str]) -> State {
    let mut s = State::new();
    s.insert(format!("at({})", where_.choose(rng).expect("rooms")), 1);
    for t in carry {
        s.insert(format!("in({t},{})", where_.choose(rng).expect("rooms")), 1);
    }
    s
}

fn thing_in(s: &State, t: &str) -> Option<String> {
    s.keys().find_map(|k| k.strip_prefix(&format!("in({t},")).map(|r| r.trim_end_matches(')').to_string()))
}

fn here(s: &State) -> String {
    s.keys().find_map(|k| k.strip_prefix("at(")).map(|r| r.trim_end_matches(')').to_string()).expect("somewhere")
}

/// `t` to one of `where_` it is not in.
fn carry_to(rng: &mut StdRng, s: &State, t: &str, where_: &[&str]) -> Fact {
    let from = thing_in(s, t);
    let to: Vec<&str> = where_.iter().filter(|r| Some(r.to_string()) != from).copied().collect();
    fact(format!("in({t},{})", to.choose(rng).expect("another room")))
}

/// Long tasks: carrying three or four things across the whole house to different rooms, 16 to
/// 31 steps, more than the planner plans in one go ([`Split::Longer`]). [`Split::Seen`] tasks
/// carry one thing, as every demonstration does.
pub fn long() -> Domain {
    let things = ["cup", "book", "keys", "ball"];
    let house = House { things: &things, one_hand: false, locked: &[] };
    let (actions, statics, fluents) = house.build();
    let mut rng = StdRng::seed_from_u64(0x5167_1046);
    let single = |rng: &mut StdRng| -> Task {
        let s = house_start(rng, &ROOMS, &things);
        let t = things.choose(rng).expect("things");
        let goal = vec![carry_to(rng, &s, t, &ROOMS)];
        Task { split: Split::Seen, start: s, goal }
    };
    let demos: Vec<Task> = (0..14).map(|_| single(&mut rng)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|_| single(&mut rng)).collect();
    for i in 0..12 {
        let s = house_start(&mut rng, &ROOMS, &things);
        let mut chosen: Vec<&str> = things.choose_multiple(&mut rng, 3 + i % 2).copied().collect();
        chosen.sort();
        let goal = chosen.iter().map(|t| carry_to(&mut rng, &s, t, &ROOMS)).collect();
        tasks.push(Task { split: Split::Longer, start: s, goal });
    }
    Domain { name: "long", actions, statics, fluents, demos, tasks, ..Domain::default() }
}

/// Carrying with one hand: picking up needs a free hand (`free(hands)`), and holding something
/// takes it. Every demonstration carries one thing, starting with free hands ([`Split::Seen`]
/// tasks do too). [`Split::Composed`] tasks start with something else in hand, so the first
/// step is to put it down somewhere, which no demonstration did before a pick.
pub fn one_hand() -> Domain {
    let things = ["cup", "book", "keys", "ball"];
    let house = House { things: &things, one_hand: true, locked: &[] };
    let (actions, statics, fluents) = house.build();
    let mut rng = StdRng::seed_from_u64(0x5167_CA44);
    let single = |rng: &mut StdRng| -> Task {
        let mut s = house_start(rng, &ROOMS, &things);
        s.insert("free(hands)".into(), 1);
        let t = things.choose(rng).expect("things");
        let goal = vec![carry_to(rng, &s, t, &ROOMS)];
        Task { split: Split::Seen, start: s, goal }
    };
    let demos: Vec<Task> = (0..14).map(|_| single(&mut rng)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|_| single(&mut rng)).collect();
    for _ in 0..12 {
        // Holding one thing; another to carry.
        let mut s = house_start(&mut rng, &ROOMS, &things);
        let mut two: Vec<&str> = things.choose_multiple(&mut rng, 2).copied().collect();
        two.sort();
        let (held, t) = (two[0], two[1]);
        let was = format!("in({held},{})", thing_in(&s, held).expect("every thing is somewhere"));
        s.remove(&was);
        s.insert(format!("holding({held})"), 1);
        let goal = vec![carry_to(&mut rng, &s, t, &ROOMS)];
        tasks.push(Task { split: Split::Composed, start: s, goal });
    }
    Domain { name: "one hand", actions, statics, fluents, demos, tasks, ..Domain::default() }
}

/// Devices that work differently by kind. Every device has the same actions (`plug_in`,
/// `charge`, `fill`, `switch_on`, `switch_off`, `unplug`), but what `switch_on` needs depends on
/// what it is: a lamp must be plugged in, a torch charged, a kettle plugged in and full. What a
/// device is, and whether it has a plug, a battery or a spout, are static facts Sigma sees.
///
/// The demonstrations use two devices of each kind; [`Split::ByKind`] tasks switch on devices
/// of the same kinds that were never shown, from scratch.
pub fn devices() -> Domain {
    // (device, kind, seen)
    let devs = [
        ("lamp", "lamp", true),
        ("desk_lamp", "lamp", true),
        ("floor_lamp", "lamp", false),
        ("reading_lamp", "lamp", false),
        ("torch", "torch", true),
        ("lantern", "torch", true),
        ("flashlight", "torch", false),
        ("headlamp", "torch", false),
        ("kettle", "kettle", true),
        ("urn", "kettle", true),
        ("jug", "kettle", false),
        ("samovar", "kettle", false),
    ];
    let seen: Vec<&str> = devs.iter().filter(|d| d.2).map(|d| d.0).collect();
    let unseen: Vec<&str> = devs.iter().filter(|d| !d.2).map(|d| d.0).collect();
    let mut actions = Vec::new();
    let mut statics = State::new();
    let mut fluents = Vec::new();
    for (d, kind, _) in devs {
        let (plug, battery, spout) = (kind != "torch", kind == "torch", kind == "kettle");
        statics.insert(format!("{kind}({d})"), 1);
        let mut has = |what: &str, yes: bool| {
            if yes {
                statics.insert(format!("has_{what}({d})"), 1);
            }
        };
        has("plug", plug);
        has("battery", battery);
        has("spout", spout);
        actions.push(schema(
            format!("plug_in({d})"),
            vec![fact(format!("has_plug({d})"))],
            vec![fact(format!("plugged({d})"))],
        ));
        actions.push(schema(
            format!("unplug({d})"),
            vec![fact(format!("plugged({d})"))],
            vec![(format!("plugged({d})"), 0), (format!("on({d})"), 0)],
        ));
        actions.push(schema(
            format!("charge({d})"),
            vec![fact(format!("has_battery({d})"))],
            vec![fact(format!("charged({d})"))],
        ));
        actions.push(schema(
            format!("fill({d})"),
            vec![fact(format!("has_spout({d})"))],
            vec![fact(format!("full({d})"))],
        ));
        let needs = match kind {
            "lamp" => vec![fact(format!("plugged({d})"))],
            "torch" => vec![fact(format!("charged({d})"))],
            _ => vec![fact(format!("plugged({d})")), fact(format!("full({d})"))],
        };
        actions.push(schema(format!("switch_on({d})"), needs, vec![fact(format!("on({d})"))]));
        actions.push(schema(format!("switch_off({d})"), vec![fact(format!("on({d})"))], vec![(format!("on({d})"), 0)]));
        for f in ["plugged", "charged", "full", "on"] {
            fluents.push(format!("{f}({d})"));
        }
    }

    let mut rng = StdRng::seed_from_u64(0x5167_DE71);
    // A start: the seen devices some way along; unseen ones untouched, so nothing is learned
    // about them by accident.
    let start = |rng: &mut StdRng| -> State {
        let mut s = State::new();
        for (d, kind, is_seen) in devs {
            if !is_seen {
                continue;
            }
            for (f, can) in [("plugged", kind != "torch"), ("charged", kind == "torch"), ("full", kind == "kettle")] {
                if can && rng.gen_bool(0.3) {
                    s.insert(format!("{f}({d})"), 1);
                }
            }
        }
        s
    };
    let task = |rng: &mut StdRng, split: Split, pool: &[&str]| -> Task {
        let s = start(rng);
        let d = pool.choose(rng).expect("devices");
        Task { split, start: s, goal: vec![fact(format!("on({d})"))] }
    };
    let demos: Vec<Task> = (0..14).map(|_| task(&mut rng, Split::Seen, &seen)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|_| task(&mut rng, Split::Seen, &seen)).collect();
    // Each unseen device twice.
    for d in unseen.iter().cycle().take(12) {
        tasks.push(Task { split: Split::ByKind, start: start(&mut rng), goal: vec![fact(format!("on({d})"))] });
    }
    Domain { name: "devices", actions, statics, fluents, demos, tasks, ..Domain::default() }
}

/// Whether `atom` can be seen in `state` in the hidden house: where a thing lies is seen only
/// from inside that room.
fn in_view(state: &State, atom: &str) -> bool {
    match atom.strip_prefix("in(").and_then(|r| r.strip_suffix(')')).and_then(|r| r.split_once(',')) {
        Some((_, room)) => state.contains_key(&format!("at({room})")),
        None => true,
    }
}

/// The house, seen from inside: Sigma sees where things are only in the room it is in, both
/// while it watches the demonstrations and on its own. [`Split::Seen`] tasks start in the room
/// with the thing to carry; [`Split::Hidden`] tasks start somewhere else, so Sigma has to go
/// and look. Tasks get 16 more cycles, enough to walk the whole house.
pub fn hidden() -> Domain {
    let things = ["cup", "book", "keys", "ball"];
    let house = House { things: &things, one_hand: false, locked: &[] };
    let (actions, statics, fluents) = house.build();
    let mut rng = StdRng::seed_from_u64(0x5167_41DE);
    let task = |rng: &mut StdRng, split: Split| -> Task {
        loop {
            let s = house_start(rng, &ROOMS, &things);
            let t = things.choose(rng).expect("things");
            let in_sight = thing_in(&s, t) == Some(here(&s));
            if in_sight == (split == Split::Seen) {
                let goal = vec![carry_to(rng, &s, t, &ROOMS)];
                return Task { split, start: s, goal };
            }
        }
    };
    let demos: Vec<Task> =
        (0..14).map(|i| task(&mut rng, if i % 2 == 0 { Split::Seen } else { Split::Hidden })).collect();
    let demos = demos.into_iter().map(|t| Task { split: Split::Seen, ..t }).collect();
    let mut tasks: Vec<Task> = (0..12).map(|_| task(&mut rng, Split::Seen)).collect();
    tasks.extend((0..12).map(|_| task(&mut rng, Split::Hidden)));
    Domain {
        name: "hidden",
        actions,
        statics,
        fluents,
        demos,
        tasks,
        visible: Some(in_view),
        extra_budget: 16,
        ..Domain::default()
    }
}

/// The office world, where which app a new document opens in is not shown but told. Sigma is
/// told it for every document ("The memo opens in editor."): for the seen documents it also
/// sees it (`fits(memo,editor)`), which is how it can learn what the words stand for; for the
/// unseen ones it is only told ([`Split::Told`]). The invoice's app is told through a rule and
/// a fact ("Every bill opens in sheets." and "The invoice is a bill."), so it also needs a step
/// of deduction.
pub fn told() -> Domain {
    let mut d = office();
    d.name = "told";
    let unseen = ["essay", "sketch", "budget", "invoice"];
    let fits: Vec<(String, String)> = d
        .statics
        .keys()
        .filter_map(|k| k.strip_prefix("fits(")?.strip_suffix(')')?.split_once(','))
        .map(|(doc, app)| (doc.to_string(), app.to_string()))
        .collect();
    for (doc, app) in &fits {
        if unseen.contains(&doc.as_str()) {
            d.withheld.insert(format!("fits({doc},{app})"));
        }
        if doc == "invoice" {
            d.told.push(format!("Every bill opens in {app}."));
            d.told.push("The invoice is a bill.".into());
        } else {
            d.told.push(format!("The {doc} opens in {app}."));
        }
    }
    d.tasks.retain(|t| t.split != Split::Longer);
    for t in &mut d.tasks {
        if t.split == Split::UnseenObjects {
            t.split = Split::Told;
        }
    }
    d
}

/// The office world with distractors: a clock ticks, notifications come and go, the battery
/// runs low, and now and then an app crashes (it stops running) or the printer turns off,
/// whatever Sigma does. The tasks are the office's own.
pub fn noisy() -> Domain {
    let mut d = office();
    d.name = "noisy office";
    for (atom, p) in [
        ("tick(clock)", 0.5),
        ("popup(news)", 0.3),
        ("popup(update)", 0.2),
        ("low(battery)", 0.1),
        ("running(editor)", 0.04),
        ("running(paint)", 0.04),
        ("running(mailer)", 0.04),
        ("on(printer)", 0.04),
    ] {
        if !d.fluents.iter().any(|f| f == atom) {
            d.fluents.push(atom.into());
        }
        d.noise.push((atom.into(), p));
    }
    d
}

/// The house with two locked doors (hall to garage, kitchen to garden) that open for whoever
/// holds the keys and unlocks them. No demonstration goes through either door or unlocks
/// anything. [`Split::Seen`] tasks stay behind the open doors; [`Split::Untaught`] tasks need
/// to reach the garage or the garden, so Sigma has to find out what `unlock` does.
pub fn locked() -> Domain {
    let things = ["cup", "book", "keys"];
    let locks = [("hall", "garage"), ("kitchen", "garden")];
    let house = House { things: &things, one_hand: false, locked: &locks };
    let (actions, statics, fluents) = house.build();
    let inside: Vec<&str> = ROOMS.iter().filter(|r| !["garage", "garden"].contains(r)).copied().collect();
    let mut rng = StdRng::seed_from_u64(0x5167_10C4);
    let seen_task = |rng: &mut StdRng| -> Task {
        let s = house_start(rng, &inside, &things);
        let t = things.choose(rng).expect("things");
        let goal = vec![carry_to(rng, &s, t, &inside)];
        Task { split: Split::Seen, start: s, goal }
    };
    let demos: Vec<Task> = (0..14).map(|_| seen_task(&mut rng)).collect();
    let mut tasks: Vec<Task> = (0..12).map(|_| seen_task(&mut rng)).collect();
    for i in 0..12 {
        let mut s = house_start(&mut rng, &inside, &["cup", "book"]);
        // The keys in hand half the time, in a room otherwise.
        if i % 2 == 0 {
            s.insert("holding(keys)".into(), 1);
        } else {
            s.insert(format!("in(keys,{})", inside.choose(&mut rng).expect("rooms")), 1);
        }
        let out = ["garage", "garden"][(i / 2) % 2];
        let goal = if i % 3 == 0 {
            vec![fact(format!("at({out})"))]
        } else {
            let t = ["cup", "book"].choose(&mut rng).expect("things");
            vec![fact(format!("in({t},{out})"))]
        };
        tasks.push(Task { split: Split::Untaught, start: s, goal });
    }
    Domain { name: "locked", actions, statics, fluents, demos, tasks, ..Domain::default() }
}

/// The office world from 3 demonstrations instead of 14.
pub fn few() -> Domain {
    let mut d = office();
    d.name = "office, 3 demos";
    d.demos.truncate(3);
    d
}

/// Cooking: every ingredient goes through the same routine before it is in the pot (take it from
/// the pantry, wash it, chop it, add it to the pot), and a dish cooks once the stove is lit and
/// all of its ingredients are in the pot.
///
/// The routine is demonstrated on the carrot and the potato only. Each dish is demonstrated
/// cooking from a pot that already holds its ingredients, so Sigma learns what each dish needs
/// but never sees the routine on the other ingredients. [`Split::Seen`] tasks put a carrot or
/// potato in the pot; [`Split::Routine`] tasks cook a dish from scratch, one goal that takes
/// the routine three or four times over on ingredients it was never shown on (14 to 18 steps,
/// beyond the planner's [`MAX_PLAN_LENGTH`]); [`Split::UnseenObjects`] tasks, last, put one
/// such ingredient in the pot.
///
/// The kitchen has the invariants a real one has, and Sigma sees them: what is an ingredient
/// and which dish calls for which (facts that never change), and which ingredients are still
/// in the pantry. An ingredient is taken from the pantry and does not go back, so the ones no
/// demonstration touched sit in the pantry through every demonstration. To version-space
/// learning (OBSERVER's) that looks like something every action needs: taking the carrot
/// always happened with the onion in the pantry. A dish from scratch takes the onion out first,
/// and a planner that believed it would then think the carrot could no longer be taken.
///
/// [`MAX_PLAN_LENGTH`]: sigma_core::planner::MAX_PLAN_LENGTH
pub fn kitchen() -> Domain {
    let seen = ["carrot", "potato"];
    let unseen = ["onion", "leek", "bean", "kale"];
    let all: Vec<&str> = seen.iter().chain(&unseen).copied().collect();
    let dishes: [(&str, &[&str]); 4] = [
        ("chili", &["bean", "onion", "kale"]),
        ("soup", &["leek", "kale", "onion"]),
        ("stew", &["carrot", "onion", "leek", "bean"]),
        ("curry", &["potato", "bean", "leek", "kale"]),
    ];
    // How far along the routine an ingredient is, in order.
    let stages = ["held", "washed", "chopped"];
    let mut actions = vec![schema("light(stove)".into(), vec![], vec![fact("on(stove)".into())])];
    let mut fluents = vec!["on(stove)".to_string()];
    // What never changes: what is an ingredient, and what each dish calls for.
    let mut statics = State::new();
    for i in &all {
        statics.insert(format!("ingredient({i})"), 1);
    }
    for (dish, needs) in dishes {
        for i in needs {
            statics.insert(format!("calls_for({dish},{i})"), 1);
        }
    }
    for i in &all {
        let pantry = format!("in({i},pantry)");
        actions.push(schema(
            format!("take({i})"),
            vec![fact(pantry.clone())],
            vec![fact(format!("held({i})")), (pantry.clone(), 0)],
        ));
        fluents.push(pantry);
        actions.push(schema(
            format!("wash({i})"),
            vec![fact(format!("held({i})"))],
            vec![fact(format!("washed({i})"))],
        ));
        actions.push(schema(
            format!("chop({i})"),
            vec![fact(format!("held({i})")), fact(format!("washed({i})"))],
            vec![fact(format!("chopped({i})"))],
        ));
        actions.push(schema(
            format!("add({i},pot)"),
            vec![fact(format!("held({i})")), fact(format!("chopped({i})"))],
            vec![(format!("held({i})"), 0), fact(format!("in({i},pot)"))],
        ));
        for f in stages {
            fluents.push(format!("{f}({i})"));
        }
        fluents.push(format!("in({i},pot)"));
    }
    for (dish, needs) in dishes {
        let mut pre: Vec<Fact> = needs.iter().map(|i| fact(format!("in({i},pot)"))).collect();
        pre.push(fact("on(stove)".into()));
        actions.push(schema(format!("cook({dish})"), pre, vec![fact(format!("cooked({dish})"))]));
        fluents.push(format!("cooked({dish})"));
    }

    let mut rng = StdRng::seed_from_u64(0x5167_C00C);
    // Everything in the pantry, the stove perhaps lit; `ahead` ingredients some way along the
    // routine (`progress` stages, at random when `None`: taken from the pantry once there is
    // one), and `in_pot` ones in the pot.
    let start = |rng: &mut StdRng, ahead: &[&str], progress: Option<usize>, in_pot: &[&str]| -> State {
        let mut s = State::new();
        if rng.gen_bool(0.4) {
            s.insert("on(stove)".into(), 1);
        }
        for i in &all {
            if in_pot.contains(i) {
                s.insert(format!("in({i},pot)"), 1);
                for f in &stages[1..] {
                    s.insert(format!("{f}({i})"), 1);
                }
            } else if ahead.contains(i) {
                let n = progress.unwrap_or_else(|| rng.gen_range(0..=3));
                for f in stages.iter().take(n) {
                    s.insert(format!("{f}({i})"), 1);
                }
                if n == 0 {
                    s.insert(format!("in({i},pantry)"), 1);
                }
            } else {
                s.insert(format!("in({i},pantry)"), 1);
            }
        }
        s
    };
    // Putting `i` in the pot. Only the seen ingredients are ever part way along.
    let routine = |rng: &mut StdRng, split: Split, i: &str, progress: Option<usize>| -> Task {
        let s = if split == Split::Seen { start(rng, &seen, progress, &[]) } else { start(rng, &[], None, &[]) };
        Task { split, start: s, goal: vec![fact(format!("in({i},pot)"))] }
    };
    // The routine from the pantry, on each seen ingredient twice; then a few from part way.
    let mut demos: Vec<Task> =
        seen.iter().cycle().take(4).map(|i| routine(&mut rng, Split::Seen, i, Some(0))).collect();
    demos.extend(seen.iter().cycle().take(4).map(|i| routine(&mut rng, Split::Seen, i, None)));
    // Each dish twice, from a pot that already holds its ingredients and the stove off.
    for _ in 0..2 {
        for (dish, needs) in dishes {
            let mut s = start(&mut rng, &[], None, needs);
            s.remove("on(stove)");
            demos.push(Task { split: Split::Seen, start: s, goal: vec![fact(format!("cooked({dish})"))] });
        }
    }
    let mut tasks: Vec<Task> =
        (0..12).map(|k| routine(&mut rng, Split::Seen, seen[k % 2], if k < 6 { Some(0) } else { None })).collect();
    for k in 0..12 {
        let (dish, _) = dishes[k % dishes.len()];
        let s = start(&mut rng, &[], None, &[]);
        tasks.push(Task { split: Split::Routine, start: s, goal: vec![fact(format!("cooked({dish})"))] });
    }
    tasks.extend(unseen.iter().cycle().take(8).map(|i| routine(&mut rng, Split::UnseenObjects, i, None)));
    Domain { name: "kitchen", actions, statics, fluents, demos, tasks, ..Domain::default() }
}
