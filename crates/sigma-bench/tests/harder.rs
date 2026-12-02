//! The harder worlds run, and Sigma does at least as well in them as it did when the floors were
//! set. Raise a floor when Sigma gets better; a run that falls below one is a regression.

use sigma_bench::{harder, run, run_options, Domain, Split};

/// (domain, split, least fraction of tasks solved).
const FLOORS: &[(&str, Split, f32)] = &[
    ("long", Split::Seen, 1.0),
    ("long", Split::Longer, 1.0),
    ("one hand", Split::Seen, 1.0),
    ("one hand", Split::Composed, 1.0),
    ("devices", Split::Seen, 1.0),
    ("devices", Split::ByKind, 1.0),
    ("hidden", Split::Seen, 1.0),
    ("hidden", Split::Hidden, 1.0),
    ("told", Split::Seen, 1.0),
    ("told", Split::Told, 1.0),
    ("noisy office", Split::Seen, 1.0),
    ("noisy office", Split::UnseenObjects, 1.0),
    ("noisy office", Split::Longer, 1.0),
    ("locked", Split::Seen, 1.0),
    ("locked", Split::Untaught, 1.0),
    ("office, 3 demos", Split::Seen, 1.0),
    ("office, 3 demos", Split::UnseenObjects, 1.0),
    ("office, 3 demos", Split::Longer, 1.0),
    ("kitchen", Split::Seen, 1.0),
    ("kitchen", Split::UnseenObjects, 1.0),
    ("kitchen", Split::Routine, 1.0),
];

fn domain(name: &str) -> Domain {
    harder::all().into_iter().find(|d| d.name == name).expect("a harder domain")
}

/// Runs the domain called `name` and checks it against its floors.
fn at_least_as_well_as_before(name: &str) {
    let domain = domain(name);
    assert!(!domain.demos.is_empty());
    let report = run(&domain);
    println!("{report}");
    let floors: Vec<_> = FLOORS.iter().filter(|f| f.0 == name).collect();
    for split in Split::ALL {
        let has = domain.tasks.iter().any(|t| t.split == split);
        assert_eq!(
            has,
            floors.iter().any(|f| f.1 == split),
            "{name}: {split:?} has tasks if and only if it has a floor"
        );
    }
    for &&(_, split, floor) in &floors {
        let got = report.success(split);
        assert!(
            got + 1e-6 >= floor,
            "{name}, {}: {:.0}% solved, below the floor of {:.0}%",
            split.label(),
            100.0 * got,
            100.0 * floor
        );
    }
}

#[test]
fn long_tasks() {
    at_least_as_well_as_before("long");
}

#[test]
fn one_hand_tasks() {
    at_least_as_well_as_before("one hand");
}

#[test]
fn device_tasks() {
    at_least_as_well_as_before("devices");
}

#[test]
fn hidden_tasks() {
    at_least_as_well_as_before("hidden");
}

#[test]
fn told_tasks() {
    at_least_as_well_as_before("told");
}

#[test]
fn noisy_office_tasks() {
    at_least_as_well_as_before("noisy office");
}

#[test]
fn locked_tasks() {
    at_least_as_well_as_before("locked");
}

#[test]
fn few_demo_tasks() {
    at_least_as_well_as_before("office, 3 demos");
}

#[test]
fn every_floor_names_a_domain() {
    let names: Vec<&str> = harder::all().iter().map(|d| d.name).collect();
    for f in FLOORS {
        assert!(names.contains(&f.0), "{} is a harder domain", f.0);
    }
}

#[test]
fn long_tasks_are_beyond_one_plan() {
    let d = domain("long");
    let truth: Vec<_> = d.actions.iter().collect();
    for t in d.tasks.iter().filter(|t| t.split == Split::Longer) {
        let mut s = t.start.clone();
        s.extend(d.statics.clone());
        let n = sigma_bench::teacher_plan(&truth, &s, &t.goal).expect("solvable").len();
        assert!(n > sigma_core::planner::MAX_PLAN_LENGTH, "{:?} takes {n} steps", t.goal);
    }
}

#[test]
fn hidden_and_told_facts_are_really_not_shown() {
    let d = domain("hidden");
    let see = d.visible.expect("a partial view");
    let s = [("at(hall)".to_string(), 1), ("in(cup,kitchen)".to_string(), 1)].into_iter().collect();
    assert!(see(&s, "in(book,hall)") && !see(&s, "in(cup,kitchen)") && see(&s, "at(kitchen)"));
    assert!(d.tasks.iter().filter(|t| t.split == Split::Hidden).all(|t| {
        let thing = t.goal[0].0.trim_start_matches("in(").split(',').next().unwrap().to_string();
        !t.start.keys().any(|k| k.starts_with(&format!("in({thing},")) && see(&t.start, k))
    }));
    let told = domain("told");
    assert_eq!(told.withheld.len(), 4);
    assert!(told.withheld.iter().all(|f| told.statics.contains_key(f)), "withheld facts hold in the world");
    let mut e = sigma_bench::engine_for(&told);
    for s in &told.told {
        e.tell(s).unwrap_or_else(|err| panic!("{s}: {err}"));
    }
}

#[test]
fn kitchen_tasks() {
    at_least_as_well_as_before("kitchen");
}

#[test]
fn a_dish_is_one_goal_beyond_one_plan_of_single_actions() {
    let d = domain("kitchen");
    let truth: Vec<_> = d.actions.iter().collect();
    for t in d.tasks.iter().filter(|t| t.split == Split::Routine) {
        assert_eq!(t.goal.len(), 1);
        let n = sigma_bench::teacher_plan(&truth, &t.start, &t.goal).expect("solvable").len();
        assert!(n > sigma_core::planner::MAX_PLAN_LENGTH, "{:?} takes {n} steps", t.goal);
    }
}

#[test]
fn without_building_blocks_no_dish_is_cooked() {
    let report = run_options(&domain("kitchen"), false, true);
    println!("{report}");
    assert_eq!(report.solved(Split::Routine).0, 0);
    assert!(report.blocks.is_empty() && report.block_steps == 0);
}
