//! The worlds beyond the desktop run, Sigma does at least as well in them as when the floors
//! were set, and without its world model it does much worse: what it solves there, it solves
//! because of what it knows of things, of space and of time.

use sigma_bench::{beyond, run, run_settings, Domain, Settings, Split};

/// (domain, split, least fraction of tasks solved).
const FLOORS: &[(&str, Split, f32)] = &[
    ("packing", Split::Seen, 1.0),
    ("packing", Split::Known, 1.0),
    ("packing", Split::Longer, 1.0),
    ("moving", Split::Seen, 1.0),
    ("moving", Split::Inside, 1.0),
    ("breakfast", Split::Seen, 1.0),
    ("breakfast", Split::UnseenObjects, 1.0),
    ("breakfast", Split::Timed, 1.0),
];

/// (domain, split, most fraction of tasks solved without the world model).
const WITHOUT: &[(&str, Split, f32)] =
    &[("packing", Split::Known, 0.5), ("moving", Split::Inside, 0.0), ("breakfast", Split::Timed, 0.0)];

/// (domain, split, most actions Sigma takes over the teacher's, on the tasks it solves). Tea and
/// toast are made together: the toast while the kettle heats, not one after the other.
const STEP_CEILINGS: &[(&str, Split, f32)] = &[("breakfast", Split::Timed, 1.1)];

fn domain(name: &str) -> Domain {
    beyond::all().into_iter().find(|d| d.name == name).expect("a domain")
}

fn at_least_as_well_as_before(name: &str) {
    let domain = domain(name);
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
            "{name}, {}: {:.0}% solved, below {:.0}%",
            split.label(),
            100.0 * got,
            100.0 * floor
        );
    }
    for &(_, split, most) in STEP_CEILINGS.iter().filter(|c| c.0 == name) {
        let got = report.step_ratio(split).expect("tasks solved");
        assert!(got <= most + 1e-6, "{name}, {}: {got:.2}x the teacher's steps, above {most:.2}x", split.label());
    }
    let without = run_settings(&domain, Settings { world_model: false, ..Settings::default() });
    println!("without the world model:\n{without}");
    for &(_, split, most) in WITHOUT.iter().filter(|w| w.0 == name) {
        let got = without.success(split);
        assert!(got <= most + 1e-6, "{name}, {}: {:.0}% solved without the world model", split.label(), 100.0 * got);
    }
}

#[test]
fn packing_needs_knowing_what_things_are_like() {
    at_least_as_well_as_before("packing");
}

#[test]
fn moving_needs_knowing_what_is_inside_what() {
    at_least_as_well_as_before("moving");
}

#[test]
fn breakfast_needs_knowing_what_takes_time() {
    at_least_as_well_as_before("breakfast");
}

#[test]
fn kinds_are_never_shown_in_packing() {
    let d = domain("packing");
    assert_eq!(d.withheld.len(), d.statics.len());
    let unseen: Vec<&str> = ["wineglass", "mug", "wine", "beer", "razor", "chisel", "pillow", "sweater"].to_vec();
    assert!(d.demos.iter().all(|t| t.goal.iter().all(|(g, _)| !unseen.iter().any(|u| g.contains(u)))));
}

#[test]
fn inside_tasks_are_about_things_that_cannot_be_carried() {
    let d = domain("moving");
    for t in d.tasks.iter().filter(|t| t.split == Split::Inside) {
        let thing = t.goal[0].0.trim_start_matches("within(").split(',').next().unwrap().to_string();
        assert!(!d.actions.iter().any(|a| a.action.starts_with(&format!("take({thing},"))), "{thing} can be carried");
    }
}
