//! The benchmark runs, and Sigma does at least as well as it did when the floors were set.
//! Raise a floor when Sigma gets better; a run that falls below one is a regression.

use sigma_bench::{domains, run, run_with, Domain, Split};

/// (domain, split, least fraction of tasks solved).
const FLOORS: &[(&str, Split, f32)] = &[
    ("office", Split::Seen, 1.0),
    ("office", Split::UnseenObjects, 1.0),
    ("office", Split::Longer, 1.0),
    ("rooms", Split::Seen, 1.0),
    ("rooms", Split::UnseenObjects, 1.0),
    ("rooms", Split::Longer, 1.0),
];

/// Runs `domain` and checks it against its floors.
fn at_least_as_well_as_before(domain: Domain) {
    assert!(!domain.demos.is_empty());
    for split in [Split::Seen, Split::UnseenObjects, Split::Longer] {
        assert!(domain.tasks.iter().any(|t| t.split == split), "{} has {split:?} tasks", domain.name);
    }
    let report = run(&domain);
    println!("{report}");
    assert!(report.demonstrated > 0 && report.schemas_after_demos > 0, "Sigma learned from watching");
    for &(name, split, floor) in FLOORS.iter().filter(|f| f.0 == domain.name) {
        let got = report.success(split);
        assert!(
            got >= floor,
            "{name}, {}: {:.0}% solved, below the floor of {:.0}%",
            split.label(),
            100.0 * got,
            100.0 * floor
        );
    }
}

#[test]
fn office_tasks() {
    at_least_as_well_as_before(domains::office());
}

#[test]
fn rooms_tasks() {
    at_least_as_well_as_before(domains::rooms());
}

#[test]
fn every_task_is_one_the_world_allows() {
    let worlds = domains::all().into_iter().chain(sigma_bench::harder::all()).chain(sigma_bench::beyond::all());
    for domain in worlds {
        let truth: Vec<_> = domain.actions.iter().collect();
        for task in domain.demos.iter().chain(&domain.tasks) {
            let start = sigma_bench::start(&domain, task);
            let p = sigma_bench::teacher_plan_in(&truth, &domain.dynamics, &start, &task.goal)
                .unwrap_or_else(|| panic!("{}: {:?} cannot be solved", domain.name, task.goal));
            assert!(!p.is_empty(), "{}: {:?} already holds at the start", domain.name, task.goal);
        }
    }
}

#[test]
fn without_general_action_models_nothing_carries_over_to_new_objects() {
    let report = run_with(&domains::office(), true);
    println!("{report}");
    assert_eq!(report.solved(Split::UnseenObjects).0, 0);
}
