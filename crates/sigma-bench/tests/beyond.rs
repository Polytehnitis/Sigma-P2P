//! The worlds beyond the desktop run, Sigma does at least as well in them as when the floors
//! were set, and none of them is lined up for Sigma's knowledge files.
//!
//! The packing and moving worlds once named their hidden facts with the exact words of
//! Sigma's table of everyday things and laws of space, and handed the engine every atom it
//! would need, so their scores measured the knowledge files rather than Sigma. They are now
//! written in words of their own: their floors are what Sigma solves that way, and it solves
//! the same with its world model as without, which is the honest finding (it has no way yet to
//! learn laws, or to bring what it knows of things to words it was never shown).

use sigma_bench::{beyond, run, run_settings, Domain, Settings, Split};
use std::collections::BTreeSet;

/// (domain, split, least fraction of tasks solved).
const FLOORS: &[(&str, Split, f32)] = &[
    ("packing", Split::Seen, 8.0 / 12.0),
    ("packing", Split::Known, 3.0 / 12.0),
    ("packing", Split::Longer, 0.0),
    ("moving", Split::Seen, 9.0 / 12.0),
    ("moving", Split::Inside, 0.0),
    ("breakfast", Split::Seen, 1.0),
    ("breakfast", Split::UnseenObjects, 1.0),
    ("breakfast", Split::Timed, 1.0),
];

/// (domain, split, most fraction of tasks solved without the world model): what Sigma does
/// solve here, it solves because of what it knows of time.
const WITHOUT: &[(&str, Split, f32)] = &[("breakfast", Split::Timed, 0.0)];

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
    if name != "breakfast" {
        // Nothing here was written for the world model, and it adds nothing.
        for &&(_, split, _) in &floors {
            assert_eq!(report.success(split), without.success(split), "{name}, {}", split.label());
        }
    }
}

#[test]
fn packing_scores_what_sigma_works_out() {
    at_least_as_well_as_before("packing");
}

#[test]
fn moving_scores_what_sigma_works_out() {
    at_least_as_well_as_before("moving");
}

#[test]
fn breakfast_needs_knowing_what_takes_time() {
    at_least_as_well_as_before("breakfast");
}

/// The predicates of Sigma's laws of space, and the kinds and properties of its table of
/// everyday things.
fn knowledge_words() -> (BTreeSet<String>, BTreeSet<String>) {
    let mut predicates = BTreeSet::new();
    let laws = include_str!("../../sigma-core/knowledge/world/laws.txt");
    for line in laws.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        for piece in line.split(['(', ')', ',', ':', '-', '.', ' ']) {
            let p = piece.trim();
            if !p.is_empty() && !p.starts_with('?') && p.chars().all(|c| c.is_ascii_lowercase() || c == '_') {
                predicates.insert(p.to_string());
            }
        }
    }
    let mut kinds = BTreeSet::new();
    let things = include_str!("../../sigma-core/knowledge/world/things.txt");
    for line in things.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if let Some((kind, properties)) = line.split_once(':') {
            kinds.insert(kind.trim().to_string());
            predicates.extend(properties.split_whitespace().map(|p| p.trim_start_matches('-').to_string()));
        }
    }
    (predicates, kinds)
}

/// The predicates a world's atoms use, and their arguments: in its actions, facts and goals.
fn world_words(d: &Domain) -> (BTreeSet<String>, BTreeSet<String>) {
    let atoms = d
        .actions
        .iter()
        .flat_map(|a| a.preconditions.iter().chain(&a.effects).map(|f| f.0.clone()))
        .chain(d.statics.keys().cloned())
        .chain(d.fluents.iter().cloned())
        .chain(d.demos.iter().chain(&d.tasks).flat_map(|t| t.goal.iter().map(|g| g.0.clone())));
    let (mut predicates, mut arguments) = (BTreeSet::new(), BTreeSet::new());
    for atom in atoms {
        let mut parts = atom.split(['(', ')', ',']).filter(|w| !w.is_empty());
        predicates.extend(parts.next().map(str::to_string));
        arguments.extend(parts.map(str::to_string));
    }
    (predicates, arguments)
}

/// Regression for the audit: packing and moving used the knowledge files' own predicates
/// (`fragile(cup)`, `inside`, `within`) and pre-registered every withheld atom, so the world
/// model was handed its answers. Neither world now names a predicate of the laws or a property
/// of the table of things, packing packs nothing the table lists by name, and nothing is
/// withheld for the engine to fill in.
#[test]
fn no_world_is_written_in_the_knowledge_files_words() {
    let (known, kinds) = knowledge_words();
    assert!(known.contains("within") && known.contains("fragile") && kinds.contains("glass"), "{known:?}");
    for name in ["packing", "moving"] {
        let d = domain(name);
        let (predicates, arguments) = world_words(&d);
        let shared: Vec<&String> = predicates.intersection(&known).collect();
        assert!(shared.is_empty(), "{name} uses the knowledge files' predicates: {shared:?}");
        assert!(d.withheld.is_empty(), "{name} withholds {:?}", d.withheld);
        for law in &d.dynamics.laws {
            let head = law.head.0.split('(').next().unwrap_or_default();
            assert!(!known.contains(head), "{name}'s law for {head} is Sigma's own");
        }
        if name == "packing" {
            let listed: Vec<&String> = arguments.intersection(&kinds).collect();
            assert!(listed.is_empty(), "packing packs things the table lists: {listed:?}");
        }
    }
}

#[test]
fn unseen_things_are_never_shown_in_packing() {
    let d = domain("packing");
    let unseen = ["goblet", "figurine", "lemonade", "molasses", "machete", "awl", "sock", "mitten"];
    assert!(d.demos.iter().all(|t| t.goal.iter().all(|(g, _)| !unseen.iter().any(|u| g.contains(u)))));
    assert!(d.tasks.iter().any(|t| t.goal.iter().any(|(g, _)| unseen.iter().any(|u| g.contains(u)))));
}

#[test]
fn inside_tasks_are_about_things_that_cannot_be_gripped() {
    let d = domain("moving");
    for t in d.tasks.iter().filter(|t| t.split == Split::Inside) {
        let thing = t.goal[0].0.split([',', ')']).nth(1).unwrap().to_string();
        assert!(!d.actions.iter().any(|a| a.action.starts_with(&format!("grab({thing},"))), "{thing} can be gripped");
    }
}
