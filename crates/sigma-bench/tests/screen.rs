//! The desktop Sigma knows only through the screen: it does at least as well as when the floors
//! were set, and looking after every action does better than looking once.

use sigma_bench::screen::{check_tasks, run, Seeing};
use sigma_bench::Split;

/// (split, least fraction of tasks solved) when Sigma looks after every action.
const FLOORS: &[(Split, f32)] =
    &[(Split::Seen, 11.0 / 12.0), (Split::UnseenObjects, 1.0), (Split::Longer, 1.0), (Split::Surprises, 10.0 / 12.0)];

#[test]
fn every_task_is_one_the_desktop_allows() {
    check_tasks().unwrap();
}

#[test]
fn sigma_sees_what_its_actions_did() {
    let seeing = run(Seeing::EveryAction);
    println!("{seeing}");
    for &(split, floor) in FLOORS {
        let got = seeing.success(split);
        assert!(
            got + 1e-6 >= floor,
            "{}: {:.0}% solved, below the floor of {:.0}%",
            split.label(),
            100.0 * got,
            100.0 * floor
        );
    }
    let once = run(Seeing::AtStart);
    println!("{once}");
    for &(split, _) in FLOORS {
        assert!(seeing.success(split) > once.success(split), "{}: looking after every action helps", split.label());
    }
}
