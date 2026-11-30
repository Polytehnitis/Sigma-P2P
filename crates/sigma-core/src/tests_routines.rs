//! Routines: "when X, do Y" in plain English, firing on observations by pushing goals.

use super::*;
use crate::language::PhraseBook;
use crate::routines::{describe, parse_routine};
use PredicateRole::*;

fn preds() -> Vec<PredicateSchema> {
    vec![
        PredicateSchema::binary("GoalBackup", Goal),
        PredicateSchema::binary("GoalWaterPlants", Goal),
        PredicateSchema::binary("SubgoalMountNAS", Subgoal),
        PredicateSchema::binary("DoorOpen", Context),
        PredicateSchema::binary("LightsOn", Context),
        PredicateSchema::binary("ActionDeleteBackups", Action),
    ]
}

fn engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for p in preds() {
        e.register_predicate(&p).unwrap();
    }
    e
}

fn read(s: &str) -> Result<crate::routines::Routine, String> {
    parse_routine(s, &preds(), &PhraseBook::default())
}

#[test]
fn routines_are_read_against_the_predicates() {
    let r = read("When the NAS is mounted, back up my files.").unwrap();
    assert_eq!(r.when, [("SubgoalMountNAS".to_string(), 1)]);
    assert_eq!(r.then, ["GoalBackup"]);
    let r = read("Back up my files whenever the door is open").unwrap();
    assert_eq!(r.when, [("DoorOpen".to_string(), 1)]);
    let r = read("If the door is open and the lights are off, then water the plants and back up").unwrap();
    assert_eq!(r.when, [("DoorOpen".to_string(), 1), ("LightsOn".to_string(), 0)]);
    assert_eq!(r.then, ["GoalWaterPlants", "GoalBackup"]);
    assert!(describe(&r).contains("I will water plants and backup"), "{}", describe(&r));
}

#[test]
fn what_is_not_understood_is_said() {
    assert!(read("back up my files").unwrap_err().contains("when"));
    assert!(read("When the moon is full, back up").unwrap_err().contains("the moon is full"));
    // Language never names an action, so neither can a routine.
    assert!(read("When the door is open, delete the backups").unwrap_err().contains("delete the backups"));
    // A consequence must be a goal, not a report.
    assert!(read("When the door is open, the lights are on").is_err());
}

#[test]
fn a_routine_fires_once_when_its_last_condition_becomes_true() {
    let mut e = engine();
    e.add_routine(read("If the door is open and the lights are off, water the plants").unwrap()).unwrap();
    let obs = |p: &str, v: usize| vec![(p.to_string(), v)];
    assert!(e.fire_routines(&obs("LightsOn", 0)).is_empty(), "the door is not open yet");
    let fired = e.fire_routines(&obs("DoorOpen", 1));
    assert_eq!(fired.len(), 1);
    assert!(e.goal_stack.contains(&"GoalWaterPlants".to_string()));
    e.goal_stack.clear();
    // Still true: not again.
    assert!(e.fire_routines(&obs("DoorOpen", 1)).is_empty());
    assert!(e.goal_stack.is_empty());
    // Closed and opened again: again.
    assert!(e.fire_routines(&obs("DoorOpen", 0)).is_empty());
    assert_eq!(e.fire_routines(&obs("DoorOpen", 1)).len(), 1);
}

#[test]
fn routines_are_stored_and_synced() {
    let dir = std::env::temp_dir().join(format!("sigma-routines-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = FactorStore::open(dir.join("a.redb")).unwrap();
    let b = FactorStore::open(dir.join("b.redb")).unwrap();
    a.save_routine("When the NAS is mounted, back up my files").unwrap();
    a.save_routine("When the door is open, water the plants").unwrap();
    assert_eq!(a.load_routines().unwrap().len(), 2);
    let mut other = engine();
    let from = a.load_or_create_identity().unwrap().author_pubkey();
    let report = b.merge_sync_state(from, a.export_sync_state().unwrap()).unwrap();
    b.refresh_engine(&mut other, &report).unwrap();
    assert_eq!(other.routines().len(), 2);
    assert_eq!(other.routines()[0].then, ["GoalBackup"]);
    assert!(b.delete_routine("when the nas is mounted back up my files").unwrap());
    let report = a.merge_sync_state(from, b.export_sync_state().unwrap()).unwrap();
    let mut mine = engine();
    a.refresh_engine(&mut mine, &report).unwrap();
    assert_eq!(mine.routines().len(), 1);
    // A routine whose predicates this device lacks is reported, not kept.
    let failed = SigmaEngine::new().load_routines(&a.load_routines().unwrap(), &PhraseBook::default());
    assert_eq!(failed.len(), 1);
}

/// "When …, open notepad": a routine may name a desktop command; it still asks first.
#[test]
fn a_routine_can_open_an_app() {
    let preds = vec![PredicateSchema::binary("LightsOn", PredicateRole::Context)];
    let r =
        crate::routines::parse_routine("When the lights are on, open notepad", &preds, &Default::default()).unwrap();
    assert_eq!(r.then, vec!["desktop.open(notepad)".to_string()]);
    assert!(crate::routines::describe(&r).contains("I will open \"notepad\""));
}
