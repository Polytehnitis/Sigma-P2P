//! File actions: the built-in backup skill, its confirmation and its undo.

use super::*;
use crate::files::{backup_skill, BACKUP, BACKUP_GOAL, UNDO_BACKUP};

fn backup_engine(id: &NodeIdentity) -> SigmaEngine {
    let mut engine = SigmaEngine::new();
    engine.compile_skill(backup_skill(id)).unwrap();
    engine.push_goal(BACKUP_GOAL);
    engine
}

#[test]
fn the_backup_skill_is_signed_and_deterministic() {
    let id = NodeIdentity::generate();
    let skill = backup_skill(&id);
    assert_eq!(skill.validate(), Ok(()));
    assert_eq!(skill, backup_skill(&id), "every start makes the same skill");
}

#[test]
fn the_backup_goal_selects_a_backup_that_waits_for_confirmation() {
    let id = NodeIdentity::generate();
    let mut engine = backup_engine(&id);
    let out = engine.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some(BACKUP));
    assert_eq!(out.awaiting_confirmation.as_ref().map(|p| p.action.as_str()), Some(BACKUP));
    assert!(engine.take_motor_commands().is_empty(), "nothing is copied without Confirm");
    assert!(engine.undo_stack().is_empty());
}

#[test]
fn a_confirmed_backup_can_be_undone_without_another_confirmation() {
    let id = NodeIdentity::generate();
    let mut engine = backup_engine(&id);
    let mut gate = ConfirmationGate::new();
    engine.cognitive_cycle();
    let (_, token) = gate.issue(&engine).unwrap();
    assert_eq!(gate.confirm(&mut engine, &token), Ok(BACKUP.to_string()));
    assert_eq!(engine.take_motor_commands(), [BACKUP]);
    assert_eq!(engine.undo_stack(), [BACKUP]);

    let undone = engine.undo().unwrap();
    assert_eq!(undone, Undone { action: BACKUP.into(), reverse_action: Some(UNDO_BACKUP.into()) });
    assert_eq!(engine.take_motor_commands(), [UNDO_BACKUP]);
    assert!(engine.undo_stack().is_empty());
}

#[test]
fn a_manifest_cannot_relax_the_backup_confirmation() {
    let id = NodeIdentity::generate();
    let mut engine = backup_engine(&id);
    let lax = ActionManifest::signed(&id, 1, vec![ActionSpec::reversible(BACKUP, "ActionNothing")]);
    engine.apply_action_manifest(&lax).unwrap();
    assert!(engine.needs_confirmation(BACKUP));
    assert!(!engine.needs_confirmation(UNDO_BACKUP));
    assert!(engine.needs_confirmation("files.delete_everything"), "unknown file actions wait");
    assert!(engine.cognitive_cycle().awaiting_confirmation.is_some());
}

#[test]
fn the_backup_goal_is_done_once_observed() {
    let id = NodeIdentity::generate();
    let mut engine = backup_engine(&id);
    engine.set_evidence(BACKUP_GOAL, 1).unwrap();
    let out = engine.cognitive_cycle();
    assert!(out.goal_stack.is_empty());
    assert_eq!(out.awaiting_confirmation, None);
}

#[test]
fn backing_up_is_understood_from_speech() {
    let id = NodeIdentity::generate();
    let engine = backup_engine(&id);
    let predicates: Vec<PredicateSchema> = engine.variables().iter().map(|v| v.schema.clone()).collect();
    let i = language::interpret("back up my files", 1.0, &predicates, &PhraseBook::default());
    assert_eq!(i.intent, Some(Intent::SetGoal(BACKUP_GOAL.into())));
}
