//! File actions: backing up the user's folders, as an action the engine selects like any other.
//!
//! A file action is an action name in the `files.` namespace. The engine treats it as a plain
//! action name; this module gives it its built-in safety rule and the skill that links the
//! backup goal to it. The copying itself happens outside the engine, in the host's actuator
//! (the app uses the `sigma-backup` crate), which also holds the user's backup plan: which
//! folders to back up and where to. Plans name the user's own paths, so they are never part
//! of an action name, a skill, an episode or synced state.
//!
//! * [`BACKUP`] copies the plan's folders to its destination, incrementally. It waits for the
//!   user's **Confirm** every time, and an [`ActionManifest`](crate::ActionManifest) cannot
//!   relax that. Once taken it goes on the undo stack.
//! * [`UNDO_BACKUP`] reverses the newest backup that has not been undone yet: the files it
//!   added are removed from the destination and the ones it replaced are put back. It touches
//!   only the backup's own copies, never the folders that were backed up, and runs without a
//!   confirmation, since the user asked for it by pressing Undo.
//! * Any other name in the namespace waits for confirmation (and the actuator refuses it), so
//!   a malformed file action can never slip through unconfirmed.

use crate::{NodeIdentity, PredicateRole, PredicateSchema, SkillPackage};

/// The namespace every file action name starts with.
pub const PREFIX: &str = "files.";
/// Back up the user's chosen folders to the chosen destination.
pub const BACKUP: &str = "files.backup";
/// Reverse the newest backup that has not been undone.
pub const UNDO_BACKUP: &str = "files.undo_backup";
/// The goal a backup achieves ("back up my files" pushes it).
pub const BACKUP_GOAL: &str = "GoalBackup";
/// Name of the built-in skill that links [`BACKUP_GOAL`] to [`BACKUP`].
pub const BACKUP_SKILL: &str = "builtin:GoalBackup->files.backup";

/// Whether `action` is in the file namespace.
pub fn is_file_action(action: &str) -> bool {
    action.starts_with(PREFIX)
}

/// Built-in confirmation rule for a file action: `None` when `action` is not one.
pub(crate) fn needs_confirmation(action: &str) -> Option<bool> {
    is_file_action(action).then(|| action != UNDO_BACKUP)
}

/// Built-in reverse of a file action.
pub(crate) fn reverse_of(action: &str) -> Option<String> {
    (action == BACKUP).then(|| UNDO_BACKUP.to_string())
}

/// The skill Sigma starts with for its first goal: to reach [`BACKUP_GOAL`], take [`BACKUP`].
/// A v1 table over (goal, action) that strongly prefers the action while the goal is open,
/// signed by `author` (the node itself). It is deterministic, so every start makes the same
/// skill; the host saves it like a taught one, so its learned weights persist and follow the
/// user to their paired devices.
pub fn backup_skill(author: &NodeIdentity) -> SkillPackage {
    let mut skill = SkillPackage {
        skill_name: BACKUP_SKILL.into(),
        version: 1,
        author_pubkey: [0; 32],
        signature: Vec::new(),
        predicates: vec![
            PredicateSchema::binary(BACKUP_GOAL, PredicateRole::Goal),
            PredicateSchema::binary(BACKUP, PredicateRole::Action),
        ],
        factor_shape: vec![2, 2],
        // (goal, action): with the goal open, backing up is ten times likelier than not.
        factor_values: vec![1.0, 1.0, 1.0, 10.0],
    };
    author.sign_skill(&mut skill);
    skill
}
