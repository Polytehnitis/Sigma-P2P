//! General action models: what an action does to *any* object, learned from what it did to a
//! few, as relational learners such as OBSERVER and FOIL generalize over constants.
//!
//! A learned action schema (see [`crate::planner`]) is about one ground action:
//! `load(memo,editor)` needs `running(editor)` and gives `loaded(memo)`. On its own it says
//! nothing about `load(budget,sheets)`. Yet the two are one action applied to different
//! arguments, and an action's name says which: the arguments in parentheses.
//!
//! * **Variables for arguments.** In each learned ground schema, an argument of the action
//!   that appears as an argument of a fact becomes a variable by its position: for
//!   `load(memo,editor)`, `running(editor)` reads `running(?2)` and `loaded(memo)` reads
//!   `loaded(?1)`. Facts about other objects stay as they are.
//! * **What every case shares.** The ground schemas of one action name and arity are joined by
//!   keeping the preconditions and effects they all have once their arguments are variables
//!   (the least general generalization of their version spaces). A precondition that held by
//!   chance for one object (another app happened to be open) does not hold for all of them, so
//!   it drops out; one that comes with the action (the app must be running) stays. Their trials
//!   and successes add up.
//! * **When it is trusted.** A general schema needs at least [`MIN_GROUNDINGS`] different ground
//!   actions behind it, and every effect must be about the action's arguments: an effect that
//!   names a fixed object (`desktop.open(Notepad)` brings `desktop.app.notepad` to the front)
//!   cannot be carried over to other arguments, so such an action is not generalized at all.
//! * **Using it.** For a ground action of the node's with no schema of its own, or with a
//!   learned schema built on fewer observations, the planner takes the general schema with
//!   this action's arguments put in ([`GeneralSchema::instantiate`]). A learned ground schema
//!   keeps its own effects; it only takes the general preconditions, which were tested on more
//!   cases.
//!
//! General schemas are computed from the ground schemas whenever they are needed, so they are
//! never stored or synced on their own, and every device that knows the same ground schemas
//! derives the same general ones.

use crate::planner::{ActionSchema, Fact};
use std::collections::BTreeMap;

/// Least number of different ground actions a general schema is learned from.
pub const MIN_GROUNDINGS: usize = 2;

/// An action name split into its name and arguments: `load(memo,editor)` is `load` and
/// `[memo, editor]`. A name with no parentheses, or empty ones, has no arguments.
pub fn split_call(name: &str) -> Option<(&str, Vec<&str>)> {
    let open = name.find('(')?;
    let inner = name[open + 1..].strip_suffix(')')?;
    if open == 0 || inner.trim().is_empty() || inner.contains(['(', ')']) {
        return None;
    }
    Some((&name[..open], inner.split(',').map(str::trim).collect()))
}

/// `atom` with every argument that is one of `args` replaced by its variable (`?1` for the
/// first). An argument repeated in `args` takes the first position's variable.
fn variablize(atom: &str, args: &[&str]) -> String {
    let Some((functor, own)) = split_call(atom) else { return atom.to_string() };
    let own: Vec<String> = own
        .iter()
        .map(|a| args.iter().position(|x| x == a).map_or_else(|| a.to_string(), |i| format!("?{}", i + 1)))
        .collect();
    format!("{functor}({})", own.join(","))
}

/// `atom` with its variables replaced by `args`. `None` when it names a variable `args` lacks.
fn substitute(atom: &str, args: &[&str]) -> Option<String> {
    let Some((functor, own)) = split_call(atom) else { return Some(atom.to_string()) };
    let own: Option<Vec<&str>> = own
        .iter()
        .map(|a| match a.strip_prefix('?') {
            Some(i) => i.parse::<usize>().ok().and_then(|i| args.get(i.checked_sub(1)?)).copied(),
            None => Some(*a),
        })
        .collect();
    Some(format!("{functor}({})", own?.join(",")))
}

fn mentions_variable(atom: &str) -> bool {
    split_call(atom).is_some_and(|(_, args)| args.iter().any(|a| a.starts_with('?')))
}

/// What an action does to its arguments, whatever they are.
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralSchema {
    /// The action's name without arguments, such as `load`.
    pub name: String,
    pub arity: usize,
    /// Facts over the variables `?1`, `?2`, … (and fixed objects), sorted.
    pub preconditions: Vec<Fact>,
    pub effects: Vec<Fact>,
    /// The ground actions it was learned from.
    pub groundings: Vec<String>,
    pub trials: u32,
    pub successes: u32,
}

impl GeneralSchema {
    /// The schema of the ground action `action` (whose name and arity must match), with its
    /// arguments put in for the variables.
    pub fn instantiate(&self, action: &str) -> Option<ActionSchema> {
        let (name, args) = split_call(action)?;
        if name != self.name || args.len() != self.arity {
            return None;
        }
        let facts = |f: &[Fact]| -> Option<Vec<Fact>> {
            let mut v: Vec<Fact> = f.iter().map(|(a, x)| Some((substitute(a, &args)?, *x))).collect::<Option<_>>()?;
            v.sort();
            v.dedup();
            Some(v)
        };
        Some(ActionSchema {
            action: action.to_string(),
            preconditions: facts(&self.preconditions)?,
            effects: facts(&self.effects)?,
            declared: false,
            trials: self.trials,
            successes: self.successes,
        })
    }
}

/// The general schemas the learned ground `schemas` support (see the module docs).
pub fn generalize<'a>(schemas: impl IntoIterator<Item = &'a ActionSchema>) -> Vec<GeneralSchema> {
    let mut groups: BTreeMap<(String, usize), Vec<&ActionSchema>> = BTreeMap::new();
    for s in schemas.into_iter().filter(|s| !s.declared) {
        if let Some((name, args)) = split_call(&s.action) {
            groups.entry((name.to_string(), args.len())).or_default().push(s);
        }
    }
    let mut out = Vec::new();
    for ((name, arity), group) in groups {
        if group.len() < MIN_GROUNDINGS {
            continue;
        }
        let lift = |s: &ActionSchema, facts: &[Fact]| -> Vec<Fact> {
            let args = split_call(&s.action).map(|c| c.1).unwrap_or_default();
            let mut v: Vec<Fact> = facts.iter().map(|(a, x)| (variablize(a, &args), *x)).collect();
            v.sort();
            v.dedup();
            v
        };
        let mut preconditions = lift(group[0], &group[0].preconditions);
        let mut effects = lift(group[0], &group[0].effects);
        for s in &group[1..] {
            let (pre, eff) = (lift(s, &s.preconditions), lift(s, &s.effects));
            preconditions.retain(|f| pre.contains(f));
            effects.retain(|f| eff.contains(f));
        }
        if effects.is_empty() || !effects.iter().all(|(a, _)| mentions_variable(a)) {
            continue;
        }
        out.push(GeneralSchema {
            name,
            arity,
            preconditions,
            effects,
            groundings: group.iter().map(|s| s.action.clone()).collect(),
            trials: group.iter().map(|s| s.trials).sum(),
            successes: group.iter().map(|s| s.successes).sum(),
        });
    }
    out
}
