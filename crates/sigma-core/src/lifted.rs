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
use std::collections::{BTreeMap, BTreeSet};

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

/// `fact` with `args` put in for its variables. `None` when it names a variable `args` lacks.
pub fn instantiate_fact((atom, x): &Fact, args: &[&str]) -> Option<Fact> {
    Some((substitute(atom, args)?, *x))
}

/// Whether every argument of `atom` is a variable (`plugged(?1)`, not `in(book,?2)`).
fn only_variables(atom: &str) -> bool {
    split_call(atom).is_some_and(|(_, args)| args.iter().all(|a| a.starts_with('?')))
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
    /// For a schema of one kind of argument: the static fact over the variables that every
    /// grounding had and the others of its action did not (`lamp(?1)`). `None` for the schema
    /// of every grounding.
    pub kind: Option<Fact>,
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

/// The functor of `atom` (`in` for `in(cup,hall)`), or the atom when it has no arguments.
fn functor(atom: &str) -> &str {
    split_call(atom).map_or(atom, |c| c.0)
}

/// The general schemas the learned ground `schemas` support (see the module docs).
pub fn generalize<'a>(schemas: impl IntoIterator<Item = &'a ActionSchema>) -> Vec<GeneralSchema> {
    let schemas: Vec<&ActionSchema> = schemas.into_iter().collect();
    // What no action is ever seen to change is static: what kind of thing a thing is.
    let changing: BTreeSet<&str> = schemas.iter().flat_map(|s| &s.effects).map(|(a, _)| functor(a)).collect();
    let mut groups: BTreeMap<(String, usize), Vec<&ActionSchema>> = BTreeMap::new();
    for s in schemas.iter().filter(|s| !s.declared) {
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
        let lifted: Vec<(Vec<Fact>, Vec<Fact>)> =
            group.iter().map(|s| (lift(s, &s.preconditions), lift(s, &s.effects))).collect();
        let join = |members: &[usize], kind: Option<Fact>| -> Option<GeneralSchema> {
            let (mut preconditions, mut effects) = lifted[members[0]].clone();
            for &i in &members[1..] {
                preconditions.retain(|f| lifted[i].0.contains(f));
                effects.retain(|f| lifted[i].1.contains(f));
            }
            // At least one effect must be about the arguments. One about a fixed object that
            // every case shares (a free hand taken) carries over with it.
            if !effects.iter().any(|(a, _)| mentions_variable(a)) {
                return None;
            }
            Some(GeneralSchema {
                name: name.clone(),
                arity,
                preconditions,
                effects,
                groundings: members.iter().map(|&i| group[i].action.clone()).collect(),
                kind,
                trials: members.iter().map(|&i| group[i].trials).sum(),
                successes: members.iter().map(|&i| group[i].successes).sum(),
            })
        };
        let all: Vec<usize> = (0..group.len()).collect();
        let whole = join(&all, None);
        // One schema per kind of argument: a static property of one argument that some cases
        // had and others not (a lamp's switch needs it plugged in, a torch's charged).
        let mut kinds: BTreeSet<&Fact> = BTreeSet::new();
        for (pre, _) in &lifted {
            for f in pre {
                let unary = split_call(&f.0).is_some_and(|(_, args)| args.len() == 1);
                if unary && only_variables(&f.0) && !changing.contains(functor(&f.0)) {
                    kinds.insert(f);
                }
            }
        }
        let mut seen_members: BTreeSet<Vec<usize>> = BTreeSet::from([all.clone()]);
        let mut variants = Vec::new();
        for kind in kinds {
            let members: Vec<usize> = all.iter().copied().filter(|&i| lifted[i].0.contains(kind)).collect();
            if members.is_empty() || !seen_members.insert(members.clone()) {
                continue;
            }
            if let Some(mut g) = join(&members, Some(kind.clone())) {
                // What a kind needs is about the action's own arguments; what else held for
                // these cases (where the book was) was chance, unless every case needs it.
                let shared = whole.as_ref().map(|w| &w.preconditions);
                g.preconditions.retain(|f| only_variables(&f.0) || shared.is_some_and(|w| w.contains(f)));
                // Only worth keeping when the kind needs something done that not every case
                // needs (a lamp plugged in), not just more facts about what it is.
                let needs_more = g
                    .preconditions
                    .iter()
                    .any(|f| changing.contains(functor(&f.0)) && shared.is_none_or(|w| !w.contains(f)));
                if needs_more {
                    variants.push(g);
                }
            }
        }
        out.extend(whole);
        out.extend(variants);
    }
    out
}
