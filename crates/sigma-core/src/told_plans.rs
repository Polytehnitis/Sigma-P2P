//! Told knowledge in plans: what the user says in plain English becomes facts the planner
//! can use, once Sigma has seen what the words stand for.
//!
//! Told sentences ([`crate::told`]) are read into a neo-Davidsonian form: "The memo opens in
//! editor." is `open(e) ∧ agent(e, the memo) ∧ in(e, x) ∧ editor(x)`. The planner reasons over
//! the host's atoms, such as `fits(memo,editor)`. Nothing says that "opens in" means `fits`,
//! so Sigma learns it the way a child learns a word, from cases where it was told something
//! and also saw it:
//!
//! * **Told relations.** Each told (or deduced) event with an agent gives a relation between
//!   two things, named by its verb and the role of the other thing (`open in`), and the pair
//!   of things (`memo`, `editor`). A thing is named by its name without "the", or, when it is a
//!   new constant, by its kind (`editor(x)` names it `editor`).
//! * **Links.** A told relation is linked to a two-argument predicate of the host when at least
//!   [`MIN_SUPPORT`] of its pairs are atoms of that predicate seen to hold, and none is seen
//!   not to hold. Names match when they are the same once lowercased, with "the" and a plural
//!   "s" dropped (`sheets` is `sheet`).
//! * **Facts.** For each pair of a linked relation, the predicate's atom, when the host has
//!   one and it is not observed, holds for planning: told "The budget opens in sheets." after
//!   seeing that told memos open where `fits` says, the planner takes `fits(budget,sheets)`.
//!
//! What is observed always wins over what is told. Rules count: what deduction derives from
//! "Every bill opens in sheets." and "The invoice is a bill." is told as much as a fact.

use crate::lifted::split_call;
use crate::told::{Atom, Term};
use crate::SigmaEngine;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Pairs of a told relation that must be seen to hold before it is linked to a predicate.
pub const MIN_SUPPORT: usize = 2;

/// The name a told constant goes by, if any.
fn name_of(c: &str, kinds: &HashMap<&str, Vec<&str>>) -> Option<String> {
    if c.starts_with('#') {
        return kinds.get(c).and_then(|k| k.first()).map(|k| norm(k));
    }
    Some(norm(c))
}

/// A name, compared loosely: lowercase, without "the" or "a", spaces as `_`, a plural "s"
/// dropped.
pub fn norm(s: &str) -> String {
    let s = s.trim().to_lowercase();
    let s = ["the ", "a ", "an "].iter().find_map(|p| s.strip_prefix(p)).unwrap_or(&s).replace(' ', "_");
    match s.strip_suffix('s') {
        Some(stem) if stem.len() >= 3 && !stem.ends_with('s') => stem.to_string(),
        _ => s,
    }
}

/// Every told relation and its pairs: `open in` → {(memo, editor), …}.
pub fn told_relations<'a>(facts: impl IntoIterator<Item = &'a Atom>) -> BTreeMap<String, BTreeSet<(String, String)>> {
    let facts: Vec<&Atom> = facts.into_iter().collect();
    let constant = |t: &'a Term| match t {
        Term::Const(c) => Some(c.as_str()),
        Term::Var(_) => None,
    };
    let mut kinds: HashMap<&str, Vec<&str>> = HashMap::new();
    for a in &facts {
        if let [t] = a.args.as_slice() {
            if let Some(c) = constant(t) {
                kinds.entry(c).or_default().push(&a.pred);
            }
        }
    }
    let mut agents: HashMap<&str, Vec<&str>> = HashMap::new();
    for a in &facts {
        if let ("agent", [e, x]) = (a.pred.as_str(), a.args.as_slice()) {
            if let (Some(e), Some(x)) = (constant(e), constant(x)) {
                agents.entry(e).or_default().push(x);
            }
        }
    }
    let mut out: BTreeMap<String, BTreeSet<(String, String)>> = BTreeMap::new();
    for a in &facts {
        let [e, y] = a.args.as_slice() else { continue };
        let (Some(e), Some(y)) = (constant(e), constant(y)) else { continue };
        if a.pred == "agent" {
            continue;
        }
        let (Some(xs), Some(verbs)) = (agents.get(e), kinds.get(e)) else { continue };
        let Some(y) = name_of(y, &kinds) else { continue };
        for x in xs {
            let Some(x) = name_of(x, &kinds) else { continue };
            for verb in verbs {
                out.entry(format!("{verb} {}", a.pred)).or_default().insert((x.clone(), y.clone()));
            }
        }
    }
    out
}

impl SigmaEngine {
    /// What told knowledge says holds, as the host's atoms that are not observed (see the
    /// module docs). `observed(atom)` is what planning knows of an atom otherwise.
    pub(crate) fn told_facts(&self, observed: impl Fn(&str) -> Option<usize>) -> Vec<String> {
        if self.told().is_empty() {
            return Vec::new();
        }
        let relations = told_relations(self.told().facts());
        // The host's two-argument atoms, by predicate and loosely named arguments.
        let mut atoms: HashMap<&str, HashMap<(String, String), &str>> = HashMap::new();
        for n in self.variables() {
            if n.schema.domain_size != 2 || n.range.is_some() || n.schema.role == crate::PredicateRole::Action {
                continue;
            }
            if let Some((functor, args)) = split_call(&n.schema.name) {
                if let [a, b] = args.as_slice() {
                    atoms.entry(functor).or_default().insert((norm(a), norm(b)), &n.schema.name);
                }
            }
        }
        let mut out = Vec::new();
        for pairs in relations.values() {
            for by_args in atoms.values() {
                for reversed in [false, true] {
                    let atom_of = |(x, y): &(String, String)| {
                        let key = if reversed { (y.clone(), x.clone()) } else { (x.clone(), y.clone()) };
                        by_args.get(&key).copied()
                    };
                    let seen: Vec<usize> = pairs.iter().filter_map(atom_of).filter_map(&observed).collect();
                    let support = seen.iter().filter(|&&x| x == 1).count();
                    if support < MIN_SUPPORT || seen.contains(&0) {
                        continue;
                    }
                    out.extend(pairs.iter().filter_map(atom_of).filter(|a| observed(a).is_none()).map(str::to_string));
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }
}
