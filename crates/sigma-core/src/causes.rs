//! Telling what an action causes from what happened to come with it.
//!
//! A schema learned from a few cases (see [`crate::planner`]) takes the first case's changes as
//! what the action does, and keeps the ones that keep following. That confuses causes with
//! coincidences in two ways, both of which a few demonstrations make likely:
//!
//! * **An effect that was hidden the first time.** When the first `open(wordpad)` only brought
//!   an already open window to the front, the window opening was no change, so it was never
//!   taken as something `open` does. Here every fact that changed at some time the action
//!   worked is a candidate, and a candidate is an effect once it has followed at least twice,
//!   in at least half of the times it could have (it did not hold already).
//! * **What would have happened anyway.** A clock that ticks every other step follows any
//!   action half the time. So a candidate found after the first case is also compared with how
//!   often the same change comes about under the node's other actions ([`Background`]): it
//!   must follow this action at least [`MIN_CONTINGENCY`] more often (the contingency
//!   `P(e | a) − P(e | other actions)` of causal learning), and more often than that base rate
//!   would explain by chance ([`MAX_CHANCE_LEVEL`], a binomial test).
//! * **An effect that depends on the situation.** `open(notepad)` leaves a saved document when
//!   it starts Notepad, and does nothing to an edited one already open. Counting alone keeps
//!   "open saves the note", since most demonstrations opened it from scratch. Here, each time
//!   the action worked (something else it does followed) and an effect it could have had did
//!   not follow, Sigma looks for what tells the two kinds of cases apart: a fact that held
//!   every time the effect followed and at none of the times it did not, or the other way
//!   round. That fact is the effect's *condition*. Plans then count on the effect only where
//!   the condition holds, which is a schema with one more precondition (see
//!   [`crate::planner`]). A later case that contradicts it removes the condition.
//!
//! Conditions are held to a simplicity prior, so that one coincidence is not explained by
//! another: only facts about the action's own arguments count (`edited(notepad)` for
//! `open(notepad)`, never `window(sheets)`), and of several that would do, the first in order
//! is taken. A miss counts only when the action did something else it is known for, so a
//! crash or a pop-up that stops the whole action is not taken for a condition.
//!
//! The world model (see [`crate::world`]) makes the same distinction for changes to things an
//! action is not about, which it may take for processes that run by themselves. One thing
//! taking another's place is the action's doing: when Sigma brings Sheets to the front and
//! WordPad leaves it, the same predicate changed the other way for the action's own argument,
//! so "a window leaves the front a step after it opens" is not learned as a process.
//!
//! All of this is bookkeeping on the device (not stored or synced): a schema loaded from
//! storage starts from its effects, and finds conditions only from the cases seen since.

use crate::planner::{Fact, State};
use std::collections::{BTreeMap, BTreeSet};

/// Most candidate effects tracked per action.
const MAX_CANDIDATES: usize = 128;
/// Most facts remembered per set of situations.
const MAX_SEEN: usize = 1024;
/// Times a candidate that was not among the first case's changes has to follow before it is
/// taken for an effect.
pub const LATER_EFFECT_FOLLOWS: u32 = 2;
/// How much likelier a candidate found later has to be to follow the action than other
/// actions (its contingency, see [`Background`]).
pub const MIN_CONTINGENCY: f32 = 0.5;
/// Largest chance that a candidate found later followed as often as it did only at the rate it
/// comes about under other actions (a binomial test).
pub const MAX_CHANCE_LEVEL: f64 = 0.01;
/// Most facts whose changes under every action are counted.
const MAX_WATCHED: usize = 1024;

/// What is known of one candidate effect of an action.
#[derive(Clone, Debug, Default)]
struct Candidate {
    /// Among the changes of the first case the schema was learned from.
    original: bool,
    /// Times the action worked while the fact did not hold already.
    chances: u32,
    /// Of those, the times it followed.
    followed: u32,
    /// The facts that held every time it followed (`None`: not known, for a schema learned
    /// before this device started counting).
    held_when_followed: Option<BTreeSet<Fact>>,
    /// The atoms that held at some time it followed.
    seen_when_followed: Option<BTreeSet<String>>,
    /// The facts that held every time it could have followed and did not.
    held_when_missed: Option<BTreeSet<Fact>>,
    /// The facts that held at some time it did not follow.
    seen_when_missed: BTreeSet<Fact>,
}

impl Candidate {
    fn misses(&self) -> u32 {
        self.chances - self.followed
    }

    /// Whether the candidate is something the action does, at least in some situations.
    fn established(&self) -> bool {
        self.original || self.followed >= LATER_EFFECT_FOLLOWS
    }
}

/// The candidate effects of one action.
#[derive(Clone, Debug, Default)]
pub(crate) struct Causes {
    candidates: BTreeMap<Fact, Candidate>,
}

impl Causes {
    /// The first case: the facts that changed are the candidates, and followed this once.
    pub(crate) fn first(before: &State, changed: &[Fact]) -> Self {
        let mut c = Causes::default();
        for f in changed {
            c.candidates.insert(
                f.clone(),
                Candidate {
                    original: true,
                    chances: 1,
                    followed: 1,
                    held_when_followed: Some(facts(before)),
                    seen_when_followed: Some(before.keys().cloned().collect()),
                    held_when_missed: None,
                    seen_when_missed: BTreeSet::new(),
                },
            );
        }
        c
    }

    /// A schema whose cases were not watched on this device: its effects, with no situations
    /// known, so no condition can be found from them.
    pub(crate) fn unwatched(effects: &[Fact], successes: u32) -> Self {
        let mut c = Causes::default();
        for f in effects {
            let n = successes.max(1);
            c.candidates.insert(f.clone(), Candidate { original: true, chances: n, followed: n, ..Default::default() });
        }
        c
    }

    /// Learns from a case where the action worked: `changed` are the facts that changed.
    pub(crate) fn worked(&mut self, before: &State, after: &State, changed: &[Fact]) {
        for f in changed {
            if !self.candidates.contains_key(f) && self.candidates.len() < MAX_CANDIDATES {
                self.candidates.insert(
                    f.clone(),
                    Candidate {
                        held_when_followed: None,
                        seen_when_followed: Some(BTreeSet::new()),
                        ..Default::default()
                    },
                );
            }
        }
        let now = facts(before);
        for (f, c) in self.candidates.iter_mut() {
            if holds(before, f) {
                continue;
            }
            c.chances += 1;
            if holds(after, f) {
                c.followed += 1;
                c.held_when_followed = match c.held_when_followed.take() {
                    // A candidate first seen now: what holds is all that is known.
                    None if c.followed == 1 => Some(now.clone()),
                    None => None,
                    Some(h) => Some(h.intersection(&now).cloned().collect()),
                };
                if let Some(seen) = c.seen_when_followed.as_mut() {
                    seen.extend(before.keys().take(MAX_SEEN.saturating_sub(seen.len())).cloned());
                }
            } else {
                c.held_when_missed = Some(match c.held_when_missed.take() {
                    None => now.clone(),
                    Some(h) => h.intersection(&now).cloned().collect(),
                });
                let room = MAX_SEEN.saturating_sub(c.seen_when_missed.len());
                c.seen_when_missed.extend(now.iter().take(room).cloned());
            }
        }
    }

    /// The candidates that are effects of their own, every time: established, and followed at
    /// least half of the times they could have. One found after the first case also has to
    /// follow this action much more often than it comes about under other actions, more often
    /// than chance would explain (a clock that ticks whatever Sigma does is no effect of
    /// anything): `elsewhere(f)` is how often it does, unknown until other actions have been
    /// seen where it could have.
    pub(crate) fn effects(&self, elsewhere: impl Fn(&Fact) -> Option<f32>) -> Vec<Fact> {
        self.candidates
            .iter()
            .filter(|(_, c)| c.established() && 2 * c.followed >= c.chances)
            .filter(|(f, c)| {
                c.original
                    || elsewhere(f).is_some_and(|r| {
                        c.followed as f32 / c.chances as f32 - r >= MIN_CONTINGENCY
                            && at_least(c.followed, c.chances, r as f64) <= MAX_CHANCE_LEVEL
                    })
            })
            .map(|(f, _)| f.clone())
            .collect()
    }

    /// The facts tracked as candidates.
    pub(crate) fn candidates(&self) -> impl Iterator<Item = &Fact> {
        self.candidates.keys()
    }

    /// The candidates that are effects only where a fact holds, with that fact: established,
    /// with cases where they followed and where they did not, and a fact about the action's
    /// arguments `args` that tells the two apart (see the module docs). With no arguments, any
    /// fact may tell them apart.
    pub(crate) fn conditions(&self, args: &[&str]) -> BTreeMap<Fact, Fact> {
        let relevant = |atom: &str| {
            args.is_empty() || crate::lifted::split_call(atom).is_some_and(|(_, a)| a.iter().any(|x| args.contains(x)))
        };
        let mut out = BTreeMap::new();
        for (f, c) in &self.candidates {
            if !c.established() || c.followed == 0 || c.misses() == 0 {
                continue;
            }
            let (Some(held_f), Some(seen_f), Some(held_m)) =
                (&c.held_when_followed, &c.seen_when_followed, &c.held_when_missed)
            else {
                continue;
            };
            // A fact that held whenever it followed and never when it did not.
            let present = held_f.iter().find(|g| g.0 != f.0 && relevant(&g.0) && !c.seen_when_missed.contains(*g));
            // A fact that never held when it followed and always when it did not.
            let absent = held_m
                .iter()
                .find(|g| g.0 != f.0 && relevant(&g.0) && !seen_f.contains(&g.0))
                .map(|(atom, _)| (atom.clone(), 0));
            let found = match (present, absent) {
                (Some(p), Some(a)) => Some(p.clone().min(a)),
                (Some(p), None) => Some(p.clone()),
                (None, a) => a,
            };
            if let Some(g) = found {
                out.insert(f.clone(), g);
            }
        }
        out
    }
}

/// How often facts come about under each action, whether it worked or not: the base rate a
/// candidate effect is compared with (the contingency of causal learning, P(e | a) − P(e | not
/// a)). Only the facts that are some action's candidates are counted, from when they became one.
#[derive(Clone, Debug, Default)]
pub(crate) struct Background {
    /// By fact, by action: (times it could have come about, times it did).
    counts: BTreeMap<Fact, BTreeMap<String, (u32, u32)>>,
}

impl Background {
    /// Starts counting `fact`.
    pub(crate) fn watch(&mut self, fact: &Fact) {
        if !self.counts.contains_key(fact) && self.counts.len() < MAX_WATCHED {
            self.counts.insert(fact.clone(), BTreeMap::new());
        }
    }

    /// Counts what came about when `action` led from `before` to `after`.
    pub(crate) fn observe(&mut self, action: &str, before: &State, after: &State) {
        for (f, by_action) in self.counts.iter_mut() {
            if holds(before, f) {
                continue;
            }
            if !by_action.contains_key(action) && by_action.len() >= crate::planner::MAX_SCHEMAS {
                continue;
            }
            let (chances, followed) = by_action.entry(action.to_string()).or_default();
            *chances += 1;
            *followed += u32::from(holds(after, f));
        }
    }

    /// How often `fact` came about under actions other than `action`, of the times it could
    /// have (`None` before it could have at all).
    pub(crate) fn elsewhere(&self, action: &str, fact: &Fact) -> Option<f32> {
        let (chances, followed) = self
            .counts
            .get(fact)?
            .iter()
            .filter(|(a, _)| *a != action)
            .fold((0, 0), |(c, f), (_, (c2, f2))| (c + c2, f + f2));
        (chances > 0).then(|| followed as f32 / chances as f32)
    }
}

/// The chance of at least `k` successes in `n` tries that each succeed with chance `p`.
fn at_least(k: u32, n: u32, p: f64) -> f64 {
    let p = p.clamp(0.0, 1.0);
    let mut term = (1.0 - p).powi(n as i32); // P(X = 0)
    let mut below = 0.0;
    for i in 0..k.min(n + 1) {
        below += term;
        // P(X = i + 1) from P(X = i).
        term = if p >= 1.0 {
            if i + 1 == n {
                1.0
            } else {
                0.0
            }
        } else {
            term * (n - i) as f64 / (i + 1) as f64 * p / (1.0 - p)
        };
    }
    (1.0 - below).clamp(0.0, 1.0)
}

fn facts(state: &State) -> BTreeSet<Fact> {
    state.iter().take(MAX_SEEN).map(|(a, x)| (a.clone(), *x)).collect()
}

fn holds(state: &State, (atom, value): &Fact) -> bool {
    state.get(atom).copied().unwrap_or(0) == *value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(facts: &[&str]) -> State {
        facts.iter().map(|f| (f.to_string(), 1)).collect()
    }

    fn fact(atom: &str, x: usize) -> Fact {
        (atom.to_string(), x)
    }

    /// Opening a closed app starts a saved document; opening one already open and edited only
    /// brings it to the front. The saved document depends on the app not being edited.
    #[test]
    fn an_effect_that_depends_on_the_situation_gets_a_condition() {
        let saved = fact("saved(notepad)", 1);
        let front = fact("front(notepad)", 1);
        let mut c = Causes::first(&state(&["window(sheets)"]), &[front.clone(), saved.clone()]);
        c.worked(&state(&[]), &state(&["front(notepad)", "saved(notepad)"]), &[front.clone(), saved.clone()]);
        assert!(c.conditions(&["notepad"]).is_empty(), "no case against it yet");
        // Edited and behind another window: it comes to the front, and stays edited.
        let before = state(&["window(notepad)", "edited(notepad)", "window(sheets)"]);
        let after = state(&["window(notepad)", "edited(notepad)", "window(sheets)", "front(notepad)"]);
        c.worked(&before, &after, std::slice::from_ref(&front));
        let conditions = c.conditions(&["notepad"]);
        assert_eq!(conditions.get(&saved), Some(&fact("edited(notepad)", 0)), "{conditions:?}");
        assert!(!conditions.contains_key(&front));
        // A fact about another app never explains it: window(sheets) is no condition.
        assert!(conditions.values().all(|g| !g.0.contains("sheets")));
    }

    #[test]
    fn binomial_tail() {
        assert!((at_least(2, 2, 0.5) - 0.25).abs() < 1e-9);
        assert!((at_least(1, 3, 0.5) - 0.875).abs() < 1e-9);
        assert_eq!(at_least(0, 3, 0.2), 1.0);
        assert_eq!(at_least(2, 2, 0.0), 0.0);
        assert!((at_least(3, 3, 1.0) - 1.0).abs() < 1e-9);
    }

    /// The window opening was hidden the first time (it was open already); it is an effect
    /// once it has followed twice.
    #[test]
    fn an_effect_hidden_at_first_is_found_later() {
        let window = fact("window(wordpad)", 1);
        let front = fact("front(wordpad)", 1);
        let mut c = Causes::first(&state(&["window(wordpad)"]), std::slice::from_ref(&front));
        assert!(!c.effects(|_| None).contains(&window));
        c.worked(&state(&[]), &state(&["window(wordpad)", "front(wordpad)"]), &[front.clone(), window.clone()]);
        assert!(!c.effects(|_| None).contains(&window), "once may be a coincidence");
        c.worked(&state(&[]), &state(&["window(wordpad)", "front(wordpad)"]), &[front.clone(), window.clone()]);
        assert!(!c.effects(|_| None).contains(&window), "nothing known of other actions yet");
        assert!(c.effects(|_| Some(0.0)).contains(&window), "no other action opens it");
    }

    /// A fact that changed once by chance (another app crashed) is not taken for an effect.
    #[test]
    fn a_change_seen_once_is_no_effect() {
        let front = fact("front(paint)", 1);
        let crash = fact("window(sheets)", 0);
        let mut c = Causes::first(&state(&[]), std::slice::from_ref(&front));
        c.worked(&state(&["window(sheets)"]), &state(&["front(paint)"]), &[front.clone(), crash.clone()]);
        for _ in 0..3 {
            c.worked(
                &state(&["window(sheets)"]),
                &state(&["front(paint)", "window(sheets)"]),
                std::slice::from_ref(&front),
            );
        }
        assert!(!c.effects(|_| None).contains(&crash));
        assert!(c.conditions(&["paint"]).is_empty());
    }

    /// A fact that comes about as often whatever is done is no effect, however often it
    /// followed this action.
    #[test]
    fn what_happens_anyway_is_no_effect() {
        let front = fact("front(paint)", 1);
        let tick = fact("tick(clock)", 1);
        let mut c = Causes::first(&state(&[]), std::slice::from_ref(&front));
        for _ in 0..2 {
            c.worked(&state(&[]), &state(&["front(paint)", "tick(clock)"]), &[front.clone(), tick.clone()]);
        }
        let mut b = Background::default();
        b.watch(&tick);
        assert!(!c.effects(|f| b.elsewhere("open(paint)", f)).contains(&tick), "nothing else known yet");
        for i in 0..4 {
            let after = if i % 2 == 0 { state(&["tick(clock)"]) } else { state(&[]) };
            b.observe("type(memo)", &state(&[]), &after);
        }
        assert_eq!(b.elsewhere("open(paint)", &tick), Some(0.5));
        assert!(!c.effects(|f| b.elsewhere("open(paint)", f)).contains(&tick));
    }

    /// A condition that a later case contradicts is dropped.
    #[test]
    fn a_contradicted_condition_is_dropped() {
        let saved = fact("saved(notepad)", 1);
        let front = fact("front(notepad)", 1);
        let mut c = Causes::first(&state(&[]), &[front.clone(), saved.clone()]);
        c.worked(
            &state(&["edited(notepad)"]),
            &state(&["edited(notepad)", "front(notepad)"]),
            std::slice::from_ref(&front),
        );
        assert!(!c.conditions(&["notepad"]).is_empty());
        // Saved even though it was edited before (and nothing else about notepad tells the
        // cases apart).
        c.worked(
            &state(&["edited(notepad)"]),
            &state(&["front(notepad)", "saved(notepad)"]),
            &[front.clone(), saved.clone(), fact("edited(notepad)", 0)],
        );
        assert!(!c.conditions(&["notepad"]).contains_key(&saved));
    }
}
