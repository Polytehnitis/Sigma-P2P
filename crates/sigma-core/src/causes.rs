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
//!   [`crate::planner`]). A later case that contradicts it removes the condition. Conditions
//!   only narrow effects the schema already has: an effect that mostly fails to follow is not
//!   brought back by finding a situation where it did, which would make plans hopeful on the
//!   strength of a coincidence.
//!
//! Conditions are held to a simplicity prior, so that one coincidence is not explained by
//! another: only facts about the action's own arguments count (`edited(notepad)` for
//! `open(notepad)`, never `window(sheets)`), and when the effect is also about things the action
//! does not name, the fact has to be about one of those too (the ball found in the kitchen
//! after `drive(cellar,kitchen)` depends on something about the ball, not on where the book
//! is), and it takes [`OTHER_THINGS_MISSES`] cases against such an effect instead of one, since an
//! action could have effects on everything around it and more of them meet a condition by
//! chance. Of several facts that would do, the first in order is taken. A miss counts only when the action did something else it is known for, so a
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
/// Cases where an effect about things the action does not name failed to follow, before Sigma
/// looks for a condition for it (one is enough for an effect about the action's own arguments).
pub const OTHER_THINGS_MISSES: u32 = 2;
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
    /// Its cases were watched on this device from the first (not a schema restored with its
    /// effects only), so its counts can be judged.
    watched: bool,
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
                    watched: true,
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
                        watched: true,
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
            c.chances = c.chances.saturating_add(1);
            if holds(after, f) {
                c.followed = c.followed.saturating_add(1);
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
    /// least half of the times they could have (a time when it held already is no case against
    /// it). One found after the first case also has to follow this action much more often than
    /// it comes about under other actions, more often than chance would explain (a clock that
    /// ticks whatever Sigma does is no effect of anything): `elsewhere(f)` is how often it does,
    /// unknown until other actions have been seen where it could have. A candidate whose cases
    /// were not watched on this device (a schema restored after a restart) is not judged here:
    /// the schema's own effect counts keep or drop it (see [`crate::planner`]).
    pub(crate) fn effects(&self, elsewhere: impl Fn(&Fact) -> Option<f32>) -> Vec<Fact> {
        self.candidates
            .iter()
            .filter(|(_, c)| c.watched && c.established() && 2 * c.followed >= c.chances)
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
        let mut out = BTreeMap::new();
        for (f, c) in &self.candidates {
            // The things the effect is about that the action does not name (the ball found in the
            // kitchen after driving there): a condition has to be about them too, or it is a
            // coincidence about something else (the book in the cellar).
            let effect_things = things(&f.0);
            let others: Vec<&str> = effect_things.iter().copied().filter(|x| !args.contains(x)).collect();
            // Such an effect is one of many an action could have on all the things around it, so
            // more of them meet a condition by chance: it takes more cases against it.
            let needed = if others.is_empty() { 1 } else { OTHER_THINGS_MISSES };
            if !c.established() || c.followed == 0 || c.misses() < needed {
                continue;
            }
            let relevant = |atom: &str| {
                let own = things(atom);
                (args.is_empty() || own.iter().any(|x| args.contains(x)))
                    && (others.is_empty() || own.iter().any(|x| others.contains(x)))
            };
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
            *chances = chances.saturating_add(1);
            *followed = followed.saturating_add(u32::from(holds(after, f)));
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
            .fold((0u64, 0u64), |(c, f), (_, &(c2, f2))| (c + u64::from(c2), f + u64::from(f2)));
        (chances > 0).then(|| followed as f32 / chances as f32)
    }
}

/// The chance of at least `k` successes in `n` tries that each succeed with chance `p` (the
/// upper tail of the binomial distribution).
///
/// Worked out in log space, so that it stays accurate however many tries there are: a
/// probability such as `(1 − p)^n` underflows to 0 once `n` is in the thousands, and a sum of
/// underflowed terms would make every result look like chance. The terms are summed from the
/// end of the distribution where they shrink away from its mode: the upper tail itself when
/// `k` is at or above the mode, otherwise the lower tail, which is then subtracted from 1 (it is
/// small there, so nothing cancels). Summing stops once the terms are too small to matter.
fn at_least(k: u32, n: u32, p: f64) -> f64 {
    let p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 1.0) };
    if k == 0 {
        return 1.0;
    }
    if k > n || p == 0.0 {
        return 0.0;
    }
    if p == 1.0 {
        return 1.0;
    }
    let (n_f, ln_p, ln_q) = (n as f64, p.ln(), (-p).ln_1p());
    // ln P(X = i).
    let ln_pmf = |i: u32| ln_choose(n, i) + i as f64 * ln_p + (n - i) as f64 * ln_q;
    // P(X = i + 1) / P(X = i) < 1 exactly when i > (n + 1)p − 1.
    if k as f64 >= (n_f + 1.0) * p - 1.0 {
        ln_sum_from(ln_pmf(k), (k..n).map(|i| ((n - i) as f64 / (i + 1) as f64).ln() + ln_p - ln_q)).exp().min(1.0)
    } else {
        // P(X <= k − 1), summed from k − 1 down: P(X = i − 1) / P(X = i) < 1 for i < (n + 1)p.
        let below =
            ln_sum_from(ln_pmf(k - 1), (1..k).rev().map(|i| (i as f64 / (n - i + 1) as f64).ln() + ln_q - ln_p)).exp();
        (1.0 - below).clamp(0.0, 1.0)
    }
}

/// ln of a sum of terms that only shrink: the first term is `exp(first)`, and each next one is
/// the one before times `exp(step)` (every step at most 0). Stops once a term is below 1e-17 of
/// the first, which leaves out less than the precision of an `f64`.
fn ln_sum_from(first: f64, steps: impl Iterator<Item = f64>) -> f64 {
    const NEGLIGIBLE: f64 = -39.0; // ln(1e-17)
    let (mut ln_term, mut sum) = (first, 1.0);
    for step in steps {
        ln_term += step;
        let relative = ln_term - first;
        if relative < NEGLIGIBLE {
            break;
        }
        sum += relative.exp();
    }
    first + sum.ln()
}

/// ln of `n` choose `k`.
fn ln_choose(n: u32, k: u32) -> f64 {
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
}

/// ln n!, exactly for small n and by Stirling's series beyond (relative error below 1e-15).
fn ln_factorial(n: u32) -> f64 {
    if n < 16 {
        return (2..=n).map(|i| (i as f64).ln()).sum();
    }
    let x = n as f64;
    let (x2, x3) = (x * x, x * x * x);
    x * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI * x).ln() + 1.0 / (12.0 * x) - 1.0 / (360.0 * x3)
        + 1.0 / (1260.0 * x3 * x2)
}

/// The things an atom is about: its arguments (`found(kitchen,ball)` is about the kitchen and
/// the ball), none for an atom without them.
fn things(atom: &str) -> Vec<&str> {
    crate::lifted::split_call(atom).map(|(_, a)| a).unwrap_or_default()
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

    /// Small cases, against values worked out by hand.
    #[test]
    fn binomial_tail() {
        assert!((at_least(2, 2, 0.5) - 0.25).abs() < 1e-12);
        assert!((at_least(1, 3, 0.5) - 0.875).abs() < 1e-12);
        assert!((at_least(5, 10, 0.5) - 0.623046875).abs() < 1e-12);
        assert_eq!(at_least(0, 3, 0.2), 1.0);
        assert_eq!(at_least(2, 2, 0.0), 0.0);
        assert_eq!(at_least(3, 3, 1.0), 1.0);
        assert_eq!(at_least(4, 3, 0.5), 0.0);
    }

    /// Relative error of `got` from `want`.
    fn off(got: f64, want: f64) -> f64 {
        ((got - want) / want).abs()
    }

    /// Regression: the tail used to start from `(1 − p)^n`, which underflows to 0 after about a
    /// thousand tries, so every result came out as chance (1.0) and no later effect could be
    /// taken once the counts grew. The reference values are exact sums over big integers.
    #[test]
    fn binomial_tail_stays_accurate_with_many_tries() {
        assert!(off(at_least(1500, 2000, 0.5), 7.371987614884475e-116) < 1e-9);
        assert!(off(at_least(1000, 2000, 0.5), 0.5089195055729272) < 1e-9);
        assert!(off(at_least(1050, 2000, 0.5), 0.013412073120140347) < 1e-9);
        assert!(off(at_least(400, 1200, 0.3), 0.006795070897039746) < 1e-9);
        assert!(off(at_least(300, 1200, 0.3), 0.9999465671008116) < 1e-9);
        assert!(off(at_least(3, 5000, 0.001), 0.8754743458022516) < 1e-9);
        assert!(off(at_least(20, 5000, 0.001), 3.378827708890364e-7) < 1e-9);
        // 0.3^1200 is about 1e-627, below the smallest f64: the tail is 0, not 1.
        assert_eq!(at_least(1200, 1200, 0.3), 0.0);
        // Every count a u32 holds.
        assert_eq!(at_least(u32::MAX, u32::MAX, 0.5), 0.0);
        assert!(at_least(1, u32::MAX, 0.5) > 1.0 - 1e-12);
    }

    /// Regression: an effect found later is still taken after thousands of chances,
    /// when it followed every time and other actions bring it about a third of the time.
    #[test]
    fn an_effect_is_still_found_after_many_cases() {
        let window = fact("window(wordpad)", 1);
        let mut c = Causes::default();
        c.candidates.insert(
            window.clone(),
            Candidate {
                watched: true,
                chances: 3000,
                followed: 3000,
                held_when_followed: Some(BTreeSet::new()),
                seen_when_followed: Some(BTreeSet::new()),
                ..Default::default()
            },
        );
        assert!(c.effects(|_| Some(0.3)).contains(&window));
        // And noise, at the rate it has anywhere, is still no effect with as many cases.
        c.candidates.get_mut(&window).unwrap().followed = 1520;
        assert!(!c.effects(|_| Some(0.5)).contains(&window));
    }

    /// An effect about something the action does not name (driving to the kitchen and the ball
    /// being found there) only takes a condition about that thing, never one about something
    /// else that happened to tell the cases apart (where the book was).
    #[test]
    fn a_condition_is_about_what_the_effect_is_about() {
        let robot = fact("robot(kitchen)", 1);
        let ball = fact("found(kitchen,ball)", 1);
        let mut c = Causes::first(&state(&["gripping(ball)", "found(cellar,book)"]), &[robot.clone(), ball.clone()]);
        c.worked(
            &state(&["found(cellar,book)", "gripping(ball)"]),
            &state(&["robot(kitchen)", "found(kitchen,ball)"]),
            &[robot.clone(), ball.clone()],
        );
        // Without the ball, and with the book elsewhere (twice, as an effect on something the
        // action does not name takes): the book tells the cases apart as well as the ball
        // does, but only the ball is about the effect.
        let miss = |c: &mut Causes| {
            c.worked(
                &state(&["found(attic,book)"]),
                &state(&["found(attic,book)", "robot(kitchen)"]),
                std::slice::from_ref(&robot),
            )
        };
        miss(&mut c);
        miss(&mut c);
        let conditions = c.conditions(&["cellar", "kitchen"]);
        assert_eq!(conditions.get(&ball), None, "gripping(ball) names no room of the action: {conditions:?}");
        assert!(conditions.values().all(|g| !g.0.contains("book")), "{conditions:?}");
        // A fact about both the ball and the action's rooms does tell it, once there are two
        // cases against the effect.
        let mut c = Causes::first(&state(&["found(cellar,ball)"]), &[robot.clone(), ball.clone()]);
        miss(&mut c);
        assert_eq!(c.conditions(&["cellar", "kitchen"]).get(&ball), None, "one case against it is not enough");
        miss(&mut c);
        assert_eq!(c.conditions(&["cellar", "kitchen"]).get(&ball), Some(&fact("found(cellar,ball)", 1)));
    }

    /// A schema restored after a restart has its effects but not their cases: its counts are
    /// not judged here, so it learns as the schema's own counts say, the same as on a device
    /// that never restarted.
    #[test]
    fn effects_restored_without_their_cases_are_not_judged() {
        let printed = fact("printed", 1);
        let tick = fact("tick", 1);
        let mut c = Causes::unwatched(&[printed.clone(), tick.clone()], 2);
        c.worked(&state(&[]), &state(&["printed"]), std::slice::from_ref(&printed));
        assert!(c.effects(|_| Some(0.0)).is_empty(), "{:?}", c.effects(|_| Some(0.0)));
        // Watched from the first case, an effect that held already is no case against it.
        let front = fact("front(paint)", 1);
        let mut c = Causes::first(&state(&[]), std::slice::from_ref(&front));
        for _ in 0..3 {
            c.worked(&state(&["front(paint)"]), &state(&["front(paint)", "saved(paint)"]), &[]);
        }
        assert_eq!(c.effects(|_| None), vec![front]);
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
