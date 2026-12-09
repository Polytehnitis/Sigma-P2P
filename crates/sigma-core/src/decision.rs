//! Operator selection, as in Sigma's decision phase: preferences over the candidate
//! operators (the node's actions), and how one is selected from their distribution.
//!
//! * **Operators.** The candidates for the deepest open (sub)goal form the operator
//!   distribution: each candidate's posterior of being taken, after preferences, normalized.
//!   `CycleOutcome::operators` reports it.
//! * **Preferences** (Soar and Sigma style), each optionally conditioned on working memory:
//!   *reject* removes a candidate, *best* restricts the choice to the best candidates, *worst*
//!   keeps a candidate only when nothing else is left, *better(a, b)* removes `b` while `a` is a
//!   candidate, and *indifferent* lets tied candidates be chosen between without a tie impasse.
//! * **Conflicting preferences.** Better preferences that contradict each other among the
//!   candidates (`a` better than `b` and `b` better than `a`, or any longer cycle) leave no
//!   undominated candidate to choose from without saying the candidates are missing. As in
//!   Soar, that is a *conflict* impasse whose candidates are all those that reached the
//!   better filter, not a none impasse. (Soar checks mutual pairs; a longer cycle is the same
//!   contradiction, so any cycle of the better relation counts.)
//! * **Selection.** [`Selection::Best`] takes the most probable operator (ties impasse, as
//!   before). [`Selection::ProbabilityMatching`] samples an operator in proportion to its
//!   probability, and [`Selection::Boltzmann`] in proportion to `exp(p / temperature)`; a
//!   sampled choice never ties. Sampling is seeded (`selection_seed`), so a run is
//!   reproducible.
//! * **Scores that are not probabilities.** A candidate's score is read as its probability:
//!   one that is not a finite number (NaN, infinite) or is negative carries no support and
//!   counts as 0. When every candidate has probability 0, probability matching has no
//!   proportion to follow; it takes the limit of equal small probabilities, a uniform choice,
//!   rather than defaulting to the last (worst-ranked) candidate.

use crate::{SigmaEngine, TIE_MARGIN};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// Most preferences an engine keeps.
pub const MAX_PREFERENCES: usize = 1024;

/// How an operator is selected from the operator distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Selection {
    /// The most probable operator; candidates within `TIE_MARGIN` impasse.
    #[default]
    Best,
    /// An operator sampled in proportion to its probability.
    ProbabilityMatching,
    /// An operator sampled in proportion to `exp(p / temperature)`.
    Boltzmann { temperature: f32 },
    /// Boltzmann selection under a temperature schedule, as Sigma anneals its choices: the
    /// temperature starts at `start` and is multiplied by `decay` after every sampled
    /// decision, never going below `floor`. Hot at first (exploring), nearly greedy later.
    Annealed { start: f32, decay: f32, floor: f32 },
}

impl Selection {
    /// The temperature after `decisions` sampled decisions (`None` for unsampled policies).
    pub fn temperature_after(self, decisions: u64) -> Option<f32> {
        let sane = |t: f32| if t.is_finite() && t > 0.0 { t } else { 1e-3 };
        match self {
            Selection::Boltzmann { temperature } => Some(sane(temperature)),
            Selection::Annealed { start, decay, floor } => {
                let decay = if decay.is_finite() { decay.clamp(0.0, 1.0) } else { 1.0 };
                let k = decisions.min(i32::MAX as u64) as i32;
                Some(sane((start * decay.powi(k)).max(floor)))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PreferenceKind {
    /// Never select the operator.
    Reject,
    /// Select among the best operators only.
    Best,
    /// Select the operator only when nothing else is left.
    Worst,
    /// While this operator is a candidate, `other` is not selected.
    Better { other: String },
    /// Ties between this operator and `other` (or, with `None`, any other indifferent
    /// operator) are not an impasse: one is chosen by the selection policy.
    Indifferent { other: Option<String> },
}

/// A preference about one operator, holding when every `(predicate, value)` of `when` does
/// (a predicate in working memory with that value, or a goal on the stack with value 1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preference {
    pub operator: String,
    pub kind: PreferenceKind,
    pub when: Vec<(String, usize)>,
}

impl Preference {
    pub fn new(operator: &str, kind: PreferenceKind) -> Self {
        Self { operator: operator.into(), kind, when: Vec::new() }
    }

    /// The same preference, holding only when `predicate` has `value`.
    pub fn when(mut self, predicate: &str, value: usize) -> Self {
        self.when.push((predicate.into(), value));
        self
    }
}

/// What the preferences made of the candidates.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Preferred {
    /// Candidates left, best first. With a conflict, every candidate that reached the better
    /// filter (the conflict impasse's candidates).
    pub ranked: Vec<(usize, f32)>,
    /// Pairs of candidates that may be chosen between without a tie impasse.
    pub indifferent: Vec<(usize, usize)>,
    /// Candidates on a cycle of better preferences: when not empty, the preferences conflict.
    pub conflicted: Vec<usize>,
}

/// A candidate's score as selection reads it: a probability, so one that is not a finite
/// number, or is below 0, carries no support.
pub(crate) fn support(score: f32) -> f32 {
    if score.is_finite() {
        score.max(0.0)
    } else {
        0.0
    }
}

/// The members of `0..n` that lie on a cycle of the directed relation `edges` (`(a, b)`: an
/// edge from `a` to `b`), in index order: those that reach, and are reached by, another member.
fn on_cycles(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    // Transitive closure (Warshall); candidate lists are short.
    let mut reach = vec![vec![false; n]; n];
    for &(a, b) in edges {
        reach[a][b] = true;
    }
    for k in 0..n {
        let via = reach[k].clone();
        for row in reach.iter_mut().filter(|row| row[k]) {
            for (r, &v) in row.iter_mut().zip(&via) {
                *r |= v;
            }
        }
    }
    (0..n).filter(|&i| (0..n).any(|j| j != i && reach[i][j] && reach[j][i])).collect()
}

/// Index of the entry `u` falls in when `weights` (non-negative, summing to more than 0) are
/// laid end to end: the first whose cumulative weight exceeds `u`. Rounding that leaves `u`
/// past the end lands on the last entry with weight, never on one without.
fn sample_index(weights: &[f32], u: f32) -> usize {
    let mut left = u;
    for (i, &w) in weights.iter().enumerate() {
        left -= w;
        if left < 0.0 {
            return i;
        }
    }
    weights.iter().rposition(|&w| w > 0.0).unwrap_or(weights.len().saturating_sub(1))
}

impl SigmaEngine {
    /// Adds a preference (replacing an identical one).
    pub fn add_preference(&mut self, p: Preference) -> Result<(), &'static str> {
        if self.preferences.len() >= MAX_PREFERENCES {
            return Err("too many preferences");
        }
        if !self.preferences.contains(&p) {
            self.preferences.push(p);
        }
        Ok(())
    }

    /// The preferences that hold now.
    fn active_preferences(&self) -> Vec<&Preference> {
        let wm = self.working_memory();
        self.preferences
            .iter()
            .filter(|p| {
                p.when
                    .iter()
                    .all(|(n, x)| wm.iter().any(|(m, y)| m == n && y == x) || (*x == 1 && self.goal_stack.contains(n)))
            })
            .collect()
    }

    /// Applies the preferences that hold to ranked candidates, and leaves out actions that
    /// failed for a stacked goal in this situation (see [`crate::failures`]).
    pub(crate) fn apply_preferences(&self, ranked: &[(usize, f32)]) -> Preferred {
        self.preferences_over(ranked, true)
    }

    /// Applies the preferences that hold to ranked candidates; with `failures`, also leaves out
    /// the actions a failure context rules out now.
    pub(crate) fn preferences_over(&self, ranked: &[(usize, f32)], failures: bool) -> Preferred {
        let prefs = self.active_preferences();
        let name = |v: usize| self.vars[v].schema.name.as_str();
        let has =
            |v: usize, f: &dyn Fn(&PreferenceKind) -> bool| prefs.iter().any(|p| p.operator == name(v) && f(&p.kind));
        let state = (failures && !self.failures.is_empty()).then(|| self.planning_state());
        let failed =
            |v: usize| state.as_ref().is_some_and(|s| self.failures.ruling_out(&self.goal_stack, name(v), s).is_some());
        let mut left: Vec<(usize, f32)> =
            ranked.iter().copied().filter(|&(v, _)| !has(v, &|k| *k == PreferenceKind::Reject) && !failed(v)).collect();
        let names: Vec<&str> = left.iter().map(|&(v, _)| name(v)).collect();
        // Better preferences among the candidates, as edges from the better to the worse one.
        let better: Vec<(usize, usize)> = prefs
            .iter()
            .filter_map(|p| match &p.kind {
                PreferenceKind::Better { other } if *other != p.operator => {
                    let a = names.iter().position(|n| *n == p.operator)?;
                    let b = names.iter().position(|n| n == other)?;
                    Some((a, b))
                }
                _ => None,
            })
            .collect();
        // Better preferences that contradict each other (a cycle): a conflict among every
        // candidate that reached this filter, as Soar's better/worse filter returns.
        let cyclic = on_cycles(left.len(), &better);
        if !cyclic.is_empty() {
            let conflicted = cyclic.iter().map(|&i| left[i].0).collect();
            return Preferred { ranked: left, indifferent: Vec::new(), conflicted };
        }
        // Better(a, b): b goes while a is a candidate.
        let dominated: Vec<&str> = prefs
            .iter()
            .filter(|p| names.contains(&p.operator.as_str()))
            .filter_map(|p| match &p.kind {
                PreferenceKind::Better { other } if *other != p.operator => Some(other.as_str()),
                _ => None,
            })
            .collect();
        left.retain(|&(v, _)| !dominated.contains(&name(v)));
        if left.iter().any(|&(v, _)| has(v, &|k| *k == PreferenceKind::Best)) {
            left.retain(|&(v, _)| has(v, &|k| *k == PreferenceKind::Best));
        }
        if left.iter().any(|&(v, _)| !has(v, &|k| *k == PreferenceKind::Worst)) {
            left.retain(|&(v, _)| !has(v, &|k| *k == PreferenceKind::Worst));
        }
        let indifferent_to = |a: usize, b: usize| {
            prefs.iter().any(|p| match &p.kind {
                PreferenceKind::Indifferent { other: Some(o) } => {
                    (p.operator == name(a) && o == name(b)) || (p.operator == name(b) && o == name(a))
                }
                _ => false,
            }) || (has(a, &|k| *k == PreferenceKind::Indifferent { other: None })
                && has(b, &|k| *k == PreferenceKind::Indifferent { other: None }))
        };
        let mut indifferent = Vec::new();
        for (i, &(a, _)) in left.iter().enumerate() {
            for &(b, _) in &left[i + 1..] {
                if indifferent_to(a, b) {
                    indifferent.push((a, b));
                }
            }
        }
        Preferred { ranked: left, indifferent, conflicted: Vec::new() }
    }

    /// The operator distribution over ranked candidates under the selection policy. Scores are
    /// read by [`support`]; when no candidate has any, the distribution is uniform (the limit
    /// of equal small probabilities).
    pub(crate) fn operator_distribution(&self, ranked: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let scores: Vec<f32> = ranked.iter().map(|c| support(c.1)).collect();
        let weights: Vec<f32> = match self.selection {
            Selection::Boltzmann { .. } | Selection::Annealed { .. } => {
                let t = self.selection.temperature_after(self.decisions).expect("sampled");
                let max = scores.iter().copied().fold(0.0, f32::max);
                scores.iter().map(|s| ((s - max) / t).exp()).collect()
            }
            _ => scores,
        };
        let z: f32 = weights.iter().sum();
        let n = ranked.len().max(1) as f32;
        ranked.iter().zip(weights).map(|(c, w)| (c.0, if z > 0.0 && z.is_finite() { w / z } else { 1.0 / n })).collect()
    }

    /// Chooses among `ranked` by the selection policy. `Err` under `Best` when the leaders tie
    /// and are not all indifferent to each other (a tie impasse), with the tied leaders; `Err`
    /// with nothing when there is no candidate. Scores are read by [`support`], so a NaN
    /// neither leads nor breaks the choice.
    pub(crate) fn select_operator(&mut self, p: &Preferred) -> Result<usize, Vec<usize>> {
        let ranked = &p.ranked;
        if ranked.is_empty() {
            return Err(Vec::new());
        }
        let lead = ranked.iter().map(|c| support(c.1)).fold(0.0, f32::max);
        let tied: Vec<usize> = ranked.iter().filter(|c| lead - support(c.1) < TIE_MARGIN).map(|c| c.0).collect();
        let all_indifferent = tied.iter().enumerate().all(|(i, &a)| {
            tied[i + 1..].iter().all(|&b| p.indifferent.contains(&(a, b)) || p.indifferent.contains(&(b, a)))
        });
        let pool: Vec<(usize, f32)> = match self.selection {
            Selection::Best if tied.len() == 1 => return Ok(tied[0]),
            Selection::Best if !all_indifferent => return Err(tied),
            // Indifferent leaders: chosen between at random.
            Selection::Best => tied.iter().map(|&v| (v, 1.0)).collect(),
            _ => self.operator_distribution(ranked),
        };
        self.decisions += 1;
        let mut rng = StdRng::seed_from_u64(self.selection_seed ^ self.decisions.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let weights: Vec<f32> = pool.iter().map(|c| support(c.1)).collect();
        let z: f32 = weights.iter().sum();
        let u = rng.gen::<f32>() * z;
        Ok(pool[sample_index(&weights, u)].0)
    }
}
