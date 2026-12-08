//! Operator selection, as in Sigma's decision phase: preferences over the candidate
//! operators (the node's actions), and how one is selected from their distribution.
//!
//! * **Operators.** The candidates for the deepest open (sub)goal form the operator
//!   distribution: each candidate's posterior of being taken, after preferences, normalized.
//!   `CycleOutcome::operators` reports it.
//! * **Preferences** (Soar and Sigma style), each optionally conditioned on the situation
//!   (working memory, the goal stack, and what the agent believes of the rest): *reject*
//!   removes a candidate, *best* restricts the choice to the best candidates, *worst* keeps a
//!   candidate only when nothing else is left, *better(a, b)* removes `b` while `a` is a
//!   candidate, and *indifferent* lets tied candidates be chosen between without a tie impasse.
//! * **Selection.** [`Selection::Best`] takes the most probable operator (ties impasse, as
//!   before). [`Selection::ProbabilityMatching`] samples an operator in proportion to its
//!   probability, and [`Selection::Boltzmann`] in proportion to `exp(p / temperature)`; a
//!   sampled choice never ties. Sampling is seeded (`selection_seed`), so a run is
//!   reproducible.

use crate::{PredicateRole, SigmaEngine, TIE_MARGIN};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;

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

/// A preference about one operator, holding when every `(predicate, value)` of `when` does: a
/// predicate in working memory with that value, a goal on the stack with value 1, or a context
/// predicate working memory says nothing about whose closed-world default is that value, or
/// whose posterior given working memory puts more than half its mass on it.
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

/// What holds now, for the conditions of preferences and of Soar application and halt rules
/// (see [`crate::soar_rules`]). A predicate has a value when working memory holds it, or, for a
/// goal, when the goal is on the stack (value 1). A context predicate working memory says
/// nothing about has what the agent believes of it: its closed-world default, or else the value
/// its posterior given working memory puts more than half its mass on, so attributes that
/// skills derive (Soar's elaborations) are conditions like any other. Working memory and the
/// posterior are read once, when first needed.
pub(crate) struct Situation<'a> {
    engine: &'a SigmaEngine,
    wm: OnceCell<Vec<(String, usize)>>,
    posterior: OnceCell<Vec<Vec<f32>>>,
}

impl<'a> Situation<'a> {
    pub(crate) fn new(engine: &'a SigmaEngine) -> Self {
        Self { engine, wm: OnceCell::new(), posterior: OnceCell::new() }
    }

    /// Whether `name` has `value`, when that is settled without inference.
    pub(crate) fn settled(&self, name: &str, value: usize) -> Option<bool> {
        let e = self.engine;
        let wm = self.wm.get_or_init(|| e.working_memory());
        if wm.iter().any(|(n, x)| n == name && *x == value) || (value == 1 && e.goal_stack.iter().any(|g| g == name)) {
            return Some(true);
        }
        let Some(&v) = e.index.get(name) else { return Some(false) };
        // Working memory holds another value, or the predicate is not a believed attribute
        // of the situation (goals, subgoals and actions; multi-valued predicates, whose values
        // are the set working memory holds).
        if wm.iter().any(|(n, _)| n == name)
            || e.vars[v].schema.role != PredicateRole::Context
            || !e.options_of(v).unique
        {
            return Some(false);
        }
        // What working memory says of it without evidence, when that is one value: a
        // closed-world predicate's default.
        let prior = e.open_prior(v);
        let mut nonzero = prior.iter().enumerate().filter(|(_, &p)| p > 0.0);
        match (nonzero.next(), nonzero.next()) {
            (Some((x, _)), None) => Some(x == value),
            _ => None,
        }
    }

    /// Whether `name` has `value`.
    pub(crate) fn holds(&self, name: &str, value: usize) -> bool {
        self.settled(name, value).unwrap_or_else(|| {
            let posterior = self.posterior.get_or_init(|| self.engine.infer(|_| None));
            let p = &posterior[self.engine.index[name]];
            let z: f32 = p.iter().sum();
            p.get(value).is_some_and(|&x| x * 2.0 > z)
        })
    }
}

/// What the preferences made of the candidates.
pub(crate) struct Preferred {
    /// Candidates left, best first.
    pub ranked: Vec<(usize, f32)>,
    /// Pairs of candidates that may be chosen between without a tie impasse.
    pub indifferent: Vec<(usize, usize)>,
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

    /// The preferences that hold in `now`. What working memory settles is read first, so the
    /// posterior is inferred only for a preference that still depends on it.
    fn active_preferences(&self, now: &Situation) -> Vec<&Preference> {
        self.preferences
            .iter()
            .filter(|p| {
                p.when.iter().all(|(n, x)| now.settled(n, *x) != Some(false))
                    && p.when.iter().all(|(n, x)| now.holds(n, *x))
            })
            .collect()
    }

    /// Applies the preferences that hold to ranked candidates, and leaves out actions that
    /// failed for a stacked goal in this situation (see [`crate::failures`]).
    pub(crate) fn apply_preferences(&self, ranked: &[(usize, f32)]) -> Preferred {
        self.preferences_over(ranked, true, &Situation::new(self))
    }

    /// Applies the preferences that hold in `now` to ranked candidates; with `failures`, also
    /// leaves out the actions a failure context rules out now.
    pub(crate) fn preferences_over(&self, ranked: &[(usize, f32)], failures: bool, now: &Situation) -> Preferred {
        let prefs = self.active_preferences(now);
        let name = |v: usize| self.vars[v].schema.name.as_str();
        let has =
            |v: usize, f: &dyn Fn(&PreferenceKind) -> bool| prefs.iter().any(|p| p.operator == name(v) && f(&p.kind));
        let state = (failures && !self.failures.is_empty()).then(|| self.planning_state());
        let failed =
            |v: usize| state.as_ref().is_some_and(|s| self.failures.ruling_out(&self.goal_stack, name(v), s).is_some());
        let mut left: Vec<(usize, f32)> =
            ranked.iter().copied().filter(|&(v, _)| !has(v, &|k| *k == PreferenceKind::Reject) && !failed(v)).collect();
        // Better(a, b): b goes while a is a candidate.
        let names: Vec<&str> = left.iter().map(|&(v, _)| name(v)).collect();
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
        Preferred { ranked: left, indifferent }
    }

    /// The operator distribution over ranked candidates under the selection policy.
    pub(crate) fn operator_distribution(&self, ranked: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let weights: Vec<f32> = match self.selection {
            Selection::Boltzmann { .. } | Selection::Annealed { .. } => {
                let t = self.selection.temperature_after(self.decisions).expect("sampled");
                let max = ranked.iter().map(|c| c.1).fold(f32::MIN, f32::max);
                ranked.iter().map(|c| ((c.1 - max) / t).exp()).collect()
            }
            _ => ranked.iter().map(|c| c.1).collect(),
        };
        let z: f32 = weights.iter().sum();
        ranked.iter().zip(weights).map(|(c, w)| (c.0, if z > 0.0 { w / z } else { 0.0 })).collect()
    }

    /// Chooses among `ranked` (non-empty) by the selection policy. `None` under `Best` when the
    /// leaders tie and are not all indifferent to each other (a tie impasse); the tied leaders
    /// are then returned in `Err`.
    pub(crate) fn select_operator(&mut self, p: &Preferred) -> Result<usize, Vec<usize>> {
        let ranked = &p.ranked;
        let tied: Vec<usize> = ranked.iter().take_while(|c| ranked[0].1 - c.1 < TIE_MARGIN).map(|c| c.0).collect();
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
        let z: f32 = pool.iter().map(|c| c.1).sum();
        let mut u = rng.gen::<f32>() * z;
        for &(v, w) in &pool {
            u -= w;
            if u < 0.0 {
                return Ok(v);
            }
        }
        Ok(pool.last().expect("non-empty").0)
    }
}
