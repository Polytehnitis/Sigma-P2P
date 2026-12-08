//! Explaining surprises and making goals from them, as MIDCA's goal-driven autonomy does.
//!
//! MIDCA notices when the world departs from what it expected (a *discrepancy*), explains why,
//! and from the explanation forms goals of its own: a fire that was not expected is explained
//! by an arsonist, and the goals are to put it out and to catch the arsonist. Here each cycle
//! looks at what changed since the last one:
//!
//! * **Discrepancies.** A fact that changed since the last cycle although the last cycle's
//!   beliefs did not predict it (its surprise, `1 - P(new value)`, is at least `threshold`, 0.5
//!   by default), or a goal achieved earlier that is undone. With no goal stacked there was no
//!   decision and no prediction, and nothing but actions is expected to change anything. A change the last action (or an action the user asked for)
//!   is known to make, by its schema (see [`crate::planner`]), is expected and is not one.
//! * **Explanations**, in this order:
//!   * an [`ExplanationPattern`] the host declared (as MIDCA's explanation patterns): this
//!     change, with these facts holding, is explained by this cause, and calls for these goals;
//!   * a learned *precursor*: every time the change happened, these facts held just before.
//!     The facts are learned as action schemas are, by keeping only what held every time, and
//!     are trusted once the change has been seen twice. The first sighting keeps every fact
//!     that held (any of them may be the one that always holds), and later ones narrow them;
//!     what all precursors hold together is bounded by [`MAX_PRECURSOR_FACTS`];
//!   * otherwise it is reported unexplained.
//! * **Goals.** The goals a pattern calls for, and, with `maintain_goals` on, an undone goal
//!   again (MIDCA's maintenance goals: what was achieved and then spoiled is achieved again;
//!   off by default, since the user may have undone it on purpose). They are pushed on the goal
//!   stack as a routine's are, so whatever Sigma then does goes through the same decision,
//!   confirmations and undo as anything else. At most [`MAX_NEW_GOALS`] are pushed per cycle,
//!   and none that is already stacked or holds.
//!
//! `CycleOutcome::discrepancies` reports each discrepancy, its explanation and the goals it
//! made. Patterns and learned precursors are kept on the device.

use crate::planner::{Fact, State};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// Surprise at which a change is a discrepancy, by default.
pub const DEFAULT_THRESHOLD: f32 = 0.5;
/// Most explanation patterns kept.
pub const MAX_PATTERNS: usize = 256;
/// Most changes whose precursors are learned.
pub const MAX_PRECURSORS: usize = 512;
/// Most facts a pattern holds.
pub const MAX_FACTS: usize = 64;
/// Most facts all learned precursors hold together. One precursor may hold more than a
/// pattern may (the first time a change is seen, everything that held is a candidate), until
/// later sightings narrow it. A change first seen when the precursors cannot take in all that
/// held is not learned, rather than learned from part of it.
pub const MAX_PRECURSOR_FACTS: usize = MAX_PRECURSORS * MAX_FACTS;
/// Times a change is seen before its precursor explains it.
pub const PRECURSOR_SIGHTINGS: u32 = 2;
/// Most goals pushed in one cycle.
pub const MAX_NEW_GOALS: usize = 4;
/// Achieved goals remembered, to notice when one is undone.
pub const MAX_ACHIEVED: usize = 32;
/// Longest name in a pattern.
const MAX_NAME: usize = 256;

/// A declared explanation: `anomaly`, while every fact of `when` holds, is explained by
/// `name`, and calls for `goals`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExplanationPattern {
    pub name: String,
    pub anomaly: Fact,
    pub when: Vec<Fact>,
    pub goals: Vec<String>,
}

impl ExplanationPattern {
    pub fn new(name: &str, anomaly: (&str, usize), goals: &[&str]) -> Self {
        Self {
            name: name.into(),
            anomaly: (anomaly.0.into(), anomaly.1),
            when: Vec::new(),
            goals: goals.iter().map(|g| g.to_string()).collect(),
        }
    }

    /// The same pattern, holding only while `atom` has `value`.
    pub fn when(mut self, atom: &str, value: usize) -> Self {
        self.when.push((atom.into(), value));
        self
    }

    fn validate(&self) -> Result<(), &'static str> {
        let bad = |s: &str| s.is_empty() || s.len() > MAX_NAME;
        if bad(&self.name) || bad(&self.anomaly.0) || self.when.iter().any(|f| bad(&f.0)) {
            return Err("malformed explanation pattern");
        }
        if self.when.len() > MAX_FACTS || self.goals.len() > MAX_NEW_GOALS || self.goals.iter().any(|g| bad(g)) {
            return Err("explanation pattern too large");
        }
        Ok(())
    }
}

/// Why something changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cause {
    /// A declared pattern, by name.
    Pattern(String),
    /// Facts that held every time before it happened.
    Precursor(Vec<Fact>),
    Unexplained,
}

/// A change Sigma did not expect, why it happened, and the goals it made.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Discrepancy {
    pub atom: String,
    /// Its value before (`None`: not observed).
    pub was: Option<usize>,
    pub now: usize,
    /// `1 - P(now)` under the last cycle's beliefs.
    pub surprise: f32,
    /// A goal achieved earlier that this undid.
    pub undid_goal: bool,
    pub cause: Cause,
    /// Goals pushed because of it.
    pub goals: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Precursor {
    sightings: u32,
    facts: Vec<Fact>,
}

/// Explanation patterns, learned precursors, and the goals achieved lately.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Autonomy {
    /// Notice discrepancies and make goals from them (on by default).
    pub enabled: bool,
    /// Surprise at which a change is a discrepancy.
    pub threshold: f32,
    /// Take on again a goal achieved earlier that is undone (off by default: the user may
    /// have undone it on purpose).
    #[serde(default)]
    pub maintain_goals: bool,
    patterns: Vec<ExplanationPattern>,
    precursors: BTreeMap<Fact, Precursor>,
    #[serde(skip)]
    achieved: VecDeque<String>,
    /// Working memory (by variable) when discrepancies were last looked for.
    #[serde(skip)]
    previous: Option<Vec<Option<usize>>>,
}

impl Default for Autonomy {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: DEFAULT_THRESHOLD,
            maintain_goals: false,
            patterns: Vec::new(),
            precursors: BTreeMap::new(),
            achieved: VecDeque::new(),
            previous: None,
        }
    }
}

impl Autonomy {
    pub fn patterns(&self) -> &[ExplanationPattern] {
        &self.patterns
    }

    /// Adds a pattern (replacing one with the same name).
    pub fn add_pattern(&mut self, p: ExplanationPattern) -> Result<(), &'static str> {
        p.validate()?;
        let mut p = p;
        p.when.sort();
        p.when.dedup();
        if let Some(old) = self.patterns.iter_mut().find(|q| q.name == p.name) {
            *old = p;
            return Ok(());
        }
        if self.patterns.len() >= MAX_PATTERNS {
            return Err("too many explanation patterns");
        }
        self.patterns.push(p);
        Ok(())
    }

    pub fn remove_pattern(&mut self, name: &str) -> bool {
        let before = self.patterns.len();
        self.patterns.retain(|p| p.name != name);
        self.patterns.len() != before
    }

    /// The facts learned to precede `anomaly` every time, once it has been seen often enough.
    pub fn precursor(&self, anomaly: &(String, usize)) -> Option<&[Fact]> {
        self.precursors
            .get(anomaly)
            .filter(|p| p.sightings >= PRECURSOR_SIGHTINGS && !p.facts.is_empty())
            .map(|p| p.facts.as_slice())
    }

    /// The facts all learned precursors hold.
    pub fn precursor_facts(&self) -> usize {
        self.precursors.values().map(|p| p.facts.len()).sum()
    }

    /// Learns from `anomaly` having happened after `before`: only what held every time stays.
    /// Nothing is dropped for being late in the alphabet: the first sighting keeps all that
    /// held, or, if the precursors cannot take that in, the change is not learned at all.
    fn sighted(&mut self, anomaly: &Fact, before: &State) {
        let held = |f: &Fact| before.get(&f.0) == Some(&f.1);
        let full = self.precursors.len() >= MAX_PRECURSORS;
        let room = MAX_PRECURSOR_FACTS.saturating_sub(self.precursor_facts());
        match self.precursors.get_mut(anomaly) {
            Some(p) => {
                p.sightings = p.sightings.saturating_add(1);
                p.facts.retain(held);
            }
            None if !full => {
                let facts: Vec<Fact> =
                    before.iter().filter(|(a, _)| **a != anomaly.0).map(|(a, x)| (a.clone(), *x)).collect();
                if facts.len() <= room {
                    self.precursors.insert(anomaly.clone(), Precursor { sightings: 1, facts });
                }
            }
            None => {}
        }
    }

    /// Explains `anomaly`, which happened after `before` and holds with `now`.
    fn explain(&mut self, anomaly: &Fact, before: &State, now: &State) -> (Cause, Vec<String>) {
        self.sighted(anomaly, before);
        let holds = |f: &Fact| now.get(&f.0).copied().unwrap_or(0) == f.1;
        if let Some(p) = self.patterns.iter().find(|p| p.anomaly == *anomaly && p.when.iter().all(holds)) {
            return (Cause::Pattern(p.name.clone()), p.goals.clone());
        }
        match self.precursor(anomaly) {
            Some(facts) => (Cause::Precursor(facts.to_vec()), Vec::new()),
            None => (Cause::Unexplained, Vec::new()),
        }
    }

    fn achieved(&mut self, goal: &str) {
        self.achieved.retain(|g| g != goal);
        if self.achieved.len() >= MAX_ACHIEVED {
            self.achieved.pop_front();
        }
        self.achieved.push_back(goal.into());
    }

    /// Bounded decoding of a stored autonomy; anything malformed is dropped.
    pub fn decode(bytes: &[u8]) -> Self {
        let mut a: Self = postcard::from_bytes(bytes).unwrap_or_default();
        a.patterns.retain(|p| p.validate().is_ok());
        a.patterns.truncate(MAX_PATTERNS);
        while a.precursors.len() > MAX_PRECURSORS {
            a.precursors.pop_last();
        }
        // What they hold together stays bounded: the first ones in order are kept whole.
        let mut held = 0usize;
        a.precursors.retain(|_, p| {
            let keep = held + p.facts.len() <= MAX_PRECURSOR_FACTS;
            held += if keep { p.facts.len() } else { 0 };
            keep
        });
        if !a.threshold.is_finite() {
            a.threshold = DEFAULT_THRESHOLD;
        }
        a
    }
}

impl crate::SigmaEngine {
    /// Whether variable `v` is a fact discrepancies are looked for in: not an action, internal
    /// or knowledge predicate.
    fn plannable_atom(&self, v: usize) -> bool {
        let n = &self.vars[v].schema;
        n.role != crate::PredicateRole::Action && !crate::graph_memory::internal(&n.name) && !self.is_knowledge(&n.name)
    }

    /// Declares an explanation pattern (see [`crate::autonomy`]).
    pub fn add_explanation_pattern(&mut self, p: ExplanationPattern) -> Result<(), &'static str> {
        self.autonomy.add_pattern(p)
    }

    /// Notices what changed unexpectedly since the last cycle, explains it and pushes the goals
    /// it calls for. `surprise` is per variable; `achieved` the goals achieved this cycle;
    /// `expected` the actions whose known effects are no discrepancy.
    pub(crate) fn notice_discrepancies(
        &mut self,
        surprise: &[f32],
        achieved: &[String],
        expected: &[String],
    ) -> Vec<Discrepancy> {
        let mut found = Vec::new();
        let wm: Vec<Option<usize>> = self.vars.iter().map(|n| n.evidence).collect();
        // Beliefs predicted this cycle only after a decision; otherwise nothing was expected
        // to change but what actions do.
        let fresh = self.trace.is_some();
        if let (true, Some(before_wm)) = (self.autonomy.enabled, self.autonomy.previous.take()) {
            let before = self.state_of(&before_wm);
            let now = self.planning_state();
            let predicted: Vec<Fact> =
                expected.iter().filter_map(|a| self.schemas.get(a)).flat_map(|s| s.effects.clone()).collect();
            let mut pushed = 0;
            for v in 0..self.vars.len() {
                let n = &self.vars[v];
                let Some(x) = n.evidence else { continue };
                let was = before_wm.get(v).copied().flatten();
                if was == Some(x) || n.range.is_some() || !self.plannable_atom(v) {
                    continue;
                }
                let atom = n.schema.name.clone();
                let fact = (atom.clone(), x);
                if predicted.contains(&fact) {
                    continue;
                }
                let s = if fresh { surprise.get(v).copied().unwrap_or(0.0) } else { 1.0 };
                let undid_goal = x == 0 && was == Some(1) && self.autonomy.achieved.contains(&atom);
                if s < self.autonomy.threshold && !undid_goal {
                    continue;
                }
                let (cause, mut goals) = self.autonomy.explain(&fact, &before, &now);
                if undid_goal && self.autonomy.maintain_goals && !goals.contains(&atom) {
                    goals.push(atom.clone());
                }
                goals.retain(|g| {
                    let open = !self.goal_stack.contains(g)
                        && self.index.get(g).is_none_or(|&gv| !self.satisfied(gv))
                        && self.index.get(g).is_none_or(|&gv| {
                            matches!(
                                self.vars[gv].schema.role,
                                crate::PredicateRole::Goal | crate::PredicateRole::Subgoal
                            )
                        });
                    let take = open && pushed < MAX_NEW_GOALS;
                    pushed += usize::from(take);
                    take
                });
                for g in &goals {
                    self.push_goal(g);
                    self.autonomy.achieved.retain(|a| a != g);
                }
                found.push(Discrepancy { atom, was, now: x, surprise: s, undid_goal, cause, goals });
            }
        }
        for g in achieved {
            self.autonomy.achieved(g);
        }
        self.autonomy.previous = Some(wm);
        found
    }
}
