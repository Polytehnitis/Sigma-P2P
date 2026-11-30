//! Why an action: the evidence for and against it, as Soar's `preferences` and `explain`
//! commands show why an operator was chosen.
//!
//! [`SigmaEngine::explain`] reruns the decision's elaboration (stacked goals desired, open
//! subgoals assumed false) without changing anything, and splits the action's belief into the
//! messages that make it up: one per factor that writes to it, as log-odds for taking it. Each
//! reason names its skill (or the memory or learned model it came from) and the working memory
//! that skill reads. Preferences about the action, its learned utility and reward advantage, and
//! the last substate's evaluation are listed with it.

use crate::program::PatternKind;
use crate::substate::Substate;
use crate::{PredicateRole, SigmaEngine};
use std::collections::HashSet;
use std::fmt::Write;

/// One factor's contribution to an action's belief.
#[derive(Clone, Debug, PartialEq)]
pub struct Reason {
    /// The skill the factor comes from (`@…` for memories and learned models).
    pub source: String,
    /// Whether it comes from a memory or a learned model rather than a skill.
    pub memory: bool,
    /// The other atoms the factor links the action to, with their value in working memory
    /// (`None`: not observed) or as the decision assumes it (stacked goals 1, open subgoals 0).
    pub reads: Vec<(String, Option<usize>)>,
    /// `ln(m(true) / m(false))` of its message: above 0 for the action, below 0 against it.
    pub log_odds: f32,
}

/// Why an action would (or would not) be chosen now.
#[derive(Clone, Debug, PartialEq)]
pub struct Explanation {
    pub action: String,
    /// The deepest open (sub)goal: what the decision is for.
    pub goal: Option<String>,
    /// P(take it) in the decision's elaboration.
    pub posterior: f32,
    /// Whether it is linked to the goal (a candidate needs that and a posterior above 0.5).
    pub linked: bool,
    /// The factor messages that make up its belief, strongest first.
    pub reasons: Vec<Reason>,
    /// Preferences about it, as written.
    pub preferences: Vec<String>,
    /// Its learned utility here, and its reward model's advantage.
    pub utility: f32,
    pub reward_advantage: f32,
    /// The last substate, when it reasoned about this action.
    pub substate: Option<Substate>,
}

impl Explanation {
    /// A readable account, one line per reason.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        let goal = self.goal.as_deref().unwrap_or("(no goal)");
        let _ = writeln!(
            s,
            "{} for {goal}: P = {:.3}{}",
            self.action,
            self.posterior,
            if self.linked { "" } else { " (not linked to the goal)" }
        );
        for r in &self.reasons {
            let reads: Vec<String> = r
                .reads
                .iter()
                .map(|(a, v)| match v {
                    Some(x) => format!("{a}={x}"),
                    None => format!("{a}=?"),
                })
                .collect();
            let side = if r.log_odds >= 0.0 { "for" } else { "against" };
            let _ = writeln!(s, "  {:+.2} {side:7} {} [{}]", r.log_odds, r.source, reads.join(", "));
        }
        for p in &self.preferences {
            let _ = writeln!(s, "  preference: {p}");
        }
        if self.utility != 0.0 || self.reward_advantage != 0.0 {
            let _ =
                writeln!(s, "  learned utility {:+.3}, reward advantage {:+.3}", self.utility, self.reward_advantage);
        }
        if let Some(sub) = &self.substate {
            let evals: Vec<String> = sub.evaluations.iter().map(|(a, v)| format!("{a}={v:.3}")).collect();
            let _ = writeln!(s, "  substate ({:?} on {}): {}", sub.impasse, sub.goal, evals.join(", "));
        }
        s
    }
}

impl SigmaEngine {
    /// Why `action` would or would not be chosen in the current state (see the module docs).
    /// `None` if it is not an action.
    pub fn explain(&self, action: &str) -> Option<Explanation> {
        let a = *self.index.get(action)?;
        if self.vars[a].schema.role != PredicateRole::Action {
            return None;
        }
        let stacked: HashSet<usize> = self.goal_stack.iter().filter_map(|g| self.index.get(g).copied()).collect();
        let clamp = |v: usize| match self.vars[v].schema.role {
            _ if stacked.contains(&v) => Some(1),
            PredicateRole::Subgoal => Some(0),
            PredicateRole::Goal if self.vars[v].evidence.is_none() => Some(0),
            _ => None,
        };
        let (_, msgs) = self.propagate(clamp);
        let beliefs = self.infer(clamp);
        let mut reasons = Vec::new();
        for (fi, f) in self.factors.iter().enumerate() {
            for (s, &u) in f.vars.iter().enumerate() {
                if u != a || f.kinds[s] == PatternKind::Condition {
                    continue;
                }
                let m = &msgs[fi][s];
                let (m0, m1) = (m.first().copied().unwrap_or(1.0), m.get(1).copied().unwrap_or(1.0));
                let log_odds = (m1.max(1e-30) / m0.max(1e-30)).ln();
                if log_odds.abs() < 1e-4 {
                    continue;
                }
                let reads = f
                    .vars
                    .iter()
                    .filter(|&&w| w != a)
                    .map(|&w| {
                        let value = self.vars[w].evidence.or_else(|| clamp(w));
                        (self.vars[w].schema.name.clone(), value)
                    })
                    .collect();
                reasons.push(Reason { source: f.skill.skill_name.clone(), memory: f.memory, reads, log_odds });
            }
        }
        reasons.sort_by(|x, y| y.log_odds.abs().total_cmp(&x.log_odds.abs()));
        let top = self.goal_stack.last().and_then(|g| self.index.get(g).copied());
        let linked = top.is_some_and(|t| self.reachable(t).1.contains(&a));
        let preferences = self
            .preferences
            .iter()
            .filter(|p| {
                p.operator == action || matches!(&p.kind, crate::PreferenceKind::Better { other } if other == action)
            })
            .map(|p| {
                let when: Vec<String> = p.when.iter().map(|(n, v)| format!("{n}={v}")).collect();
                let when = if when.is_empty() { String::new() } else { format!(" when {}", when.join(", ")) };
                format!("{} {:?}{when}", p.operator, p.kind)
            })
            .collect();
        let substate = self.substates().first().filter(|s| s.candidates.iter().any(|c| c == action)).cloned();
        Some(Explanation {
            action: action.into(),
            goal: top.map(|t| self.vars[t].schema.name.clone()),
            posterior: beliefs[a].get(1).copied().unwrap_or(0.0),
            linked,
            reasons,
            preferences,
            utility: self.utility(a),
            reward_advantage: self.reward_advantage(a),
            substate,
        })
    }
}
