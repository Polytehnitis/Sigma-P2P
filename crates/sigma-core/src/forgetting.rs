//! Forgetting working memory by activation, as Soar's working-memory activation (`wma`) and
//! forgetting do.
//!
//! Every element of working memory has a base-level activation from its history of use:
//! `ln Σ (now − t + 1)^−d` over the cycles `t` it was set or tested, with decay `d`. An element is
//! *set* when evidence is given for it (a value, or a set of values for a multi-valued
//! predicate) and *tested* when the decision's active chain reads it. With
//! [`SigmaEngine::forgetting`] set, context elements whose activation falls below the threshold
//! are forgotten at the start of a cycle: their evidence (one value or a set of them) is
//! withdrawn (so the graph infers them again, or a closed-world predicate reads its default), and
//! [`CycleOutcome::forgotten`](crate::CycleOutcome) lists them. Nothing is lost for good: the
//! episodes that held them keep them. Goals, subgoals, actions, knowledge and the predicates in
//! [`Forgetting::keep`] are never forgotten. Forgetting is off by default.

use crate::{PredicateRole, SigmaEngine};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Uses of a working-memory element remembered (the oldest matter least).
pub const MAX_WM_USES: usize = 16;

/// How working memory is forgotten.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Forgetting {
    /// Base-level decay `d` (Soar's default 0.5).
    pub decay: f32,
    /// Activation below which an element is forgotten. With `d = 0.5`, −2 forgets an element
    /// set once and never tested after about 54 cycles.
    pub threshold: f32,
    /// Predicates (by name, without arguments) never forgotten.
    pub keep: Vec<String>,
}

impl Default for Forgetting {
    fn default() -> Self {
        Self { decay: 0.5, threshold: -2.0, keep: Vec::new() }
    }
}

impl SigmaEngine {
    /// Whether variable `v` holds evidence: a value, or a set of values of a multi-valued
    /// predicate (which keeps its evidence in `multi`, not `evidence`).
    fn in_working_memory(&self, v: usize) -> bool {
        self.vars[v].evidence.is_some() || self.multi.contains_key(&v)
    }

    /// Records a use of variable `v` now.
    pub(crate) fn touch(&mut self, v: usize) {
        let uses = self.wm_uses.entry(v).or_default();
        if uses.back() == Some(&self.wm_cycle) {
            return;
        }
        if uses.len() == MAX_WM_USES {
            uses.pop_front();
        }
        uses.push_back(self.wm_cycle);
    }

    /// The base-level activation of working-memory element `atom` (`None` when it is not in
    /// working memory or was never used).
    pub fn wm_activation(&self, atom: &str) -> Option<f32> {
        let v = *self.index.get(atom)?;
        if !self.in_working_memory(v) {
            return None;
        }
        let d = self.forgetting.as_ref().map_or(0.5, |f| f.decay);
        self.activation_of_var(v, d)
    }

    fn activation_of_var(&self, v: usize, d: f32) -> Option<f32> {
        let uses: &VecDeque<u64> = self.wm_uses.get(&v)?;
        let sum: f32 = uses.iter().map(|&t| ((self.wm_cycle.saturating_sub(t) + 1) as f32).powf(-d)).sum();
        (sum > 0.0).then(|| sum.ln())
    }

    /// At the start of a cycle: forgets the context elements whose activation fell below the
    /// threshold. Returns their names.
    pub(crate) fn forget_inactive(&mut self) -> Vec<String> {
        self.wm_cycle += 1;
        let Some(f) = self.forgetting.clone() else { return Vec::new() };
        let mut out = Vec::new();
        for v in 0..self.vars.len() {
            let n = &self.vars[v];
            if !self.in_working_memory(v)
                || n.schema.role != PredicateRole::Context
                || crate::graph_memory::internal(&n.schema.name)
                || self.is_knowledge(&n.schema.name)
                || f.keep.iter().any(|k| k == crate::atom_base(&n.schema.name))
            {
                continue;
            }
            // An element with no recorded use (set before forgetting was turned on) starts now.
            let Some(a) = self.activation_of_var(v, f.decay) else {
                self.touch(v);
                continue;
            };
            if a < f.threshold {
                out.push(n.schema.name.clone());
                self.vars[v].evidence = None;
                self.exact.remove(&v);
                self.multi.remove(&v);
                self.wm_uses.remove(&v);
            }
        }
        out
    }

    /// After a decision: the working memory the active chain read counts as tested.
    pub(crate) fn touch_tested(&mut self, factors: &[usize]) {
        let mut tested: Vec<usize> = factors
            .iter()
            .flat_map(|&f| self.factors[f].vars.iter().copied())
            .filter(|&v| self.in_working_memory(v))
            .collect();
        tested.sort_unstable();
        tested.dedup();
        for v in tested {
            self.touch(v);
        }
    }
}
