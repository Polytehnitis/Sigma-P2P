//! Operators carried out by substates, as in Soar's operator no-change.
//!
//! In Soar a selected operator with no rule to apply it reaches an *operator no-change*
//! impasse, and a substate works out how to apply it with operators of its own: a complex
//! task is broken into steps. Here an action can be *decomposed* into a completion goal
//! ([`SigmaEngine::decompose_operator`]). When the decision selects it, the action does not go
//! to the motor buffer. Instead an [`OperatorFrame`] goes on the operator stack and its goal on
//! the goal stack, so the following cycles choose the sub-actions that achieve that goal (its
//! own subgoals are promoted as the root goal's are). Sub-operators may be decomposed in turn.
//!
//! * The operator is **applied** when its goal is achieved (set to 1 in working memory): the goal
//!   leaves the stack and [`CycleOutcome::completed_operators`](crate::CycleOutcome) names it.
//! * It is **retracted**, as a Soar operator whose proposal no longer matches, when the goal it was
//!   chosen for leaves the stack first: its goal and everything stacked above it go too.
//! * A decomposed operator already on the operator stack is never selected again inside it.

use crate::{PredicateRole, SigmaEngine};
use serde::{Deserialize, Serialize};

/// Deepest nesting of decomposed operators.
pub const MAX_OPERATOR_DEPTH: usize = 8;

/// A decomposed operator being carried out in a substate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OperatorFrame {
    /// The selected action.
    pub operator: String,
    /// The goal whose achievement applies it.
    pub goal: String,
    /// The goal on top of the stack when it was selected.
    pub parent: Option<String>,
    /// Cycles since it was selected.
    pub cycles: u32,
    /// The state it was selected in, and that state's features (for its utility).
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub features: Vec<String>,
    /// Reward received while it was carried out, discounted per cycle from its selection.
    #[serde(default)]
    pub reward: f32,
}

impl SigmaEngine {
    /// Decomposes `operator` (an `Action`) into `goal` (a `Goal` or `Subgoal`): selecting the
    /// operator stacks the goal, and achieving the goal applies the operator.
    pub fn decompose_operator(&mut self, operator: &str, goal: &str) -> Result<(), &'static str> {
        let role = |n: &str| self.index.get(n).map(|&v| self.vars[v].schema.role);
        if role(operator) != Some(PredicateRole::Action) {
            return Err("the operator must be an action");
        }
        if !matches!(role(goal), Some(PredicateRole::Goal | PredicateRole::Subgoal)) {
            return Err("the completion goal must be a goal or subgoal");
        }
        self.decompositions.insert(operator.into(), goal.into());
        Ok(())
    }

    /// Takes a decomposition back: the operator is a primitive action again.
    pub fn undecompose_operator(&mut self, operator: &str) {
        self.decompositions.remove(operator);
    }

    /// The decomposed operators being carried out, outermost first.
    pub fn operator_stack(&self) -> &[OperatorFrame] {
        &self.operator_stack
    }

    /// Whether `action` is a decomposed operator that cannot be selected now (it is already
    /// being carried out, or the operator stack is full).
    pub(crate) fn operator_blocked(&self, action: &str) -> bool {
        self.decompositions.contains_key(action)
            && (self.operator_stack.iter().any(|f| f.operator == action)
                || self.operator_stack.len() >= MAX_OPERATOR_DEPTH)
    }

    /// If `action` is decomposed, opens its substate instead of taking it: true when it did.
    pub(crate) fn begin_operator(&mut self, action: &str) -> bool {
        let Some(goal) = self.decompositions.get(action).cloned() else { return false };
        if self.operator_blocked(action) {
            return false;
        }
        self.operator_stack.push(OperatorFrame {
            operator: action.into(),
            goal: goal.clone(),
            parent: self.goal_stack.last().cloned(),
            cycles: 0,
            state: self.last.as_ref().map(|l| l.state.clone()).unwrap_or_else(|| self.state_key()),
            features: self.last.as_ref().map(|l| l.features.clone()).unwrap_or_else(|| self.q_features()),
            reward: 0.0,
        });
        if !self.goal_stack.contains(&goal) {
            self.goal_stack.push(goal);
        }
        true
    }

    /// Closes the substates of operators that were applied (their goal achieved and popped) or
    /// retracted (the goal they were chosen for is gone), and takes what was stacked for them
    /// off the goal stack. Returns the applied operators, and every frame that ended (outermost
    /// first), to be credited by [`Self::credit_operators`] once the goal stack is settled.
    pub(crate) fn settle_operators(&mut self) -> (Vec<String>, Vec<OperatorFrame>) {
        let mut applied = Vec::new();
        let mut ended = Vec::new();
        let mut i = 0;
        while i < self.operator_stack.len() {
            let f = &self.operator_stack[i];
            let parent_gone = f.parent.as_ref().is_some_and(|p| !self.goal_stack.contains(p));
            let goal_gone = !self.goal_stack.contains(&f.goal);
            if !parent_gone && !goal_gone {
                i += 1;
                continue;
            }
            // This frame and every frame above it end.
            ended = self.operator_stack.drain(i..).collect();
            if parent_gone {
                // Retracted: its goal and what was stacked for it go.
                if let Some(at) = self.goal_stack.iter().position(|g| *g == ended[0].goal) {
                    self.goal_stack.truncate(at);
                }
            } else {
                applied.push(ended[0].operator.clone());
                // Frames opened inside it are retracted with it.
                for f in &ended[1..] {
                    if let Some(at) = self.goal_stack.iter().position(|g| *g == f.goal) {
                        self.goal_stack.truncate(at);
                    }
                }
            }
            break;
        }
        for f in &mut self.operator_stack {
            f.cycles += 1;
        }
        (applied, ended)
    }

    /// Credits operators that ended (see [`Self::settle_operators`]), innermost first. Called
    /// once the goal stack is settled: each backup bootstraps from the state the operator ended
    /// in, which is the state without the goals it and its sub-operators stacked (empty, and so
    /// terminal, when nothing else is left). Crediting before they left the stack valued the
    /// end state as if they were still being pursued.
    pub(crate) fn credit_operators(&mut self, ended: &[OperatorFrame]) {
        for f in ended.iter().rev() {
            self.credit_operator(f);
        }
    }

    /// Adds this cycle's reward to every operator being carried out, discounted by how long
    /// ago each was selected.
    pub(crate) fn accumulate_operator_reward(&mut self, reward: f32) {
        if reward == 0.0 || !reward.is_finite() {
            return;
        }
        for f in &mut self.operator_stack {
            f.reward += crate::graph_memory::Q_DISCOUNT.powi(f.cycles as i32) * reward;
        }
    }

    /// Hierarchical reinforcement learning: a decomposed operator's utility is backed up when
    /// it ends, as one semi-Markov step. Its return is the discounted reward received while it
    /// ran plus the discounted best utility of the state it ended in:
    /// `Q(s, o) += Q_RATE · (R + γ^k · max_b Q(s', b) − Q(s, o))`, for an operator that ran `k`
    /// cycles. Its sub-operators learn their own utilities as usual.
    fn credit_operator(&mut self, f: &OperatorFrame) {
        use crate::graph_memory::{Q_DISCOUNT, Q_RATE};
        let k = f.cycles as i32 + 1;
        let q = self.models.q_value(&f.operator, &f.state, &f.features);
        let target = f.reward + Q_DISCOUNT.powi(k) * self.best_future_utility();
        self.apply_q_step(&f.operator, &f.state, &f.features, Q_RATE * (target - q));
    }
}
