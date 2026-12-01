//! Memory of failed choices, after ICARUS's failure contexts.
//!
//! ICARUS remembers the commitments made while solving a problem that did not work out, and
//! does not make them again while it works on that problem. Here a commitment is an action
//! taken for a goal, and it fails when the action's schema (see [`crate::planner`]) says what
//! it does, everything it needs held, and none of what it does followed. Only a declared
//! schema, or a learned one that has worked at least twice, is trusted to say what an action
//! does: one seen to work once may describe a coincidence.
//!
//! * **What is remembered.** A [`FailureContext`]: the goal the action was taken for, the
//!   action, and the facts that held when it failed (the schema's preconditions and the values
//!   its effects started from). These are the least facts that describe the failure, so the
//!   context also matches any situation that adds to them, as ICARUS treats a known failure
//!   as a partial specification.
//! * **When it counts.** A failure can be bad luck: a click that missed, a window that was
//!   slow. So an action is retried once, and only after `tolerance` failures (2 by default)
//!   in a matching situation does the context rule it out.
//! * **What it rules out.** While the goal is on the stack and the context's facts hold, the
//!   action is not a candidate of the decision cycle, its substates or planning. The planner
//!   checks each state of its search, so a step ruled out here can still be part of a plan
//!   that reaches it from somewhere else. With nothing left, the impasse goes to peers as any
//!   other does.
//! * **How long.** Failures belong to their problem: a context is forgotten once its goal has
//!   left the stack, achieved or not. [`FailureMemory::clear`] forgets them all at once.

use crate::planner::{Fact, State};
use serde::{Deserialize, Serialize};

/// Most failure contexts kept; the oldest go first.
pub const MAX_FAILURES: usize = 256;
/// Failures in a matching situation before an action is ruled out.
pub const DEFAULT_TOLERANCE: u32 = 2;

/// An action that failed for a goal, and the facts it failed in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureContext {
    /// The goal the action was taken for.
    pub goal: String,
    pub action: String,
    /// The facts it failed in, sorted.
    pub when: Vec<Fact>,
    /// Failures recorded in situations this context matches.
    pub failures: u32,
}

impl FailureContext {
    /// Whether this context describes `state`: every one of its facts holds there.
    pub fn matches(&self, state: &State) -> bool {
        self.when.iter().all(|(atom, x)| state.get(atom).copied().unwrap_or(0) == *x)
    }
}

/// The failure contexts of the problems being worked on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FailureMemory {
    contexts: Vec<FailureContext>,
    /// Failures before an action is ruled out (at least 1).
    pub tolerance: u32,
}

impl Default for FailureMemory {
    fn default() -> Self {
        Self { contexts: Vec::new(), tolerance: DEFAULT_TOLERANCE }
    }
}

impl FailureMemory {
    /// The contexts kept, oldest first.
    pub fn contexts(&self) -> &[FailureContext] {
        &self.contexts
    }

    pub fn is_empty(&self) -> bool {
        self.contexts.is_empty()
    }

    pub fn clear(&mut self) {
        self.contexts.clear();
    }

    fn limit(&self) -> u32 {
        self.tolerance.max(1)
    }

    /// Records that `action`, taken for `goal`, failed where the facts of `when` held. A known
    /// context that matches the situation counts the failure; otherwise a new one starts.
    /// Returns the context when this failure is the one that rules the action out.
    pub fn record(&mut self, goal: &str, action: &str, mut when: Vec<Fact>) -> Option<FailureContext> {
        when.sort();
        when.dedup();
        // A known context matches when its facts are among these.
        let known = self
            .contexts
            .iter()
            .position(|c| c.goal == goal && c.action == action && c.when.iter().all(|f| when.contains(f)));
        let at = match known {
            Some(i) => {
                self.contexts[i].failures += 1;
                i
            }
            None => {
                if self.contexts.len() >= MAX_FAILURES {
                    self.contexts.remove(0);
                }
                self.contexts.push(FailureContext { goal: goal.into(), action: action.into(), when, failures: 1 });
                self.contexts.len() - 1
            }
        };
        let c = &self.contexts[at];
        (c.failures == self.limit()).then(|| c.clone())
    }

    /// The context that rules `action` out in `state` while `goals` are stacked, if any.
    pub fn ruling_out(&self, goals: &[String], action: &str, state: &State) -> Option<&FailureContext> {
        let limit = self.limit();
        self.contexts
            .iter()
            .find(|c| c.failures >= limit && c.action == action && goals.contains(&c.goal) && c.matches(state))
    }

    /// Forgets the contexts of goals no longer on the stack.
    pub fn forget_goals(&mut self, open: &[String]) {
        self.contexts.retain(|c| open.contains(&c.goal));
    }
}
