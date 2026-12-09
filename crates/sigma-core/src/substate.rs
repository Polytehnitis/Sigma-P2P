//! Reflective impasse substates, as in Sigma.
//!
//! When the decision phase reaches an impasse (none, tie, conflict or no-change), the engine
//! does not just look one step ahead: it opens a *substate* one level below the state that
//! impassed. The substate starts from a copy of that state's working memory and goals
//! (Sigma's impasse-copy-state) and problem-solves in it: for each candidate it imagines
//! taking the action, predicts what that would bring about, and keeps deciding inside the
//! imagined state. A decision inside the imagined state can impasse in turn, which opens a
//! deeper substate (up to [`MAX_SUBSTATE_DEPTH`]). Candidates are valued by the discounted
//! probability of reaching the (sub)goal the impasse arose for.
//!
//! Imagining an action predicts what it brings about: the stacked (sub)goals it makes likely,
//! and every other predicate its learned transition model (see [`crate::graph_memory`]) says
//! it changes, to whatever value (a door shut, a light turned off, a context Sigma is in).
//!
//! A substate that settles the impasse returns its result, the selected action, to the state
//! above and is removed. One that does not stays on the state stack, and keeps reasoning in
//! the following cycles, looking one step further each time (up to [`MAX_HORIZON`]). When the
//! impasse goes away or changes (other goal, other candidates, other kind), every lower state
//! is deleted.
//!
//! A settled substate is compiled into a chunk (see [`SigmaEngine::chunk`]) that tests the
//! facts its result was traced to: the result is replayed with facts withheld, observed ones
//! and the defaults of closed-world predicates alike, and the memories built from the
//! situation as it was (the backed-up utilities of this state, the episodic cues of what was
//! observed) are built again without them, so a fact the result rests on is not hidden in a
//! memory. A chunk sure the action should be taken settles a conflict over it from then on: it
//! is the conclusion of the substate that reasoned that conflict out, so the conflict does not
//! open a substate again every cycle.

use crate::graph_memory::{
    internal, next_name, transition_name, EPISODIC_SKILL, Q_WEIGHT, REWARD_WEIGHT, UTILITY_SKILL,
};
use crate::program::{Conditional, Function, Pattern, PredicateDef, Program, Skill, Term, TypeDef};
use crate::{
    ImpasseKind, NodeIdentity, PatternKind, PredicateRole, PredicateSchema, SigmaEngine, SkillPackage, MAX_TABLE_LEN,
    SUBGOAL_PROMOTION, TIE_MARGIN,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Deepest level of nested substates (the top state is level 0).
pub const MAX_SUBSTATE_DEPTH: usize = 3;
/// Furthest a substate looks ahead (it starts at 1 and deepens each cycle it persists).
pub const MAX_HORIZON: usize = 4;
/// Discount per imagined step.
pub const DISCOUNT: f32 = 0.9;
/// Most imagined decisions per cycle, across all substates.
const SIMULATION_BUDGET: usize = 256;
/// A factor message this sure an action should (or should not) be taken counts as a vote.
const CONFLICT_SURE: f32 = 0.8;
/// Most context conditions a chunk tests.
pub const MAX_CHUNK_CONDITIONS: usize = 6;
/// Most conditions a traced chunk may need (beyond, the substate's result is not chunked: a
/// rule cut short of what it depends on would be overgeneral).
pub const MAX_TRACED_CONDITIONS: usize = 12;
/// Most observed facts the trace weighs (beyond, chunking falls back to the situation).
const MAX_TRACED_CANDIDATES: usize = 16;

/// How a chunk's conditions are chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Chunking {
    /// From the substate's reasoning, as Soar's explanation-based chunking: the observed facts
    /// its result depends on, a minimal set that still yields the same result (the default).
    #[default]
    Traced,
    /// The observed situation: context linked to the goal, the root goal or the action, at most
    /// [`MAX_CHUNK_CONDITIONS`], by name.
    Situation,
}
/// Weight a chunk gives its action in the situation it was learned in (as a demonstration).
pub const CHUNK_WEIGHT: f32 = 10.0;
/// Skill names of chunks start with this.
pub const CHUNK_PREFIX: &str = "chunk:";

/// Whether a skill may be offered to the swarm: any skill but a chunk that is not
/// [`shareable_chunk`] (a ground chunk describes the user's own situations, so it only follows
/// the user to their paired devices).
pub fn offered_to_peers(skill: &Skill) -> bool {
    !skill.skill_name.starts_with(CHUNK_PREFIX) || shareable_chunk(skill)
}

/// Whether `skill` is a chunk general enough to offer to peers: a variablized rule whose
/// patterns name no constant, so it says nothing about the user's own things.
pub fn shareable_chunk(skill: &Skill) -> bool {
    let Some(p) = skill.program_body() else { return false };
    skill.skill_name.starts_with(CHUNK_PREFIX)
        && p.conditionals.iter().flat_map(|c| &c.patterns).any(|pat| !pat.args.is_empty())
        && p.conditionals.iter().flat_map(|c| &c.patterns).all(|pat| pat.args.iter().all(|t| matches!(t, Term::Var(_))))
}

/// One level of the state stack below the top state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Substate {
    /// 1 for a substate of the top state, 2 for one opened inside it, and so on.
    pub depth: usize,
    /// The impasse that opened it.
    pub impasse: ImpasseKind,
    /// The (sub)goal on top of the stack when the impasse arose.
    pub goal: String,
    /// The candidate actions it reasons about.
    pub candidates: Vec<String>,
    /// What reasoning in the substate concluded: each candidate's value (discounted chance of
    /// reaching the root goal), plus `"(nothing)"` for doing nothing where that is an option.
    pub evaluations: Vec<(String, f32)>,
    /// How many steps ahead it has looked.
    pub horizon: usize,
    /// Deepest substate opened while imagining (`depth` when none was needed).
    pub deepest: usize,
    /// The action it returned to the state above, once the impasse is settled.
    pub result: Option<String>,
    /// Consecutive cycles it has been open.
    pub cycles: u32,
    /// The observed facts its result depends on (with [`Chunking::Traced`]), `atom=value`:
    /// what the chunk tests.
    #[serde(default)]
    pub dependencies: Vec<String>,
}

/// What elaboration found for the decision phase.
pub(crate) struct Elaboration {
    /// Posteriors with the active goals clamped (subgoaling).
    pub p1: Vec<Vec<f32>>,
    /// Posteriors with goals desired and open subgoals assumed false (action choice).
    pub p2: Vec<Vec<f32>>,
    /// The deepest open (sub)goal.
    pub top: usize,
    pub top_factors: Vec<usize>,
    /// Candidate actions for `top` with `P(true) > 0.5`, best first.
    pub ranked: Vec<(usize, f32)>,
    /// Stacked goals (role `Goal`), clamped to desired.
    pub stacked: HashSet<usize>,
}

/// The outcome of the decision phase.
pub(crate) struct Decision {
    pub selected: Option<usize>,
    pub impasse: Option<(ImpasseKind, Vec<usize>, bool)>,
    /// The substate that worked on this cycle's impasse, if any.
    pub substate: Option<Substate>,
    /// The operator distribution the choice was made from.
    pub operators: Vec<(usize, f32)>,
}

/// Imagined decisions left this cycle, and the deepest substate reached.
struct Search {
    budget: usize,
    deepest: usize,
}

impl SigmaEngine {
    /// The state stack below the top state: substates still working on an impasse.
    pub fn substates(&self) -> &[Substate] {
        &self.substates
    }

    /// Elaboration: subgoals the active goals call for are pushed, then the candidate actions
    /// for the deepest open (sub)goal are ranked.
    pub(crate) fn elaborate(&mut self, root: usize) -> Elaboration {
        let stacked: HashSet<usize> = self
            .goal_stack
            .iter()
            .filter_map(|g| self.index.get(g).copied())
            .filter(|&v| self.vars[v].schema.role == PredicateRole::Goal)
            .collect();

        // Elaboration 1: which subgoal states do the active goals call for? A subgoal observed
        // false is still needed, so its observation does not hide the need.
        // Goals not on the stack are not desired, so they call for nothing (an unstacked
        // `G(pc)` must not promote `Ready(pc)` because a program grounds both).
        let goals = |v: usize| match self.vars[v].schema.role {
            _ if stacked.contains(&v) => Some(1),
            PredicateRole::Goal if self.vars[v].evidence.is_none() => Some(0),
            _ => None,
        };
        let observed_false: Vec<usize> = (0..self.vars.len())
            .filter(|&v| self.vars[v].schema.role == PredicateRole::Subgoal && self.vars[v].evidence == Some(0))
            .collect();
        let p1 = if observed_false.is_empty() {
            self.infer(goals)
        } else {
            let mut needs = self.hypothetical();
            observed_false.iter().for_each(|&v| needs.vars[v].evidence = None);
            needs.infer(goals)
        };
        // Subgoals of the root goal, and of the goals of operators carried out in substates.
        let mut chain = self.reachable(root).1;
        for f in &self.operator_stack {
            if let Some(&g) = self.index.get(&f.goal) {
                chain.extend(self.reachable(g).1);
            }
        }
        for v in chain {
            let s = &self.vars[v].schema;
            if s.role == PredicateRole::Subgoal
                && !self.satisfied(v)
                && p1[v].get(1).is_some_and(|&p| p > SUBGOAL_PROMOTION)
                && !self.goal_stack.contains(&s.name)
            {
                self.goal_stack.push(s.name.clone());
            }
        }

        // Elaboration 2: action posteriors for the deepest open (sub)goal.
        let p2 = self.infer(|v| match self.vars[v].schema.role {
            _ if stacked.contains(&v) => Some(1),
            PredicateRole::Subgoal => Some(0),
            PredicateRole::Goal if self.vars[v].evidence.is_none() => Some(0),
            _ => None,
        });
        let top = self.index[self.goal_stack.last().expect("root is on the stack")];
        let (top_factors, candidates) = self.reachable(top);
        let mut ranked: Vec<(usize, f32)> = candidates
            .into_iter()
            .filter(|&v| self.vars[v].schema.role == PredicateRole::Action)
            .filter(|&v| !self.operator_blocked(&self.vars[v].schema.name))
            .filter_map(|v| p2[v].get(1).map(|&p| (v, p)))
            .filter(|&(_, p)| p > 0.5)
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        Elaboration { p1, p2, top, top_factors, ranked, stacked }
    }

    /// The decision phase: select the best candidate, or reach an impasse and reflect on it
    /// in a substate. `repeats` tells whether selecting an action would repeat the last
    /// decision with nothing changed (a no-change impasse).
    pub(crate) fn decide(&mut self, e: &Elaboration, repeats: impl Fn(usize) -> bool) -> Decision {
        // Preferences shape the candidates; the operator distribution is what is left.
        let preferred = self.apply_preferences(&e.ranked);
        let operators = self.operator_distribution(&preferred.ranked);
        let others: Vec<usize> = preferred.ranked.iter().map(|c| c.0).collect();
        let (kind, candidates, stuck) = if preferred.ranked.is_empty() {
            // None impasse: a rewarded action from a similar episode settles it at once.
            if let Some(a) = self.recall_action().filter(|&a| !self.apply_preferences(&[(a, 1.0)]).ranked.is_empty()) {
                self.substates.clear();
                return Decision {
                    selected: Some(a),
                    impasse: Some((ImpasseKind::None, vec![a], true)),
                    substate: None,
                    operators: vec![(a, 1.0)],
                };
            }
            // Otherwise plan: a sequence of actions whose known preconditions and effects lead
            // to the goal, combined in a way no skill describes (see [`crate::planner`]).
            if let Some(a) = self.plan_step(e.top) {
                self.substates.clear();
                return Decision {
                    selected: Some(a),
                    impasse: Some((ImpasseKind::None, vec![a], true)),
                    substate: None,
                    operators: vec![(a, 1.0)],
                };
            }
            // Otherwise reason about every action connected to the goal, by a skill or by a
            // learned action model that predicts an effect on an open (sub)goal (and that no
            // preference rules out).
            let (_, reach) = self.reachable(e.top);
            let mut actions: Vec<usize> =
                reach.into_iter().filter(|&v| self.vars[v].schema.role == PredicateRole::Action).collect();
            for a in self.modeled_means() {
                if !actions.contains(&a) {
                    actions.push(a);
                }
            }
            let scored: Vec<(usize, f32)> = actions.iter().map(|&a| (a, 0.0)).collect();
            let actions: Vec<usize> = self.apply_preferences(&scored).ranked.into_iter().map(|c| c.0).collect();
            // When nothing plans its way there and nothing known bears on it, try something
            // new.
            if actions.is_empty() {
                if let Some(a) = self.explore_step(e.top) {
                    self.substates.clear();
                    return Decision {
                        selected: Some(a),
                        impasse: Some((ImpasseKind::None, vec![a], true)),
                        substate: None,
                        operators: vec![(a, 1.0)],
                    };
                }
            }
            (ImpasseKind::None, actions, None)
        } else {
            // A tie, or a conflict (between the preferences, a cycle of better preferences, or
            // between what is known about the selected operator), opens a substate unless a
            // chunk already settles it.
            if preferred.conflicted.is_empty() {
                match self.select_operator(&preferred) {
                    Err(tied) => {
                        if let Some(a) = self.settled_by_chunk(&tied, e) {
                            self.substates.clear();
                            return Decision { selected: Some(a), impasse: None, substate: None, operators };
                        }
                        return self.reflect_on(ImpasseKind::Tie, e, tied, None, operators);
                    }
                    Ok(a) if self.conflicted(a, e) => {}
                    Ok(a) if repeats(a) => {
                        return self.reflect_on(ImpasseKind::NoChange, e, others, Some(a), operators);
                    }
                    Ok(a) => {
                        self.substates.clear();
                        return Decision { selected: Some(a), impasse: None, substate: None, operators };
                    }
                }
            }
            if let Some(a) = self.settled_by_chunk(&others, e) {
                self.substates.clear();
                return Decision { selected: Some(a), impasse: None, substate: None, operators };
            }
            (ImpasseKind::Conflict, others, None)
        };
        self.reflect_on(kind, e, candidates, stuck, operators)
    }

    /// Reflects on an impasse in a substate, and reports the decision it comes to.
    fn reflect_on(
        &mut self,
        kind: ImpasseKind,
        e: &Elaboration,
        candidates: Vec<usize>,
        stuck: Option<usize>,
        operators: Vec<(usize, f32)>,
    ) -> Decision {
        let (selected, resolved, substate) = self.reflect(kind, e, &candidates, stuck);
        let reported = match kind {
            ImpasseKind::None if !resolved => Vec::new(),
            ImpasseKind::NoChange => stuck.into_iter().collect(),
            _ => candidates,
        };
        Decision { selected, impasse: Some((kind, reported, resolved)), substate: Some(substate), operators }
    }

    /// Opens (or continues) the substate for an impasse and reasons in it.
    fn reflect(
        &mut self,
        kind: ImpasseKind,
        e: &Elaboration,
        candidates: &[usize],
        stuck: Option<usize>,
    ) -> (Option<usize>, bool, Substate) {
        let goal = self.vars[e.top].schema.name.clone();
        // Candidates are valued by how well they lead to the root goal of the stack.
        let root = self.index[&self.goal_stack[0]];
        let names: Vec<String> = candidates.iter().map(|&v| self.vars[v].schema.name.clone()).collect();
        // The same impasse as last cycle: keep reasoning in its substate, a step further.
        // Anything else: delete the lower states and open a new one.
        let (horizon, cycles) = match self.substates.first() {
            Some(s) if s.impasse == kind && s.goal == goal && s.candidates == names => {
                ((s.horizon + 1).min(MAX_HORIZON), s.cycles + 1)
            }
            _ => (1, 1),
        };
        self.substates.clear();

        let state = self.hypothetical();
        let mut search = Search { budget: SIMULATION_BUDGET, deepest: 1 };
        let mut evaluations: Vec<(usize, f32)> = candidates
            .iter()
            .map(|&a| {
                // The repeated action has just been seen not to change anything.
                let v = if Some(a) == stuck {
                    0.0
                } else {
                    state.imagine(a, root, candidates, horizon, 1, &[], &mut search)
                };
                // Reinforcement learning: the reward model's advantage for the action, and its
                // backed-up utility in this state.
                (a, (v + REWARD_WEIGHT * self.reward_advantage(a) + Q_WEIGHT * self.utility(a)).max(0.0))
            })
            .collect();
        evaluations.sort_by(|a, b| b.1.total_cmp(&a.1));
        // Doing nothing is an option unless the candidates tie with each other.
        let idle = (kind != ImpasseKind::Tie).then(|| state.idle_value(root, candidates));
        let best = evaluations.first().copied();
        let runner_up = match (evaluations.get(1), idle) {
            (Some(&(_, v)), Some(i)) => v.max(i),
            (Some(&(_, v)), None) => v,
            (None, Some(i)) => i,
            (None, None) => 0.0,
        };
        let resolved = best.is_some_and(|(_, v)| v > 0.0 && v - runner_up >= TIE_MARGIN);
        let selected = match (resolved, kind) {
            (true, _) => best.map(|b| b.0),
            // An unsettled no-change keeps its action selected; anything else selects nothing.
            (false, ImpasseKind::NoChange) => stuck,
            (false, _) => None,
        };
        let mut evaluations: Vec<(String, f32)> =
            evaluations.into_iter().map(|(a, v)| (self.vars[a].schema.name.clone(), v)).collect();
        if let Some(i) = idle {
            evaluations.push(("(nothing)".into(), i));
        }
        let substate = Substate {
            depth: 1,
            impasse: kind,
            goal,
            candidates: names,
            evaluations,
            horizon,
            deepest: search.deepest,
            result: resolved.then(|| selected.map(|a| self.vars[a].schema.name.clone())).flatten(),
            cycles,
            dependencies: Vec::new(),
        };
        let mut substate = substate;
        self.chunk_trace = None;
        if let (true, Some(a), Chunking::Traced) = (resolved, selected, self.chunking) {
            let trace = self.trace_dependencies(kind, e.top, root, candidates, horizon, a, stuck);
            if let Some(deps) = &trace {
                substate.dependencies = deps
                    .iter()
                    .map(|&v| format!("{}={}", self.vars[v].schema.name, self.fact_value(v).unwrap_or(0)))
                    .collect();
            }
            self.chunk_trace = Some((e.top, a, trace));
        }
        if !resolved {
            self.substates.push(substate.clone());
        }
        (selected, resolved, substate)
    }

    /// The context a chunk may test: linked to the goal, the root goal or the action, and
    /// observed, or holding a closed-world predicate's default (a fact too: the result may rest
    /// on something being absent).
    fn chunk_candidates(&self, top: usize, root: usize, action: usize) -> Vec<usize> {
        let mut conditions: Vec<usize> = Vec::new();
        for start in [top, root, action] {
            for v in self.reachable(start).1 {
                let n = &self.vars[v];
                if n.schema.role == PredicateRole::Context
                    && self.fact_value(v).is_some()
                    && n.range.is_none()
                    && !crate::graph_memory::internal(&n.schema.name)
                    && !conditions.contains(&v)
                {
                    conditions.push(v);
                }
            }
        }
        conditions.sort_by(|&a, &b| self.vars[a].schema.name.cmp(&self.vars[b].schema.name));
        conditions
    }

    /// Explanation-based chunking: which observed facts the substate's result depends on. The
    /// substate's valuation is replayed with facts withheld (unobserved): starting from every
    /// candidate fact, each is dropped in turn when the substate still settles on `action`
    /// without it. What is left is a minimal set of facts that suffices for the result, so the
    /// chunk tests exactly that. `None` when more than [`MAX_TRACED_CONDITIONS`] are needed.
    #[allow(clippy::too_many_arguments)]
    fn trace_dependencies(
        &self,
        kind: ImpasseKind,
        top: usize,
        root: usize,
        candidates: &[usize],
        horizon: usize,
        action: usize,
        stuck: Option<usize>,
    ) -> Option<Vec<usize>> {
        let all = self.chunk_candidates(top, root, action);
        if all.len() > MAX_TRACED_CANDIDATES {
            return Some(all.into_iter().take(MAX_CHUNK_CONDITIONS).collect());
        }
        let settles = |kept: &[usize]| {
            let withheld: Vec<usize> = all.iter().copied().filter(|v| !kept.contains(v)).collect();
            let h = self.withholding(&withheld);
            let (state, features) = (h.state_key(), h.q_features());
            let mut search = Search { budget: SIMULATION_BUDGET, deepest: 1 };
            let mut values: Vec<(usize, f32)> = candidates
                .iter()
                .map(|&a| {
                    let v = if Some(a) == stuck {
                        0.0
                    } else {
                        h.imagine(a, root, candidates, horizon, 1, &[], &mut search)
                    };
                    // The backed-up utility of the action in the situation without the withheld
                    // facts, not in the one it was learned for.
                    let q = self.models.q_value(&self.vars[a].schema.name, &state, &features);
                    (a, (v + REWARD_WEIGHT * self.reward_advantage(a) + Q_WEIGHT * q).max(0.0))
                })
                .collect();
            values.sort_by(|a, b| b.1.total_cmp(&a.1));
            let idle = (kind != ImpasseKind::Tie).then(|| h.idle_value(root, candidates));
            let runner_up = values.get(1).map(|c| c.1).into_iter().chain(idle).fold(0.0, f32::max);
            values.first().is_some_and(|&(a, v)| a == action && v > 0.0 && v - runner_up >= TIE_MARGIN)
        };
        let mut kept = all.clone();
        for &v in &all {
            let without: Vec<usize> = kept.iter().copied().filter(|&u| u != v).collect();
            if settles(&without) {
                kept = without;
            }
        }
        (kept.len() <= MAX_TRACED_CONDITIONS).then_some(kept)
    }

    /// [`Self::hypothetical`] without the facts of `withheld`: observed ones are unobserved,
    /// and a closed-world one's default (0) is no longer assumed. The memory factors built from
    /// the situation as it was are built again for the situation without them: the backed-up
    /// utilities of this state (for the state without the facts), and the episodic cues on what
    /// was observed (none on a withheld fact). Otherwise a result resting on a withheld fact
    /// would still follow from a memory that had it baked in, and the fact would be traced as
    /// not needed.
    fn withholding(&self, withheld: &[usize]) -> SigmaEngine {
        let mut h = self.hypothetical();
        for &v in withheld {
            if h.vars[v].evidence.take().is_none() {
                h.open_world.insert(v);
            }
            h.exact.remove(&v);
            h.multi.remove(&v);
            h.percepts.remove(&v);
        }
        // Factor indices stay as they are (masks over them are copied): stale memory factors
        // are made neutral, and the utilities of the new state are added at the end.
        for f in h.factors.iter_mut().filter(|f| f.memory) {
            let name = f.skill.skill_name.as_str();
            let cue_on_withheld = name == EPISODIC_SKILL
                && f.vars.len() == 2
                && f.kinds[1] == PatternKind::Condition
                && withheld.contains(&f.vars[1]);
            if name == UTILITY_SKILL || cue_on_withheld {
                f.table.fill(1.0);
            }
        }
        if let Some(b) = self.utility_factors_for(&h.state_key(), &h.q_features()) {
            h.factors.extend(b.factors);
        }
        h
    }

    /// Whether `v` holds its closed-world default: unobserved, of a closed-world predicate, and
    /// not withheld.
    fn closed_world_default(&self, v: usize) -> bool {
        let n = &self.vars[v];
        n.evidence.is_none()
            && n.range.is_none()
            && !self.multi.contains_key(&v)
            && !self.percepts.contains_key(&v)
            && !self.open_world.contains(&v)
            && self.options_of(v).closed_world
    }

    /// What working memory holds of `v` as a fact: its evidence, or its closed-world default.
    fn fact_value(&self, v: usize) -> Option<usize> {
        self.vars[v].evidence.or_else(|| self.closed_world_default(v).then_some(0))
    }

    /// A copy of this state's knowledge, working memory and goals to reason in (no memories,
    /// action safety or buffers beyond the current percepts).
    pub(crate) fn hypothetical(&self) -> SigmaEngine {
        SigmaEngine {
            vars: self.vars.clone(),
            index: self.index.clone(),
            factors: self.factors.clone(),
            skills: self.skills.clone(),
            initial: self.initial.clone(),
            goal_stack: self.goal_stack.clone(),
            percepts: self.percepts.clone(),
            exact: self.exact.clone(),
            particle_percepts: self.particle_percepts.clone(),
            particle_count: self.particle_count,
            particle_seed: self.particle_seed,
            tabulate_continuous: self.tabulate_continuous,
            attended: self.attended.clone(),
            idle: self.idle.clone(),
            inference: self.inference,
            options: self.options.clone(),
            manual: self.manual.clone(),
            replace: self.replace.clone(),
            vector: self.vector.clone(),
            multi: self.multi.clone(),
            appraisal_priors: self.appraisal_priors.clone(),
            open_world: self.open_world.clone(),
            knowledge: self.knowledge.clone(),
            knowledge_atoms: self.knowledge_atoms.clone(),
            ontologies: self.ontologies.clone(),
            ..SigmaEngine::default()
        }
    }

    /// How likely `goal` holds if `action` is taken and the other candidates are not: the
    /// one-step value, with stacked goals desired and open subgoals assumed false.
    fn step_value(&self, action: Option<usize>, goal: usize, candidates: &[usize]) -> f32 {
        let stacked: HashSet<usize> = self
            .goal_stack
            .iter()
            .filter_map(|g| self.index.get(g).copied())
            .filter(|&v| self.vars[v].schema.role == PredicateRole::Goal)
            .collect();
        let p = self.infer(|v| match self.vars[v].schema.role {
            _ if v == goal => None,
            _ if Some(v) == action => Some(1),
            _ if candidates.contains(&v) => Some(0),
            _ if stacked.contains(&v) => Some(1),
            PredicateRole::Subgoal => Some(0),
            _ => None,
        });
        p[goal].get(1).copied().unwrap_or(0.0)
    }

    /// The value of taking no candidate at all.
    fn idle_value(&self, goal: usize, candidates: &[usize]) -> f32 {
        DISCOUNT * self.step_value(None, goal, candidates)
    }

    /// Imagines taking `action` in this (hypothetical) state and keeps deciding inside the
    /// imagined state for up to `horizon` steps. Returns the discounted probability that `goal`
    /// is reached.
    /// `taken` lists the actions already imagined on this path, which are not taken again (a
    /// repeat would change nothing the imagination can see).
    #[allow(clippy::too_many_arguments)]
    fn imagine(
        &self,
        action: usize,
        goal: usize,
        candidates: &[usize],
        horizon: usize,
        depth: usize,
        taken: &[usize],
        search: &mut Search,
    ) -> f32 {
        if search.budget == 0 {
            return 0.0;
        }
        search.budget -= 1;
        let now = DISCOUNT * self.step_value(Some(action), goal, candidates);
        if horizon <= 1 {
            return now;
        }
        // Predicted effects: open (sub)goals that the action makes likely, and likelier than
        // doing nothing would, become true. Subgoals are predicted with the goals not
        // assumed (their pull on subgoals is a need, not an effect).
        let goals: HashSet<usize> = self
            .vars
            .iter()
            .enumerate()
            .filter(|(_, n)| n.schema.role == PredicateRole::Goal)
            .map(|(v, _)| v)
            .collect();
        let predict = |act: bool, goals_free: bool| {
            self.infer(|v| {
                if v == action {
                    Some(usize::from(act))
                } else if candidates.contains(&v)
                    || (!goals_free && goals.contains(&v) && self.vars[v].evidence.is_none())
                {
                    Some(0)
                } else {
                    None
                }
            })
        };
        let (sub, sub_idle) = (predict(true, false), predict(false, false));
        let (top, top_idle) = (predict(true, true), predict(false, true));
        let mut next = self.hypothetical();
        let (mut confidence, mut changed) = (1.0, false);
        let an = &self.vars[action].schema.name;
        for g in &self.goal_stack {
            let v = self.index[g];
            let (p, idle) = if goals.contains(&v) { (&top, &top_idle) } else { (&sub, &sub_idle) };
            let (mut q, mut q0) = (p[v].get(1).copied().unwrap_or(0.0), idle[v].get(1).copied().unwrap_or(0.0));
            // The learned action and transition models' predictions, where they say more. The
            // transition model reads the predicate's current value; doing nothing leaves it.
            if let Some(&m) = self.index.get(&next_name(g, an)) {
                let (mq, mq0) = (sub[m].get(1).copied().unwrap_or(0.0), sub_idle[m].get(1).copied().unwrap_or(0.0));
                if mq - mq0 > q - q0 {
                    (q, q0) = (mq, mq0);
                }
            }
            if let Some(&m) = self.index.get(&transition_name(g, an)) {
                let mq = sub[m].get(1).copied().unwrap_or(0.0);
                let mq0 = if self.satisfied(v) { 1.0 } else { 0.0 };
                // An unlearned (uniform) transition model never passes this.
                if mq > SUBGOAL_PROMOTION && mq - mq0 > q - q0 {
                    (q, q0) = (mq, mq0);
                }
            }
            if !self.satisfied(v) && q > SUBGOAL_PROMOTION && q - q0 >= TIE_MARGIN {
                confidence *= q;
                next.vars[v].evidence = Some(1);
                changed = true;
            }
        }
        // Every other predicate the action's learned transition model says it changes, to any
        // value: a context Sigma brings about or undoes on the way (the door shut, the light
        // off). Doing nothing leaves a predicate as it is, so any change is the action's.
        for f in self.memory_factors() {
            // A transition model of this action: [action, p now, parents now…, p next].
            let k = f.vars.len();
            if k < 3 || f.vars[0] != action {
                continue;
            }
            let (v, m) = (f.vars[1], f.vars[k - 1]);
            let n = &self.vars[v];
            if n.schema.role == PredicateRole::Action
                || internal(&n.schema.name)
                || n.range.is_some()
                || self.goal_stack.contains(&n.schema.name)
                || self.vars[m].schema.name != transition_name(&n.schema.name, an)
            {
                continue;
            }
            let Some(now) = self.fact_value(v) else { continue };
            let Some((x, &q)) = sub[m].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) else { continue };
            // An unlearned (uniform) transition model never passes this.
            if x != now && q > SUBGOAL_PROMOTION {
                confidence *= q;
                next.vars[v].evidence = Some(x);
                next.open_world.remove(&v);
                changed = true;
            }
        }
        if !changed {
            return now; // nothing predicted to change
        }
        if next.satisfied(goal) {
            return now.max(DISCOUNT * confidence);
        }
        next.pop_satisfied_goals();
        let Some(root) = next.goal_stack.first().map(|g| next.index[g]) else {
            return now.max(DISCOUNT * confidence);
        };
        // Decide inside the imagined state; a tie there opens a deeper substate.
        let path: Vec<usize> = taken.iter().copied().chain([action]).collect();
        let e = next.elaborate(root);
        let ranked: Vec<(usize, f32)> = e.ranked.into_iter().filter(|c| !path.contains(&c.0)).collect();
        let tied: Vec<usize> = ranked.iter().take_while(|c| ranked[0].1 - c.1 < TIE_MARGIN).map(|c| c.0).collect();
        let tail = match tied.len() {
            // Nothing more to do in the imagined state: it is worth what it already achieves.
            0 => DISCOUNT * next.step_value(None, goal, &[]),
            1 => next.imagine(tied[0], goal, &[tied[0]], horizon - 1, depth, &path, search),
            _ if depth < MAX_SUBSTATE_DEPTH => {
                search.deepest = search.deepest.max(depth + 1);
                tied.iter()
                    .map(|&b| next.imagine(b, goal, &tied, horizon - 1, depth + 1, &path, search))
                    .fold(0.0, f32::max)
            }
            _ => next.imagine(tied[0], goal, &tied, horizon - 1, depth, &path, search),
        };
        now.max(DISCOUNT * confidence * tail)
    }

    /// Chunking, as in Sigma: compiles what a substate concluded into a rule, so the same
    /// situation is decided at once next time, without an impasse. The rule is over the
    /// (sub)goal the impasse arose for, the context working memory holds that the decision
    /// depended on (observed context predicates linked to that goal, to the root goal or to the
    /// action, at most [`MAX_CHUNK_CONDITIONS`]), and the action. Its one strong entry is that
    /// situation with the action taken. Returned unsigned.
    ///
    /// As in Sigma, the rule is *variablized* where it can be: when the atoms carry arguments
    /// (`Backed(nas)`, `Mounted(nas)`, `Mount(nas)`) declared by a program skill, each constant
    /// becomes a variable of its type, so the rule is a v2 conditional
    /// `Backed(X1), Mounted(X1) -> Mount(X1)` that applies to every value of the type, not only
    /// to the one it was learned for. Goal and conditions are read-only patterns and the action
    /// is written, as in a rule. Atoms without arguments stay as they are; a chunk with no
    /// argument at all is a v1 table over the ground atoms, as before.
    pub fn chunk(&self, top: usize, action: usize) -> Option<Skill> {
        let root = self.index.get(self.goal_stack.first()?).copied()?;
        let conditions: Vec<usize> = match (&self.chunk_trace, self.chunking) {
            // The facts the substate's result was traced to depend on.
            (Some((t, a, trace)), Chunking::Traced) if *t == top && *a == action => trace.clone()?,
            _ => {
                let mut c = self.chunk_candidates(top, root, action);
                c.truncate(MAX_CHUNK_CONDITIONS);
                c
            }
        };
        // A traced fact no longer known (`chunk` is public, so evidence may have changed since
        // the substate settled) leaves no rule rather than one over a guessed value. A
        // closed-world default is a fact too.
        let conditions: Vec<(usize, usize)> =
            conditions.iter().map(|&v| self.fact_value(v).map(|x| (v, x))).collect::<Option<_>>()?;
        self.rule_chunk(top, root, &conditions, action)
    }

    /// The chunk that takes `action` for (sub)goal `top`, serving `root`, when each condition
    /// variable holds its value: variablized when its atoms carry arguments, else a v1 table.
    pub(crate) fn rule_chunk(
        &self,
        top: usize,
        root: usize,
        conditions: &[(usize, usize)],
        action: usize,
    ) -> Option<Skill> {
        let slots: Vec<usize> = [top].into_iter().chain(conditions.iter().map(|c| c.0)).chain([action]).collect();
        // A goal is decided on as desired, an open subgoal as not yet holding.
        let goal_value = usize::from(self.vars[top].schema.role == PredicateRole::Goal);
        let values: Vec<usize> = [goal_value].into_iter().chain(conditions.iter().map(|c| c.1)).chain([1]).collect();
        // A variablized rule also tests the root goal it served, desired: grounded over every
        // constant, it must fire only for the instance whose goal is on the stack.
        let (general_slots, general_values) = if root == top {
            (slots.clone(), values.clone())
        } else {
            let mut s = slots.clone();
            let mut x = values.clone();
            s.insert(1, root);
            x.insert(1, 1);
            (s, x)
        };
        if let Some(general) = self.general_chunk(&general_slots, &general_values) {
            return Some(general);
        }
        let predicates: Vec<PredicateSchema> = slots.iter().map(|&v| self.vars[v].schema.clone()).collect();
        let factor_shape: Vec<usize> = predicates.iter().map(|p| p.domain_size).collect();
        let len = factor_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).filter(|&n| n <= MAX_TABLE_LEN)?;
        let mut factor_values = vec![1.0; len];
        let flat = values.iter().zip(&factor_shape).fold(0, |acc, (x, d)| acc * d + x);
        factor_values[flat] = CHUNK_WEIGHT;
        let situation: Vec<String> =
            slots.iter().zip(&values).map(|(&v, x)| format!("{}={x}", self.vars[v].schema.name)).collect();
        let tag = blake3::hash(situation.join(",").as_bytes()).to_hex();
        Some(Skill::from(SkillPackage {
            skill_name: format!(
                "{CHUNK_PREFIX}{}->{}#{}",
                self.vars[top].schema.name,
                self.vars[action].schema.name,
                &tag[..12]
            ),
            version: 1,
            author_pubkey: [0; 32],
            signature: Vec::new(),
            predicates,
            factor_shape,
            factor_values,
        }))
    }

    /// The declaration of the predicate behind ground atom `atom` and the types of its
    /// arguments and value, from the program skills that declare it.
    fn declaration(&self, atom: &str) -> Option<(PredicateDef, Vec<TypeDef>)> {
        let base = crate::atom_base(atom);
        self.skills.iter().find_map(|s| {
            let p = s.program_body()?;
            let def = p.predicates.iter().find(|d| d.name == base)?;
            let types: Option<Vec<TypeDef>> = def
                .args
                .iter()
                .chain(def.value_type.as_ref())
                .map(|t| p.types.iter().find(|ty| &ty.name == t).cloned())
                .collect();
            Some((def.clone(), types?))
        })
    }

    /// The variablized chunk over `slots` (goal, conditions, action) holding `values`, when at
    /// least one atom has arguments and every such atom's predicate is declared by a program.
    fn general_chunk(&self, slots: &[usize], values: &[usize]) -> Option<Skill> {
        let mut types: Vec<TypeDef> = Vec::new();
        let mut predicates: Vec<PredicateDef> = Vec::new();
        let mut patterns: Vec<Pattern> = Vec::new();
        // Each (constant, type) becomes one variable, in order of appearance.
        let mut variables: Vec<(String, String)> = Vec::new();
        let add_type = |types: &mut Vec<TypeDef>, t: TypeDef| -> Option<()> {
            match types.iter().find(|x| x.name == t.name) {
                Some(old) if *old != t => None,
                Some(_) => Some(()),
                None => {
                    types.push(t);
                    Some(())
                }
            }
        };
        for (i, &v) in slots.iter().enumerate() {
            let schema = &self.vars[v].schema;
            let kind = if i + 1 == slots.len() { PatternKind::Action } else { PatternKind::Condition };
            let base = crate::atom_base(&schema.name);
            let args: Vec<&str> = match schema.name.strip_prefix(base).and_then(|r| r.strip_prefix('(')) {
                Some(rest) => rest.strip_suffix(')')?.split(',').collect(),
                None => Vec::new(),
            };
            let def = if args.is_empty() {
                // An atom without arguments: declared as itself (a boolean, or over a value
                // type named after its domain).
                let value_type = (schema.domain_size != 2).then(|| {
                    let name = format!("chunk-values-{}", schema.domain_size);
                    (name.clone(), TypeDef::range(&name, 0, schema.domain_size as i32))
                });
                if let Some((_, t)) = &value_type {
                    add_type(&mut types, t.clone())?;
                }
                PredicateDef {
                    name: schema.name.clone(),
                    role: schema.role,
                    args: Vec::new(),
                    value_type: value_type.map(|v| v.0),
                }
            } else {
                let (def, def_types) = self.declaration(&schema.name)?;
                if def.args.len() != args.len() || def.role != schema.role {
                    return None;
                }
                for t in def_types {
                    add_type(&mut types, t)?;
                }
                def
            };
            let terms: Vec<Term> = args
                .iter()
                .zip(&def.args)
                .map(|(&c, ty)| {
                    let key = (c.to_string(), ty.clone());
                    let i = variables.iter().position(|k| *k == key).unwrap_or_else(|| {
                        variables.push(key);
                        variables.len() - 1
                    });
                    Term::Var(format!("X{}", i + 1))
                })
                .collect();
            match predicates.iter().find(|d| d.name == def.name) {
                Some(old) if *old != def => return None,
                Some(_) => {}
                None => predicates.push(def.clone()),
            }
            patterns.push(Pattern { kind, predicate: def.name.clone(), args: terms });
        }
        if variables.is_empty() {
            return None;
        }
        let dims: Vec<usize> = slots.iter().map(|&v| self.vars[v].schema.domain_size).collect();
        let len = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).filter(|&n| n <= MAX_TABLE_LEN)?;
        let mut table = vec![1.0; len];
        table[values.iter().zip(&dims).fold(0, |acc, (x, d)| acc * d + x)] = CHUNK_WEIGHT;
        // Named after the generalized situation, so the same rule learned from other constants
        // is the same chunk.
        let shown = |p: &Pattern| {
            let args: Vec<String> = p
                .args
                .iter()
                .map(|t| match t {
                    Term::Var(x) => x.clone(),
                    _ => String::new(),
                })
                .collect();
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            crate::program::atom_name(&p.predicate, &refs)
        };
        let situation: Vec<String> = patterns.iter().zip(values).map(|(p, x)| format!("{}={x}", shown(p))).collect();
        let tag = blake3::hash(situation.join(",").as_bytes()).to_hex();
        let name = format!(
            "{CHUNK_PREFIX}{}->{}#{}",
            shown(&patterns[0]),
            shown(patterns.last().expect("an action")),
            &tag[..12]
        );
        let program = Program {
            types,
            predicates,
            conditionals: vec![Conditional {
                name: "chunk".into(),
                patterns,
                function_vars: Vec::new(),
                function: Function::Table(table),
                learnable: false,
                normal: None,
            }],
        };
        program.ground().ok()?;
        Some(Skill::program(&name, 1, program))
    }

    /// Signs a chunk with `author` and compiles it as a skill.
    pub fn learn_chunk(&mut self, author: &NodeIdentity, chunk: impl Into<Skill>) -> Result<Skill, &'static str> {
        let mut chunk = chunk.into();
        if !chunk.skill_name.starts_with(CHUNK_PREFIX) {
            return Err("not a chunk");
        }
        chunk.version = self.export_skill(&chunk.skill_name).map_or(1, |s| s.version + 1);
        author.sign(&mut chunk);
        self.compile_skill(chunk.clone())?;
        Ok(chunk)
    }

    /// Actions whose learned model predicts that they bring about an open (sub)goal.
    fn modeled_means(&self) -> Vec<usize> {
        let open: Vec<&String> = self.goal_stack.iter().filter(|g| !self.satisfied(self.index[*g])).collect();
        let effective = |f: &crate::FactorNode, a: usize| {
            let an = &self.vars[a].schema.name;
            if f.vars[0] != a
                || f.table.len() != 4
                || !open.iter().any(|g| self.vars[f.vars[1]].schema.name == next_name(g, an))
            {
                return false;
            }
            let t: Vec<f32> = f.table.iter().copied().collect();
            let (q, q0) = (t[3] / (t[2] + t[3]), t[1] / (t[0] + t[1]));
            q > SUBGOAL_PROMOTION && q - q0 >= TIE_MARGIN
        };
        // A transition model, read at the (sub)goal's current value (and its parents', for a
        // context-conditioned one): binary, [a, g, @Trans] or [a, g, parents…, @Trans].
        let transition = |f: &crate::FactorNode, a: usize| {
            let an = &self.vars[a].schema.name;
            let n = f.vars.len();
            if n < 3 || f.vars[0] != a || f.table.shape()[1] != 2 {
                return false;
            }
            let g = &self.vars[f.vars[1]].schema.name;
            if !open.contains(&g) || self.vars[f.vars[n - 1]].schema.name != transition_name(g, an) {
                return false;
            }
            // Row of: action taken, current value, and the parents' current values.
            let mut row = vec![1];
            for &v in &f.vars[1..n - 1] {
                let Some(x) = self.vars[v].evidence else { return false };
                row.push(x);
            }
            let at = |y: usize| {
                let idx: Vec<usize> = row.iter().copied().chain([y]).collect();
                f.table[idx.as_slice()]
            };
            at(1) / (at(0) + at(1)) > SUBGOAL_PROMOTION
        };
        (0..self.vars.len())
            .filter(|&a| self.vars[a].schema.role == PredicateRole::Action)
            .filter(|&a| self.memory_factors().iter().any(|f| effective(f, a) || transition(f, a)))
            .collect()
    }

    /// A conflict: among the factors that send `action` a message, some are sure it should be
    /// taken and others sure it should not (Sigma's operator both accepted and rejected).
    ///
    /// A chunk sure it should be taken settles it: a chunk is what a substate concluded, and one
    /// that applies here was compiled from this conflict (or one like it). Its vote is not one
    /// more side of the conflict but its resolution, as a Soar chunk returns the preference
    /// that resolved the impasse. Without this, the opposing factor keeps the conflict open,
    /// and every cycle opens a substate again to reach the same conclusion. (A chunk sure of
    /// another candidate settles the conflict too: see [`Self::settled_by_chunk`].)
    fn conflicted(&self, action: usize, e: &Elaboration) -> bool {
        let votes = self.support(action, &self.decision_clamp(e));
        let chunk = |fi: usize| self.factors[fi].skill.skill_name.starts_with(CHUNK_PREFIX);
        if votes.iter().any(|&(fi, p)| chunk(fi) && p >= CONFLICT_SURE) {
            return false;
        }
        let others = || votes.iter().filter(|(fi, _)| !chunk(*fi)).map(|v| v.1);
        others().any(|p| p >= CONFLICT_SURE) && others().any(|p| p <= 1.0 - CONFLICT_SURE)
    }

    /// What the decision phase assumes while reading factor messages: stacked goals desired,
    /// open subgoals not yet holding.
    fn decision_clamp<'a>(&'a self, e: &'a Elaboration) -> impl Fn(usize) -> Option<usize> + 'a {
        move |v: usize| match self.vars[v].schema.role {
            _ if e.stacked.contains(&v) => Some(1),
            PredicateRole::Subgoal => Some(0),
            _ => None,
        }
    }

    /// The candidate a tie or conflict is settled on by a chunk that applies: the one the
    /// surest chunk is sure should be taken (first in rank order on equal votes). A chunk is the
    /// conclusion of a substate that reasoned out an impasse like this one, as a Soar chunk
    /// returns the preference that resolved it, so it settles the impasse whichever candidate
    /// that substate chose. Without this, a conflict a substate settled on another candidate
    /// opened again every cycle (the chunk votes for the candidate it chose, not on the one in
    /// conflict), and so did a tie whose leaders are both near certain (a chunk's weight cannot
    /// lift a posterior of 0.99 clear of another's): every cycle reflected again and learned
    /// the same chunk again.
    fn settled_by_chunk(&self, candidates: &[usize], e: &Elaboration) -> Option<usize> {
        let chunk = |fi: usize| self.factors[fi].skill.skill_name.starts_with(CHUNK_PREFIX);
        // Only candidates a chunk is over can be settled by one: no message passing otherwise.
        let touched: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&v| self.factors.iter().enumerate().any(|(fi, f)| chunk(fi) && f.vars.contains(&v)))
            .collect();
        if touched.is_empty() {
            return None;
        }
        let votes = self.supports(&touched, &self.decision_clamp(e));
        let mut best: Option<(usize, f32)> = None;
        for (&v, votes) in touched.iter().zip(&votes) {
            let sure =
                votes.iter().filter(|&&(fi, p)| chunk(fi) && p >= CONFLICT_SURE).map(|v| v.1).fold(0.0, f32::max);
            if sure > 0.0 && best.is_none_or(|(_, b)| sure > b) {
                best = Some((v, sure));
            }
        }
        best.map(|b| b.0)
    }

    /// Each factor that sends binary `v` a message, with that message's P(true) (grid or
    /// exact messages).
    fn support(&self, v: usize, clamp: &dyn Fn(usize) -> Option<usize>) -> Vec<(usize, f32)> {
        self.supports(&[v], clamp).swap_remove(0)
    }

    /// [`Self::support`] for each of `vs`, from one round of message passing.
    fn supports(&self, vs: &[usize], clamp: &dyn Fn(usize) -> Option<usize>) -> Vec<Vec<(usize, f32)>> {
        let binary = |v: usize| self.vars[v].schema.domain_size == 2;
        if self.particle_count.is_some() || !vs.iter().copied().any(binary) {
            return vec![Vec::new(); vs.len()];
        }
        let slots = |v: usize| -> Vec<(usize, usize)> {
            if !binary(v) {
                return Vec::new();
            }
            self.factors
                .iter()
                .enumerate()
                .flat_map(|(fi, f)| {
                    f.vars
                        .iter()
                        .enumerate()
                        .filter(move |&(s, &u)| u == v && f.kinds[s] != PatternKind::Condition)
                        .map(move |(s, _)| (fi, s))
                })
                .collect()
        };
        if let Some(state) = self.exact_state(clamp) {
            return vs
                .iter()
                .map(|&v| slots(v).iter().map(|&(fi, s)| (fi, state.message_mass(fi, s, 1))).collect())
                .collect();
        }
        let (_, msgs) = self.propagate(clamp);
        vs.iter().map(|&v| slots(v).iter().map(|&(fi, s)| (fi, msgs[fi][s][1])).collect()).collect()
    }
}
