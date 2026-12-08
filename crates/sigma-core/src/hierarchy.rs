//! Nested skills learned from solved plans, as ICARUS learns hierarchical skills.
//!
//! ICARUS turns each problem it solves into a new skill, indexed by the goal it achieves and
//! made of the skills it used. Later problems can then use the new skill as one step, so the
//! skills it learns grow into a hierarchy. Here a plan that reaches a (sub)goal in two or
//! more steps (see [`crate::planner`]) leaves a [`LearnedSkill`] behind:
//!
//! * **An operator for the goal.** The action `achieve.<goal>` is registered and decomposed
//!   into the goal (see [`crate::operators`]): selecting it stacks the goal, and the steps that
//!   reach it (the plan's chunks, or a plan) carry it out in a substate.
//! * **A step for later plans.** Its schema is the plan's: the facts the plan needed that its
//!   own steps did not bring about (preconditions, found by regressing through the steps),
//!   and the facts it left changed (effects, the goal among them). A sequence in which a step
//!   needs a value that an earlier step set otherwise, or that an earlier step needed
//!   otherwise and nothing changed since, can never be taken as a whole, so it leaves no skill
//!   behind. The step costs what the steps it stands for cost (see
//!   [`SigmaEngine::learned_skill_cost`]): it makes a bigger plan shallower, so the planner's
//!   bounds reach further, without making long routines look cheaper than they are.
//! * **Nesting.** When that bigger plan succeeds in turn, its own skill has the smaller one as
//!   a step: [`SigmaEngine::skill_tree`] shows the hierarchy. A goal's plan is kept while a
//!   step's substate plans for the step's own goal, and is taken up again when that is done,
//!   so a plan and the plans of its steps nest as the skills do.
//!
//! A plan for a goal never uses that goal's own skill. Solving the goal again with fewer
//! steps updates the skill. Learned skills stay on this device, as schemas do.

use crate::planner::{ActionSchema, Fact};
use crate::{PredicateRole, PredicateSchema, SigmaEngine};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write;

/// Prefix of the actions of learned skills.
pub const SKILL_PREFIX: &str = "achieve.";
/// Most learned skills kept.
pub const MAX_LEARNED_SKILLS: usize = 256;
/// Most steps a learned skill lists.
pub const MAX_STEPS: usize = 32;

/// A skill learned from a solved plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnedSkill {
    /// Its action: `achieve.<goal>`.
    pub name: String,
    /// The (sub)goal it achieves.
    pub goal: String,
    /// The actions it was carried out with, in order (learned skills among them).
    pub steps: Vec<String>,
    /// Facts it needs that its own steps do not bring about, sorted.
    pub preconditions: Vec<Fact>,
    /// Facts it leaves changed, sorted (the goal among them).
    pub effects: Vec<Fact>,
    /// Times a plan has reached its goal this way (the first included).
    pub solved: u32,
}

/// The skills learned from solved plans, by action.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SkillHierarchy {
    skills: BTreeMap<String, LearnedSkill>,
}

impl SkillHierarchy {
    pub fn get(&self, name: &str) -> Option<&LearnedSkill> {
        self.skills.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = &LearnedSkill> {
        self.skills.values()
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// Bounded decoding of stored skills; anything malformed is dropped.
    pub fn decode(bytes: &[u8]) -> Self {
        let mut h: Self = postcard::from_bytes(bytes).unwrap_or_default();
        h.skills.retain(|k, s| {
            *k == s.name
                && s.name == skill_name(&s.goal)
                && (1..=MAX_STEPS).contains(&s.steps.len())
                && s.effects.iter().any(|(a, x)| *a == s.goal && *x == 1)
        });
        while h.skills.len() > MAX_LEARNED_SKILLS {
            h.skills.pop_last();
        }
        h
    }
}

/// The action of the skill that achieves `goal`.
pub fn skill_name(goal: &str) -> String {
    format!("{SKILL_PREFIX}{goal}")
}

/// What a sequence of steps needs and does: the preconditions no earlier step brings about,
/// and the facts left changed. `None` when the sequence can never be taken as a whole: a step
/// needs an atom to hold a value that an earlier step set it to otherwise, or that an earlier
/// step needed it to hold otherwise with nothing changing it since.
pub fn regress(steps: &[&ActionSchema]) -> Option<(Vec<Fact>, Vec<Fact>)> {
    let mut produced: BTreeMap<String, usize> = BTreeMap::new();
    let mut needed: Vec<Fact> = Vec::new();
    for s in steps {
        for f in &s.preconditions {
            match produced.get(&f.0) {
                // An earlier step brought it about.
                Some(&x) if x == f.1 => {}
                // An earlier step left it holding something else.
                Some(_) => return None,
                None => match needed.iter().find(|n| n.0 == f.0) {
                    Some(n) if n.1 == f.1 => {}
                    // Needed to hold something else before, and nothing changed it.
                    Some(_) => return None,
                    None => needed.push(f.clone()),
                },
            }
        }
        for (atom, x) in &s.effects {
            produced.insert(atom.clone(), *x);
        }
    }
    needed.sort();
    Some((needed, produced.into_iter().collect()))
}

impl SigmaEngine {
    /// The skills learned from solved plans.
    pub fn learned_skills(&self) -> &SkillHierarchy {
        &self.hierarchy
    }

    /// Learns (or improves) the skill for `goal` from the actions a plan reached it with.
    /// Returns the skill's name when it is new or changed.
    pub(crate) fn learn_skill_from_plan(&mut self, goal: usize, actions: &[String]) -> Option<String> {
        let mut steps: Vec<String> = actions.to_vec();
        steps.dedup();
        let goal_name = self.vars[goal].schema.name.clone();
        let name = skill_name(&goal_name);
        if steps.len() < 2 || steps.len() > MAX_STEPS || steps.contains(&name) {
            return None;
        }
        let schemas: Vec<ActionSchema> = steps
            .iter()
            .map(|a| self.schemas.get(a).cloned().or_else(|| self.decomposed_step(a)))
            .collect::<Option<_>>()?;
        let refs: Vec<&ActionSchema> = schemas.iter().collect();
        let (preconditions, mut effects) = regress(&refs)?;
        effects.retain(|f| f.0 != goal_name);
        effects.push((goal_name.clone(), 1));
        effects.sort();
        if let Some(known) = self.hierarchy.skills.get_mut(&name) {
            known.solved += 1;
            if steps.len() >= known.steps.len() {
                return None;
            }
            known.steps = steps;
            known.preconditions = preconditions;
            known.effects = effects;
        } else {
            if self.hierarchy.skills.len() >= MAX_LEARNED_SKILLS {
                return None;
            }
            let skill = LearnedSkill { name: name.clone(), goal: goal_name, steps, preconditions, effects, solved: 1 };
            self.hierarchy.skills.insert(name.clone(), skill);
        }
        self.install_learned_skill(&name).ok()?;
        Some(name)
    }

    /// What taking the learned skill `name` costs a plan: what its steps cost (each step's
    /// expected tries, a nested skill's own cost), times the expected tries of the skill as a
    /// whole once it has been seen to fail. `None` for anything but a learned skill.
    pub fn learned_skill_cost(&self, name: &str) -> Option<f32> {
        self.learned_skill_cost_at(name, 0)
    }

    fn learned_skill_cost_at(&self, name: &str, depth: usize) -> Option<f32> {
        let skill = self.hierarchy.skills.get(name)?;
        let steps: f32 = skill
            .steps
            .iter()
            .map(|step| {
                let nested = (depth < crate::operators::MAX_OPERATOR_DEPTH)
                    .then(|| self.learned_skill_cost_at(step, depth + 1))
                    .flatten();
                nested.or_else(|| self.schemas.get(step).map(ActionSchema::cost)).unwrap_or(1.0)
            })
            .sum();
        let reliability = self.schemas.get(name).map_or(1.0, |s| s.reliability().max(0.05));
        Some(steps / reliability)
    }

    /// The schema of a decomposed operator with no schema of its own: it achieves its goal.
    fn decomposed_step(&self, action: &str) -> Option<ActionSchema> {
        self.decompositions.get(action).map(|g| ActionSchema::new(action, &[], &[(g, 1)]))
    }

    /// Registers a learned skill's action, decomposes it into its goal and declares its schema.
    fn install_learned_skill(&mut self, name: &str) -> Result<(), &'static str> {
        let s = self.hierarchy.skills.get(name).ok_or("no such learned skill")?.clone();
        if !self.index.contains_key(&s.goal) {
            self.register_predicate(&PredicateSchema::binary(&s.goal, PredicateRole::Goal))?;
        }
        if !self.index.contains_key(&s.name) {
            self.register_predicate(&PredicateSchema::binary(&s.name, PredicateRole::Action))?;
        }
        self.decompose_operator(&s.name, &s.goal)?;
        let pre: Vec<(&str, usize)> = s.preconditions.iter().map(|(a, x)| (a.as_str(), *x)).collect();
        let eff: Vec<(&str, usize)> = s.effects.iter().map(|(a, x)| (a.as_str(), *x)).collect();
        self.schemas.declare(ActionSchema::new(&s.name, &pre, &eff))
    }

    /// Takes over stored learned skills (on restore), installing each one that still fits.
    pub fn load_learned_skills(&mut self, hierarchy: SkillHierarchy) {
        self.hierarchy = hierarchy;
        let names: Vec<String> = self.hierarchy.skills.keys().cloned().collect();
        for name in names {
            if self.install_learned_skill(&name).is_err() {
                self.hierarchy.skills.remove(&name);
            }
        }
    }

    /// Forgets a learned skill: its action is a plain, undecomposed action again.
    pub fn forget_learned_skill(&mut self, name: &str) -> bool {
        if self.hierarchy.skills.remove(name).is_none() {
            return false;
        }
        self.undecompose_operator(name);
        self.schemas.remove(name);
        true
    }

    /// The learned skill `name` and its steps, nested, one per line.
    pub fn skill_tree(&self, name: &str) -> Option<String> {
        let mut out = String::new();
        self.write_tree(name, 0, &mut Vec::new(), &mut out);
        self.hierarchy.skills.contains_key(name).then_some(out)
    }

    fn write_tree(&self, name: &str, depth: usize, seen: &mut Vec<String>, out: &mut String) {
        let _ = writeln!(out, "{}{name}", "  ".repeat(depth));
        let Some(s) = self.hierarchy.skills.get(name) else { return };
        if seen.iter().any(|n| n == name) {
            return;
        }
        seen.push(name.to_string());
        for step in &s.steps {
            self.write_tree(step, depth + 1, seen, out);
        }
        seen.pop();
    }
}
