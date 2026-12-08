//! Sigma's own part in play: what to try is decided by its cognitive cycle, and where to go
//! next by its planner.
//!
//! The player (see [`crate::agent`]) sees frames and keeps the map of states it has been in.
//! It does not decide on its own what is worth trying, and it does not search the map itself:
//!
//! * **What each kind of action does is Sigma's to learn.** Every kind of action (a key, or a
//!   click on an object of a given color and size) is an action of a [`SigmaEngine`], with a
//!   schema that says what it is for: taken, something changes (the goal [`NOVEL`]). The engine
//!   learns, from every action taken, how often each kind did that, as it does for any
//!   learned schema; that reliability is what the player weighs options by, here and on the
//!   map.
//! * **The choice is a decision cycle.** In a state with something untried, the kinds on offer
//!   are the engine's candidates (the others are rejected, as Soar rejects an operator not
//!   proposed), and the goal is that something changes. No skill links an action to the goal,
//!   so the cycle reaches a none impasse and plans with the schemas: the step of the cheapest
//!   plan, a kind's cost being what it takes on average to change something with it, as
//!   learned, and how salient its best object here is, as seen, is the action. What followed is
//!   learned at the start of the next cycle.
//! * **The way to the frontier is planned.** When nothing worth trying is left here, the map is
//!   given to the core planner ([`sigma_core::planner`]) as schemas, one per known move (from
//!   this state to that one) and one per state with something worth trying (trying it there,
//!   at a cost that grows as its promise falls), and the plan to the cheapest is followed.
//!
//! Nothing here knows about any game.

use sigma_core::planner::{self, ActionSchema, Bounds, Fact, Heuristic, State};
use sigma_core::{PredicateRole, PredicateSchema, Preference, PreferenceKind, SigmaEngine};
use std::collections::{BTreeMap, BTreeSet};

/// The goal of every decision: that something changes.
pub const NOVEL: &str = "Novel";

/// How the last action came about, for learning what it did.
enum Last {
    /// Selected by a decision cycle: the next cycle learns what followed it.
    Chosen,
    /// Taken by the player (a step on a planned way, or a last resort): learned from as an
    /// action Sigma watched itself take, from working memory as it was then.
    Taken { kind: String, before: Vec<Option<usize>> },
}

/// The engine that decides what to try, and the planner over the map.
pub struct Mind {
    engine: SigmaEngine,
    kinds: BTreeSet<String>,
    last: Option<Last>,
    /// Decision cycles run, and how many selected an action.
    pub cycles: u64,
    pub decisions: u64,
    /// Plans to the frontier found.
    pub plans: u64,
}

impl Default for Mind {
    fn default() -> Self {
        Mind::new()
    }
}

impl Mind {
    pub fn new() -> Mind {
        let mut engine = SigmaEngine::new();
        // Kinds of action are many and simple: no lifted schemas or building blocks to find
        // among them, and a kind that did nothing twice is not ruled out (the player only
        // offers kinds untried in the state it is in, so failing is how it learns).
        engine.ground_schemas_only = true;
        engine.building_blocks_off = true;
        engine.explore = false;
        engine.failures.tolerance = u32::MAX;
        engine
            .register_predicate(&PredicateSchema::binary(NOVEL, PredicateRole::Goal))
            .expect("a fresh engine takes the goal");
        Mind { engine, kinds: BTreeSet::new(), last: None, cycles: 0, decisions: 0, plans: 0 }
    }

    /// Makes `kind` one of the engine's actions, with a schema proposed for it: it is taken so
    /// that something changes. How often it does is learned, as for any learned schema
    /// (Laplace's rule: a half before it is tried). Declared, it would be trusted until seen to
    /// fail, which suits an action the host knows, not a kind of click it is guessing about.
    fn know(&mut self, kind: &str) {
        if self.kinds.contains(kind) {
            return;
        }
        let action = PredicateSchema::binary(kind, PredicateRole::Action);
        let schema = ActionSchema::new(kind, &[], &[(NOVEL, 1)]);
        if self.engine.register_predicate(&action).is_ok() && self.engine.schemas.propose(schema).is_ok() {
            self.kinds.insert(kind.to_string());
        }
    }

    /// The chance, learned from every action of this kind taken so far, that it changes
    /// something (a half for a kind never tried).
    pub fn reliability(&self, kind: &str) -> f32 {
        self.engine.schemas.get(kind).map_or(1.0, |s| s.reliability())
    }

    /// Learns what the last action did: whether anything visible `changed`.
    pub fn observe(&mut self, changed: bool) {
        let Some(last) = self.last.take() else { return };
        let _ = self.engine.set_evidence(NOVEL, usize::from(changed));
        match last {
            Last::Chosen => {
                // A cycle with nothing to decide: it learns from the action the last one
                // selected, and stops there.
                self.engine.goal_stack.clear();
                self.engine.cognitive_cycle();
                self.engine.take_motor_commands();
            }
            Last::Taken { kind, before } => self.engine.learn_action(&kind, &before),
        }
    }

    /// The player takes an action of `kind` itself: Sigma learns from it all the same.
    pub fn took(&mut self, kind: &str) {
        self.know(kind);
        let _ = self.engine.set_evidence(NOVEL, 0);
        self.last = Some(Last::Taken { kind: kind.to_string(), before: self.engine.snapshot() });
    }

    /// A decision cycle over the kinds of action on offer, each with how salient its best
    /// object is here (0 to 1). The kind selected, if the cycle selects one.
    pub fn decide(&mut self, offered: &[(String, f32)]) -> Option<String> {
        for (kind, _) in offered {
            self.know(kind);
        }
        // What is not on offer here is rejected; what is costs what it takes, on average, to
        // change something with it, the less so the more salient its object.
        let open: BTreeMap<&str, f32> = offered.iter().map(|(k, p)| (k.as_str(), *p)).collect();
        self.engine.preferences = self
            .kinds
            .iter()
            .filter(|k| !open.contains_key(k.as_str()))
            .map(|k| Preference::new(k, PreferenceKind::Reject))
            .collect();
        for (&kind, &salience) in &open {
            if let Some(mut s) = self.engine.schemas.get(kind).cloned() {
                let tries = 1.0 / s.reliability().max(0.05);
                s.extra_cost = tries / salience.max(0.01) - tries;
                let _ = self.engine.schemas.propose(s);
            }
        }
        let _ = self.engine.set_evidence(NOVEL, 0);
        self.engine.goal_stack.clear();
        self.engine.push_goal(NOVEL);
        let outcome = self.engine.cognitive_cycle();
        self.engine.take_motor_commands();
        self.cycles += 1;
        let chosen = outcome.selected_action.filter(|a| open.contains_key(a.as_str()));
        if chosen.is_some() {
            self.decisions += 1;
            self.last = Some(Last::Chosen);
        }
        chosen
    }

    /// The cheapest way over the map to a state where something is worth trying: `moves` are
    /// the known moves `(from, to)`, by index, and `targets` the states with something worth
    /// trying, each with what trying it there costs beyond the step itself. At most `steps`
    /// steps, the trying included. The moves to take, by index into `moves`.
    pub fn plan_route(
        &mut self,
        from: usize,
        moves: &[(usize, usize)],
        targets: &[(usize, f32)],
        steps: usize,
    ) -> Option<Vec<usize>> {
        const AT: &str = "at";
        const TRIED: &str = "tried";
        let at = |n: usize| -> Vec<(&str, usize)> { vec![(AT, n + 1)] };
        let mut schemas: Vec<ActionSchema> =
            moves.iter().enumerate().map(|(i, &(a, b))| ActionSchema::new(&format!("m{i}"), &at(a), &at(b))).collect();
        for &(n, extra) in targets {
            let mut s = ActionSchema::new(&format!("t{n}"), &at(n), &[(TRIED, 1)]);
            s.extra_cost = extra;
            schemas.push(s);
        }
        let refs: Vec<&ActionSchema> = schemas.iter().collect();
        let start: State = State::from([(AT.to_string(), from + 1)]);
        let goal: Vec<Fact> = vec![(TRIED.to_string(), 1)];
        let bounds = Bounds { steps, expansions: 4 * (moves.len() + targets.len()) + 64 };
        let plan = planner::plan_search_within(
            &refs,
            &start,
            &goal,
            &BTreeSet::new(),
            &sigma_core::world::Dynamics::default(),
            Heuristic::Additive,
            bounds,
            |_, _| true,
        )?;
        self.plans += 1;
        Some(plan.steps.iter().filter_map(|s| s.action.strip_prefix('m')?.parse().ok()).collect())
    }
}

impl Mind {
    /// One line on what Sigma has learned and done: for logs.
    pub fn summary(&self) -> String {
        let kinds: Vec<String> = self
            .kinds
            .iter()
            .filter_map(|k| self.engine.schemas.get(k))
            .map(|s| format!("{}={}/{}", s.action, s.successes, s.trials))
            .collect();
        format!("{} cycles, {} decisions, {} routes | {}", self.cycles, self.decisions, self.plans, kinds.join(" "))
    }
}
