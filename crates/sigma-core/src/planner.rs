//! Open-ended planning: reaching a goal by combining actions in ways no skill describes.
//!
//! Skills and chunks tell Sigma what to do in situations it has met. When nothing it knows
//! leads on (a **none** impasse), the engine plans instead, as a classical STRIPS planner
//! does, over *action schemas*: what each action needs to hold before it is taken
//! (preconditions) and what holds after it (effects). Facts are `(atom, value)` pairs of
//! working memory, and an atom working memory does not hold counts as 0, as it does for
//! goals.
//!
//! * **Where schemas come from.** Each time an action is taken, the facts that changed are
//!   compared with what held before (`ActionSchemas::observe`). The first time, every fact
//!   that held is a candidate precondition and every change a candidate effect. Later
//!   observations keep only the preconditions that held every time the action worked, and
//!   the effects that followed every time (the version-space learning of OBSERVER and EXPO).
//!   What only came with an action by coincidence is told apart from what it causes (see
//!   [`crate::causes`]): an effect hidden the first time is found later, a change that comes
//!   about as often under other actions is no effect, and an effect that follows only in some
//!   situations is planned with only there.
//!   A failure with every precondition holding lowers the schema's reliability, which makes
//!   its steps cost more. The host can also declare schemas (`declare_action_schema`), and a
//!   decomposed operator (see [`crate::operators`]) is a step that achieves its completion
//!   goal, as an HTN method. Actions the user asks for in so many words ("open notepad") are
//!   learned from too.
//! * **Search.** Best-first (A*-ordered) search forward from the current working memory,
//!   guided by a heuristic of the relaxed problem (each fact's cheapest support, ignoring what
//!   actions undo): the means-ends differences between a state and the goal, weighed by what
//!   it takes to remove them. Which relaxed estimate is used is [`Heuristic`]:
//!   - [`Heuristic::Additive`] (the default) sums the costs of the unmet goal facts and of a
//!     step's preconditions (h_add). It is well informed and fast, but it counts a step that
//!     serves two facts twice, so it can overestimate: it is **not admissible**, and the plan
//!     it finds is a good one, not necessarily the cheapest.
//!   - [`Heuristic::Max`] takes the dearest of them instead (h_max). It never overestimates,
//!     so the search is A* proper and returns the **cheapest plan within the bounds**, at the
//!     price of expanding more states.
//!
//!   A goal no chain of actions can reach is reported at once, without search. Search is
//!   bounded ([`MAX_EXPANSIONS`] states, [`MAX_PLAN_LENGTH`] steps). Because of the step
//!   bound, a state reached again is pruned only when an earlier path to it was at most as
//!   cheap *and* at most as long: a cheaper-or-equal but longer path has fewer steps left, so
//!   it does not stand in for a shorter one.
//! * **Execution and monitoring.** The plan's first step is selected and the plan is kept.
//!   Each later cycle that still impasses takes the next step if its preconditions hold, and
//!   plans again from where things stand when they do not (an action failed, or the world
//!   changed).
//! * **Chunking.** Once the goal is achieved, every step that was taken is compiled into a
//!   chunk, as a settled substate's result is: the goal, the step's preconditions and its
//!   effects' values before it (so the rule fires only while its work is still undone), and
//!   the action. The next time, the decision cycle takes each step at once, with no impasse
//!   and no search.
//!
//! * **Out of view.** An atom the host reports out of view (`out_of_view`) keeps what it last
//!   held for [`BELIEF_CYCLES`] cycles. When nothing known reaches the goal, the search may
//!   assume what a step needs of atoms out of view (at a cost per fact, never the goal), so
//!   Sigma goes to look where it has not looked lately, and plans again every cycle as it
//!   sees more. Told knowledge fills in atoms nothing is known of (see [`crate::told_plans`]).
//! * **Trying something new.** When no plan is found even so, a step toward the goal is
//!   blocked by a fact no known action achieves: Sigma gets to where the step's other needs
//!   hold and tries an action it never took about the same things, once per state of those
//!   things, and learns from what it did (`explore`, on by default; never an action that needs
//!   the user's confirmation).
//!
//! * **What is kept.** Schemas are stored on this device (see [`crate::storage`]), and so is
//!   what learning them has counted beyond the schemas themselves (how often each effect
//!   followed, the preconditions earlier actions had brought about, near-miss suspects and
//!   what stops actions; see [`ActionSchemas::learning_bytes`]), so a restart does not
//!   make Sigma learn them again from scratch.
//!
//! Planning only ever *selects* one of the node's own actions, so a planned action goes
//! through the same confirmations and undo as any other.

use crate::program::Skill;
use crate::world::Dynamics;
use crate::{graph_memory, PredicateRole, SigmaEngine};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

/// Most steps in a plan.
pub const MAX_PLAN_LENGTH: usize = 12;
/// Most states one search expands.
pub const MAX_EXPANSIONS: usize = 4096;
/// Most schemas kept.
pub const MAX_SCHEMAS: usize = 512;
/// Most preconditions or effects a schema holds.
pub const MAX_FACTS: usize = 64;
/// Longest atom or action name in a schema.
const MAX_NAME: usize = 256;
/// Cycles an atom out of view is still believed to hold what it last held.
pub const BELIEF_CYCLES: u64 = 64;
/// Cycles after which an atom out of view is unknown again, worth going to look at.
pub const LOOK_CYCLES: u64 = 16;
/// Extra cost of a step for each precondition it only assumes (an unknown fact).
const ASSUME_COST: f32 = 2.0;
/// Extra cost of a step whose effects already hold (it only lets time pass, see
/// [`crate::world`]), so that waiting is preferred to doing something again.
const IDLE_COST: f32 = 0.01;
/// The value of an unknown atom in a search state: any precondition on it may be assumed.
const UNKNOWN: usize = usize::MAX;

/// A fact: an atom and the value it holds.
pub type Fact = (String, usize);
/// A planning state: the facts that hold with a value other than 0 (absent atoms hold 0).
pub type State = BTreeMap<String, usize>;

fn holds(state: &State, (atom, value): &Fact) -> bool {
    state.get(atom).copied().unwrap_or(0) == *value
}

/// Whether `atom` is unknown in a search state, so a precondition on it may be assumed.
fn unknown(state: &State, (atom, _): &Fact) -> bool {
    state.get(atom) == Some(&UNKNOWN)
}

fn set(state: &mut State, (atom, value): &Fact) {
    if *value == 0 {
        state.remove(atom);
    } else {
        state.insert(atom.clone(), *value);
    }
}

/// What an action needs and does.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionSchema {
    pub action: String,
    /// Facts that must hold for the action to work, sorted.
    pub preconditions: Vec<Fact>,
    /// Facts that hold after it, sorted.
    pub effects: Vec<Fact>,
    /// Declared by the host, not learned: observations count its trials but do not revise it.
    pub declared: bool,
    /// Times it was taken with its preconditions holding.
    pub trials: u32,
    /// Of those, the times its effects followed.
    pub successes: u32,
    /// Cost of a step beyond its expected tries: a building block's step costs what the steps
    /// it stands for cost (see [`crate::blocks`]). Never stored.
    #[serde(skip)]
    pub extra_cost: f32,
}

impl ActionSchema {
    /// A declared schema.
    pub fn new(action: &str, preconditions: &[(&str, usize)], effects: &[(&str, usize)]) -> Self {
        let facts = |f: &[(&str, usize)]| {
            let mut v: Vec<Fact> = f.iter().map(|(a, x)| (a.to_string(), *x)).collect();
            v.sort();
            v.dedup();
            v
        };
        Self {
            action: action.into(),
            preconditions: facts(preconditions),
            effects: facts(effects),
            declared: true,
            trials: 0,
            successes: 0,
            extra_cost: 0.0,
        }
    }

    /// Chance that the action does what it says when its preconditions hold (Laplace's rule;
    /// a declared schema no one has seen fail is trusted).
    pub fn reliability(&self) -> f32 {
        if self.declared && self.trials == self.successes {
            return 1.0;
        }
        (self.successes as f32 + 1.0) / (self.trials as f32 + 2.0)
    }

    /// Cost of a step: the expected number of tries (and a block's extra cost).
    pub(crate) fn cost(&self) -> f32 {
        1.0 / self.reliability().max(0.05) + self.extra_cost
    }

    pub fn applicable(&self, state: &State) -> bool {
        self.preconditions.iter().all(|f| holds(state, f))
    }

    fn apply(&self, state: &State) -> State {
        let mut next = state.clone();
        self.effects.iter().for_each(|f| set(&mut next, f));
        next
    }

    fn validate(&self) -> Result<(), &'static str> {
        let long = |s: &str| s.is_empty() || s.len() > MAX_NAME;
        if long(&self.action) || self.effects.is_empty() {
            return Err("a schema needs an action and an effect");
        }
        if self.preconditions.len() > MAX_FACTS || self.effects.len() > MAX_FACTS {
            return Err("too many facts in a schema");
        }
        if self.preconditions.iter().chain(&self.effects).any(|(a, x)| long(a) || *x > u16::MAX as usize) {
            return Err("malformed fact in a schema");
        }
        if self.successes > self.trials {
            return Err("more successes than trials");
        }
        Ok(())
    }
}

/// The action schemas a node knows, by action.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionSchemas {
    schemas: BTreeMap<String, ActionSchema>,
    /// For each learned schema, how often each of its effects followed, of the times it
    /// worked. Kept on this device only (stored beside the schemas, see
    /// [`ActionSchemas::learning_bytes`], never synced); a schema without counts starts from
    /// its effects.
    #[serde(skip)]
    counts: EffectCounts,
    /// For each learned schema, the preconditions that earlier actions had brought about when
    /// it was first seen (the teacher powered the printer on before printing): what a single
    /// case says it needs beyond its own arguments. On this device only.
    #[serde(skip)]
    supported: EffectCounts,
    /// For a schema whose general form failed where its one case had worked: the facts that
    /// case had and every failure since lacked, one of which is still missing from what it
    /// needs (see [`ActionSchemas::near_miss`]).
    #[serde(skip)]
    suspects: EffectCounts,
    /// What stops an action from working, learned from the times it should have and did not
    /// (see [`ActionSchemas::blocked`]). On this device only.
    #[serde(skip)]
    blockers: Blockers,
    /// For each learned schema, what tells its effects from what came with them, and the
    /// situations its effects depend on (see [`crate::causes`]). On this device only.
    #[serde(skip)]
    causes: CausesByAction,
}

/// [`crate::causes::Causes`] by action, and how often their candidates come about anyway.
#[derive(Clone, Debug, Default)]
struct CausesByAction(BTreeMap<String, crate::causes::Causes>, crate::causes::Background);

impl PartialEq for CausesByAction {
    // Bookkeeping, as the effect counts are.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// What learning schemas has counted beyond the schemas themselves: the bookkeeping fields of
/// [`ActionSchemas`], stored under a key of their own so that the schemas' own stored form
/// stays as it was (see [`ActionSchemas::learning_bytes`]).
#[derive(Default, Serialize, Deserialize)]
struct SchemaLearning {
    counts: EffectCounts,
    supported: EffectCounts,
    suspects: EffectCounts,
    blockers: Blockers,
}

/// Most kinds of action whose blockers are remembered.
const MAX_BLOCKER_KINDS: usize = MAX_SCHEMAS;

/// Facts that stop actions of a kind from working (a pop-up in front stops every
/// `desktop.open`), by action name without arguments.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Blockers {
    /// The facts that held at some time an action of the kind worked.
    worked: BTreeMap<String, BTreeSet<String>>,
    /// The facts that held every time one failed though all it needs held, and never when one
    /// worked, and how many such failures there were.
    suspects: BTreeMap<String, (u32, BTreeSet<String>)>,
}

impl PartialEq for Blockers {
    // Bookkeeping, as the effect counts are.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Failures with the same suspects before they are taken to stop actions of a kind.
pub const BLOCKED_FAILURES: u32 = 2;
/// Facts remembered per kind of action as having held when one worked, at most.
const MAX_WORKED_FACTS: usize = 1024;

/// An action's name without its arguments (`desktop.open` for `desktop.open(notepad)`).
fn kind_of(action: &str) -> &str {
    crate::lifted::split_call(action).map_or(action, |c| c.0)
}

/// How often each effect of a learned schema followed: (times it worked, count by effect).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct EffectCounts(BTreeMap<String, (u32, BTreeMap<Fact, u32>)>);

impl PartialEq for EffectCounts {
    // Counts are bookkeeping: two sets of schemas are equal when their schemas are.
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl ActionSchemas {
    pub fn get(&self, action: &str) -> Option<&ActionSchema> {
        self.schemas.get(action)
    }

    pub fn iter(&self) -> impl Iterator<Item = &ActionSchema> {
        self.schemas.values()
    }

    pub fn len(&self) -> usize {
        self.schemas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.schemas.is_empty()
    }

    /// Adds or replaces a declared schema.
    pub fn declare(&mut self, schema: ActionSchema) -> Result<(), &'static str> {
        let schema = ActionSchema { declared: true, ..schema };
        schema.validate()?;
        if !self.schemas.contains_key(&schema.action) && self.schemas.len() >= MAX_SCHEMAS {
            return Err("too many action schemas");
        }
        self.schemas.insert(schema.action.clone(), schema);
        Ok(())
    }

    /// Adds a schema the host suggests but does not vouch for: what the action needs and does
    /// is as given, but how reliable it is, is learned (Laplace's rule over the times it is
    /// taken, a half before any), and observation revises it as it does a learned schema. A
    /// declared schema is instead trusted until it is seen to fail. Not over a declared one.
    pub fn propose(&mut self, schema: ActionSchema) -> Result<(), &'static str> {
        if self.schemas.get(&schema.action).is_some_and(|s| s.declared) {
            return Err("the action has a declared schema");
        }
        let schema = ActionSchema { declared: false, ..schema };
        schema.validate()?;
        if !self.schemas.contains_key(&schema.action) && self.schemas.len() >= MAX_SCHEMAS {
            return Err("too many action schemas");
        }
        self.schemas.insert(schema.action.clone(), schema);
        Ok(())
    }

    pub fn remove(&mut self, action: &str) -> Option<ActionSchema> {
        self.counts.0.remove(action);
        self.supported.0.remove(action);
        self.suspects.0.remove(action);
        self.causes.0.remove(action);
        self.schemas.remove(action)
    }

    /// Learns from `action` having been taken in `before`, leading to `after`.
    pub fn observe(&mut self, action: &str, before: &State, after: &State) {
        self.observe_after_actions(action, before, after, &BTreeSet::new());
    }

    /// The preconditions of `action`'s learned schema that earlier actions had brought about
    /// when it was first seen, and still hold every time since.
    pub fn supported(&self, action: &str) -> Vec<Fact> {
        let Some(s) = self.schemas.get(action) else { return Vec::new() };
        let Some((_, facts)) = self.supported.0.get(action) else { return Vec::new() };
        facts.keys().filter(|f| s.preconditions.contains(f)).cloned().collect()
    }

    /// The effects of `action`'s learned schema that follow only where a fact holds, with that
    /// fact (see [`crate::causes`]). Plans count on such an effect only where its condition
    /// holds. Only effects the schema already has get conditions: a condition makes plans more
    /// careful about an effect, never more hopeful about one that mostly fails to follow.
    pub fn conditions(&self, action: &str) -> BTreeMap<Fact, Fact> {
        let Some(s) = self.schemas.get(action).filter(|s| !s.declared) else { return BTreeMap::new() };
        let Some(causes) = self.causes.0.get(action) else { return BTreeMap::new() };
        let args = crate::lifted::split_call(action).map(|c| c.1).unwrap_or_default();
        let mut c = causes.conditions(&args);
        c.retain(|f, g| s.effects.contains(f) && !s.preconditions.iter().any(|p| p.0 == g.0 && p.1 != g.1));
        c
    }

    /// Learns from `action` having worked in `before`: nothing that held then stops actions of
    /// its kind.
    pub fn worked(&mut self, action: &str, before: &State) {
        let kind = kind_of(action).to_string();
        let worked = self.blockers.worked.entry(kind.clone()).or_default();
        for atom in before.keys() {
            if worked.len() < MAX_WORKED_FACTS {
                worked.insert(atom.clone());
            }
        }
        if let Some((_, suspects)) = self.blockers.suspects.get_mut(&kind) {
            suspects.retain(|a| !before.contains_key(a));
        }
    }

    /// Learns from `action` having done nothing in `before`, though everything its schema says
    /// it needs held: something that held then, and never when an action of its kind worked,
    /// stops it (a pop-up in front). The suspects are the facts every such failure had; the
    /// next failure narrows them, the next success clears the ones it had.
    pub fn blocked(&mut self, action: &str, before: &State) {
        let kind = kind_of(action).to_string();
        let worked = self.blockers.worked.get(&kind);
        let now: BTreeSet<String> = before.keys().filter(|a| worked.is_none_or(|w| !w.contains(*a))).cloned().collect();
        if now.is_empty() {
            return;
        }
        let (failures, suspects) = self.blockers.suspects.entry(kind).or_default();
        let narrowed: BTreeSet<String> = suspects.intersection(&now).cloned().collect();
        if narrowed.is_empty() {
            *failures = 1;
            *suspects = now;
        } else {
            *failures += 1;
            *suspects = narrowed;
        }
    }

    /// What held in `before` that never held when an action of `action`'s kind worked (nothing
    /// before one has worked).
    pub fn unusual(&self, action: &str, before: &State) -> Vec<String> {
        let Some(worked) = self.blockers.worked.get(kind_of(action)) else { return Vec::new() };
        before.keys().filter(|a| !worked.contains(*a)).cloned().collect()
    }

    /// What stops actions like `action`, as a fact that has to not hold first: one of the
    /// suspects (see [`Self::blocked`]) that an action can undo (`achievable`), so a plan can
    /// clear the way (dismiss the pop-up) before it. A failure can be bad luck, so only once
    /// the suspects have been there at [`BLOCKED_FAILURES`] failures.
    pub fn blocker(&self, action: &str, achievable: impl Fn(&Fact) -> bool) -> Option<Fact> {
        let (failures, suspects) = self.blockers.suspects.get(kind_of(action))?;
        if *failures < BLOCKED_FAILURES {
            return None;
        }
        suspects.iter().map(|a| (a.clone(), 0)).find(|f| achievable(f))
    }

    /// Learns from a near miss: what `action`'s schema generalizes to failed in a case that
    /// lacked the facts `lacked` its one case had. One of them is needed after all. The
    /// suspects are the facts every such failure lacked; one at a time is taken as needed,
    /// first one `achievable` (so the next try can bring it about), and dropped from the
    /// suspects. When the next try fails with it in place, the search goes on.
    pub fn near_miss(&mut self, action: &str, lacked: Vec<Fact>, achievable: impl Fn(&Fact) -> bool) {
        let Some(s) = self.schemas.get(action) else { return };
        let lacked: BTreeSet<Fact> = lacked.into_iter().filter(|f| s.preconditions.contains(f)).collect();
        let (_, suspects) = self.suspects.0.entry(action.to_string()).or_insert_with(|| (0, BTreeMap::new()));
        if suspects.is_empty() {
            suspects.extend(lacked.iter().map(|f| (f.clone(), 1)));
        } else {
            suspects.retain(|f, _| lacked.contains(f));
        }
        let pick = suspects.keys().find(|f| achievable(f)).or_else(|| suspects.keys().next()).cloned();
        let Some(pick) = pick else { return };
        suspects.remove(&pick);
        self.supported.0.entry(action.to_string()).or_default().1.insert(pick, 1);
    }

    /// [`ActionSchemas::observe`], where the atoms of `produced` hold what earlier actions made
    /// them hold (not what they held by chance).
    pub fn observe_after_actions(&mut self, action: &str, before: &State, after: &State, produced: &BTreeSet<String>) {
        // What comes about under every action, whatever it is (see [`crate::causes`]).
        self.causes.1.observe(action, before, after);
        let mut changed: Vec<Fact> = after
            .keys()
            .chain(before.keys())
            .filter(|a| before.get(*a) != after.get(*a))
            .map(|a| (a.clone(), after.get(a).copied().unwrap_or(0)))
            .collect();
        changed.sort();
        changed.dedup();
        let Some(s) = self.schemas.get_mut(action) else {
            if changed.is_empty() || action.len() > MAX_NAME || self.schemas.len() >= MAX_SCHEMAS {
                return;
            }
            let mut preconditions: Vec<Fact> = before.iter().map(|(a, x)| (a.clone(), *x)).collect();
            preconditions.truncate(MAX_FACTS);
            changed.truncate(MAX_FACTS);
            let schema = ActionSchema {
                action: action.into(),
                preconditions,
                effects: changed,
                declared: false,
                trials: 1,
                successes: 1,
                extra_cost: 0.0,
            };
            if schema.validate().is_ok() {
                let supported = schema.preconditions.iter().filter(|(a, _)| produced.contains(a));
                self.supported.0.insert(action.into(), (1, supported.map(|f| (f.clone(), 1)).collect()));
                self.counts.0.remove(action);
                let causes = crate::causes::Causes::first(before, &schema.effects);
                causes.candidates().for_each(|f| self.causes.1.watch(f));
                self.causes.0.insert(action.into(), causes);
                self.schemas.insert(action.into(), schema);
            }
            return;
        };
        let worked = s.effects.iter().any(|f| changed.contains(f));
        if s.declared {
            if s.applicable(before) {
                s.trials += 1;
                s.successes += u32::from(s.effects.iter().all(|f| holds(after, f)));
            }
            return;
        }
        if worked {
            // Only what held every time it worked is needed. Its doing is what followed at
            // at least half the times it worked: something else that happened to change at the
            // time (a clock ticked) drops out, and an effect undone at once by something else
            // (the app crashed) stays.
            s.preconditions.retain(|f| holds(before, f));
            let (times, counts) = self.counts.0.entry(action.to_string()).or_insert_with(|| {
                (s.successes.max(1), s.effects.iter().map(|f| (f.clone(), s.successes.max(1))).collect())
            });
            *times += 1;
            for (f, n) in counts.iter_mut() {
                *n += u32::from(holds(after, f) && changed.contains(f));
            }
            let mut effects: BTreeSet<Fact> =
                counts.iter().filter(|(_, &n)| 2 * n >= *times).map(|(f, _)| f.clone()).collect();
            // Telling causes from coincidences (see [`crate::causes`]): an effect hidden the
            // first time (it held already) is one once it keeps following. Which effects only
            // follow in some situations is asked when planning ([`ActionSchemas::conditions`]).
            let causes = self
                .causes
                .0
                .entry(action.to_string())
                .or_insert_with(|| crate::causes::Causes::unwatched(&s.effects, s.successes));
            causes.worked(before, after, &changed);
            let background = &mut self.causes.1;
            causes.candidates().for_each(|f| background.watch(f));
            effects.extend(causes.effects(|f| background.elsewhere(action, f)));
            s.effects = effects.into_iter().take(MAX_FACTS).collect();
            s.trials += 1;
            s.successes += 1;
            if s.effects.is_empty() {
                self.schemas.remove(action);
                self.counts.0.remove(action);
                self.supported.0.remove(action);
                self.causes.0.remove(action);
            }
        } else if s.applicable(before) {
            // Nothing it is known for happened, though everything it needs held.
            s.trials += 1;
        }
    }

    /// Bounded decoding of stored schemas; anything malformed is dropped.
    pub fn decode(bytes: &[u8]) -> Self {
        let mut s: Self = postcard::from_bytes(bytes).unwrap_or_default();
        s.schemas.retain(|k, v| *k == v.action && v.validate().is_ok());
        while s.schemas.len() > MAX_SCHEMAS {
            s.schemas.pop_last();
        }
        s
    }

    /// What learning the schemas has counted beyond the schemas themselves (effect counts,
    /// supported preconditions, near-miss suspects, blockers), to store beside them. Without
    /// it a restarted node would start each schema's counts again from its effects, forget
    /// which preconditions a teacher had set up, and have to fail again before it knew what
    /// blocks an action.
    pub fn learning_bytes(&self) -> Vec<u8> {
        let learning = SchemaLearning {
            counts: self.counts.clone(),
            supported: self.supported.clone(),
            suspects: self.suspects.clone(),
            blockers: self.blockers.clone(),
        };
        postcard::to_allocvec(&learning).unwrap_or_default()
    }

    /// Takes over stored learning state ([`Self::learning_bytes`]), bounded: counts for
    /// schemas this node no longer holds, over-long names and anything past the limits are
    /// dropped. Unreadable bytes change nothing.
    pub fn load_learning(&mut self, bytes: &[u8]) {
        let Ok(mut l) = postcard::from_bytes::<SchemaLearning>(bytes) else { return };
        let fact_ok = |(a, x): &Fact| !a.is_empty() && a.len() <= MAX_NAME && *x <= u16::MAX as usize;
        let keep = |c: &mut EffectCounts| {
            c.0.retain(|action, (_, facts)| {
                facts.retain(|f, _| fact_ok(f));
                while facts.len() > MAX_FACTS {
                    facts.pop_last();
                }
                self.schemas.get(action).is_some_and(|s| !s.declared)
            });
        };
        keep(&mut l.counts);
        keep(&mut l.supported);
        keep(&mut l.suspects);
        let name_ok = |a: &String| !a.is_empty() && a.len() <= MAX_NAME;
        let b = &mut l.blockers;
        b.worked.retain(|k, atoms| {
            atoms.retain(name_ok);
            while atoms.len() > MAX_WORKED_FACTS {
                atoms.pop_last();
            }
            name_ok(k)
        });
        b.suspects.retain(|k, (_, atoms)| {
            atoms.retain(name_ok);
            while atoms.len() > MAX_WORKED_FACTS {
                atoms.pop_last();
            }
            name_ok(k)
        });
        while b.worked.len() > MAX_BLOCKER_KINDS {
            b.worked.pop_last();
        }
        while b.suspects.len() > MAX_BLOCKER_KINDS {
            b.suspects.pop_last();
        }
        self.counts = l.counts;
        self.supported = l.supported;
        self.suspects = l.suspects;
        self.blockers = l.blockers;
    }
}

/// One step of a plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanStep {
    pub action: String,
    /// What it needs to hold when it is taken.
    pub preconditions: Vec<Fact>,
    /// What holds after it.
    pub effects: Vec<Fact>,
}

/// A sequence of actions that reaches a goal from a state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub goal: Vec<Fact>,
    pub steps: Vec<PlanStep>,
    /// Sum of the steps' costs (expected tries).
    pub cost: f32,
    /// States the search expanded.
    pub expanded: usize,
}

impl Plan {
    pub fn actions(&self) -> Vec<&str> {
        self.steps.iter().map(|s| s.action.as_str()).collect()
    }
}

/// Which estimate of the cost still to go guides the search (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Heuristic {
    /// h_add: a step's relaxed cost is its own plus the sum of its preconditions' costs, and a
    /// state's is the sum over the unmet goal facts. Informative, but not admissible (a step
    /// serving two facts is counted twice), so the plan found need not be the cheapest. The
    /// default.
    #[default]
    Additive,
    /// h_max: the dearest precondition instead of their sum, and the dearest unmet goal fact.
    /// Admissible: it never overestimates, so the search returns the cheapest plan of at most
    /// [`MAX_PLAN_LENGTH`] steps (when it finishes within [`MAX_EXPANSIONS`] states).
    Max,
}

impl Heuristic {
    /// How the costs of several facts needed together combine.
    fn combine(self, a: f32, b: f32) -> f32 {
        match self {
            Heuristic::Additive => a + b,
            Heuristic::Max => a.max(b),
        }
    }
}

/// Cheapest cost of each fact in the relaxed problem (deletes ignored), from `state`, under the
/// additive heuristic. Facts that hold already cost 0.
fn relaxed_costs(schemas: &[&ActionSchema], state: &State, dynamics: &Dynamics) -> HashMap<Fact, f32> {
    relaxed_costs_with(schemas, state, dynamics, Heuristic::Additive)
}

/// [`relaxed_costs`] under `h`: the preconditions of a step combine as `h` says.
fn relaxed_costs_with(
    schemas: &[&ActionSchema],
    state: &State,
    dynamics: &Dynamics,
    h: Heuristic,
) -> HashMap<Fact, f32> {
    let mut cost: HashMap<Fact, f32> = state.iter().map(|(a, x)| ((a.clone(), *x), 0.0)).collect();
    let of = |cost: &HashMap<Fact, f32>, f: &Fact| {
        if holds(state, f) {
            Some(0.0)
        } else if unknown(state, f) {
            Some(cost.get(f).copied().unwrap_or(ASSUME_COST).min(ASSUME_COST))
        } else {
            cost.get(f).copied()
        }
    };
    loop {
        let mut changed = false;
        for s in schemas {
            let Some(pre) = s.preconditions.iter().try_fold(0.0, |acc, f| of(&cost, f).map(|c| h.combine(acc, c)))
            else {
                continue;
            };
            let c = pre + s.cost();
            for e in &s.effects {
                // An unknown fact can be assumed as a precondition, never as a goal: what
                // achieving it costs is its own.
                let old = if holds(state, e) { Some(0.0) } else { cost.get(e).copied() };
                if old.is_none_or(|old| c < old - 1e-6) {
                    cost.insert(e.clone(), c);
                    changed = true;
                }
            }
        }
        // What laws and processes bring about from what is reachable (see [`crate::world`]).
        changed |= dynamics.relax_with(&mut cost, h == Heuristic::Max);
        if !changed {
            return cost;
        }
    }
}

fn heuristic(
    schemas: &[&ActionSchema],
    state: &State,
    goal: &[Fact],
    dynamics: &Dynamics,
    h: Heuristic,
) -> Option<f32> {
    let unmet: Vec<&Fact> = goal.iter().filter(|f| !holds(state, f)).collect();
    if unmet.is_empty() {
        return Some(0.0);
    }
    let cost = relaxed_costs_with(schemas, state, dynamics, h);
    unmet.iter().try_fold(0.0, |acc, f| cost.get(*f).map(|c| h.combine(acc, *c)))
}

/// [`heuristic`] for one search, with its schemas and goal compiled once: facts are numbered,
/// and each state's relaxed costs are worked out over arrays instead of maps of strings. It
/// settles on the same costs, the cheapest that the schemas, laws and processes allow, so it
/// gives what [`heuristic`] gives (debug builds check that it does). Building blocks (see
/// [`crate::blocks`]) put hundreds of groundings in a search, and this is what every state it
/// reaches is weighed by: it made re-planning with them several times slower.
struct Relaxed<'a> {
    dynamics: &'a Dynamics,
    /// Each atom's name, by number.
    atoms: Vec<&'a str>,
    /// Each fact's atom and value, by number.
    facts: Vec<(usize, usize)>,
    /// Each schema's preconditions, effects and cost.
    steps: Vec<(Vec<usize>, Vec<usize>, f32)>,
    goal: Vec<usize>,
    h: Heuristic,
}

impl<'a> Relaxed<'a> {
    fn new(schemas: &[&'a ActionSchema], goal: &'a [Fact], dynamics: &'a Dynamics, h: Heuristic) -> Self {
        let mut atom_ids: HashMap<&'a str, usize> = HashMap::new();
        let mut fact_ids: HashMap<(usize, usize), usize> = HashMap::new();
        let mut atoms = Vec::new();
        let mut facts = Vec::new();
        let mut id = |(atom, value): &'a Fact| {
            let a = *atom_ids.entry(atom.as_str()).or_insert_with(|| {
                atoms.push(atom.as_str());
                atoms.len() - 1
            });
            *fact_ids.entry((a, *value)).or_insert_with(|| {
                facts.push((a, *value));
                facts.len() - 1
            })
        };
        let steps = schemas
            .iter()
            .map(|s| {
                let pre = s.preconditions.iter().map(&mut id).collect();
                let eff = s.effects.iter().map(&mut id).collect();
                (pre, eff, s.cost())
            })
            .collect();
        let goal = goal.iter().map(&mut id).collect();
        Relaxed { dynamics, atoms, facts, steps, goal, h }
    }

    fn heuristic(&self, state: &State) -> Option<f32> {
        let present: Vec<Option<usize>> = self.atoms.iter().map(|a| state.get(*a).copied()).collect();
        let values: Vec<usize> = present.iter().map(|v| v.unwrap_or(0)).collect();
        let holds: Vec<bool> = self.facts.iter().map(|&(a, x)| values[a] == x).collect();
        if self.goal.iter().all(|&f| holds[f]) {
            return Some(0.0);
        }
        let unknown: Vec<bool> = self.facts.iter().map(|&(a, _)| values[a] == UNKNOWN).collect();
        // What [`relaxed_costs`] keeps in its map: the facts of `state`, at 0, and those
        // reached since. Of the facts of the schemas and the goal, here; of the others (only
        // laws and processes look at them), in `others`.
        let mut cost: Vec<Option<f32>> =
            self.facts.iter().map(|&(a, x)| (present[a] == Some(x)).then_some(0.0)).collect();
        let mut others: HashMap<Fact, f32> = HashMap::new();
        if !self.dynamics.is_empty() {
            let mine: BTreeSet<(&str, usize)> = self.facts.iter().map(|&(a, x)| (self.atoms[a], x)).collect();
            others.extend(
                state.iter().filter(|(a, x)| !mine.contains(&(a.as_str(), **x))).map(|(a, x)| ((a.clone(), *x), 0.0)),
            );
        }
        // The schemas' costs settle first, and only then do laws and processes (much the
        // slower part) add what they bring about, until neither lowers a cost.
        loop {
            loop {
                let mut changed = false;
                for (pre, eff, step_cost) in &self.steps {
                    let of = |f: usize| {
                        if holds[f] {
                            Some(0.0)
                        } else if unknown[f] {
                            Some(cost[f].unwrap_or(ASSUME_COST).min(ASSUME_COST))
                        } else {
                            cost[f]
                        }
                    };
                    let Some(p) = pre.iter().try_fold(0.0, |acc, &f| of(f).map(|c| self.h.combine(acc, c))) else {
                        continue;
                    };
                    let c = p + step_cost;
                    for &e in eff {
                        let old = if holds[e] { Some(0.0) } else { cost[e] };
                        if old.is_none_or(|old| c < old - 1e-6) {
                            cost[e] = Some(c);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            if self.dynamics.is_empty() {
                break;
            }
            let mut map = std::mem::take(&mut others);
            for (f, &(a, x)) in self.facts.iter().enumerate() {
                if let Some(c) = cost[f] {
                    map.insert((self.atoms[a].to_string(), x), c);
                }
            }
            let changed = self.dynamics.relax_with(&mut map, self.h == Heuristic::Max);
            for (f, &(a, x)) in self.facts.iter().enumerate() {
                cost[f] = map.remove(&(self.atoms[a].to_string(), x));
            }
            others = map;
            if !changed {
                break;
            }
        }
        self.goal.iter().filter(|&&f| !holds[f]).try_fold(0.0, |acc, &f| cost[f].map(|c| self.h.combine(acc, c)))
    }
}

#[derive(PartialEq)]
struct Open {
    f: f32,
    g: f32,
    node: usize,
}

impl Eq for Open {}

impl Ord for Open {
    // A min-heap on f, then deeper (larger g) first, then older nodes first.
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.total_cmp(&self.f).then(self.g.total_cmp(&other.g)).then(other.node.cmp(&self.node))
    }
}

impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Best-first search, guided by the additive heuristic, for a plan from `start` to a state
/// where every fact of `goal` holds. The heuristic is not admissible, so the plan need not be
/// the cheapest; [`plan_optimal`] finds the cheapest. `None` when no plan of at most
/// [`MAX_PLAN_LENGTH`] steps is found within [`MAX_EXPANSIONS`] states. A goal that already
/// holds gives an empty plan.
pub fn plan(schemas: &[&ActionSchema], start: &State, goal: &[Fact]) -> Option<Plan> {
    plan_where(schemas, start, goal, |_, _| true)
}

/// A* with the admissible h_max heuristic: the cheapest plan of at most [`MAX_PLAN_LENGTH`]
/// steps from `start` to `goal`, when the search finishes within [`MAX_EXPANSIONS`] states.
pub fn plan_optimal(schemas: &[&ActionSchema], start: &State, goal: &[Fact]) -> Option<Plan> {
    plan_search(schemas, start, goal, &BTreeSet::new(), &Dynamics::default(), Heuristic::Max, |_, _| true)
}

/// [`plan`], taking a step only in the states where `allowed(schema, state)` says it may be
/// taken (for instance, where no failure context rules it out).
pub fn plan_where(
    schemas: &[&ActionSchema],
    start: &State,
    goal: &[Fact],
    allowed: impl Fn(&ActionSchema, &State) -> bool,
) -> Option<Plan> {
    plan_assuming(schemas, start, goal, &BTreeSet::new(), allowed)
}

/// [`plan_where`], where the atoms of `unknown` (absent from `start`) are not known to hold
/// any value: a step may assume what it needs of them, at a cost per fact, and
/// the plan then goes and finds out. A goal is never assumed.
pub fn plan_assuming(
    schemas: &[&ActionSchema],
    start: &State,
    goal: &[Fact],
    unknown_atoms: &BTreeSet<String>,
    allowed: impl Fn(&ActionSchema, &State) -> bool,
) -> Option<Plan> {
    plan_in(schemas, start, goal, unknown_atoms, &Dynamics::default(), allowed)
}

/// [`plan_assuming`] in a world with `dynamics` (see [`crate::world`]): after each step, laws
/// recompute what they derive and processes under way run on (their timers are atoms of
/// `start`, see [`crate::world::WorldModel::with_timers`]), so a step can be letting time pass.
pub fn plan_in(
    schemas: &[&ActionSchema],
    start: &State,
    goal: &[Fact],
    unknown_atoms: &BTreeSet<String>,
    dynamics: &Dynamics,
    allowed: impl Fn(&ActionSchema, &State) -> bool,
) -> Option<Plan> {
    plan_search(schemas, start, goal, unknown_atoms, dynamics, Heuristic::Additive, allowed)
}

/// Whether reaching a state at cost `g` in `depth` steps is no better than a way already found
/// (`labels`, one per path kept): one at most as cheap and at most as long. A path as cheap
/// but shorter is kept, since it has more of [`MAX_PLAN_LENGTH`] left.
fn dominated(labels: &[(f32, usize)], g: f32, depth: usize) -> bool {
    labels.iter().any(|&(b, d)| b <= g + 1e-6 && d <= depth)
}

/// How far one search may go: at most `steps` steps in a plan, and `expansions` states
/// expanded. The engine's own searches keep to [`MAX_PLAN_LENGTH`] and [`MAX_EXPANSIONS`] (the
/// default); a host that plans over a bigger space of its own, such as a map of the states
/// of a game, may allow more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub steps: usize,
    pub expansions: usize,
}

impl Default for Bounds {
    fn default() -> Self {
        Bounds { steps: MAX_PLAN_LENGTH, expansions: MAX_EXPANSIONS }
    }
}

/// [`plan_in`] guided by heuristic `h`: with [`Heuristic::Max`], an A* search that returns the
/// cheapest plan within the bounds.
pub fn plan_search(
    schemas: &[&ActionSchema],
    start: &State,
    goal: &[Fact],
    unknown_atoms: &BTreeSet<String>,
    dynamics: &Dynamics,
    h: Heuristic,
    allowed: impl Fn(&ActionSchema, &State) -> bool,
) -> Option<Plan> {
    plan_search_within(schemas, start, goal, unknown_atoms, dynamics, h, Bounds::default(), allowed)
}

/// [`plan_search`] within `bounds` instead of the engine's own.
#[allow(clippy::too_many_arguments)]
pub fn plan_search_within(
    schemas: &[&ActionSchema],
    start: &State,
    goal: &[Fact],
    unknown_atoms: &BTreeSet<String>,
    dynamics: &Dynamics,
    h: Heuristic,
    bounds: Bounds,
    allowed: impl Fn(&ActionSchema, &State) -> bool,
) -> Option<Plan> {
    let mut start = start.clone();
    dynamics.close(&mut start);
    for atom in unknown_atoms {
        start.entry(atom.clone()).or_insert(UNKNOWN);
    }
    let start = &start;
    let relaxed = Relaxed::new(schemas, goal, dynamics, h);
    let heuristic = |state: &State| {
        let estimate = relaxed.heuristic(state);
        debug_assert!(
            match (estimate, heuristic(schemas, state, goal, dynamics, h)) {
                (Some(a), Some(b)) => (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                (a, b) => a.is_none() && b.is_none(),
            },
            "the compiled heuristic differs from the plain one"
        );
        estimate
    };
    let h0 = heuristic(start)?;
    // Nodes: state, parent, schema taken, cost so far, depth.
    let mut nodes: Vec<(State, usize, usize, f32, usize)> = vec![(start.clone(), usize::MAX, usize::MAX, 0.0, 0)];
    // For each state, the (cost, depth) of every path to it that no other is at least as good
    // in both: under the step bound, a cheaper but longer path does not stand in for a
    // shorter one.
    let mut best: HashMap<State, Vec<(f32, usize)>> = HashMap::from([(start.clone(), vec![(0.0, 0)])]);
    let mut open = BinaryHeap::from([Open { f: h0, g: 0.0, node: 0 }]);
    let mut expanded = 0;
    while let Some(Open { g, node, .. }) = open.pop() {
        let (state, _, _, _, depth) = nodes[node].clone();
        // A better way here was found since this one was queued.
        if best.get(&state).is_some_and(|labels| !labels.contains(&(g, depth))) {
            continue;
        }
        if goal.iter().all(|f| holds(&state, f)) {
            let mut steps = Vec::new();
            let mut at = node;
            while nodes[at].1 != usize::MAX {
                let s = schemas[nodes[at].2];
                steps.push(PlanStep {
                    action: s.action.clone(),
                    preconditions: s.preconditions.clone(),
                    effects: s.effects.clone(),
                });
                at = nodes[at].1;
            }
            steps.reverse();
            return Some(Plan { goal: goal.to_vec(), steps, cost: g, expanded });
        }
        expanded += 1;
        if expanded > bounds.expansions {
            return None;
        }
        if depth >= bounds.steps {
            continue;
        }
        for (i, s) in schemas.iter().enumerate() {
            if !s.preconditions.iter().all(|f| holds(&state, f) || unknown(&state, f)) || !allowed(s, &state) {
                continue;
            }
            // What the step assumes, it now takes as holding.
            let mut assumed = 0;
            let mut next = state.clone();
            for f in &s.preconditions {
                if unknown(&state, f) {
                    set(&mut next, f);
                    assumed += 1;
                }
            }
            let next = dynamics.advance(&state, s.apply(&next));
            if next == state {
                continue;
            }
            // A step that does nothing but let time pass is better taken as waiting.
            let idle = !s.effects.is_empty() && s.effects.iter().all(|f| holds(&state, f));
            let g2 = g + s.cost() + ASSUME_COST * assumed as f32 + if idle { IDLE_COST } else { 0.0 };
            if best.get(&next).is_some_and(|labels| dominated(labels, g2, depth + 1)) {
                continue;
            }
            let Some(estimate) = heuristic(&next) else { continue };
            let labels = best.entry(next.clone()).or_default();
            labels.retain(|&(b, d)| !(g2 <= b + 1e-6 && depth < d));
            labels.push((g2, depth + 1));
            nodes.push((next, node, i, g2, depth + 1));
            open.push(Open { f: g2 + estimate, g: g2, node: nodes.len() - 1 });
        }
    }
    None
}

/// Why `goal` cannot be reached from `state`: a fact some step toward it needs that no
/// schema achieves, and the step's other needs. Regresses through the achievers that miss the
/// fewest facts, as means-ends analysis does. When nothing known leads toward the goal at
/// all, the goal itself is blocked, with nothing else needed. `None` when it is reachable.
fn blocked_fact(
    schemas: &[&ActionSchema],
    state: &State,
    goal: &Fact,
    dynamics: &Dynamics,
) -> Option<(Fact, Vec<Fact>)> {
    let cost = relaxed_costs(schemas, state, dynamics);
    let reachable = |f: &Fact| holds(state, f) || cost.contains_key(f);
    let mut wanted = goal.clone();
    let mut seen: BTreeSet<Fact> = BTreeSet::new();
    let mut found = None;
    for _ in 0..MAX_PLAN_LENGTH {
        if reachable(&wanted) || !seen.insert(wanted.clone()) {
            return found;
        }
        // The step toward `wanted` that misses the fewest facts. When no known action gives
        // it at all, `wanted` itself is what is blocked.
        let Some(step) = schemas
            .iter()
            .filter(|s| s.effects.contains(&wanted))
            .min_by_key(|s| s.preconditions.iter().filter(|f| !reachable(f)).count())
        else {
            return found.or_else(|| Some((wanted, Vec::new())));
        };
        let missing: Vec<&Fact> = step.preconditions.iter().filter(|f| !reachable(f)).collect();
        let first = (*missing.first()?).clone();
        let context: Vec<Fact> = step.preconditions.iter().filter(|f| reachable(f)).cloned().collect();
        if !schemas.iter().any(|s| s.effects.contains(&first)) {
            return Some((first, context));
        }
        found = Some((first.clone(), context));
        wanted = first;
    }
    found
}

/// The first step toward the state where every fact about `action`'s arguments that known
/// actions bring about and need holds (`saved(memo)` for `send(memo)`: saving gives it and
/// printing needs it). `None` when that already holds, or cannot be reached.
fn prepare_step(
    schemas: &[&ActionSchema],
    state: &State,
    action: &str,
    allowed: impl Fn(&ActionSchema, &State) -> bool,
) -> Option<String> {
    let (_, args) = crate::lifted::split_call(action)?;
    let about =
        |atom: &str| crate::lifted::split_call(atom).is_some_and(|(_, own)| own.iter().all(|a| args.contains(a)));
    let needed: BTreeSet<&Fact> = schemas.iter().flat_map(|s| &s.preconditions).collect();
    let mut goal: Vec<Fact> = schemas
        .iter()
        .flat_map(|s| &s.effects)
        .filter(|f| f.1 == 1 && about(&f.0) && needed.contains(f) && !holds(state, f))
        .cloned()
        .collect();
    goal.sort();
    goal.dedup();
    if goal.is_empty() {
        return None;
    }
    let p = plan_where(schemas, state, &goal, allowed)?;
    p.steps.first().map(|s| s.action.clone())
}

/// Whether the engine plans on a none impasse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Planning {
    /// Plan when nothing known leads on (the default).
    #[default]
    On,
    Off,
}

/// What planning did this cycle, for the host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanReport {
    /// The (sub)goal planned for.
    pub goal: String,
    /// The plan's actions, in order.
    pub steps: Vec<String>,
    /// Index of the step taken this cycle.
    pub step: usize,
    /// True when the plan was made this cycle (first time, or replanning after a step's
    /// preconditions failed to hold).
    pub planned: bool,
}

/// A step that was taken, remembered for chunking: the goal and root goal it served, the
/// facts it was taken in (by variable), and the action.
#[derive(Clone, Debug)]
pub(crate) struct Taken {
    root: usize,
    conditions: Vec<(usize, usize)>,
    action: usize,
}

/// The plan being carried out.
#[derive(Clone, Debug)]
pub(crate) struct ActivePlan {
    goal: usize,
    plan: Plan,
    next: usize,
    taken: Vec<Taken>,
    /// Made assuming something out of view: planned again every cycle, as Sigma sees more.
    assuming: bool,
    /// For each step, whether it is taken toward `goal` itself rather than toward another goal
    /// the plan reaches meanwhile (see [`serving`]). Only those steps are learned from as ways
    /// to reach `goal`.
    serves: Vec<bool>,
}

/// Which steps of `plan` lead to `goal`: going back from the end, a step leads there when it
/// brings about the goal, or something a later step leading there needs, or what makes a
/// process or law bring one of those about (the kettle switched on, for tea). A plan made
/// for several goals at once interleaves steps toward each (the toaster switched on while the
/// kettle heats); the others lead elsewhere. Every step leads there when it is not known what
/// some fact needs.
pub fn serving(plan: &Plan, goal: &Fact, dynamics: &Dynamics) -> Vec<bool> {
    let all = vec![true; plan.steps.len()];
    let mut needed: BTreeSet<Fact> = BTreeSet::new();
    let add = |f: Fact, needed: &mut BTreeSet<Fact>| -> bool {
        let mut todo = vec![f];
        while let Some(f) = todo.pop() {
            if !needed.insert(f.clone()) {
                continue;
            }
            match dynamics.causes(&f) {
                Some(more) => todo.extend(more),
                None => return false,
            }
        }
        true
    };
    if !add(goal.clone(), &mut needed) {
        return all;
    }
    let mut serves = vec![false; plan.steps.len()];
    for (i, step) in plan.steps.iter().enumerate().rev() {
        if !step.effects.iter().any(|f| needed.contains(f)) {
            continue;
        }
        serves[i] = true;
        for f in &step.preconditions {
            if !add(f.clone(), &mut needed) {
                return all;
            }
        }
    }
    serves
}

impl SigmaEngine {
    /// Declares what an action needs and does, for planning. It replaces a learned schema for
    /// the same action, and is not revised by experience.
    pub fn declare_action_schema(&mut self, schema: ActionSchema) -> Result<(), &'static str> {
        self.schemas.declare(schema)
    }

    /// The facts of working memory that planning reasons over: observed, discrete, not actions,
    /// knowledge or internal predicates, with a value other than 0. An atom out of view counts
    /// as what it last held, for [`BELIEF_CYCLES`] cycles after it went out of view (the cup is
    /// still in the kitchen after Sigma left it). Atoms nothing is known of hold what the user
    /// told Sigma, once it has linked the told words to them (see [`crate::told_plans`]).
    pub fn planning_state(&self) -> State {
        let evidence: Vec<Option<usize>> = self
            .vars
            .iter()
            .enumerate()
            .map(|(v, n)| {
                n.evidence.or_else(|| {
                    let (x, when) = self.remembered.get(&v)?;
                    (self.belief_clock.saturating_sub(*when) < BELIEF_CYCLES).then_some(*x)
                })
            })
            .collect();
        let mut state = self.state_of(&evidence);
        // What the user told Sigma, where nothing is observed (see [`crate::told_plans`]).
        let observed = |atom: &str| self.index.get(atom).and_then(|&v| evidence[v]);
        for atom in self.told_facts(observed) {
            let v = self.index[&atom];
            if self.plannable(&atom, self.vars[v].schema.role) {
                state.insert(atom, 1);
            }
        }
        // What the world model knows of what things are like, where nothing is observed or
        // told (see [`crate::world`]); then what its laws derive, and the processes under way.
        if self.world.on {
            for (v, n) in self.vars.iter().enumerate() {
                let name = &n.schema.name;
                if evidence[v].is_some() || state.contains_key(name) || n.schema.domain_size != 2 || n.range.is_some() {
                    continue;
                }
                if self.plannable(name, n.schema.role) && self.world.knows(name) == Some(true) {
                    state.insert(name.clone(), 1);
                }
            }
            let dynamics = self.world.dynamics();
            dynamics.close(&mut state);
            self.world.with_timers(&mut state);
        }
        state
    }

    /// The world model's laws and processes, for planning (see [`crate::world`]).
    fn dynamics(&self) -> Dynamics {
        self.world.dynamics()
    }

    /// `schemas` and, when a process is known and the host has a [`crate::world::WAIT`]
    /// action, a step that only lets time pass.
    fn with_wait(&self, mut schemas: Vec<ActionSchema>, dynamics: &Dynamics) -> Vec<ActionSchema> {
        let wait = crate::world::WAIT;
        let has_wait = self
            .index
            .get(wait)
            .is_some_and(|&v| self.vars[v].schema.role == PredicateRole::Action && !self.operator_blocked(wait));
        if !dynamics.processes.is_empty() && has_wait && !schemas.iter().any(|s| s.action == wait) {
            schemas.push(ActionSchema::new(wait, &[], &[]));
        }
        schemas
    }

    /// The atoms planning may assume something of: out of view, and either never seen or not
    /// seen for [`LOOK_CYCLES`] cycles (an atom seen not to hold a moment ago is not worth
    /// going back for), or with `recent_too`, every atom out of view (things move).
    fn unknown_atoms(&self, recent_too: bool) -> BTreeSet<String> {
        self.vars
            .iter()
            .enumerate()
            .filter(|(_, n)| n.evidence.is_none() && n.range.is_none() && n.schema.domain_size == 2)
            .filter(|(_, n)| self.plannable(&n.schema.name, n.schema.role))
            .filter(|(v, _)| {
                recent_too
                    || self.remembered.get(v).is_none_or(|(x, when)| {
                        let age = self.belief_clock.saturating_sub(*when);
                        if *x == 0 {
                            age >= LOOK_CYCLES
                        } else {
                            age >= BELIEF_CYCLES
                        }
                    })
            })
            .map(|(_, n)| n.schema.name.clone())
            .collect()
    }

    pub(crate) fn state_of(&self, evidence: &[Option<usize>]) -> State {
        self.vars
            .iter()
            .zip(evidence)
            .filter(|(n, _)| self.plannable(&n.schema.name, n.schema.role) && n.range.is_none())
            .filter_map(|(n, x)| x.filter(|&x| x != 0).map(|x| (n.schema.name.clone(), x)))
            .collect()
    }

    /// Whether an atom is part of the states plans go through. A percept that lasts one cycle
    /// (not persistent: "the screen just changed") is about a moment, not a state an action
    /// leaves the world in, so it is neither needed by an action nor brought about by one.
    fn plannable(&self, name: &str, role: PredicateRole) -> bool {
        role != PredicateRole::Action
            && !graph_memory::internal(name)
            && !self.is_knowledge(name)
            && self.predicate_options(name).persistent
    }

    /// Learns `action`'s schema from what changed since `before` (a planning state).
    #[cfg(test)]
    pub(crate) fn learn_schema(&mut self, action: &str, before: &State) {
        let after = self.planning_state();
        self.schemas.observe(action, before, &after);
    }

    /// What is observed now, atom by atom (`None`: not observed), to learn from an action
    /// taken next (see [`SigmaEngine::learn_action`]).
    pub fn snapshot(&self) -> Vec<Option<usize>> {
        self.vars.iter().map(|n| n.evidence).collect()
    }

    /// Learns `action`'s schema from what changed since `before` (a [`SigmaEngine::snapshot`]
    /// taken just before it). Only atoms observed both before and after count: one that came
    /// into view or went out of it did not change because of the action, and one observed
    /// neither time holds what Sigma believes of it, or was told. A fact Sigma first came to
    /// know of after `before` was taken (a window seen for the first time) did not hold before.
    pub fn learn_action(&mut self, action: &str, before: &[Option<usize>]) {
        let now = self.snapshot();
        // A fact Sigma had never seen before the action, and sees now, was not there before it:
        // a window that just opened is a new fact on the screen, one the action brought about.
        let new_facts = self.vars.iter().zip(&now).skip(before.len()).map(|(n, x)| {
            let new_fact = n.schema.role == PredicateRole::Context && n.schema.domain_size == 2 && x.is_some();
            new_fact.then_some(0)
        });
        let before: Vec<Option<usize>> = before.iter().copied().chain(new_facts).collect();
        let before = before.as_slice();
        let (b, a): (Vec<Option<usize>>, Vec<Option<usize>>) = before
            .iter()
            .zip(&now)
            .map(|(&b, &a)| match (b, a) {
                (Some(_), Some(_)) => (b, a),
                _ => (b.or(a), b.or(a)),
            })
            .unzip();
        let (mut before, mut after) = (self.state_of(&b), self.state_of(&a));
        // What was observed neither time holds what Sigma believes or was told, both times.
        let believed = self.planning_state();
        for (n, _) in self.vars.iter().zip(&b).filter(|(_, x)| x.is_none()) {
            if let Some(&x) = believed.get(&n.schema.name) {
                before.insert(n.schema.name.clone(), x);
                after.insert(n.schema.name.clone(), x);
            }
        }
        // What laws derive, or processes brought about, is not the action's doing (see
        // [`crate::world`]).
        if self.world.on {
            let dynamics = self.dynamics();
            dynamics.close(&mut before);
            dynamics.close(&mut after);
            for atom in self.world.observe(action, &before, &after) {
                if dynamics.derived(&atom) {
                    before.remove(&atom);
                    after.remove(&atom);
                } else {
                    match before.get(&atom) {
                        Some(&x) => after.insert(atom, x),
                        None => after.remove(&atom),
                    };
                }
            }
        }
        self.learn_blockers(action, &before, &after);
        self.learn_from_near_miss(action, &before, &after);
        let produced: BTreeSet<String> =
            self.produced.iter().filter_map(|&v| self.vars.get(v)).map(|n| n.schema.name.clone()).collect();
        self.schemas.observe_after_actions(action, &before, &after, &produced);
        // What it did joins the trace building blocks are found on (see [`crate::blocks`]).
        self.action_trace.push(action, before != after);
        // What changed now holds because of an action.
        for (v, (b, a)) in b.iter().zip(&a).enumerate() {
            if b != a {
                self.produced.insert(v);
            }
        }
    }

    /// Learns what stops actions (see [`ActionSchemas::blocked`]): `action` worked when
    /// something its schema says it does followed (anything at all, with no schema yet), and
    /// failed when its schema said it would work and nothing it does followed.
    fn learn_blockers(&mut self, action: &str, before: &State, after: &State) {
        let schema = self.usable_schemas().into_iter().find(|s| s.action == action);
        let happened = |f: &Fact| holds(after, f) && !holds(before, f);
        match schema {
            Some(s) if s.effects.iter().any(happened) => self.schemas.worked(action, before),
            Some(s) if s.applicable(before) => self.schemas.blocked(action, before),
            Some(_) => {}
            None if before != after => self.schemas.worked(action, before),
            None => {}
        }
    }

    /// Learning from a near miss, as Winston's arch learner does: `action` was expected to work
    /// by a general schema learned from one case, yet did nothing. Something about fixed
    /// objects that case had and this one lacks (the mail app was open then, by chance it
    /// seemed) is needed after all (see [`ActionSchemas::near_miss`]).
    fn learn_from_near_miss(&mut self, action: &str, before: &State, after: &State) {
        let Some((name, args)) = crate::lifted::split_call(action) else { return };
        let general = crate::lifted::generalize_with(self.schemas.iter(), |a| self.schemas.supported(a));
        // An action's own schema can know better than the general one: `cook(chili)` needs the
        // beans in the pot, which `cook(soup)` does not, so the general `cook(?1)` leaves it out.
        // When the action did nothing where the general preconditions held and its own did not,
        // its own preconditions are what planning uses for it from now on. Both have to rest on
        // more than one case: a general schema from one case is corrected below instead.
        if before == after && !self.own_preconditions.contains(action) {
            let own = self.schemas.get(action).filter(|s| !s.declared && s.successes >= 2 && !s.applicable(before));
            let general_held = general
                .iter()
                .filter(|g| {
                    g.name == name && g.arity == args.len() && g.groundings.len() >= crate::lifted::MIN_GROUNDINGS
                })
                .filter_map(|g| g.instantiate(action))
                .any(|i| i.applicable(before));
            if own.is_some() && general_held {
                self.own_preconditions.insert(action.to_string());
            }
        }
        let mut missing: Vec<(String, Vec<Fact>)> = Vec::new();
        for g in general.iter().filter(|g| g.name == name && g.arity == args.len()) {
            let ([source], None) = (g.groundings.as_slice(), &g.kind) else { continue };
            let Some(expected) = g.instantiate(action) else { continue };
            let happened = expected.effects.iter().any(|f| holds(after, f) && !holds(before, f));
            if happened || !expected.applicable(before) {
                continue;
            }
            let Some((s, own)) = self.schemas.get(source).zip(crate::lifted::split_call(source).map(|c| c.1)) else {
                continue;
            };
            let fixed =
                |atom: &str| crate::lifted::split_call(atom).is_none_or(|(_, a)| !a.iter().any(|x| own.contains(x)));
            let lacked = s.preconditions.iter().filter(|f| fixed(&f.0) && !holds(before, f)).cloned().collect();
            missing.push((source.clone(), lacked));
        }
        if missing.is_empty() {
            return;
        }
        let schemas = self.usable_schemas();
        let achievable = |f: &Fact| schemas.iter().any(|s| s.effects.contains(f));
        for (source, lacked) in missing {
            self.schemas.near_miss(&source, lacked, achievable);
        }
    }

    /// Remembers what held when the user's own request `action` was taken, to learn from it
    /// at the start of the next cycle.
    pub(crate) fn note_requested(&mut self, action: &str) {
        let before = self.snapshot();
        self.requested.push((action.to_string(), before));
    }

    /// Learns from the user's requested actions since the last cycle.
    pub(crate) fn learn_requested(&mut self) {
        for (action, before) in std::mem::take(&mut self.requested) {
            self.learn_action(&action, &before);
        }
    }

    /// The schemas usable now: actions this node has, not ruled out by a preference or an
    /// operator already being carried out, and decomposed operators as steps that achieve
    /// their completion goal.
    fn usable_schemas(&self) -> Vec<ActionSchema> {
        let now = crate::decision::Situation::new(self);
        let usable = |a: &str| {
            self.index.get(a).is_some_and(|&v| {
                self.vars[v].schema.role == PredicateRole::Action
                    && !self.operator_blocked(a)
                    && !self.preferences_over(&[(v, 1.0)], false, &now).ranked.is_empty()
            })
        };
        let mut out: Vec<ActionSchema> = self.schemas.iter().filter(|s| usable(&s.action)).cloned().collect();
        if !self.ground_schemas_only {
            self.add_general_schemas(&mut out, usable);
        }
        for (op, goal) in &self.decompositions {
            if usable(op) && !out.iter().any(|s| s.action == *op) {
                out.push(ActionSchema::new(op, &[], &[(goal, 1)]));
            }
        }
        // A learned skill costs what its steps cost, not one step's worth (see
        // [`crate::hierarchy`]).
        for s in out.iter_mut() {
            if let Some(c) = self.learned_skill_cost(&s.action) {
                s.extra_cost = c - 1.0 / s.reliability().max(0.05);
            }
        }
        // What stops an action has to be cleared first, when some action clears it.
        let blockers: Vec<Option<Fact>> = out
            .iter()
            .map(|s| {
                self.schemas.blocker(&s.action, |f| out.iter().any(|o| o.action != s.action && o.effects.contains(f)))
            })
            .collect();
        for (s, b) in out.iter_mut().zip(blockers) {
            if let Some(b) = b.filter(|b| !s.preconditions.iter().any(|p| p.0 == b.0)) {
                s.preconditions.push(b);
                s.preconditions.sort();
            }
        }
        // An effect that follows only where a fact holds is a step of its own, with that fact
        // as one more precondition (see [`crate::causes`]).
        let mut variants = Vec::new();
        for s in out.iter_mut().filter(|s| !s.declared) {
            let conditions = self.schemas.conditions(&s.action);
            if conditions.is_empty() {
                continue;
            }
            let mut by_condition: BTreeMap<&Fact, Vec<&Fact>> = BTreeMap::new();
            for (effect, condition) in &conditions {
                by_condition.entry(condition).or_default().push(effect);
            }
            for (condition, effects) in by_condition {
                if s.preconditions.iter().any(|p| p.0 == condition.0 && p.1 != condition.1) {
                    continue;
                }
                let mut v = s.clone();
                v.preconditions.push(condition.clone());
                v.preconditions.sort();
                v.preconditions.dedup();
                v.effects.retain(|f| !conditions.contains_key(f) || effects.contains(&f));
                variants.push(v);
            }
            s.effects.retain(|f| !conditions.contains_key(f));
        }
        // A step whose every effect has a condition is only taken where one holds.
        out.retain(|s| !s.effects.is_empty() || s.declared);
        out.extend(variants);
        out
    }

    /// Puts general schemas to use (see [`crate::lifted`]): the node's actions with no schema of
    /// their own get the general one with their arguments put in, and a learned schema takes
    /// the general preconditions, tested on more cases. Declared schemas stay as they are, and
    /// an instance whose facts are not all known predicates is left out.
    fn add_general_schemas(&self, out: &mut Vec<ActionSchema>, usable: impl Fn(&str) -> bool) {
        let general = crate::lifted::generalize_with(self.schemas.iter(), |a| self.schemas.supported(a));
        if general.is_empty() {
            return;
        }
        let state = self.planning_state();
        for var in &self.vars {
            let name = &var.schema.name;
            if var.schema.role != PredicateRole::Action || self.decompositions.contains_key(name) || !usable(name) {
                continue;
            }
            let Some((call, args)) = crate::lifted::split_call(name) else { continue };
            // Of the general schemas for this action, the most demanding one for this kind
            // of argument (the one for every kind when its kind is not known).
            let instance = general
                .iter()
                .filter(|g| g.name == call && g.arity == args.len())
                .filter_map(|g| {
                    let instance = g.instantiate(name)?;
                    let known =
                        instance.preconditions.iter().chain(&instance.effects).all(|(a, _)| self.index.contains_key(a));
                    let of_kind = match &g.kind {
                        None => true,
                        Some(k) => crate::lifted::instantiate_fact(k, &args).is_some_and(|f| holds(&state, &f)),
                    };
                    (known && of_kind).then_some(instance)
                })
                .max_by_key(|i| i.preconditions.len());
            let Some(instance) = instance else { continue };
            match out.iter_mut().find(|s| s.action == *name) {
                Some(own) if own.declared || self.own_preconditions.contains(name) => {}
                Some(own) => own.preconditions = instance.preconditions,
                None => out.push(instance),
            }
        }
    }

    /// Plans from the current working memory to a state where every fact of `goal` holds.
    pub fn plan_for(&self, goal: &[(&str, usize)]) -> Option<Plan> {
        let goal: Vec<Fact> = goal.iter().map(|(a, x)| (a.to_string(), *x)).collect();
        let dynamics = self.dynamics();
        let mut schemas = self.with_wait(self.usable_schemas(), &dynamics);
        self.add_building_blocks(&mut schemas);
        let refs: Vec<&ActionSchema> = schemas.iter().collect();
        let p = plan_search(
            &refs,
            &self.planning_state(),
            &goal,
            &BTreeSet::new(),
            &dynamics,
            self.heuristic,
            |s, state| self.step_allowed(&s.action, state),
        )?;
        crate::blocks::unfold(p, &refs).map(|(p, _)| p)
    }

    /// The building blocks Sigma has invented from what it keeps doing (see [`crate::blocks`]),
    /// most steps saved first.
    pub fn building_blocks(&self) -> Vec<crate::blocks::Block> {
        crate::blocks::mine(&self.action_trace, |a| self.schemas.get(a))
    }

    /// The actions building blocks are found on.
    pub fn action_trace(&self) -> &crate::blocks::ActionTrace {
        &self.action_trace
    }

    /// Takes over a stored action trace (on restore).
    pub fn load_action_trace(&mut self, trace: crate::blocks::ActionTrace) {
        self.action_trace = trace;
    }

    /// Steps of the plans made so far that came from building blocks.
    pub fn block_steps(&self) -> usize {
        self.block_steps
    }

    /// Adds a step for each grounding of each building block over `schemas` (see
    /// [`crate::blocks`]), unless blocks are off.
    fn add_building_blocks(&self, schemas: &mut Vec<ActionSchema>) {
        if self.building_blocks_off {
            return;
        }
        let blocks = self.building_blocks();
        let refs: Vec<&ActionSchema> = schemas.iter().collect();
        let steps: Vec<ActionSchema> = blocks.iter().flat_map(|b| crate::blocks::instances(b, &refs)).collect();
        schemas.extend(steps);
    }

    /// Whether no failure context rules `action` out in `state` (see [`crate::failures`]); for a
    /// building block's step, none of its actions.
    fn step_allowed(&self, action: &str, state: &State) -> bool {
        match crate::blocks::unfold_name(action) {
            Some(actions) => actions.iter().all(|a| self.step_allowed(a, state)),
            None => self.failures.ruling_out(&self.goal_stack, action, state).is_none(),
        }
    }

    /// Records a failure of `action`, taken for `goal` in `before`, when its schema says what
    /// it does, all it needs held, and none of what it does followed (see [`crate::failures`]).
    pub(crate) fn note_failure(&mut self, goal: usize, action: &str, before: &State) {
        let Some(schema) = self.schemas.get(action) else { return };
        // A learned schema seen to work once may only describe a coincidence.
        if !schema.declared && schema.successes < 2 {
            return;
        }
        let after = self.planning_state();
        if !schema.applicable(before) || schema.effects.iter().any(|f| holds(&after, f)) {
            return;
        }
        let mut when = schema.preconditions.clone();
        when.extend(schema.effects.iter().map(|(atom, _)| (atom.clone(), before.get(atom).copied().unwrap_or(0))));
        // What held that never did when an action of its kind worked (a pop-up in front) is
        // part of what the failure was: without it, the action is worth trying again.
        when.extend(self.schemas.unusual(action, before).into_iter().map(|a| (a, 1)));
        let goal = self.vars[goal].schema.name.clone();
        if let Some(c) = self.failures.record(&goal, action, when) {
            self.ruled_out.push(c);
        }
    }

    /// The plan being carried out, if any.
    pub fn active_plan(&self) -> Option<&Plan> {
        self.plan.as_ref().map(|p| &p.plan)
    }

    /// On a none impasse for `top`: the next step of the plan for it, planning (again) when
    /// there is none or its next step cannot be taken. `None` when no plan is found.
    pub(crate) fn plan_step(&mut self, top: usize) -> Option<usize> {
        if self.planning == Planning::Off {
            return None;
        }
        self.switch_plans(top);
        let mut state = self.planning_state();
        // A goal is reached when it is seen to hold, not when it is only believed to.
        if self.vars[top].evidence.is_none() {
            state.remove(&self.vars[top].schema.name);
        }
        let reusable = self.plan.as_ref().is_some_and(|p| {
            p.goal == top
                && !p.assuming
                && p.plan.steps.get(p.next).is_some_and(|s| {
                    s.preconditions.iter().all(|f| holds(&state, f)) && self.step_allowed(&s.action, &state)
                })
        });
        let planned = !reusable;
        if planned {
            let name = self.vars[top].schema.name.clone();
            let dynamics = self.dynamics();
            let mut schemas = self.with_wait(self.usable_schemas(), &dynamics);
            // A goal's own learned skill is no way to reach it.
            schemas.retain(|s| self.decompositions.get(&s.action) != Some(&name));
            self.add_building_blocks(&mut schemas);
            // The same search that failed last time would fail again.
            let attempt = (top, state.clone(), schemas.clone(), self.failures.contexts().to_vec());
            if self.plan_failed.as_ref() == Some(&attempt) {
                self.plan = None;
                return None;
            }
            let refs: Vec<&ActionSchema> = schemas.iter().collect();
            let goal = [(name.clone(), 1)];
            let plan = |state: &State, goal: &[Fact]| {
                plan_search(&refs, state, goal, &BTreeSet::new(), &dynamics, self.heuristic, |s, at| {
                    self.step_allowed(&s.action, at)
                })
                .filter(|p| !p.steps.is_empty())
            };
            // The other goals Sigma was given are planned for too, so that steps toward them
            // are taken while this one waits on something (the toaster put on while the kettle
            // heats); when no plan reaches them all within bounds, this goal alone.
            let mut joint_state = state.clone();
            let joint = self.joint_goal(top, &mut joint_state);
            let together = (joint.len() > 1).then(|| plan(&joint_state, &joint)).flatten();
            let interleaved = together.is_some();
            let known = together.or_else(|| plan(&state, &goal));
            let assuming = known.is_none();
            let found = known.or_else(|| {
                // Nothing known leads there: perhaps something out of view does, so plan to go
                // and find out; first where Sigma has not looked lately, then anywhere.
                [false, true].into_iter().find_map(|recent_too| {
                    let unknown = self.unknown_atoms(recent_too);
                    if unknown.is_empty() {
                        return None;
                    }
                    plan_search(&refs, &state, &goal, &unknown, &dynamics, self.heuristic, |s, at| {
                        self.step_allowed(&s.action, at)
                    })
                    .filter(|p| !p.steps.is_empty())
                })
            });
            self.plan_failed = if found.is_none() { Some(attempt) } else { None };
            // A building block's step is carried out as the actions it stands for.
            let found = found.and_then(|p| crate::blocks::unfold(p, &refs));
            let found = found.map(|(p, n)| {
                self.block_steps += n;
                p
            });
            // A plan for the same goal that was cut short keeps the steps taken so far, which
            // still count towards its chunks.
            let taken = match self.plan.take() {
                Some(p) if p.goal == top => p.taken,
                _ => Vec::new(),
            };
            let found = found?;
            let serves = if interleaved { serving(&found, &goal[0], &dynamics) } else { vec![true; found.steps.len()] };
            self.plan = Some(ActivePlan { goal: top, plan: found, next: 0, taken, assuming, serves });
        }
        let p = self.plan.as_ref().expect("a plan");
        let step = p.plan.steps[p.next].clone();
        let Some(&action) = self.index.get(&step.action) else {
            self.plan = None;
            return None;
        };
        // The facts the step is taken in: its preconditions and what its effects change, as
        // they hold now (only observed ones; the goal is the chunk's own first condition).
        let mut conditions: Vec<(usize, usize)> = Vec::new();
        for (atom, _) in step.preconditions.iter().chain(&step.effects) {
            if let Some(&v) = self.index.get(atom) {
                if let Some(x) = self.vars[v].evidence {
                    if v != top && !conditions.iter().any(|c| c.0 == v) {
                        conditions.push((v, x));
                    }
                }
            }
        }
        let root = self.goal_stack.first().and_then(|g| self.index.get(g)).copied().unwrap_or(top);
        let p = self.plan.as_mut().expect("a plan");
        // Letting time pass is no rule to learn: it is what the plan needed then. Nor is a
        // step toward another goal a way to reach this one.
        if step.action != crate::world::WAIT && p.serves.get(p.next).copied().unwrap_or(true) {
            p.taken.push(Taken { root, conditions, action });
        }
        p.next += 1;
        self.plan_report = Some(PlanReport {
            goal: self.vars[top].schema.name.clone(),
            steps: p.plan.steps.iter().map(|s| s.action.clone()).collect(),
            step: p.next - 1,
            planned,
        });
        Some(action)
    }

    /// Trying something new, when no plan reaches `top` even assuming what is out of view: a
    /// step toward it is blocked by a fact no known action achieves (the door to the garage is
    /// not unlocked), so Sigma gets to where that step's other needs hold (the hall) and tries
    /// an action it has never taken that is about the same things (`unlock(hall,garage)`).
    /// Before trying it, Sigma brings those things as far along as known actions bring them
    /// (see [`prepare_step`]). Each untried action is tried once in a given state; what it did is learned as any
    /// action is, and the next cycle plans with it. An action that needs the user's
    /// confirmation is never tried this way. `None` when there is nothing to try.
    pub(crate) fn explore_step(&mut self, top: usize) -> Option<usize> {
        if self.planning == Planning::Off || !self.explore {
            return None;
        }
        let name = self.vars[top].schema.name.clone();
        let state = self.planning_state();
        let schemas = self.usable_schemas();
        let refs: Vec<&ActionSchema> = schemas.iter().collect();
        let (blocked, context) = blocked_fact(&refs, &state, &(name, 1), &self.dynamics())?;
        let (_, wanted) = crate::lifted::split_call(&blocked.0)?;
        if !context.iter().all(|f| holds(&state, f)) {
            // First get to where the blocked step's other needs hold.
            let p = plan_where(&refs, &state, &context, |s, at| self.step_allowed(&s.action, at))?;
            return p.steps.first().and_then(|s| self.index.get(&s.action)).copied();
        }
        let known: BTreeSet<&str> = schemas.iter().map(|s| s.action.as_str()).collect();
        // What holds about an action's own arguments: trying it again is only worth it once
        // that has changed (the keys are in hand now), not when a clock ticked.
        let about = |action: &str| -> State {
            let args = crate::lifted::split_call(action).map(|c| c.1).unwrap_or_default();
            state
                .iter()
                .filter(|(atom, _)| {
                    crate::lifted::split_call(atom).is_some_and(|(_, own)| own.iter().any(|a| args.contains(a)))
                        || crate::lifted::split_call(atom).is_none_or(|(_, own)| own.len() == 1)
                })
                .map(|(a, x)| (a.clone(), *x))
                .collect()
        };
        let fresh = self.vars.iter().enumerate().find(|(_, n)| {
            let a = n.schema.name.as_str();
            n.schema.role == PredicateRole::Action
                && !known.contains(a)
                && !self.needs_confirmation(a)
                && !self.operator_blocked(a)
                && crate::lifted::split_call(a).is_some_and(|(_, args)| wanted.iter().all(|w| args.contains(w)))
                && !self.explored.contains(&(a.to_string(), about(a)))
        });
        let (v, n) = fresh?;
        // First bring its arguments as far along as known actions can (the memo saved, as
        // it is before it is printed): a new action on a thing most likely needs what other
        // actions on it need.
        if let Some(step) = prepare_step(&refs, &state, &n.schema.name, |s, at| self.step_allowed(&s.action, at)) {
            return self.index.get(&step).copied();
        }
        let tried = (n.schema.name.clone(), about(&n.schema.name));
        self.explored.insert(tried);
        Some(v)
    }

    /// The facts a plan for `top` reaches: `top`, and, when `top` is one of the goals Sigma was
    /// given (not a subgoal of one, nor the goal of an operator under way), every other such
    /// goal still open, nearest the top of the stack first. Each is taken out of `state` when
    /// it is only believed to hold, as `top` is.
    fn joint_goal(&self, top: usize, state: &mut State) -> Vec<Fact> {
        let mut goal = vec![(self.vars[top].schema.name.clone(), 1)];
        let given = |v: usize| {
            let name = &self.vars[v].schema.name;
            self.vars[v].schema.role != PredicateRole::Subgoal && !self.operator_stack.iter().any(|f| f.goal == *name)
        };
        if !given(top) {
            return goal;
        }
        for g in self.goal_stack.iter().rev() {
            let Some(&v) = self.index.get(g) else { continue };
            if v == top || !given(v) || self.satisfied(v) {
                continue;
            }
            if self.vars[v].evidence.is_none() {
                state.remove(g);
            }
            goal.push((g.clone(), 1));
        }
        goal
    }

    /// Planning for `top`: sets the plan of another goal aside while that goal is still
    /// stacked (a step's own goal is being worked on), and takes up `top`'s plan if it was set
    /// aside.
    fn switch_plans(&mut self, top: usize) {
        if self.plan.as_ref().is_some_and(|p| p.goal == top) {
            return;
        }
        let resumed = self.suspended_plans.iter().position(|p| p.goal == top).map(|i| self.suspended_plans.remove(i));
        if let Some(current) = self.plan.take() {
            if self.goal_stack.contains(&self.vars[current.goal].schema.name) {
                if self.suspended_plans.len() >= crate::operators::MAX_OPERATOR_DEPTH {
                    self.suspended_plans.remove(0);
                }
                self.suspended_plans.push(current);
            }
        }
        self.plan = resumed;
    }

    /// Ends the plan whose goal was achieved, compiling each step taken into a chunk and
    /// learning a skill from the steps (see [`crate::hierarchy`]), or drops one whose goal left
    /// the stack unachieved. Returns the chunks (signed and queued for compiling when
    /// `chunk_author` is set) and the skills learned.
    pub(crate) fn settle_plan(&mut self) -> (Vec<Skill>, Vec<String>) {
        let stacked = |e: &Self, g: usize| e.goal_stack.contains(&e.vars[g].schema.name);
        let suspended = std::mem::take(&mut self.suspended_plans);
        self.suspended_plans = suspended.into_iter().filter(|p| stacked(self, p.goal)).collect();
        let Some(p) = self.plan.as_ref() else { return (Vec::new(), Vec::new()) };
        if !self.satisfied(p.goal) {
            if !stacked(self, p.goal) {
                self.plan = None;
            }
            return (Vec::new(), Vec::new());
        }
        let p = self.plan.take().expect("a plan");
        let actions: Vec<String> = p.taken.iter().map(|t| self.vars[t.action].schema.name.clone()).collect();
        let learned: Vec<String> = self.learn_skill_from_plan(p.goal, &actions).into_iter().collect();
        let mut chunks: Vec<Skill> = Vec::new();
        for t in &p.taken {
            if t.conditions.len() > crate::substate::MAX_TRACED_CONDITIONS {
                continue;
            }
            let Some(mut c) = self.rule_chunk(p.goal, t.root, &t.conditions, t.action) else { continue };
            if chunks.iter().any(|x| x.skill_name == c.skill_name) {
                continue;
            }
            if let Some(author) = &self.chunk_author {
                c.version = self.export_skill(&c.skill_name).map_or(1, |s| s.version + 1);
                author.sign(&mut c);
                self.pending_chunks.push(c.clone());
            }
            chunks.push(c);
        }
        (chunks, learned)
    }
}
