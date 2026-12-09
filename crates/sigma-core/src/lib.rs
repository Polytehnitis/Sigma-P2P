//! sigma-core: a clean-room, declarative factor-graph cognitive engine.
//!
//! Skills are signed factor tables over typed predicates. Nothing in a skill is ever
//! executed: the engine runs sum-product message passing and *selects* one of the
//! node's own primitive actions (`PredicateRole::Action`).
//!
//! Truth convention: value `1` means "true" for a binary predicate. A `Goal` on the goal
//! stack is clamped to `1` (desired). A `Subgoal` names a state the goal needs; it is
//! satisfied once working memory holds it `1`, and until then it is assumed `0`
//! (closed world) when choosing an action.

pub mod actions;
pub mod activation;
pub mod appraisal;
pub mod autonomy;
pub mod blocks;
pub mod categorize;
pub mod causes;
pub mod code;
pub mod commonsense;
pub mod console;
pub mod conversation;
pub mod crypto;
pub mod decision;
pub mod demos;
pub mod desktop;
pub mod docs;
mod exact;
pub mod explain;
pub mod failures;
pub mod field;
pub mod files;
pub mod folders;
pub mod forgetting;
pub mod generalize;
#[cfg(feature = "gpu")]
pub mod gpu;
/// Without the `gpu` feature there is no GPU backend; see the feature's `gpu` module.
#[cfg(not(feature = "gpu"))]
pub mod gpu {
    /// Always `false`: built without the `gpu` feature.
    pub fn available() -> bool {
        false
    }
    /// Always 0: built without the `gpu` feature.
    pub fn sweeps() -> usize {
        0
    }
}
pub mod graph_memory;
pub mod hierarchy;
pub mod inspect;
pub mod knowledge;
pub mod language;
pub mod lifted;
pub mod map;
pub mod memory;
pub mod mind;
pub mod neural;
pub mod opencyc;
pub mod operators;
pub mod owl;
pub mod parametric;
pub mod parse;
pub mod particles;
pub mod planner;
pub mod plm;
pub mod procedures;
pub mod program;
pub mod rephrase;
pub mod rosie;
pub mod routines;
pub mod soar_rules;
pub mod storage;
pub mod substate;
pub mod svs;
pub mod sync;
pub mod told;
pub mod told_plans;
pub mod web;
pub mod wordnet;
pub mod world;

use ndarray::{ArrayD, Dimension, IxDyn};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

pub use actions::{
    ActionManifest, ActionSpec, ConfirmationGate, PendingAction, Undone, ACTION_FAILED_REWARD, ACTION_WORKED_REWARD,
};
pub use crypto::NodeIdentity;
pub use decision::{Preference, PreferenceKind, Selection};
pub use desktop::DesktopAction;
pub use graph_memory::{ActionModel, LearnedModels};
pub use language::{Intent, Interpretation, PhraseBook, Route};
pub use map::MapEstimate;
pub use memory::{Episode, EpisodeQuery, EpisodeRecall, EpisodicMemory, SemanticMemory, SemanticRecall};
pub use mind::{Appraisal, Emotion, MindModel, OtherAgent};
pub use planner::{ActionSchema, ActionSchemas, Plan, PlanReport, PlanStep, Planning};
pub use plm::Plm;
pub use program::{
    Conditional, Extensions, Flags, Function, Pattern, PatternKind, Piece, PredicateDef, PredicateOptions, Program,
    Skill, SkillBody, Term, TypeDef, TypeKind, ValueMap,
};
pub use storage::FactorStore;
pub use substate::Substate;
pub use sync::{SyncReport, SyncState, SyncSummary};

/// Predicate options and flags set with [`SigmaEngine::set_predicate_options`],
/// [`SigmaEngine::set_replace`] and [`SigmaEngine::set_vector`].
#[derive(Clone, Debug, Default)]
struct ManualOptions {
    options: HashMap<String, PredicateOptions>,
    replace: HashSet<String>,
    vector: HashSet<String>,
}

/// The predicate options and flags a skill's extensions carry (v3 and v4 skills).
fn skill_extensions(skill: &Skill) -> (&[(String, PredicateOptions)], Option<&Flags>) {
    match &skill.body {
        SkillBody::Extended(_, x) => (&x.predicate_options, None),
        SkillBody::Flagged(_, x, f) => (&x.predicate_options, Some(f)),
        SkillBody::Table { .. } | SkillBody::Program(_) => (&[], None),
    }
}

/// Largest factor value a skill may carry.
pub const MAX_FACTOR_VALUE: f32 = 100.0;
/// Largest factor table a skill may carry (entries).
pub const MAX_TABLE_LEN: usize = 1 << 16;
/// Posterior above which an unsatisfied subgoal is pushed onto the goal stack.
pub const SUBGOAL_PROMOTION: f32 = 0.65;
/// Authors and skills below this score are quarantined.
pub const QUARANTINE: f32 = 0.25;
const DEMO_WEIGHT: f32 = 10.0;
const MIN_WEIGHT: f32 = 1e-3;
/// Message passing runs to quiescence (largest message change below `BP_TOLERANCE`),
/// for at most `BP_ITERS` sweeps.
pub(crate) const BP_ITERS: usize = 50;
const BP_TOLERANCE: f32 = 1e-5;
/// Candidate actions whose posteriors differ by less than this are tied.
pub const TIE_MARGIN: f32 = 0.02;

/// How messages summarize out the other variables of a factor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Inference {
    /// Sum-product: beliefs are marginal probabilities (the default).
    #[default]
    SumProduct,
    /// Max-product: beliefs are max-marginals, the probability of the best joint assignment
    /// that gives the variable each value, so their argmaxes form a MAP estimate.
    MaxProduct,
    /// Variational message passing (mean field), as PySigma declares: a factor sends each
    /// variable `exp(E_q[log f])`, the expectation over the other variables' current beliefs,
    /// so beliefs are a fully factorized approximation that minimizes `KL(q || p)`. Runs on
    /// the region grid.
    VariationalMessagePassing,
    /// Expectation propagation with a Gaussian family for continuous variables, as PySigma
    /// declares: a factor's message into a continuous variable is the moment-matched Gaussian
    /// of the tilted belief (cavity times the exact message) divided by the cavity. Discrete
    /// variables get sum-product messages (EP with a categorical family). Runs on the region
    /// grid.
    ExpectationPropagation,
}

impl Inference {
    /// Whether this kind of inference runs on the region grid or the exact piecewise-linear
    /// path only (not on particles).
    pub fn grid_only(self) -> bool {
        matches!(self, Inference::VariationalMessagePassing | Inference::ExpectationPropagation)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PredicateRole {
    Context,
    Goal,
    Subgoal,
    Action,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicateSchema {
    pub name: String,
    pub domain_size: usize,
    pub role: PredicateRole,
}

impl PredicateSchema {
    /// A boolean predicate (`domain_size == 2`).
    pub fn binary(name: &str, role: PredicateRole) -> Self {
        Self { name: name.into(), domain_size: 2, role }
    }
}

/// A purely declarative skill: a signed factor table over typed predicates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkillPackage {
    pub skill_name: String,
    pub version: u64,
    pub author_pubkey: [u8; 32],
    pub signature: Vec<u8>,
    pub predicates: Vec<PredicateSchema>,
    pub factor_shape: Vec<usize>,
    pub factor_values: Vec<f32>,
}

impl SkillPackage {
    /// Structural, numerical and cryptographic checks. Must pass before compilation.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.predicates.is_empty() || self.factor_shape.len() != self.predicates.len() {
            return Err("factor rank does not match predicate count");
        }
        let len = self
            .factor_shape
            .iter()
            .try_fold(1usize, |acc, &d| if d < 2 { None } else { acc.checked_mul(d) })
            .filter(|&n| n <= MAX_TABLE_LEN)
            .ok_or("invalid or oversized factor shape")?;
        if len != self.factor_values.len() {
            return Err("factor length does not match shape");
        }
        if self.predicates.iter().zip(&self.factor_shape).any(|(p, &d)| p.domain_size != d) {
            return Err("factor shape does not match predicate domains");
        }
        let names: HashSet<_> = self.predicates.iter().map(|p| &p.name).collect();
        if names.len() != self.predicates.len() {
            return Err("duplicate predicate");
        }
        if self
            .predicates
            .iter()
            .any(|p| graph_memory::internal(&p.name) && appraisal::appraisal_schema(&p.name).as_ref() != Some(p))
        {
            return Err("reserved predicate name");
        }
        if !self.factor_values.iter().all(|v| v.is_finite() && (0.0..=MAX_FACTOR_VALUE).contains(v)) {
            return Err("factor value out of bounds");
        }
        NodeIdentity::verify_skill_signature(self)
    }

    /// Sorted predicate names, the key peers match impasse queries against.
    pub fn signature_key(&self) -> String {
        let mut names: Vec<&str> = self.predicates.iter().map(|p| p.name.as_str()).collect();
        names.sort_unstable();
        names.join(",")
    }
}

#[derive(Clone, Debug)]
pub struct VariableNode {
    pub schema: PredicateSchema,
    pub evidence: Option<usize>,
    /// `[lo, hi)` for a continuous value, split into `domain_size` equal regions.
    pub range: Option<(f32, f32)>,
}

/// One (ground) factor. A v1 skill compiles to one; a v2 skill to one per conditional binding.
#[derive(Clone, Debug)]
pub struct FactorNode {
    pub skill: Arc<Skill>,
    pub vars: Vec<usize>,
    /// Message direction of each slot (v1 factors are all `Condact`).
    pub kinds: Vec<PatternKind>,
    pub table: ArrayD<f32>,
    /// Where `table` sits in the skill's flat weights. Factors grounded from the same
    /// conditional slice share it, so their learned tables are kept equal.
    pub offset: usize,
    pub author_pubkey: [u8; 32],
    pub utility_score: f32,
    /// Gradient learning may change this factor (v1: always; v2: per conditional).
    pub learnable: bool,
    /// Slot the table is a conditional distribution over (see `Conditional::normal`).
    pub normal: Option<usize>,
    /// Analytic (piecewise-linear or Gaussian) form, evaluated at particle points.
    pub analytic: Option<Arc<program::Analytic>>,
    /// Compiled from a memory or a learned model (see [`graph_memory`]), not from a skill.
    pub memory: bool,
    /// Where each table entry (row-major) sits in the skill's flat weights, when the entries
    /// are not one contiguous run from `offset` (a pattern padded by an affine transform).
    pub layout: Option<Arc<Vec<usize>>>,
}

impl FactorNode {
    /// Position of table entry `i` (row-major) in the skill's flat weights.
    pub fn weight_index(&self, i: usize) -> usize {
        match &self.layout {
            Some(l) => l[i],
            None => self.offset + i,
        }
    }
}

/// A broken chain: `missing_predicate` (reached from `goal`) has no skill linking it to an action.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImpasseEvent {
    pub goal: String,
    pub missing_predicate: String,
    pub role: PredicateRole,
}

impl ImpasseEvent {
    /// Whether `skill` answers this impasse and nothing else, so it may be accepted from an
    /// untrusted peer while the impasse is open. It must mention the missing predicate (with
    /// the impasse's role); its only goals may be the impasse's goal and missing predicate;
    /// and every one of its factors must hang off the missing predicate through the skill's
    /// own subgoals (context and action predicates end a chain, they do not link one). So a
    /// skill cannot carry unrelated goals or rules for other situations along with the answer.
    pub fn admits(&self, skill: &Skill) -> Result<(), &'static str> {
        let base = |name: &str| name.split('(').next().unwrap_or(name).to_string();
        let (goal, missing) = (base(&self.goal), base(&self.missing_predicate));
        // Each factor's predicates (by name) and every predicate's role.
        let (factors, roles): (Vec<Vec<String>>, HashMap<String, PredicateRole>) = match &skill.body {
            SkillBody::Table { predicates, .. } => (
                vec![predicates.iter().map(|p| base(&p.name)).collect()],
                predicates.iter().map(|p| (base(&p.name), p.role)).collect(),
            ),
            SkillBody::Program(p) | SkillBody::Extended(p, _) | SkillBody::Flagged(p, _, _) => (
                p.conditionals.iter().map(|c| c.patterns.iter().map(|pat| pat.predicate.clone()).collect()).collect(),
                p.predicates.iter().map(|d| (d.name.clone(), d.role)).collect(),
            ),
        };
        if roles.get(&missing) != Some(&self.role) {
            return Err("skill does not answer the impasse");
        }
        if roles.iter().any(|(name, role)| *role == PredicateRole::Goal && *name != goal && *name != missing) {
            return Err("skill carries goals beyond the impasse");
        }
        // Walk from the missing predicate (and the goal) through subgoals.
        let mut reached = vec![false; factors.len()];
        let mut frontier: Vec<String> = vec![missing.clone(), goal.clone()];
        let mut seen: HashSet<String> = frontier.iter().cloned().collect();
        while let Some(p) = frontier.pop() {
            for (i, f) in factors.iter().enumerate() {
                if reached[i] || !f.contains(&p) {
                    continue;
                }
                reached[i] = true;
                for q in f {
                    let links = matches!(roles.get(q), Some(PredicateRole::Subgoal | PredicateRole::Goal));
                    if links && seen.insert(q.clone()) {
                        frontier.push(q.clone());
                    }
                }
            }
        }
        if reached.iter().any(|r| !r) {
            return Err("skill carries rules unrelated to the impasse");
        }
        let used: HashSet<&String> = factors.iter().flatten().collect();
        if roles.keys().any(|name| !used.contains(name)) {
            return Err("skill declares predicates it does not use");
        }
        Ok(())
    }
}

/// Sigma's decision impasses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImpasseKind {
    /// No candidate action for the deepest open (sub)goal.
    None,
    /// Several candidates that the available knowledge does not tell apart.
    Tie,
    /// The same action was selected again while working memory did not change.
    NoChange,
    /// The best candidate is both strongly supported and strongly opposed by different
    /// factors (Sigma's operator that is both accepted and rejected).
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionImpasse {
    pub kind: ImpasseKind,
    /// The (sub)goal on top of the stack when the impasse arose.
    pub goal: String,
    pub candidates: Vec<String>,
    /// True when reasoning in a substate (or, for a none impasse, episodic recall) settled it.
    pub resolved: bool,
    /// Consecutive cycles this kind of impasse has persisted.
    pub cycles: u32,
}

#[derive(Clone, Debug, Default)]
pub struct CycleOutcome {
    pub goal_stack: Vec<String>,
    pub selected_action: Option<String>,
    /// Posterior distribution of every predicate.
    pub beliefs: Vec<(String, Vec<f32>)>,
    /// `(skill_name, author_pubkey)` of every factor in the active chain.
    pub provenance: Vec<(String, [u8; 32])>,
    /// Structural impasse (missing skill), broadcast to peers.
    pub impasse: Option<ImpasseEvent>,
    /// Decision impasse (none, tie, conflict or no-change) from this cycle's decision phase.
    pub decision_impasse: Option<DecisionImpasse>,
    /// The substate that reasoned about this cycle's impasse: settled (with its `result`) or
    /// still open on the state stack (see `SigmaEngine::substates`).
    pub substate: Option<Substate>,
    pub appraisal: Appraisal,
    /// Skills that took part in elaboration, when an attention budget is set.
    pub attended_skills: Vec<String>,
    /// The selected action needs the user's confirmation: it is held here instead of
    /// entering the motor buffer (see [`ConfirmationGate`]).
    pub awaiting_confirmation: Option<PendingAction>,
    /// The chunk a substate's result was compiled into this cycle (see [`SigmaEngine::chunk`]):
    /// signed and compiled when `chunk_author` is set, else unsigned, for the host to adopt
    /// with [`SigmaEngine::learn_chunk`].
    pub chunk: Option<Skill>,
    /// The operator distribution of this cycle's decision: each candidate action, after
    /// preferences, with its selection probability under the selection policy.
    pub operators: Vec<(String, f32)>,
    /// Working memory that action patterns replaced at the end of the cycle (predicates with
    /// Sigma's `replace` option), as `(atom, value)`.
    pub replaced: Vec<(String, usize)>,
    /// Working memory forgotten at the start of the cycle, its activation too low (see
    /// [`forgetting`]).
    pub forgotten: Vec<String>,
    /// Decomposed operators being carried out in substates, outermost first (see
    /// [`operators`]). A selected decomposed operator opens one instead of entering the motor
    /// buffer.
    pub operator_stack: Vec<operators::OperatorFrame>,
    /// Decomposed operators applied at the start of this cycle (their goal was achieved).
    pub completed_operators: Vec<String>,
    /// What planning did this cycle, when a none impasse was settled by a plan (see
    /// [`planner`]).
    pub plan: Option<planner::PlanReport>,
    /// Chunks compiled from a plan whose goal was achieved this cycle, one per step taken
    /// (signed and compiled at the start of the next cycle when `chunk_author` is set).
    pub plan_chunks: Vec<Skill>,
    /// Actions that failed often enough for a goal this cycle that they are no longer tried
    /// for it in such a situation (see [`failures`]).
    pub ruled_out: Vec<failures::FailureContext>,
    /// Skills learned (or improved) this cycle from a solved plan (see [`hierarchy`]).
    pub learned_skills: Vec<String>,
    /// What changed unexpectedly since the last cycle, why, and the goals it made (see
    /// [`autonomy`]).
    pub discrepancies: Vec<autonomy::Discrepancy>,
}

/// A particle message over a continuous predicate: weighted samples of its value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Particles {
    pub values: Vec<f32>,
    pub weights: Vec<f32>,
}

impl Particles {
    pub fn mean(&self) -> f32 {
        let z: f32 = self.weights.iter().sum();
        self.values.iter().zip(&self.weights).map(|(x, w)| x * w).sum::<f32>() / z
    }
}

/// Factors and marginals of the last decision, kept for reinforcement.
#[derive(Debug, Default)]
struct Trace {
    factors: Vec<usize>,
    marginals: Vec<Vec<f32>>,
}

/// What the previous decision saw, for no-change detection.
#[derive(Debug)]
struct LastDecision {
    action: Option<usize>,
    wm: Vec<Option<usize>>,
    goals: Vec<String>,
    impasse: Option<(ImpasseKind, u32)>,
    /// The state the action was chosen in, and its features, for backing up its utility.
    state: String,
    features: Vec<String>,
    /// The (sub)goal the decision was for.
    goal: Option<usize>,
}

#[derive(Debug, Default)]
pub struct SigmaEngine {
    vars: Vec<VariableNode>,
    index: HashMap<String, usize>,
    factors: Vec<FactorNode>,
    skills: Vec<Arc<Skill>>,
    /// Initial flat weights of each skill.
    initial: HashMap<String, Vec<f32>>,
    pub goal_stack: Vec<String>,
    /// Goals reached while others on the stack were still open: watched, and opened again when
    /// they are seen undone (bringing another app to the front hid the one that had to be).
    reached: Vec<String>,
    trace: Option<Trace>,
    last: Option<LastDecision>,
    /// Perception buffer: soft evidence that lasts one decision cycle.
    percepts: HashMap<usize, Vec<f32>>,
    /// Motor buffer: selected actions not yet taken by an actuator.
    motor: Vec<String>,
    pub episodic: EpisodicMemory,
    pub semantic: SemanticMemory,
    /// Most factors that may take part in one cycle's elaboration (`None`: all).
    pub attention_budget: Option<usize>,
    attended: Option<Vec<bool>>,
    /// Last cycle's beliefs, the predictions this cycle's observations are appraised against.
    prediction: Vec<Vec<f32>>,
    last_reward: f32,
    /// The last cycle's appraisal.
    pub appraisal: Appraisal,
    /// Particles per continuous variable for particle-based message passing (`None`: messages
    /// over continuous variables stay piecewise-constant over regions).
    pub particle_count: Option<usize>,
    /// Seed for particle sampling, so inference is reproducible for a given state.
    pub particle_seed: u64,
    /// Solve continuous variables on the fixed region grid (functions tabulated at region
    /// midpoints) instead of exactly with piecewise-linear functions (the default; see
    /// [`plm`]). Particles, when `particle_count` is set, take precedence over both.
    pub tabulate_continuous: bool,
    /// Exact values behind continuous evidence (`set_value`).
    exact: HashMap<usize, f32>,
    /// Particle messages in the perception buffer.
    particle_percepts: HashMap<usize, Particles>,
    /// Actions without an [`ActionSpec`] need confirmation too (default: only actions
    /// marked `irreversible` do).
    pub confirm_unlisted_actions: bool,
    /// Action specs, the undo stack and the action awaiting confirmation.
    safety: actions::ActionSafety,
    /// The state stack below the top state: substates still reasoning about an impasse.
    substates: Vec<Substate>,
    /// Learned action and reward models (compiled into the graph each cycle).
    pub models: LearnedModels,
    /// The concepts `@Category` ranges over, in slot order.
    category_names: Vec<String>,
    /// Chunking: when set, what a substate concludes is compiled at once into a rule signed
    /// by this identity (see [`SigmaEngine::chunk`]).
    pub chunk_author: Option<NodeIdentity>,
    /// Signed chunks waiting to be compiled at the start of the next cycle.
    pending_chunks: Vec<Skill>,
    /// How an operator is selected from the operator distribution.
    pub selection: Selection,
    /// Seed of sampled selections, so a run is reproducible.
    pub selection_seed: u64,
    /// Sampled selections so far (varies the sample from one decision to the next).
    decisions: u64,
    /// Preferences over operators (see [`decision`]).
    pub preferences: Vec<Preference>,
    /// Predicate options, by predicate name (see [`PredicateOptions`]): those set directly
    /// (`manual`) and those the compiled skills' extensions carry.
    options: HashMap<String, PredicateOptions>,
    /// Options and flags set directly rather than by a skill: they stay when skills come and go.
    manual: ManualOptions,
    /// Evidence of multi-valued predicates: the set of values that hold.
    multi: HashMap<usize, Vec<usize>>,
    /// Sum-product (marginals) or max-product (MAP) message passing.
    pub inference: Inference,
    /// Threads that compute factor messages in parallel within a sweep: 0 (the default) uses
    /// the machine's cores less one (kept for the app's interface), up to 8; 1 stays on the
    /// calling thread. Small graphs always stay on one thread. Results are the same either way:
    /// each factor's messages depend only on the previous sweep.
    pub threads: usize,
    /// Compute sum-product and max-product grid messages on the GPU (cargo feature `gpu`; see
    /// [`gpu`]). Falls back to the CPU when the feature is off, no adapter is found or the
    /// graph or inference mode is not supported there.
    pub gpu: bool,
    /// Soft evidence on the appraisal predicates from the last cycle's appraisal.
    appraisal_priors: HashMap<usize, Vec<f32>>,
    /// Closed-world atoms whose default (0) is not assumed: withheld while a substate replays
    /// its reasoning to find what its result depends on (see [`substate`]).
    open_world: HashSet<usize>,
    /// Predicates (by name) whose working memory action patterns replace each cycle.
    replace: HashSet<String>,
    /// Vector predicates (by name): beliefs normalized to unit length.
    vector: HashSet<String>,
    /// Transitions lived, for structure learning (see [`generalize`]).
    experience: VecDeque<generalize::Experience>,
    /// Transitions since the last structure-learning pass.
    since_structure: usize,
    /// Unsupervised category learning: every cycle, the context working memory holds is
    /// categorized into the semantic memory's concepts, or starts a new one (see
    /// [`SemanticMemory::discover`]).
    pub discover_categories: bool,
    /// Turns off automatic structure learning of transition parents and perception models
    /// (it still runs on demand with [`SigmaEngine::learn_model_structure`]).
    pub fixed_structure: bool,
    /// Installed knowledge bases (see [`knowledge`]).
    knowledge: Vec<Arc<knowledge::KnowledgeBase>>,
    /// Atoms of installed knowledge: long-term facts, for which no models are learned.
    knowledge_atoms: HashSet<String>,
    /// Factors of installed knowledge that no stacked goal reaches, left out of message passing
    /// during a decision cycle (see [`SigmaEngine::idle_knowledge_mask`]).
    idle: Option<Vec<bool>>,
    /// Forgetting of working memory by activation (see [`forgetting`]); off when `None`.
    pub forgetting: Option<forgetting::Forgetting>,
    /// Cycles counted for working-memory activation, and each element's recent uses.
    wm_cycle: u64,
    wm_uses: HashMap<usize, VecDeque<u64>>,
    /// How chunks choose their conditions (see [`substate::Chunking`]).
    pub chunking: substate::Chunking,
    /// The last settled substate's trace: (goal, action, the facts its result depends on).
    chunk_trace: Option<(usize, usize, Option<Vec<usize>>)>,
    /// Actions carried out by substates: action -> completion goal (see [`operators`]).
    decompositions: HashMap<String, String>,
    /// Decomposed operators being carried out, outermost first.
    operator_stack: Vec<operators::OperatorFrame>,
    /// Eligibility-trace decay λ of utility learning (Soar-RL's `trace-decay-rate`): 0, the
    /// default, backs up only the last decision; 1 shares each error with every earlier one,
    /// discounted.
    pub td_lambda: f32,
    /// Decisions still eligible for credit (see [`generalize::Eligibility`]).
    eligibility: Vec<generalize::Eligibility>,
    /// Activation of knowledge identifiers, which orders retrievals (see [`activation`]).
    pub activation: activation::Activation,
    /// Imported OWL ontologies (see [`owl`]), whose knowledge bases are in `knowledge`.
    ontologies: Vec<Arc<owl::InstalledOntology>>,
    /// What the user told Sigma in plain English, and what follows from it (see [`told`]).
    told: told::ToldKb,
    /// The conversation: what was said, what it is about, what Sigma asked (see [`conversation`]).
    conversation: conversation::Conversation,
    /// Answers Sigma looked up on the web, by question (see [`web`]).
    learned: web::Learned,
    /// Common-sense knowledge on disk, when the user downloaded it (see [`commonsense`]).
    commonsense: Option<Arc<commonsense::Store>>,
    /// Programming documentation on disk, when the user built a pack (see [`docs`]).
    docs: Option<Arc<docs::Store>>,
    /// "When X, do Y" routines (see [`routines`]).
    routines: routines::Routines,
    /// While a retrieval runs, the factors connected to its knowledge base: the others cannot
    /// change its result, so they sit out message passing (see [`SigmaEngine::ask`]).
    scope: std::sync::RwLock<Option<Vec<bool>>>,
    /// What each action needs and does, learned or declared (see [`planner`]).
    pub schemas: planner::ActionSchemas,
    /// Whether a none impasse is settled by planning.
    pub planning: planner::Planning,
    /// What guides plan search: the additive heuristic (fast, plans need not be the cheapest,
    /// the default) or h_max (admissible: the cheapest plan within bounds). See [`planner`].
    pub heuristic: planner::Heuristic,
    /// Plans only with each action's own schema, never with general ones learned across
    /// actions of the same name (see [`lifted`]). Off by default.
    pub ground_schemas_only: bool,
    /// Plans without the building blocks Sigma invents from what it keeps doing (see
    /// [`blocks`]). Off by default.
    pub building_blocks_off: bool,
    /// The actions Sigma watched or took, which blocks are mined from (see [`blocks`]).
    action_trace: blocks::ActionTrace,
    /// Steps of the plans made so far that came from building blocks.
    block_steps: usize,
    /// Actions planned with their own learned preconditions, not the general ones, since the
    /// general ones were seen to hold when the action did nothing (see [`planner`]).
    own_preconditions: HashSet<String>,
    /// What each atom last held when its evidence was cleared (it went out of view), and the
    /// cycle that happened in (see [`planner`]: beliefs, and looking).
    remembered: HashMap<usize, (usize, u64)>,
    /// Decision cycles run, the clock of `remembered`.
    belief_clock: u64,
    /// Whether Sigma tries actions it never took when no plan reaches its goal (see
    /// [`planner`]). On by default.
    pub explore: bool,
    /// Atoms whose observed value an action brought about (see [`planner::ActionSchemas::supported`]);
    /// an atom leaves it when it is seen to change otherwise.
    produced: HashSet<usize>,
    /// Actions tried that way, and what held of their arguments then.
    explored: HashSet<(String, planner::State)>,
    /// What everyday things are like, laws of space, and processes learned (see [`world`]).
    pub world: world::WorldModel,
    /// The plan being carried out.
    plan: Option<planner::ActivePlan>,
    /// What planning did in this cycle's decision.
    plan_report: Option<planner::PlanReport>,
    /// Actions the user asked for since the last cycle, with what held when they were taken.
    requested: Vec<(String, Vec<Option<usize>>)>,
    /// The last search that found no plan: goal, state and schemas.
    plan_failed: Option<(usize, planner::State, Vec<planner::ActionSchema>, Vec<failures::FailureContext>)>,
    /// Actions that failed for the goals being worked on (see [`failures`]).
    pub failures: failures::FailureMemory,
    /// Failure contexts that ruled an action out this cycle.
    ruled_out: Vec<failures::FailureContext>,
    /// Plans of goals lower on the stack, set aside while a step's own goal is planned for.
    suspended_plans: Vec<planner::ActivePlan>,
    /// Skills learned from solved plans (see [`hierarchy`]).
    hierarchy: hierarchy::SkillHierarchy,
    /// Discrepancies, their explanations and the goals made from them (see [`autonomy`]).
    pub autonomy: autonomy::Autonomy,
}

impl SigmaEngine {
    pub fn new() -> Self {
        Self { explore: true, ..Self::default() }
    }

    /// The factors compiled from skills.
    pub fn factors(&self) -> &[FactorNode] {
        &self.factors[..self.factors.iter().position(|f| f.memory).unwrap_or(self.factors.len())]
    }

    /// The factors compiled from memories and learned models (see [`graph_memory`]).
    pub fn memory_factors(&self) -> &[FactorNode] {
        &self.factors[self.factors().len()..]
    }

    pub fn variables(&self) -> &[VariableNode] {
        &self.vars
    }

    pub fn skills(&self) -> &[Arc<Skill>] {
        &self.skills
    }

    /// Adds a predicate, or checks it agrees with the one already known.
    pub fn register_predicate(&mut self, p: &PredicateSchema) -> Result<usize, &'static str> {
        // Every inference allocates each variable's domain: an empty one has no distribution,
        // and one past the largest factor table no skill can use (a predicate synced from a
        // paired device is registered here too, on every start).
        if p.domain_size == 0 || p.domain_size > MAX_TABLE_LEN {
            return Err("predicate domain size out of bounds");
        }
        match self.index.get(&p.name) {
            Some(&v) if self.vars[v].schema != *p => Err("predicate schema conflict"),
            Some(&v) => Ok(v),
            None => {
                self.vars.push(VariableNode { schema: p.clone(), evidence: None, range: None });
                self.index.insert(p.name.clone(), self.vars.len() - 1);
                Ok(self.vars.len() - 1)
            }
        }
    }

    /// Verifies, grounds and links a skill (v1 or v2) into the factor graph, replacing
    /// older versions of it.
    pub fn compile_skill(&mut self, skill: impl Into<Skill>) -> Result<(), &'static str> {
        let skill = skill.into();
        let grounding = skill.validate_and_ground()?;
        let conflict = |p: &PredicateSchema| self.index.get(&p.name).is_some_and(|&v| self.vars[v].schema != *p);
        let range_conflict = |(n, lo, hi): &(String, f32, f32)| {
            self.index.get(n).is_some_and(|&v| self.vars[v].range.is_some_and(|r| r != (*lo, *hi)))
        };
        if grounding.atoms.iter().chain(grounding.factors.iter().flat_map(|f| &f.predicates)).any(conflict)
            || grounding.ranges.iter().any(range_conflict)
        {
            return Err("predicate schema conflict");
        }
        if self.skill(&skill.skill_name).is_some_and(|old| old.version > skill.version) {
            return Err("stale skill version");
        }
        // Checked against the options set directly and by other skills: a new version of a
        // skill may change its own.
        let others = self.options_excluding(&skill.skill_name);
        for (name, o) in &grounding.options {
            if others.get(name).is_some_and(|old| old != o) {
                return Err("predicate option conflict");
            }
        }
        self.remove_skill(&skill.skill_name);
        for p in &grounding.atoms {
            self.register_predicate(p)?;
        }
        for (n, lo, hi) in &grounding.ranges {
            self.vars[self.index[n]].range = Some((*lo, *hi));
        }
        self.initial.insert(skill.skill_name.clone(), grounding.weights);
        let skill = Arc::new(skill);
        for g in grounding.factors {
            let vars = g.predicates.iter().map(|p| self.register_predicate(p)).collect::<Result<_, _>>()?;
            let shape: Vec<usize> = g.predicates.iter().map(|p| p.domain_size).collect();
            let table = ArrayD::from_shape_vec(IxDyn(&shape), g.values).map_err(|_| "factor shape error")?;
            self.factors.push(FactorNode {
                author_pubkey: skill.author_pubkey,
                skill: skill.clone(),
                vars,
                kinds: g.kinds,
                table,
                offset: g.offset,
                utility_score: 0.5,
                learnable: g.learnable,
                normal: g.normal,
                analytic: g.analytic,
                memory: false,
                layout: g.layout.map(Arc::new),
            });
        }
        self.skills.push(skill);
        self.rebuild_options();
        // Memory factors stay after the skill factors.
        self.factors.sort_by_key(|f| f.memory);
        self.apply_learned_functions();
        self.trace = None;
        Ok(())
    }

    /// Replaces a compiled skill's live (learned) flat weights after bounds checks.
    pub fn apply_weights(&mut self, skill_name: &str, weights: &[f32]) -> bool {
        let Some(init) = self.initial.get(skill_name) else { return false };
        let ok = weights.len() == init.len()
            && weights.iter().all(|w| w.is_finite() && (0.0..=MAX_FACTOR_VALUE).contains(w));
        if ok {
            for f in self.factors.iter_mut().filter(|f| f.skill.skill_name == skill_name) {
                let at: Vec<usize> = (0..f.table.len()).map(|i| f.weight_index(i)).collect();
                f.table.iter_mut().zip(at).for_each(|(t, i)| *t = weights[i]);
            }
        }
        ok
    }

    /// A skill's live flat weights (v2: every conditional function, concatenated).
    pub fn skill_weights(&self, skill_name: &str) -> Option<Vec<f32>> {
        let init = self.initial.get(skill_name)?.clone();
        let (mut sum, mut count) = (vec![0.0; init.len()], vec![0u32; init.len()]);
        for f in self.factors.iter().filter(|f| f.skill.skill_name == skill_name) {
            for (i, w) in f.table.iter().enumerate() {
                sum[f.weight_index(i)] += w;
                count[f.weight_index(i)] += 1;
            }
        }
        Some(init.into_iter().zip(sum).zip(count).map(|((w, s), c)| if c == 0 { w } else { s / c as f32 }).collect())
    }

    /// Re-ties factors grounded from the same function slice to their average.
    fn tie_parameters(&mut self, names: &HashSet<String>) {
        for name in names {
            if let Some(w) = self.skill_weights(name) {
                self.apply_weights(name, &w);
            }
        }
    }

    pub fn set_evidence(&mut self, name: &str, value: usize) -> Result<(), &'static str> {
        let v = *self.index.get(name).ok_or("unknown predicate")?;
        if value >= self.vars[v].schema.domain_size {
            return Err("value outside predicate domain");
        }
        if self.vars[v].evidence != Some(value) {
            self.produced.remove(&v);
        }
        self.vars[v].evidence = Some(value);
        self.remembered.remove(&v);
        self.exact.remove(&v);
        self.multi.remove(&v);
        self.touch(v);
        Ok(())
    }

    pub fn clear_evidence(&mut self, name: &str) {
        if let Some(&v) = self.index.get(name) {
            self.vars[v].evidence = None;
            self.remembered.remove(&v);
            self.exact.remove(&v);
            self.multi.remove(&v);
        }
    }

    /// Clears an atom's evidence because it went out of view (Sigma left the room, the window
    /// was covered), not because it stopped being true: planning goes on believing what it
    /// last held for a while, and goes back to look once that is stale (see [`planner`]).
    pub fn out_of_view(&mut self, name: &str) {
        if let Some(&v) = self.index.get(name) {
            if let Some(x) = self.vars[v].evidence {
                self.remembered.insert(v, (x, self.belief_clock));
            }
            self.vars[v].evidence = None;
            self.exact.remove(&v);
            self.multi.remove(&v);
        }
    }

    /// Categorizes what working memory holds of the visible context predicates without a
    /// label: it joins the concept that explains it best, or starts a new one. Returns the
    /// concept, or `None` when working memory holds no context.
    pub fn discover_category(&mut self) -> Option<String> {
        let features: Vec<(String, usize)> = self
            .working_memory()
            .into_iter()
            .filter(|(n, _)| {
                !graph_memory::internal(n)
                    && self.index.get(n).is_some_and(|&v| {
                        self.vars[v].schema.role == PredicateRole::Context && self.vars[v].range.is_none()
                    })
            })
            .collect();
        (!features.is_empty()).then(|| self.semantic.discover(&features))
    }

    /// The current temperature of a Boltzmann or annealed selection (`None` otherwise).
    pub fn temperature(&self) -> Option<f32> {
        self.selection.temperature_after(self.decisions)
    }

    /// Sets the options of predicate `name` (a predicate name, applying to all its ground
    /// atoms), as a v3 skill's extensions do.
    pub fn set_predicate_options(&mut self, name: &str, options: PredicateOptions) -> Result<(), &'static str> {
        let continuous = self.vars.iter().any(|n| atom_base(&n.schema.name) == name && n.range.is_some());
        if continuous && (options.closed_world || !options.unique) {
            return Err("a continuous predicate is open world and unique");
        }
        self.manual.options.insert(name.to_string(), options);
        self.options.insert(name.to_string(), options);
        Ok(())
    }

    /// Sigma's `replace` option for predicate `name`: what action patterns write into its
    /// working memory replaces it at the end of each decision cycle.
    pub fn set_replace(&mut self, name: &str, on: bool) -> Result<(), &'static str> {
        self.flag(name, on, true)
    }

    /// Sigma's `vector` option for predicate `name`: its beliefs are vectors normalized to
    /// unit length (compare them with [`SigmaEngine::vector_similarity`]).
    pub fn set_vector(&mut self, name: &str, on: bool) -> Result<(), &'static str> {
        self.flag(name, on, false)
    }

    fn flag(&mut self, name: &str, on: bool, replace: bool) -> Result<(), &'static str> {
        if self.vars.iter().any(|n| atom_base(&n.schema.name) == name && n.range.is_some()) {
            return Err("replace and vector apply to discrete predicates");
        }
        let manual = if replace { &mut self.manual.replace } else { &mut self.manual.vector };
        if on {
            manual.insert(name.to_string());
        } else {
            manual.remove(name);
        }
        let set = if replace { &mut self.replace } else { &mut self.vector };
        if on {
            set.insert(name.to_string());
        } else {
            set.remove(name);
        }
        Ok(())
    }

    fn is_vector(&self, v: usize) -> bool {
        !self.vector.is_empty() && self.vector.contains(atom_base(&self.vars[v].schema.name))
    }

    /// Cosine similarity of the beliefs of two vector (or any discrete) predicates of the same
    /// dimension, given working memory.
    pub fn vector_similarity(&self, a: &str, b: &str) -> Option<f32> {
        let (x, y) = (self.posterior(a)?, self.posterior(b)?);
        if x.len() != y.len() {
            return None;
        }
        let dot: f32 = x.iter().zip(&y).map(|(p, q)| p * q).sum();
        let n = (x.iter().map(|p| p * p).sum::<f32>() * y.iter().map(|q| q * q).sum::<f32>()).sqrt();
        (n > 0.0).then_some(dot / n)
    }

    /// The signed vector a vector predicate holds in the split encoding of
    /// [`Function::signed_embedding`]: its `2·d` values are the positive parts of `d`
    /// components followed by their negative parts, and the signed vector is their difference,
    /// normalized to unit length. `None` for an odd domain or no belief.
    pub fn signed_vector(&self, name: &str) -> Option<Vec<f32>> {
        let b = self.posterior(name)?;
        if b.len() < 2 || b.len() % 2 != 0 {
            return None;
        }
        let d = b.len() / 2;
        let u: Vec<f32> = (0..d).map(|i| b[i] - b[d + i]).collect();
        let n = u.iter().map(|x| x * x).sum::<f32>().sqrt();
        (n > 0.0 && n.is_finite()).then(|| u.into_iter().map(|x| x / n).collect())
    }

    /// Cosine similarity of two signed vectors (see [`SigmaEngine::signed_vector`]): from -1
    /// (opposite) to 1.
    pub fn signed_similarity(&self, a: &str, b: &str) -> Option<f32> {
        let (x, y) = (self.signed_vector(a)?, self.signed_vector(b)?);
        (x.len() == y.len()).then(|| x.iter().zip(&y).map(|(p, q)| p * q).sum())
    }

    /// Sigma's `replace`: every replace predicate that an action pattern writes into takes the
    /// value its belief now favours (computed without its old value), replacing what working
    /// memory held. Returns what was replaced.
    fn replace_working_memory(&mut self) -> Vec<(String, usize)> {
        if self.replace.is_empty() {
            return Vec::new();
        }
        let written: Vec<usize> = (0..self.vars.len())
            .filter(|&v| self.replace.contains(atom_base(&self.vars[v].schema.name)) && self.vars[v].range.is_none())
            .filter(|&v| {
                self.factors.iter().any(|f| {
                    !f.memory && f.vars.iter().zip(&f.kinds).any(|(&u, k)| u == v && *k == PatternKind::Action)
                })
            })
            .collect();
        if written.is_empty() {
            return Vec::new();
        }
        let mut fresh = self.hypothetical();
        for &v in &written {
            fresh.vars[v].evidence = None;
            fresh.multi.remove(&v);
        }
        let stacked: HashSet<usize> = self.goal_stack.iter().filter_map(|g| self.index.get(g).copied()).collect();
        let beliefs = fresh.infer(|v| stacked.contains(&v).then_some(1));
        let mut out = Vec::new();
        for v in written {
            let b = &beliefs[v];
            let d = b.len() as f32;
            let (x, &best) = b.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("a domain");
            // Only an informative message replaces working memory.
            if best >= 1.0 / d + 0.05 && self.vars[v].evidence != Some(x) {
                self.vars[v].evidence = Some(x);
                self.exact.remove(&v);
                self.multi.remove(&v);
                out.push((self.vars[v].schema.name.clone(), x));
            }
        }
        out
    }

    /// The options of the predicate behind atom `name` (the defaults when none were set).
    pub fn predicate_options(&self, name: &str) -> PredicateOptions {
        if self.options.is_empty() {
            return PredicateOptions::default();
        }
        self.options.get(atom_base(name)).copied().unwrap_or_default()
    }

    fn options_of(&self, v: usize) -> PredicateOptions {
        self.predicate_options(&self.vars[v].schema.name)
    }

    /// Evidence for a multi-valued predicate: every value in `values` holds (and no other).
    pub fn set_evidence_values(&mut self, name: &str, values: &[usize]) -> Result<(), &'static str> {
        let v = *self.index.get(name).ok_or("unknown predicate")?;
        if self.options_of(v).unique {
            return Err("predicate is unique: use set_evidence");
        }
        if values.is_empty() || values.iter().any(|&x| x >= self.vars[v].schema.domain_size) {
            return Err("value outside predicate domain");
        }
        let mut set = values.to_vec();
        set.sort_unstable();
        set.dedup();
        self.vars[v].evidence = None;
        self.exact.remove(&v);
        self.multi.insert(v, set);
        self.touch(v);
        Ok(())
    }

    /// Ends one cycle's hold on non-persistent evidence.
    fn forget_transient(&mut self) {
        for v in 0..self.vars.len() {
            if !self.options_of(v).persistent {
                self.vars[v].evidence = None;
                self.exact.remove(&v);
                self.multi.remove(&v);
            }
        }
    }

    /// Puts a (possibly uncertain) percept in the perception buffer for the next cycle.
    pub fn perceive(&mut self, name: &str, distribution: &[f32]) -> Result<(), &'static str> {
        let v = *self.index.get(name).ok_or("unknown predicate")?;
        if distribution.len() != self.vars[v].schema.domain_size
            || !distribution.iter().all(|p| p.is_finite() && *p >= 0.0)
            || distribution.iter().sum::<f32>() <= 0.0
        {
            return Err("invalid percept distribution");
        }
        self.percepts.insert(v, normalize(distribution.to_vec()));
        self.particle_percepts.remove(&v);
        Ok(())
    }

    /// The region of continuous predicate `name` that contains `x` (clamped to the range).
    pub fn region_of(&self, name: &str, x: f32) -> Result<usize, &'static str> {
        let v = &self.vars[*self.index.get(name).ok_or("unknown predicate")?];
        let (lo, hi) = v.range.ok_or("not a continuous predicate")?;
        if !x.is_finite() {
            return Err("value is not finite");
        }
        let bins = v.schema.domain_size;
        Ok((((x - lo) / (hi - lo) * bins as f32).floor().max(0.0) as usize).min(bins - 1))
    }

    /// Sets a continuous predicate to `x` (its region, and the exact value for the exact and
    /// particle paths).
    ///
    /// Like its region, the exact value is clamped to the range `[lo, hi]`. Every function is
    /// cut into half-open pieces `[a, b)`, so a reading at the top of the range is kept as the
    /// largest value below `hi`: the limit from below, where the last piece ends (not a point
    /// outside every piece, where every function would be zero).
    pub fn set_value(&mut self, name: &str, x: f32) -> Result<(), &'static str> {
        let r = self.region_of(name, x)?;
        let v = self.index[name];
        let (lo, hi) = self.vars[v].range.expect("region_of accepts only continuous predicates");
        let x = x.clamp(lo, hi);
        let x = if x >= hi { hi.next_down().max(lo) } else { x };
        self.set_evidence(name, r)?;
        self.exact.insert(v, x);
        Ok(())
    }

    /// Perceives a noisy continuous reading: a normal percept centred on `x`.
    pub fn perceive_value(&mut self, name: &str, x: f32, std: f32) -> Result<(), &'static str> {
        let centres = self.centres(name)?;
        if !(x.is_finite() && std.is_finite() && std > 0.0) {
            return Err("invalid reading");
        }
        let dist: Vec<f32> = centres.iter().map(|c| (-0.5 * ((c - x) / std).powi(2)).exp()).collect();
        self.perceive(name, &dist)
    }

    /// Perceives a particle message (weighted samples). With `particle_count` set it enters
    /// message passing as particles; otherwise it is projected onto the regions.
    pub fn perceive_particles(&mut self, name: &str, particles: &Particles) -> Result<(), &'static str> {
        let mut dist = vec![0.0; self.centres(name)?.len()];
        if particles.values.len() != particles.weights.len() {
            return Err("particle values and weights differ in length");
        }
        // Only the particles that carry weight: a non-finite value or weight among the others
        // would otherwise reach the kernel density the particle path builds from them.
        let mut kept = Particles { values: Vec::new(), weights: Vec::new() };
        for (&x, &w) in particles.values.iter().zip(&particles.weights) {
            if w.is_finite() && w > 0.0 {
                dist[self.region_of(name, x)?] += w;
                kept.values.push(x);
                kept.weights.push(w);
            }
        }
        self.perceive(name, &dist)?;
        self.particle_percepts.insert(self.index[name], kept);
        Ok(())
    }

    /// Posterior of `name` given working memory alone (no goal assumptions).
    pub fn posterior(&self, name: &str) -> Option<Vec<f32>> {
        let v = *self.index.get(name)?;
        Some(self.infer(|_| None).swap_remove(v))
    }

    /// Posterior mean of a continuous predicate.
    pub fn expected_value(&self, name: &str) -> Option<f32> {
        // VMP and EP run on the exact path or the grid, never on particles.
        if self.particle_count.is_some() && !self.inference.grid_only() {
            return self.particle_belief(name).map(|p| p.mean());
        }
        let v = *self.index.get(name)?;
        if self.vars[v].range.is_some() {
            if let Some(mean) = self.exact_mean(v) {
                return Some(mean);
            }
        }
        let centres = self.centres(name).ok()?;
        Some(self.posterior(name)?.iter().zip(&centres).map(|(p, c)| p * c).sum())
    }

    /// Draws a particle message from the posterior of a continuous predicate, equally weighted:
    /// resampled from the particle belief when particles are in use, else drawn from the exact
    /// piecewise-linear density, or from the region posterior (a region by its probability,
    /// then a uniform point inside it) on the grid.
    pub fn sample_particles(&self, name: &str, n: usize, rng: &mut impl rand::Rng) -> Option<Particles> {
        let v = *self.index.get(name)?;
        self.vars[v].range?;
        if self.particle_count.is_some() && !self.inference.grid_only() {
            return Some(self.particle_belief(name)?.resample(n, rng));
        }
        self.posterior_draws(v, n, rng)
    }

    fn centres(&self, name: &str) -> Result<Vec<f32>, &'static str> {
        let v = &self.vars[*self.index.get(name).ok_or("unknown predicate")?];
        let (lo, hi) = v.range.ok_or("not a continuous predicate")?;
        let w = (hi - lo) / v.schema.domain_size as f32;
        Ok((0..v.schema.domain_size).map(|i| lo + (i as f32 + 0.5) * w).collect())
    }

    /// Drains the motor buffer: every action selected (and, where needed, confirmed) since
    /// the last call, oldest first. Actuators take actions only from here.
    pub fn take_motor_commands(&mut self) -> Vec<String> {
        std::mem::take(&mut self.motor)
    }

    /// Working memory as `(predicate, value)`: evidence, then the most likely value of each percept.
    pub fn working_memory(&self) -> Vec<(String, usize)> {
        let mut wm: Vec<(String, usize)> =
            self.vars.iter().filter_map(|n| n.evidence.map(|x| (n.schema.name.clone(), x))).collect();
        for (&v, p) in &self.percepts {
            if self.vars[v].evidence.is_none() && !self.multi.contains_key(&v) {
                let x = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |m| m.0);
                wm.push((self.vars[v].schema.name.clone(), x));
            }
        }
        for (&v, set) in &self.multi {
            wm.extend(set.iter().map(|&x| (self.vars[v].schema.name.clone(), x)));
        }
        wm.sort();
        wm
    }

    /// Pushes a top-level goal (registering it as a binary `Goal` predicate if unknown).
    pub fn push_goal(&mut self, name: &str) {
        if !self.index.contains_key(name) {
            let _ = self.register_predicate(&PredicateSchema::binary(name, PredicateRole::Goal));
        }
        if !self.goal_stack.iter().any(|g| g == name) {
            self.goal_stack.push(name.into());
        }
    }

    /// Removes every goal/subgoal that working memory now holds true.
    ///
    /// A goal reached while others were still open stays watched until the stack is empty:
    /// when it is seen not to hold any more (something done for a later goal undid it), it
    /// goes back on the stack, so all of a request holds at the end, not each part once.
    pub fn pop_satisfied_goals(&mut self) -> Vec<String> {
        if self.goal_stack.is_empty() {
            self.reached.clear();
        }
        let undone: Vec<String> = std::mem::take(&mut self.reached)
            .into_iter()
            .filter(|g| {
                let seen_undone = self.index.get(g).is_some_and(|&v| self.vars[v].evidence == Some(0));
                if !seen_undone {
                    self.reached.push(g.clone());
                }
                seen_undone
            })
            .collect();
        for g in undone {
            if !self.goal_stack.contains(&g) {
                self.goal_stack.push(g);
            }
        }
        let (done, open): (Vec<String>, Vec<String>) = std::mem::take(&mut self.goal_stack)
            .into_iter()
            .partition(|g| self.index.get(g).is_some_and(|&v| self.satisfied(v)));
        self.goal_stack = open;
        if self.goal_stack.is_empty() {
            self.reached.clear();
        } else {
            for g in &done {
                if !self.reached.contains(g) {
                    self.reached.push(g.clone());
                }
            }
        }
        done
    }

    /// One decision cycle: elaboration (message passing to quiescence, subgoaling), then
    /// decision (select an action, or reach a none / tie / no-change impasse).
    pub fn cognitive_cycle(&mut self) -> CycleOutcome {
        self.belief_clock += 1;
        for chunk in std::mem::take(&mut self.pending_chunks) {
            let _ = self.compile_skill(chunk);
        }
        self.plan_report = None;
        self.ruled_out.clear();
        let forgotten = self.forget_inactive();
        // This cycle's reward reaches every decomposed operator still being carried out.
        self.accumulate_operator_reward(self.last_reward);
        // A decomposed operator selected last cycle is credited when it ends, over its whole
        // duration, not as a primitive step.
        let opened = self.last.as_ref().and_then(|l| l.action).is_some_and(|a| {
            self.operator_stack.iter().any(|f| f.operator == self.vars[a].schema.name && f.cycles == 0)
        });
        // The goal stack is settled before anything is learned from the last transition: goals
        // reached since leave it, and decomposed operators applied or retracted close, with what
        // was stacked for them. The state the last decision led to is the one after that, so
        // every utility backup bootstraps from it (and an empty stack is terminal). Backing up
        // first read the goals just reached, or just retracted, as still pursued.
        let open = self.goal_stack.len();
        let achieved = self.pop_satisfied_goals();
        let (completed_operators, ended) = self.settle_operators();
        // The last action's utility is backed up from the reward since and the state it led to.
        if let Some((a, state, features)) =
            self.last.as_ref().and_then(|l| Some((l.action?, l.state.clone(), l.features.clone())))
        {
            if !opened {
                self.back_up_utility(&state, &features, a, self.last_reward);
            }
        }
        self.credit_operators(&ended);
        // Memories and models join the graph; the last action's models learn what followed it.
        self.rebuild_memory_factors();
        self.idle = self.idle_knowledge_mask();
        if let Some((a, before, goal)) = self.last.as_ref().and_then(|l| Some((l.action?, l.wm.clone(), l.goal))) {
            self.learn_action_models(a, &before);
            self.record_experience(a, &before);
            // An action still awaiting confirmation was not taken: nothing to learn from yet.
            let name = self.vars[a].schema.name.clone();
            if self.pending_action().is_none_or(|p| p.action != name) && !self.decompositions.contains_key(&name) {
                if let Some(goal) = goal {
                    let before = self.state_of(&before);
                    self.note_failure(goal, &name, &before);
                }
                self.learn_action(&name, &before);
            }
        }
        // Actions whose known effects are expected this cycle: the last one, and the user's.
        let mut expected: Vec<String> = self.requested.iter().map(|r| r.0.clone()).collect();
        expected.extend(self.last.as_ref().and_then(|l| l.action).map(|a| self.vars[a].schema.name.clone()));
        self.learn_requested();
        self.learn_perception_models();
        if self.discover_categories {
            self.discover_category();
        }
        // Appraise what changed since the last cycle, before elaborating on it.
        let progress = achieved.len() as f32 / open.max(1) as f32;
        self.failures.forget_goals(&self.goal_stack);
        let (plan_chunks, learned_skills) = self.settle_plan();
        let surprise = self.surprise();
        // Unexpected changes are explained, and may call for goals of Sigma's own.
        let discrepancies = self.notice_discrepancies(&surprise, &achieved, &expected);
        let mut appraisal = Appraisal {
            desirability: (progress + std::mem::take(&mut self.last_reward)).clamp(-1.0, 1.0),
            surprise: surprise.iter().copied().fold(0.0, f32::max),
            ..Appraisal::default()
        };
        let Some(root) = self.goal_stack.first().and_then(|g| self.index.get(g)).copied() else {
            self.trace = None;
            self.last = None;
            self.substates.clear();
            self.percepts.clear();
            self.particle_percepts.clear();
            self.forget_transient();
            self.idle = None;
            self.appraisal = self.appraise(appraisal, false);
            let replaced = self.replace_working_memory();
            self.operator_stack.clear();
            return CycleOutcome {
                appraisal: self.appraisal.clone(),
                replaced,
                completed_operators,
                forgotten,
                plan_chunks,
                ruled_out: std::mem::take(&mut self.ruled_out),
                learned_skills,
                discrepancies,
                ..CycleOutcome::default()
            };
        };
        // Appraisals of the situation enter the graph before elaboration, so skills can
        // condition on them this cycle (control and being stuck come from the last decision).
        appraisal.familiarity = self.familiarity();
        self.set_appraisal_priors(&appraisal, None);
        self.attended = self.attend(&surprise);
        let elaboration = self.elaborate(root);
        let wm: Vec<Option<usize>> = self.vars.iter().map(|n| n.evidence).collect();
        let last = self.last.as_ref().map(|l| (l.action, l.wm.clone(), l.goals.clone()));
        let goals = self.goal_stack.clone();
        let repeats = |a: usize| {
            last.as_ref().is_some_and(|(action, w, g)| *action == Some(a) && same_evidence(w, &wm) && *g == goals)
        };
        let substate::Decision { selected, impasse, substate, operators } = self.decide(&elaboration, repeats);
        let substate::Elaboration { p1, p2, top, top_factors, .. } = elaboration;
        // Chunking: a substate that settled the impasse leaves a rule behind.
        let chunk = match (&substate, selected) {
            // Signed now, compiled at the start of the next cycle (so this cycle's trace,
            // which reinforcement reads, keeps its factor indices).
            (Some(s), Some(a)) if s.result.is_some() => self.chunk(top, a).map(|mut c| {
                if let Some(author) = &self.chunk_author {
                    c.version = self.export_skill(&c.skill_name).map_or(1, |s| s.version + 1);
                    author.sign(&mut c);
                    self.pending_chunks.push(c.clone());
                }
                c
            }),
            _ => None,
        };
        let decision_impasse = impasse.map(|(kind, cands, resolved)| DecisionImpasse {
            kind,
            goal: self.vars[top].schema.name.clone(),
            candidates: cands.iter().map(|&v| self.vars[v].schema.name.clone()).collect(),
            resolved,
            cycles: match self.last.as_ref().and_then(|l| l.impasse) {
                Some((k, n)) if k == kind => n + 1,
                _ => 1,
            },
        });
        self.last = Some(LastDecision {
            action: selected,
            wm,
            goals: self.goal_stack.clone(),
            impasse: decision_impasse.as_ref().map(|d| (d.kind, d.cycles)),
            state: self.state_key(),
            features: self.q_features(),
            goal: Some(top),
        });

        let mut active = self.reachable(root).0;
        for f in top_factors {
            if !active.contains(&f) {
                active.push(f);
            }
        }
        let mut marginals = p2.clone();
        for (v, m) in marginals.iter_mut().enumerate() {
            if self.vars[v].schema.role == PredicateRole::Action {
                *m = one_hot(usize::from(Some(v) == selected), m.len());
            }
        }
        appraisal.control = selected.and_then(|v| p2[v].get(1).copied()).unwrap_or(0.0);
        let stuck = decision_impasse.as_ref().is_some_and(|d| !d.resolved && d.kind != ImpasseKind::NoChange);
        self.appraisal = self.appraise(appraisal, stuck);
        let attended_skills = match &self.attended {
            Some(mask) => {
                let mut names: Vec<String> = (0..self.factors.len())
                    .filter(|&f| mask[f] && !self.factors[f].memory)
                    .map(|f| self.factors[f].skill.skill_name.clone())
                    .collect();
                names.sort();
                names.dedup();
                names
            }
            None => Vec::new(),
        };
        let mut outcome = CycleOutcome {
            appraisal: self.appraisal.clone(),
            attended_skills,
            goal_stack: self.goal_stack.clone(),
            selected_action: selected.map(|v| self.vars[v].schema.name.clone()),
            beliefs: self
                .vars
                .iter()
                .enumerate()
                .filter(|(_, n)| !graph_memory::internal(&n.schema.name))
                .map(|(v, n)| {
                    let p = if n.schema.role == PredicateRole::Subgoal { &p1[v] } else { &p2[v] };
                    (n.schema.name.clone(), p.clone())
                })
                .collect(),
            provenance: active
                .iter()
                .map(|&f| (self.factors[f].skill.skill_name.clone(), self.factors[f].author_pubkey))
                .collect(),
            impasse: self.detect_structural_impasse(),
            decision_impasse,
            substate,
            awaiting_confirmation: None,
            chunk,
            operators: operators.into_iter().map(|(v, p)| (self.vars[v].schema.name.clone(), p)).collect(),
            replaced: Vec::new(),
            forgotten,
            operator_stack: Vec::new(),
            completed_operators,
            plan: self.plan_report.take(),
            plan_chunks,
            ruled_out: std::mem::take(&mut self.ruled_out),
            learned_skills,
            discrepancies,
        };
        outcome.replaced = self.replace_working_memory();
        self.touch_tested(&active);
        self.trace = Some(Trace { factors: active, marginals });
        self.prediction = p2;
        self.attended = None;
        self.idle = None;
        self.episodic.record(self.goal_stack.clone(), self.working_memory(), outcome.selected_action.clone());
        if let Some(action) = outcome.selected_action.clone() {
            // A decomposed operator opens a substate instead of entering the motor buffer.
            if !self.begin_operator(&action) {
                outcome.awaiting_confirmation = self.dispatch(action);
            }
        }
        outcome.operator_stack = self.operator_stack.clone();
        self.percepts.clear();
        self.particle_percepts.clear();
        self.forget_transient();
        outcome
    }

    /// Per variable: how unexpected its newly observed value is (1 - last cycle's prediction).
    fn surprise(&self) -> Vec<f32> {
        let prev = self.last.as_ref().map(|l| &l.wm);
        (0..self.vars.len())
            .map(|v| {
                let now = self.vars[v].evidence.or_else(|| {
                    self.percepts
                        .get(&v)
                        .and_then(|p| p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|m| m.0))
                });
                match (now, self.prediction.get(v)) {
                    (Some(x), Some(p)) if prev.and_then(|w| w.get(v).copied().flatten()) != Some(x) => {
                        1.0 - p.get(x).copied().unwrap_or(0.0)
                    }
                    _ => 0.0,
                }
            })
            .collect()
    }

    /// Fraction of working memory that the recalled episode shares.
    fn familiarity(&self) -> f32 {
        let wm = self.working_memory();
        let Some((episode, _)) = self.recall_episode(false) else { return 0.0 };
        if wm.is_empty() {
            return 0.0;
        }
        wm.iter().filter(|kv| episode.state.contains(kv)).count() as f32 / wm.len() as f32
    }

    /// The action of the episode recalled for this situation with a reward as part of the cue,
    /// if that episode was in fact rewarded and its action is still one of this node's actions.
    fn recall_action(&self) -> Option<usize> {
        let (episode, _) = self.recall_episode(true)?;
        let a = *self.index.get(episode.action.as_deref()?)?;
        (episode.reward > 0.0 && self.vars[a].schema.role == PredicateRole::Action).then_some(a)
    }

    /// Walks the chain from the root goal; reports the first open (sub)goal with no
    /// factor path onward to an `Action`.
    pub fn detect_structural_impasse(&self) -> Option<ImpasseEvent> {
        let goal = self.goal_stack.iter().find(|g| !self.index.get(*g).is_some_and(|&v| self.satisfied(v)))?;
        let missing = match self.index.get(goal) {
            None => {
                return Some(ImpasseEvent {
                    goal: goal.clone(),
                    missing_predicate: goal.clone(),
                    role: PredicateRole::Goal,
                })
            }
            Some(&root) => self.dead_end(root, None, &mut HashSet::new())?,
        };
        Some(ImpasseEvent {
            goal: goal.clone(),
            missing_predicate: self.vars[missing].schema.name.clone(),
            role: self.vars[missing].schema.role,
        })
    }

    fn dead_end(&self, v: usize, from: Option<usize>, seen: &mut HashSet<usize>) -> Option<usize> {
        let mut reaches_action = false;
        for fi in self.factors_of(v) {
            if Some(fi) == from {
                continue;
            }
            if !seen.insert(fi) {
                reaches_action = true; // already explored along another branch
                continue;
            }
            for &u in self.factors[fi].vars.iter().filter(|&&u| u != v) {
                match self.vars[u].schema.role {
                    PredicateRole::Context => {}
                    PredicateRole::Action => reaches_action = true,
                    _ if self.satisfied(u) => reaches_action = true,
                    _ => {
                        if let Some(dead) = self.dead_end(u, Some(fi), seen) {
                            return Some(dead);
                        }
                        reaches_action = true;
                    }
                }
            }
        }
        (!reaches_action).then_some(v)
    }

    /// Bounded multiplicative Hebbian update of every factor in the last decision's chain:
    /// each entry is scaled by `exp(reward · Π marginals)`. Returns per-factor author attributions.
    pub fn reinforce_factors(&mut self, reward: f32) -> Vec<([u8; 32], f32)> {
        let reward = if reward.is_finite() { reward.clamp(-1.0, 1.0) } else { 0.0 };
        self.episodic.reward_last(reward);
        self.last_reward = reward;
        if let Some(a) = self.last.as_ref().and_then(|l| l.action) {
            self.learn_reward_model(a, reward);
        }
        let Some(trace) = self.trace.as_ref() else { return Vec::new() };
        let mut attributions = Vec::new();
        let mut touched = HashSet::new();
        for &fi in &trace.factors {
            let f = &mut self.factors[fi];
            for (idx, w) in f.table.indexed_iter_mut() {
                let co: f32 = f.vars.iter().enumerate().map(|(j, &v)| trace.marginals[v][idx[j]]).product();
                *w = (*w * (reward * co).exp()).clamp(MIN_WEIGHT, MAX_FACTOR_VALUE);
            }
            f.utility_score = (f.utility_score + 0.25 * reward).clamp(0.0, 1.0);
            attributions.push((f.author_pubkey, reward));
            touched.insert(f.skill.skill_name.clone());
        }
        self.tie_parameters(&touched);
        attributions
    }

    /// One step of Sigma-style gradient descent on the likelihood of working memory.
    ///
    /// A learnable factor's function moves `rate` toward the factor's belief (the normalized
    /// product of its function and its incoming messages; see [`gradient_step`]: an EM step,
    /// which fills in latent slots from what the function already says) and is renormalized: per
    /// configuration of the other slots when the factor has a `normal` slot (a conditional
    /// distribution), else over the whole table. Each group keeps its original total weight,
    /// so only the shape of the function is learned. With full evidence this converges to the
    /// observed frequencies. Returns the summed log local partition functions before the step
    /// (a likelihood proxy that rises as the functions fit the data).
    pub fn learn_gradient(&mut self, rate: f32) -> f32 {
        let rate = if rate.is_finite() { rate.clamp(0.0, 1.0) } else { 0.0 };
        let exact = self.exact_state(&|_| None);
        let (prior, msgs) = if exact.is_some() { (Vec::new(), Vec::new()) } else { self.propagate(|_| None) };
        let mut log_z = 0.0;
        let mut touched = HashSet::new();
        for fi in 0..self.factors.len() {
            if !self.factors[fi].learnable {
                continue;
            }
            let inbound: Vec<Vec<f32>> = self.factors[fi]
                .vars
                .iter()
                .enumerate()
                .map(|(s, &v)| match &exact {
                    Some(state) => state.grid_belief(self, v, Some((fi, s))),
                    None => self.belief(v, &prior, &msgs, Some((fi, s))),
                })
                .collect();
            // Gaussian and neural functions learn their parameters, not just their tables.
            if let Some(ll) = self.learn_analytic(fi, rate, &inbound) {
                log_z += ll;
                continue;
            }
            // Their tables are their tabulation at every slice: a step on one factor's table
            // alone would fork it from the function (and be undone when it is tabulated again).
            let parametric =
                |a: &program::Analytic| matches!(a.function, Function::Gaussian { .. } | Function::Neural(_));
            if self.factors[fi].analytic.as_deref().is_some_and(parametric) {
                continue;
            }
            let Some(z) = gradient_step(&mut self.factors[fi], &inbound, rate) else { continue };
            log_z += z.ln();
            touched.insert(self.factors[fi].skill.skill_name.clone());
        }
        self.tie_parameters(&touched);
        self.trace = None;
        log_z
    }

    /// Removes every skill with a factor matching `pred`, returning the removed skills.
    pub fn evict_skills(&mut self, pred: impl Fn(&FactorNode) -> bool) -> Vec<Skill> {
        let names: HashSet<String> =
            self.factors.iter().filter(|f| pred(f)).map(|f| f.skill.skill_name.clone()).collect();
        let gone = self.skills.iter().filter(|s| names.contains(&s.skill_name)).map(|s| (**s).clone()).collect();
        names.iter().for_each(|n| self.remove_skill(n));
        self.trace = None;
        gone
    }

    /// Turns a demonstrated assignment into a new signed skill and compiles it.
    pub fn learn_new_skill_from_experience(
        &mut self,
        identity: &NodeIdentity,
        skill_name: &str,
        predicates: Vec<PredicateSchema>,
        demonstration: &[usize],
    ) -> Result<SkillPackage, &'static str> {
        let factor_shape: Vec<usize> = predicates.iter().map(|p| p.domain_size).collect();
        if demonstration.len() != factor_shape.len() || demonstration.iter().zip(&factor_shape).any(|(x, d)| x >= d) {
            return Err("demonstration does not fit predicates");
        }
        let len = factor_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).filter(|&n| n <= MAX_TABLE_LEN);
        let mut factor_values = vec![1.0; len.ok_or("factor too large")?];
        let flat = demonstration.iter().zip(&factor_shape).fold(0, |acc, (x, d)| acc * d + x);
        factor_values[flat] = DEMO_WEIGHT;
        let version = self.skill(skill_name).map_or(1, |s| s.version + 1);
        let mut skill = SkillPackage {
            skill_name: skill_name.into(),
            version,
            author_pubkey: [0; 32],
            signature: Vec::new(),
            predicates,
            factor_shape,
            factor_values,
        };
        identity.sign_skill(&mut skill);
        self.compile_skill(skill.clone())?;
        Ok(skill)
    }

    pub fn export_skill(&self, skill_name: &str) -> Option<Skill> {
        self.skill(skill_name).map(|s| (**s).clone())
    }

    pub fn export_all_skills(&self) -> Vec<Skill> {
        self.skills.iter().map(|s| (**s).clone()).collect()
    }

    fn skill(&self, skill_name: &str) -> Option<&Arc<Skill>> {
        self.skills.iter().find(|s| s.skill_name == skill_name)
    }

    fn remove_skill(&mut self, skill_name: &str) {
        self.factors.retain(|f| f.skill.skill_name != skill_name);
        let before = self.skills.len();
        self.skills.retain(|s| s.skill_name != skill_name);
        self.initial.remove(skill_name);
        if self.skills.len() != before {
            // The options and flags only that skill carried go with it.
            self.rebuild_options();
        }
    }

    /// Removes every skill `author` signed (an author that fell into quarantine), with the
    /// predicate options their extensions set. Returns the skills removed.
    pub fn evict_author(&mut self, author: &[u8; 32]) -> Vec<Skill> {
        let names: HashSet<String> =
            self.skills.iter().filter(|s| s.author_pubkey == *author).map(|s| s.skill_name.clone()).collect();
        let gone = self.skills.iter().filter(|s| names.contains(&s.skill_name)).map(|s| (**s).clone()).collect();
        names.iter().for_each(|n| self.remove_skill(n));
        self.trace = None;
        gone
    }

    /// The predicate options set directly and by every compiled skill but `skill_name`.
    fn options_excluding(&self, skill_name: &str) -> HashMap<String, PredicateOptions> {
        let mut options = self.manual.options.clone();
        for s in self.skills.iter().filter(|s| s.skill_name != skill_name) {
            for (name, o) in skill_extensions(s).0 {
                options.entry(name.clone()).or_insert(*o);
            }
        }
        options
    }

    /// Recomputes the live predicate options and flags from those set directly and those of
    /// the compiled skills.
    fn rebuild_options(&mut self) {
        self.options = self.options_excluding("");
        self.replace = self.manual.replace.clone();
        self.vector = self.manual.vector.clone();
        for s in &self.skills {
            if let Some(f) = skill_extensions(s).1 {
                self.replace.extend(f.replace.iter().cloned());
                self.vector.extend(f.vector.iter().cloned());
            }
        }
    }

    /// Whether factor `fi` sits out message passing: outside the attention budget, or idle
    /// knowledge during a decision cycle.
    pub(crate) fn masked(&self, fi: usize) -> bool {
        let out = |m: &Option<Vec<bool>>| m.as_ref().is_some_and(|mask| mask.get(fi) == Some(&false));
        out(&self.attended) || out(&self.idle) || self.scope.read().is_ok_and(|s| out(&s))
    }

    /// Every factor connected to variable `start` (memory factors included), as a mask.
    pub(crate) fn component_mask(&self, start: usize) -> Vec<bool> {
        let slots = self.slots_by_var();
        let mut mask = vec![false; self.factors.len()];
        let mut seen = vec![false; self.vars.len()];
        let mut queue = vec![start];
        seen[start] = true;
        while let Some(v) = queue.pop() {
            for &(fi, _) in &slots[v] {
                if std::mem::replace(&mut mask[fi], true) {
                    continue;
                }
                for &u in &self.factors[fi].vars {
                    if !std::mem::replace(&mut seen[u], true) {
                        queue.push(u);
                    }
                }
            }
        }
        mask
    }

    /// Runs `f` with message passing limited to the factors in `mask`.
    pub(crate) fn scoped<R>(&self, mask: Vec<bool>, f: impl FnOnce() -> R) -> R {
        struct Reset<'a>(&'a std::sync::RwLock<Option<Vec<bool>>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                if let Ok(mut s) = self.0.write() {
                    *s = None;
                }
            }
        }
        if let Ok(mut s) = self.scope.write() {
            *s = Some(mask);
        }
        let _reset = Reset(&self.scope);
        f()
    }

    fn satisfied(&self, v: usize) -> bool {
        self.vars[v].evidence.is_some_and(|e| e > 0)
    }

    fn factors_of(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.factors.len()).filter(move |&f| !self.factors[f].memory && self.factors[f].vars.contains(&v))
    }

    /// Breadth-first factors and variables connected to `start` (variables in BFS order).
    fn reachable(&self, start: usize) -> (Vec<usize>, Vec<usize>) {
        let (mut fs, mut vs) = (Vec::new(), vec![start]);
        let mut queue = VecDeque::from([start]);
        while let Some(v) = queue.pop_front() {
            for f in self.factors_of(v) {
                if fs.contains(&f) {
                    continue;
                }
                fs.push(f);
                for &u in &self.factors[f].vars {
                    if !vs.contains(&u) {
                        vs.push(u);
                        queue.push_back(u);
                    }
                }
            }
        }
        (fs, vs)
    }

    /// Loopy sum-product to quiescence. `clamp` adds assumptions on top of working-memory
    /// evidence. A `Condition` slot never receives messages from its factor, and an `Action`
    /// slot never sends any into it.
    fn infer(&self, clamp: impl Fn(usize) -> Option<usize>) -> Vec<Vec<f32>> {
        let mut beliefs = self.infer_raw(&clamp);
        let exponential: Vec<usize> = if self.options.is_empty() {
            Vec::new()
        } else {
            (0..self.vars.len()).filter(|&v| self.options_of(v).exponential).collect()
        };
        if !exponential.is_empty() {
            for (v, b) in self.boltzmann_beliefs(&clamp, &exponential) {
                beliefs[v] = b;
            }
        }
        if !self.options.is_empty() || !self.vector.is_empty() {
            for (v, b) in beliefs.iter_mut().enumerate() {
                *b = self.shape_belief(v, std::mem::take(b));
            }
        }
        beliefs
    }

    fn infer_raw(&self, clamp: impl Fn(usize) -> Option<usize>) -> Vec<Vec<f32>> {
        if let Some(n) = self.particle_count.filter(|_| !self.inference.grid_only()) {
            if let Some((beliefs, _)) = self.infer_particles(&clamp, n) {
                return beliefs;
            }
        }
        if let Some(beliefs) = self.infer_exact(&clamp) {
            return beliefs;
        }
        let (prior, msgs) = self.propagate(clamp);
        self.beliefs(&prior, &msgs)
    }

    /// The beliefs of the exponential predicates `vars` (see [`PredicateOptions::exponential`]):
    /// the Boltzmann distribution `exp(U(x)) / Σ exp(U)` over each one's utility
    /// `U(x) = u_0(x) + Σ_i u_i(x)`.
    ///
    /// The incoming terms are read as additive utilities (log-domain values), not as
    /// probabilities: `u_0` is what working memory says of the predicate (a percept's values;
    /// a value that evidence or a clamp rules out gets `−∞`), and each factor's `u_i(x)` is its
    /// expected value at `x`, `Σ f(x, y) Π_j q_j(y_j)` over the other slots' cavities `q_j` (the
    /// maximum instead under max-product), left unnormalized so its scale is the utility's.
    /// Exponentiating the normalized product of the messages instead, as this once did,
    /// multiplied the utilities rather than adding them and squashed them into `[0, 1]` first,
    /// which flattened a peaked choice (`[0.01, 0.81]` became `[0.31, 0.69]`).
    ///
    /// The cavities come from the exact path when the graph has continuous variables (as region
    /// masses, with each factor at its tabulation over the region grid), else from grid
    /// message passing; particle inference reads exponential predicates the same way.
    fn boltzmann_beliefs(&self, clamp: &impl Fn(usize) -> Option<usize>, vars: &[usize]) -> Vec<(usize, Vec<f32>)> {
        let exact = self.exact_state(clamp);
        let (prior, msgs) = match exact {
            Some(_) => (self.grid_prior(clamp), Vec::new()),
            None => self.propagate(clamp),
        };
        let maximize = self.inference == Inference::MaxProduct;
        let slots = self.slots_by_var();
        let cavity = |u: usize, fi: usize, j: usize| -> Vec<f32> {
            if self.factors[fi].kinds[j] == PatternKind::Action {
                return normalize(vec![1.0; prior[u].len()]);
            }
            match &exact {
                Some(state) => state.grid_belief(self, u, Some((fi, j))),
                None => self.belief_over(u, &prior, &msgs, Some((fi, j)), &slots[u]),
            }
        };
        vars.iter()
            .map(|&v| {
                let mut utility: Vec<f64> =
                    prior[v].iter().map(|&p| if p > 0.0 { p as f64 } else { f64::NEG_INFINITY }).collect();
                for &(fi, s) in &slots[v] {
                    let f = &self.factors[fi];
                    if self.masked(fi) || f.kinds[s] == PatternKind::Condition {
                        continue;
                    }
                    let cavities: Vec<Vec<f32>> =
                        (0..f.vars.len()).map(|j| if j == s { Vec::new() } else { cavity(f.vars[j], fi, j) }).collect();
                    let mut u = vec![0.0f64; utility.len()];
                    for_each_indexed(&f.table, |idx, w| {
                        let q = (0..idx.len())
                            .filter(|&j| j != s)
                            .fold(w as f64, |acc, j| acc * cavities[j][idx[j]] as f64);
                        u[idx[s]] = if maximize { u[idx[s]].max(q) } else { u[idx[s]] + q };
                    });
                    utility.iter_mut().zip(u).for_each(|(a, b)| *a += b);
                }
                let top = utility.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let b = if top.is_finite() {
                    utility.iter().map(|&x| (x - top).exp() as f32).collect()
                } else {
                    vec![1.0; utility.len()]
                };
                (v, normalize(b))
            })
            .collect()
    }

    /// A predicate's options applied to its belief (a distribution; an exponential predicate's
    /// is already its Boltzmann distribution, see [`Self::boltzmann_beliefs`]): normalized to
    /// sum 1 or, for a multi-valued or unnormalized predicate, scaled so the largest value is 1.
    fn shape_belief(&self, v: usize, mut b: Vec<f32>) -> Vec<f32> {
        if self.is_vector(v) {
            let n = b.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 0.0 && n.is_finite() {
                b.iter_mut().for_each(|x| *x /= n);
            }
            return b;
        }
        let o = self.options_of(v);
        if o.normalize && o.unique {
            return normalize(b);
        }
        let max = b.iter().copied().fold(0.0f32, f32::max);
        if max > 0.0 && max.is_finite() {
            b.iter_mut().for_each(|x| *x /= max);
        }
        b
    }

    /// Runs message passing; returns each variable's prior and the final factor-to-variable messages.
    #[allow(clippy::type_complexity)]
    fn propagate(&self, clamp: impl Fn(usize) -> Option<usize>) -> (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>) {
        let prior = self.grid_prior(&clamp);
        let tables: Vec<&ArrayD<f32>> = self.factors.iter().map(|f| &f.table).collect();
        let msgs = self.message_passing(&prior, &tables);
        (prior, msgs)
    }

    /// Each variable's prior over its regions/values: evidence or a clamp, else a percept.
    fn grid_prior(&self, clamp: &impl Fn(usize) -> Option<usize>) -> Vec<Vec<f32>> {
        (0..self.vars.len())
            .map(|v| {
                let d = self.vars[v].schema.domain_size;
                match self.vars[v].evidence.or_else(|| clamp(v)) {
                    Some(x) => one_hot(x, d),
                    None => self.open_prior(v),
                }
            })
            .collect()
    }

    /// What working memory says of `v` without evidence or a clamp: the set of values of a
    /// multi-valued predicate, a percept, the default value of a closed-world predicate, or
    /// nothing (uniform).
    pub(crate) fn open_prior(&self, v: usize) -> Vec<f32> {
        let d = self.vars[v].schema.domain_size;
        if let Some(set) = self.multi.get(&v) {
            return (0..d).map(|x| if set.contains(&x) { 1.0 } else { 0.0 }).collect();
        }
        if let Some(p) = self.percepts.get(&v).or_else(|| self.appraisal_priors.get(&v)) {
            return p.clone();
        }
        if self.vars[v].range.is_none() && self.options_of(v).closed_world && !self.open_world.contains(&v) {
            return one_hot(0, d);
        }
        vec![1.0; d]
    }

    /// Loopy sum-product over `tables` (one per factor, indexed like `prior`'s domains).
    fn message_passing(&self, prior: &[Vec<f32>], tables: &[&ArrayD<f32>]) -> Vec<Vec<Vec<f32>>> {
        self.message_passing_traced(prior, tables, None, None)
    }

    /// [`Self::message_passing`], recording each sweep's largest change and the messages that
    /// changed in it into `trace` (see [`inspect`]).
    ///
    /// `base` is, per variable, what an `Action` slot sends into its factor in place of the
    /// variable's belief: the base measure that "no information" means over the variable's
    /// domain. On the grid (`None`) that is uniform over the values or the equal-width regions;
    /// over particles it is the importance weight of each particle, since a sum over particles
    /// drawn from a proposal `q` estimates an integral only with weights `1/q`.
    ///
    /// Updates are damped adaptively (see [`Damping`]): geometrically, in log space, for
    /// variational messages and EP's messages into continuous variables (the natural
    /// parameters of the messages' exponential family, so a damped EP message stays a
    /// Gaussian quotient), and linearly for sum- and max-product.
    pub(crate) fn message_passing_traced(
        &self,
        prior: &[Vec<f32>],
        tables: &[&ArrayD<f32>],
        base: Option<&[Vec<f32>]>,
        mut trace: Option<&mut inspect::Recorder>,
    ) -> Vec<Vec<Vec<f32>>> {
        let fixed = prior;
        let uniforms: Vec<Vec<f32>> = prior.iter().map(|p| normalize(vec![1.0; p.len()])).collect();
        let uniform = |v: usize| uniforms[v].clone();
        let unobserved = |v: usize| base.map_or_else(|| uniform(v), |b| b[v].clone());
        let mut msgs: Vec<Vec<Vec<f32>>> =
            self.factors.iter().map(|f| f.vars.iter().map(|&v| uniform(v)).collect()).collect();
        // Slots over multi-valued predicates, which are maximized over (Sigma's universal).
        let universal: Vec<Vec<bool>> =
            self.factors.iter().map(|f| f.vars.iter().map(|&v| !self.options_of(v).unique).collect()).collect();
        let maximize = self.inference == Inference::MaxProduct;
        let variational = self.inference == Inference::VariationalMessagePassing;
        let ep = self.inference == Inference::ExpectationPropagation;
        let masked_factors: Vec<bool> = (0..self.factors.len()).map(|fi| self.masked(fi)).collect();
        let masked = |fi: usize| masked_factors[fi];
        let slots = self.slots_by_var();
        // Where each factor slot sits among its variable's slots (see `Cavities`).
        let mut slot_pos: Vec<Vec<usize>> = self.factors.iter().map(|f| vec![0; f.vars.len()]).collect();
        for of_v in &slots {
            for (k, &(fi, s)) in of_v.iter().enumerate() {
                slot_pos[fi][s] = k;
            }
        }
        // Variables some active factor reads: the only ones whose cavities are needed.
        let mut needed = vec![false; self.vars.len()];
        for fi in (0..self.factors.len()).filter(|&fi| !masked(fi)) {
            for &v in &self.factors[fi].vars {
                needed[v] = true;
            }
        }
        // Factors that sit out keep their uniform messages and cost nothing.
        let work: usize = (0..self.factors.len())
            .filter(|&fi| !masked(fi))
            .map(|fi| tables[fi].len() * self.factors[fi].vars.len())
            .sum::<usize>()
            + (0..self.vars.len()).filter(|&v| needed[v]).map(|v| 2 * slots[v].len() * prior[v].len()).sum::<usize>();
        let threads = self.worker_threads(work);
        let inbound_of = |fi: usize, cav: &[Option<Cavities>]| -> Vec<Vec<f32>> {
            let f = &self.factors[fi];
            f.vars
                .iter()
                .enumerate()
                .map(|(s, &v)| {
                    let c = cav[v].as_ref().expect("a variable of an active factor has cavities");
                    match f.kinds[s] {
                        PatternKind::Action => unobserved(v),
                        // Mean field: the other variables' whole beliefs, not cavities.
                        _ if variational => c.full(),
                        _ => c.without(slot_pos[fi][s]),
                    }
                })
                .collect()
        };
        #[cfg(feature = "gpu")]
        let device = (self.gpu && !variational && !ep && !universal.iter().flatten().any(|&u| u))
            .then(|| {
                let domains: Vec<Vec<usize>> =
                    self.factors.iter().map(|f| f.vars.iter().map(|&v| prior[v].len()).collect()).collect();
                gpu::Sweep::new(tables, &domains)
            })
            .flatten();
        let mut damping = Damping::default();
        for _ in 0..BP_ITERS {
            // On the GPU: incoming messages here, the factor products there, normalized here.
            #[cfg(feature = "gpu")]
            let on_gpu = device.as_ref().and_then(|g| {
                let cav = Cavities::all(fixed, &msgs, &slots, &needed, threads);
                let inbound = par_map(self.factors.len(), threads, |fi| {
                    if masked(fi) {
                        self.factors[fi].vars.iter().map(|&v| uniform(v)).collect()
                    } else {
                        inbound_of(fi, &cav)
                    }
                });
                let out = g.run(&inbound, maximize)?;
                Some(
                    out.into_iter()
                        .enumerate()
                        .map(|(fi, slots)| {
                            let f = &self.factors[fi];
                            slots
                                .into_iter()
                                .enumerate()
                                .map(|(s, m)| {
                                    if masked(fi) || f.kinds[s] == PatternKind::Condition {
                                        uniform(f.vars[s])
                                    } else {
                                        normalize(m)
                                    }
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>(),
                )
            });
            #[cfg(not(feature = "gpu"))]
            let on_gpu: Option<Vec<Vec<Vec<f32>>>> = None;
            #[cfg_attr(not(feature = "gpu"), allow(clippy::unnecessary_literal_unwrap))]
            // `None` for a factor that sits out: its messages stay as they are (uniform).
            let next: Vec<Option<Vec<Vec<f32>>>> = on_gpu.map_or_else(
                || {
                    let cav = Cavities::all(fixed, &msgs, &slots, &needed, threads);
                    par_map(self.factors.len(), threads, |fi| {
                        let f = &self.factors[fi];
                        if masked(fi) {
                            return None;
                        }
                        let inbound = inbound_of(fi, &cav);
                        Some(
                            (0..f.vars.len())
                                .map(|s| {
                                    if f.kinds[s] == PatternKind::Condition {
                                        return uniform(f.vars[s]);
                                    }
                                    if variational {
                                        // exp(E_q[log f]) over the other slots.
                                        let mut out = vec![0.0f32; inbound[s].len()];
                                        for_each_indexed(tables[fi], |idx, w| {
                                            let q = (0..inbound.len())
                                                .filter(|&j| j != s)
                                                .fold(1.0, |acc, j| acc * inbound[j][idx[j]]);
                                            out[idx[s]] += q * w.max(1e-30).ln();
                                        });
                                        let top = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                        return normalize(out.into_iter().map(|l| (l - top).exp()).collect());
                                    }
                                    if ep && self.vars[f.vars[s]].range.is_some() {
                                        let mut out = vec![0.0; inbound[s].len()];
                                        for_each_indexed(tables[fi], |idx, w| {
                                            out[idx[s]] += (0..inbound.len())
                                                .filter(|&j| j != s)
                                                .fold(w, |acc, j| acc * inbound[j][idx[j]]);
                                        });
                                        // The cavity is the variable's belief without this
                                        // factor, on an `Action` slot too: its belief does not
                                        // flow into the factor there, but the message still
                                        // meets it in the variable's belief.
                                        let cavity = cav[f.vars[s]]
                                            .as_ref()
                                            .expect("a variable of an active factor has cavities")
                                            .without(slot_pos[fi][s]);
                                        return self.ep_project(f.vars[s], &cavity, normalize(out));
                                    }
                                    if maximize {
                                        // Max-product: every other slot is maximized over.
                                        let mut out = vec![0.0f32; inbound[s].len()];
                                        for_each_indexed(tables[fi], |idx, w| {
                                            let p = (0..inbound.len())
                                                .filter(|&j| j != s)
                                                .fold(w, |acc, j| acc * inbound[j][idx[j]]);
                                            out[idx[s]] = out[idx[s]].max(p);
                                        });
                                        return normalize(out);
                                    }
                                    if !universal[fi].iter().enumerate().any(|(j, &u)| u && j != s) {
                                        let mut out = vec![0.0; inbound[s].len()];
                                        for_each_indexed(tables[fi], |idx, w| {
                                            out[idx[s]] += (0..inbound.len())
                                                .filter(|&j| j != s)
                                                .fold(w, |acc, j| acc * inbound[j][idx[j]]);
                                        });
                                        return normalize(out);
                                    }
                                    // Multi-valued slots are maximized over, the others summed (within
                                    // each assignment of the multi-valued ones).
                                    // One running sum per (value of `s`, assignment of the other
                                    // multi-valued slots), at a mixed-radix position: summed in
                                    // table order, then the largest sum for each value is kept.
                                    let shape = tables[fi].shape();
                                    let mut stride = vec![0usize; shape.len()];
                                    let mut groups_per_value = 1;
                                    for j in (0..shape.len()).rev().filter(|&j| j != s && universal[fi][j]) {
                                        stride[j] = groups_per_value;
                                        groups_per_value *= shape[j];
                                    }
                                    let mut groups = vec![0.0f32; inbound[s].len() * groups_per_value];
                                    for_each_indexed(tables[fi], |idx, w| {
                                        let g = idx[s] * groups_per_value
                                            + (0..idx.len()).map(|j| idx[j] * stride[j]).sum::<usize>();
                                        let p = (0..inbound.len())
                                            .filter(|&j| j != s)
                                            .fold(w, |acc, j| acc * inbound[j][idx[j]]);
                                        groups[g] += p;
                                    });
                                    let out: Vec<f32> = groups
                                        .chunks(groups_per_value)
                                        .map(|c| c.iter().copied().fold(0.0f32, f32::max))
                                        .collect();
                                    normalize(out)
                                })
                                .collect(),
                        )
                    })
                },
                |all| all.into_iter().map(Some).collect(),
            );
            // The largest change the undamped update makes: the residual, which decides
            // convergence.
            let delta = next
                .iter()
                .zip(&msgs)
                .filter_map(|(n, m)| n.as_ref().map(|n| (n, m)))
                .flat_map(|(n, m)| n.iter().flatten().zip(m.iter().flatten()))
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            damping.observe(f64::from(delta), f64::from(BP_TOLERANCE));
            let next: Vec<Option<Vec<Vec<f32>>>> = if damping.share > 0.0 {
                let t = damping.share as f32;
                next.into_iter()
                    .zip(&msgs)
                    .zip(&self.factors)
                    .map(|((n, old), f)| {
                        n.map(|n| {
                            n.into_iter()
                                .zip(old)
                                .zip(&f.vars)
                                .map(|((n, o), &v)| {
                                    let log_space = variational || (ep && self.vars[v].range.is_some());
                                    damp_grid(n, o, t, log_space)
                                })
                                .collect()
                        })
                    })
                    .collect()
            } else {
                next
            };
            if let Some(t) = trace.as_deref_mut() {
                let full: Vec<Vec<Vec<f32>>> =
                    next.iter().zip(&msgs).map(|(n, m)| n.clone().unwrap_or_else(|| m.clone())).collect();
                t.record(&msgs, &full, delta);
            }
            for (m, n) in msgs.iter_mut().zip(next) {
                if let Some(n) = n {
                    *m = n;
                }
            }
            if delta < BP_TOLERANCE {
                break;
            }
        }
        msgs
    }

    /// Expectation propagation's projection of a factor's message `msg` into continuous
    /// variable `v`, given the cavity (its belief without this factor): the tilted belief
    /// `cavity · msg` is moment-matched by a Gaussian (its mean and variance, plus the region
    /// width's own spread), and the message is that Gaussian divided by the cavity.
    fn ep_project(&self, v: usize, cavity: &[f32], msg: Vec<f32>) -> Vec<f32> {
        let Some((lo, hi)) = self.vars[v].range else { return msg };
        if self.vars[v].evidence.is_some() {
            return msg;
        }
        let d = msg.len();
        let w = (hi - lo) / d as f32;
        let centres: Vec<f32> = (0..d).map(|i| lo + (i as f32 + 0.5) * w).collect();
        let tilted = normalize(cavity.iter().zip(&msg).map(|(c, m)| c * m).collect());
        let mean: f32 = tilted.iter().zip(&centres).map(|(p, x)| p * x).sum();
        let var = tilted.iter().zip(&centres).map(|(p, x)| p * (x - mean).powi(2)).sum::<f32>() + w * w / 12.0;
        if !(var.is_finite() && var > 0.0) {
            return msg;
        }
        let q: Vec<f32> = centres.iter().map(|x| (-0.5 * (x - mean).powi(2) / var).exp()).collect();
        let out: Vec<f32> =
            q.iter().zip(cavity).map(|(q, c)| if *c > 1e-12 { (q / c).min(1e12) } else { *q }).collect();
        normalize(out)
    }

    fn belief(&self, v: usize, prior: &[Vec<f32>], msgs: &[Vec<Vec<f32>>], skip: Option<(usize, usize)>) -> Vec<f32> {
        let slots: Vec<(usize, usize)> = self
            .factors
            .iter()
            .enumerate()
            .flat_map(|(fi, f)| f.vars.iter().enumerate().filter(|&(_, &u)| u == v).map(move |(s, _)| (fi, s)))
            .collect();
        self.belief_over(v, prior, msgs, skip, &slots)
    }

    /// Every `(factor, slot)` over each variable, in factor order: what [`Self::belief`] would
    /// find by scanning all factors, computed once for a whole propagation.
    pub(crate) fn slots_by_var(&self) -> Vec<Vec<(usize, usize)>> {
        let mut out = vec![Vec::new(); self.vars.len()];
        for (fi, f) in self.factors.iter().enumerate() {
            for (s, &v) in f.vars.iter().enumerate() {
                out[v].push((fi, s));
            }
        }
        out
    }

    /// The beliefs of every variable, from one propagation's messages.
    pub(crate) fn beliefs(&self, prior: &[Vec<f32>], msgs: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
        let slots = self.slots_by_var();
        (0..self.vars.len()).map(|v| self.belief_over(v, prior, msgs, None, &slots[v])).collect()
    }

    /// [`Self::belief`] over the given `(factor, slot)`s of `v` (see [`Self::slots_by_var`]).
    fn belief_over(
        &self,
        v: usize,
        prior: &[Vec<f32>],
        msgs: &[Vec<Vec<f32>>],
        skip: Option<(usize, usize)>,
        slots: &[(usize, usize)],
    ) -> Vec<f32> {
        let b =
            slots.iter().filter(|&&fs| skip != Some(fs)).fold(prior[v].clone(), |b, &(fi, s)| times(b, &msgs[fi][s]));
        normalize(b)
    }
}

/// One gradient step on factor `f` given its incoming messages `inbound` (one per slot): the
/// normalized function moves `rate` toward the factor's belief, then each group of entries
/// normalized together (per row of the `normal` slot, else the whole table) is renormalized and
/// keeps its total weight. Returns the local partition function before the step, or `None`
/// when it is zero.
///
/// The factor's belief `b(x) = f(x) q(x) / Z`, with `q(x) = Π_j m_{j→f}(x_j)` and
/// `Z = Σ_x f(x) q(x)`, is the posterior over the factor's configurations: the expected
/// sufficient statistics of EM, and the gradient of `log Z` with respect to `log f`. It
/// includes `f` itself, so a slot whose variable is latent (a uniform incoming message) is
/// filled in by what the function already says about it, and hidden values specialize; a
/// step toward `q` alone would give every hidden value the same share whatever `f` says. With
/// every slot observed, `q` is one configuration and both agree.
pub(crate) fn gradient_step(f: &mut FactorNode, inbound: &[Vec<f32>], rate: f32) -> Option<f32> {
    let groups = |idx: &[usize]| -> usize {
        // Rows that are normalized together: all slots except `normal`, or one group.
        f.normal.map_or(0, |n| (0..idx.len()).filter(|&j| j != n).fold(0, |a, j| a * f.table.shape()[j] + idx[j]))
    };
    let n_groups = f.normal.map_or(1, |n| f.table.len() / f.table.shape()[n]);
    let (mut mass, mut z) = (vec![0.0f32; n_groups], 0.0f32);
    let posterior: Vec<f32> = f
        .table
        .indexed_iter()
        .map(|(idx, &w)| {
            let q: f32 = idx.slice().iter().enumerate().map(|(j, &x)| inbound[j][x]).product();
            mass[groups(idx.slice())] += w;
            z += w * q;
            w * q
        })
        .collect();
    if z <= 0.0 || !z.is_finite() {
        return None;
    }
    // Step on p = w / mass toward the belief, then renormalize each group and restore its mass.
    // A group with no mass (a row the function rules out) has no distribution to step on and
    // no mass to restore: it stays zero (floored to `MIN_WEIGHT` below) rather than NaN.
    let mut stepped: Vec<(usize, f32)> = f
        .table
        .indexed_iter()
        .zip(&posterior)
        .map(|((idx, &w), &b)| {
            let g = groups(idx.slice());
            (g, if mass[g] > 0.0 { w / mass[g] + rate * b / z } else { 0.0 })
        })
        .collect();
    let mut sums = vec![0.0f32; n_groups];
    stepped.iter().for_each(|&(g, p)| sums[g] += p);
    stepped.iter_mut().for_each(|(g, p)| *p = if sums[*g] > 0.0 { *p / sums[*g] * mass[*g] } else { 0.0 });
    f.table.iter_mut().zip(stepped).for_each(|(w, (_, p))| *w = p.clamp(MIN_WEIGHT, MAX_FACTOR_VALUE));
    Some(z)
}

/// The predicate an atom name (`Pred` or `Pred(a,b)`) is a ground instance of.
pub(crate) fn atom_base(atom: &str) -> &str {
    atom.split('(').next().unwrap_or(atom)
}

/// Whether two evidence snapshots agree (variables registered since count as unobserved).
fn same_evidence(a: &[Option<usize>], b: &[Option<usize>]) -> bool {
    let n = a.len().max(b.len());
    (0..n).all(|i| a.get(i).copied().flatten() == b.get(i).copied().flatten())
}

fn one_hot(x: usize, d: usize) -> Vec<f32> {
    (0..d).map(|i| if i == x { 1.0 } else { 0.0 }).collect()
}

/// Work per sweep (table entries times slots, plus message products) below which message
/// passing stays on one thread: handing tasks to the pool costs more than it saves.
const PARALLEL_WORK: usize = 1 << 18;
/// Most threads used for message passing by default.
const MAX_THREADS: usize = 8;

impl SigmaEngine {
    /// Threads for a sweep of `work` (see [`SigmaEngine::threads`]).
    pub(crate) fn worker_threads(&self, work: usize) -> usize {
        if work < PARALLEL_WORK {
            return 1;
        }
        match self.threads {
            0 => default_threads(),
            t => t,
        }
    }
}

/// The machine's cores less one (left to the app's interface), from 1 to [`MAX_THREADS`].
pub(crate) fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(1).clamp(1, MAX_THREADS)
}

/// The worker pool of `threads` threads, started on first use and kept: a sweep hands it
/// tasks instead of starting threads, which cost more than a small sweep's work.
fn pool(threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    static POOLS: std::sync::Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>> = std::sync::Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, p)) = pools.iter().find(|(t, _)| *t == threads) {
        return Some(p.clone());
    }
    let p = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("sigma-bp-{i}"))
        .build()
        .ok()
        .map(Arc::new)?;
    pools.push((threads, p.clone()));
    Some(p)
}

/// `(0..n).map(f)` on a pool of up to `threads` threads (see [`pool`]); the results are in
/// order, exactly as on one thread, since each `f(i)` depends on `i` alone.
pub(crate) fn par_map<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    use rayon::prelude::*;
    let threads = threads.min(n);
    match (threads > 1).then(|| pool(threads)).flatten() {
        Some(p) => p.install(|| (0..n).into_par_iter().map(f).collect()),
        None => (0..n).map(f).collect(),
    }
}

/// Calls `f` with each entry of `table` and its index, in the table's logical (row-major)
/// order: what `indexed_iter` does, without building an index for every entry.
pub(crate) fn for_each_indexed(table: &ArrayD<f32>, mut f: impl FnMut(&[usize], f32)) {
    let shape = table.shape();
    let mut idx = vec![0usize; shape.len()];
    for &w in table.iter() {
        f(&idx, w);
        for d in (0..idx.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Slots of a variable above which its cavities come from running products (see [`Cavities`]).
const HUB_SLOTS: usize = 32;

/// Many normalized messages over a wide domain multiply down towards zero: `b · m`, rescaled
/// before the product underflows f32 (the scale is normalized away).
fn times(mut b: Vec<f32>, m: &[f32]) -> Vec<f32> {
    b.iter_mut().zip(m).for_each(|(x, m)| *x *= m);
    let top = b.iter().copied().fold(0.0f32, f32::max);
    if top > 0.0 && top < 1e-12 {
        b.iter_mut().for_each(|x| *x /= top);
    }
    b
}

/// A variable's beliefs for one sweep, with or without one slot's message (its cavities).
///
/// A variable with few slots multiplies its messages afresh for each cavity, in slot order:
/// `O(D²)` products for `D` slots, which is little for small `D`. A hub with more than
/// [`HUB_SLOTS`] (a knowledge base's identifier can have hundreds) keeps running products
/// instead: `prefix[k]` is the prior times the messages of slots `..k`, `suffix[k]` the
/// messages of slots `k..`, and the cavity of slot `k` is `prefix[k] · suffix[k + 1]`, `O(D)` in
/// all. Its beliefs then differ from the slot-order product only by float rounding.
pub(crate) enum Cavities<'a> {
    Few { prior: &'a [f32], msgs: &'a [Vec<Vec<f32>>], slots: &'a [(usize, usize)] },
    Hub { prefix: Vec<Vec<f32>>, suffix: Vec<Vec<f32>> },
}

impl<'a> Cavities<'a> {
    /// Every `needed` variable's cavities; the hubs' running products one hub per task.
    fn all(
        prior: &'a [Vec<f32>],
        msgs: &'a [Vec<Vec<f32>>],
        slots: &'a [Vec<(usize, usize)>],
        needed: &[bool],
        threads: usize,
    ) -> Vec<Option<Self>> {
        let hubs: Vec<usize> = (0..prior.len()).filter(|&v| needed[v] && slots[v].len() > HUB_SLOTS).collect();
        let mut built = par_map(hubs.len(), threads, |i| Cavities::new(&prior[hubs[i]], msgs, &slots[hubs[i]]))
            .into_iter()
            .zip(&hubs)
            .rev()
            .collect::<Vec<_>>();
        (0..prior.len())
            .map(|v| {
                if built.last().is_some_and(|&(_, &h)| h == v) {
                    return built.pop().map(|(c, _)| c);
                }
                needed[v].then(|| Cavities::new(&prior[v], msgs, &slots[v]))
            })
            .collect()
    }

    fn new(prior: &'a [f32], msgs: &'a [Vec<Vec<f32>>], slots: &'a [(usize, usize)]) -> Self {
        if slots.len() <= HUB_SLOTS {
            return Cavities::Few { prior, msgs, slots };
        }
        let mut prefix = Vec::with_capacity(slots.len() + 1);
        prefix.push(prior.to_vec());
        for &(fi, s) in slots {
            let next = times(prefix.last().expect("prefix starts with the prior").clone(), &msgs[fi][s]);
            prefix.push(next);
        }
        let mut suffix = vec![vec![1.0f32; prior.len()]; slots.len() + 1];
        for (k, &(fi, s)) in slots.iter().enumerate().rev() {
            suffix[k] = times(suffix[k + 1].clone(), &msgs[fi][s]);
        }
        Cavities::Hub { prefix, suffix }
    }

    /// The whole belief, every slot's message included.
    fn full(&self) -> Vec<f32> {
        match self {
            Cavities::Few { .. } => self.product(None),
            Cavities::Hub { prefix, .. } => normalize(prefix.last().expect("prefix starts with the prior").clone()),
        }
    }

    /// The belief without the message of slot `k` (the `k`th of the variable's slots).
    fn without(&self, k: usize) -> Vec<f32> {
        match self {
            Cavities::Few { .. } => self.product(Some(k)),
            Cavities::Hub { prefix, suffix } => {
                normalize(prefix[k].iter().zip(&suffix[k + 1]).map(|(a, b)| a * b).collect())
            }
        }
    }

    /// A few-slot variable's belief, skipping slot `skip`: [`SigmaEngine::belief_over`]'s product.
    fn product(&self, skip: Option<usize>) -> Vec<f32> {
        let Cavities::Few { prior, msgs, slots } = self else { unreachable!("only for a few slots") };
        let b = slots
            .iter()
            .enumerate()
            .filter(|&(k, _)| Some(k) != skip)
            .fold(prior.to_vec(), |b, (_, &(fi, s))| times(b, &msgs[fi][s]));
        normalize(b)
    }
}

/// Adaptive damping of synchronous message passing (on the grid and on the exact path).
///
/// Updates run undamped while message passing makes progress, so a tree still converges in as
/// many sweeps as its diameter, exactly as before. Once [`DAMPING_WARM_UP`] sweeps have passed,
/// a residual (the largest change an undamped update would make) that has not halved over the
/// last [`DAMPING_WINDOW`] sweeps means the messages are cycling or wandering instead of
/// settling, as synchronous loopy propagation can. From then on each update keeps a share of
/// the old message: half at first, and a tenth more each further window without progress, up
/// to [`MAX_DAMPING`]. Damping leaves fixed points where they are: a damped update leaves a
/// message unchanged exactly when the undamped one does.
#[derive(Clone, Debug, Default)]
pub(crate) struct Damping {
    /// Share of the old message kept by each update (0: undamped).
    pub(crate) share: f64,
    residuals: Vec<f64>,
    raised_at: Option<usize>,
}

/// Sweeps before [`Damping`] judges progress: enough for a tree of that diameter to settle.
pub(crate) const DAMPING_WARM_UP: usize = 10;
/// Sweeps over which the residual must halve (see [`Damping`]).
pub(crate) const DAMPING_WINDOW: usize = 5;
/// Largest share of the old message a damped update keeps.
pub(crate) const MAX_DAMPING: f64 = 0.8;

impl Damping {
    /// Takes in one sweep's residual: the largest change its undamped update makes.
    pub(crate) fn observe(&mut self, residual: f64, tolerance: f64) {
        let t = self.residuals.len();
        self.residuals.push(residual);
        let waited = self.raised_at.is_none_or(|at| t - at >= DAMPING_WINDOW);
        if t >= DAMPING_WARM_UP && waited && residual > tolerance && residual > 0.5 * self.residuals[t - DAMPING_WINDOW]
        {
            self.share = if self.share == 0.0 { 0.5 } else { (self.share + 0.1).min(MAX_DAMPING) };
            self.raised_at = Some(t);
        }
    }
}

/// A grid message damped toward the old one, keeping share `t` of it: linearly, or in log
/// space (`new^(1-t)·old^t`). In log space a value the new message rules out stays zero, and
/// one the old message had at zero is floored at the smallest positive value, so it recovers.
fn damp_grid(new: Vec<f32>, old: &[f32], t: f32, log_space: bool) -> Vec<f32> {
    let mixed = new.iter().zip(old).map(|(&n, &o)| {
        if !log_space {
            (1.0 - t) * n + t * o
        } else if n > 0.0 {
            ((1.0 - t) * n.ln() + t * o.max(f32::MIN_POSITIVE).ln()).exp()
        } else {
            0.0
        }
    });
    normalize(mixed.collect())
}

pub(crate) fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let sum: f32 = v.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        v.iter_mut().for_each(|x| *x /= sum);
    } else {
        let n = v.len() as f32;
        v.iter_mut().for_each(|x| *x = 1.0 / n);
    }
    v
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_actions;
#[cfg(test)]
mod tests_activation;
#[cfg(test)]
mod tests_affine;
#[cfg(test)]
mod tests_architecture;
#[cfg(test)]
mod tests_audit;
#[cfg(test)]
mod tests_autonomy;
#[cfg(test)]
mod tests_blocks;
#[cfg(test)]
mod tests_categorize;
#[cfg(test)]
mod tests_causes;
#[cfg(test)]
mod tests_code;
#[cfg(test)]
mod tests_commonsense;
#[cfg(test)]
mod tests_console;
#[cfg(test)]
mod tests_continuous;
#[cfg(test)]
mod tests_continuous_args;
#[cfg(test)]
mod tests_continuous_math;
#[cfg(test)]
mod tests_conversation;
#[cfg(test)]
mod tests_decision;
#[cfg(test)]
mod tests_decision_cycle;
#[cfg(test)]
mod tests_desktop;
#[cfg(test)]
mod tests_docs;
#[cfg(test)]
mod tests_exact;
#[cfg(test)]
mod tests_failures;
#[cfg(test)]
mod tests_files;
#[cfg(test)]
mod tests_folders;
#[cfg(test)]
mod tests_forgetting;
#[cfg(test)]
mod tests_gaps;
#[cfg(test)]
mod tests_generalize;
#[cfg(test)]
mod tests_gpu;
#[cfg(test)]
mod tests_graph_memory;
#[cfg(test)]
mod tests_hardening;
#[cfg(test)]
mod tests_hierarchy;
#[cfg(test)]
mod tests_knowledge;
#[cfg(test)]
mod tests_language;
#[cfg(test)]
mod tests_learning;
#[cfg(test)]
mod tests_lifted;
#[cfg(test)]
mod tests_map;
#[cfg(test)]
mod tests_mapped;
#[cfg(test)]
mod tests_memory;
#[cfg(test)]
mod tests_mind;
#[cfg(test)]
mod tests_models;
#[cfg(test)]
mod tests_neural;
#[cfg(test)]
mod tests_opencyc;
#[cfg(test)]
mod tests_operators;
#[cfg(test)]
mod tests_options;
#[cfg(test)]
mod tests_owl;
#[cfg(test)]
mod tests_parse;
#[cfg(test)]
mod tests_particles;
#[cfg(test)]
mod tests_planner;
#[cfg(test)]
mod tests_procedures;
#[cfg(test)]
mod tests_rephrase;
#[cfg(test)]
mod tests_rl;
#[cfg(test)]
mod tests_rosie;
#[cfg(test)]
mod tests_routines;
#[cfg(test)]
mod tests_seeing;
#[cfg(test)]
mod tests_smaller;
#[cfg(test)]
mod tests_soar_rules;
#[cfg(test)]
mod tests_substates;
#[cfg(test)]
mod tests_svs;
#[cfg(test)]
mod tests_sync;
#[cfg(test)]
mod tests_told;
#[cfg(test)]
mod tests_tooling;
#[cfg(test)]
mod tests_v2;
#[cfg(test)]
mod tests_web;
#[cfg(test)]
mod tests_wordnet;
#[cfg(test)]
mod tests_world;
