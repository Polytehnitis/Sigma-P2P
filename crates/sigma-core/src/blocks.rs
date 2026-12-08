//! Building blocks Sigma invents: action sequences it keeps reusing become new steps.
//!
//! Learned skills (see [`crate::hierarchy`]) are indexed by the goal they reached, so they help
//! only when the same goal comes back. People also notice *how* they keep doing things: take
//! it, wash it, chop it, put it in the pot, whatever "it" is. That routine becomes one thing
//! they can do, and a longer task is planned in routines instead of in single moves. This
//! module does that for Sigma, in the manner of macro-operators (STRIPS's MACROPs, Korf's
//! macro-operators, MACRO-FF) and of the chunking of repeated sequences in human skill:
//!
//! * **What Sigma did.** Every action Sigma watches or takes that changed something goes on an
//!   [`ActionTrace`]; one that changed nothing breaks the trace, so no block spans it.
//! * **What keeps coming back.** Every stretch of 2 to [`MAX_BLOCK_STEPS`] actions on the trace
//!   is *variablized* as general action models are (see [`crate::lifted`]): each object becomes
//!   a variable by its first appearance, so `take(carrot) wash(carrot)` and `take(leek)
//!   wash(leek)` are both `take(?1) ; wash(?1)`. A stretch counts only when each of its
//!   actions needs something an earlier one in it brought about (by their learned schemas),
//!   so two actions that only happened to follow each other are no block. A pattern seen at
//!   least [`MIN_USES`] times, on at least two different groundings, is a [`Block`]. A block
//!   that only ever occurred inside a longer one is left out, so the longer one stands for
//!   both. The blocks that save the most steps are kept ([`MAX_BLOCKS`]).
//! * **A new step.** When planning, each block is put in for every binding of its variables
//!   to objects whose actions Sigma has schemas for, general ones included, so a block learned
//!   on carrots also chops leeks. Its schema is the sequence's: what it needs that its own
//!   steps do not bring about, and what it leaves changed, as a learned skill's is (see
//!   [`crate::hierarchy::regress`]). It costs what its steps cost, so plans stay as short as
//!   before, but the search takes it as one step: a plan of four routines and two moves is six
//!   steps deep, not eighteen, and the planner's bounds ([`crate::planner::MAX_PLAN_LENGTH`]
//!   steps) reach much further. A sequence that can never be taken as a whole (a step needs
//!   what an earlier one undid, or two need one thing held two ways) is no step. Finding the
//!   bindings is a search of its own, bounded ([`MAX_INSTANCES`] steps, after looking at
//!   [`MAX_GROUNDING_WORK`] actions), so a block of six steps over many objects cannot hold up
//!   planning, whether or not any binding fits.
//! * **Carried out step by step.** A plan that uses a block is unfolded into the block's
//!   actions before it is carried out, so each action goes through monitoring, confirmation,
//!   undo and chunking as any other, and the skill learned from the plan lists them.
//!
//! The trace is kept on this device with the schemas (see [`crate::storage`]); blocks are mined
//! from it whenever they are needed, so nothing else is stored or synced.
//! `building_blocks_off = true` turns blocks off.

use crate::lifted::split_call;
use crate::planner::{ActionSchema, Plan, PlanStep};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;

/// Prefix of the name of a block's step in a plan, before it is unfolded.
pub const BLOCK_PREFIX: &str = "block:";
/// What separates a block's actions in its step's name.
const SEPARATOR: &str = " ; ";
/// Most actions kept on the trace.
pub const MAX_TRACE: usize = 512;
/// Most actions in a block.
pub const MAX_BLOCK_STEPS: usize = 6;
/// Least times a pattern is seen before it is a block.
pub const MIN_USES: usize = 2;
/// Most blocks used at once.
pub const MAX_BLOCKS: usize = 16;
/// Most groundings of one block put in a search.
pub const MAX_INSTANCES: usize = 64;
/// Most actions looked at while grounding one block. Each step of a block may be any action of
/// its name, so a block of [`MAX_BLOCK_STEPS`] steps over `n` actions of each name has up to
/// `n^6` groundings to try, and when few or none of them fit (the last step needs an object
/// none of the earlier ones were taken on) there is nothing else to stop the search.
pub const MAX_GROUNDING_WORK: usize = 4096;
/// Longest action name kept on the trace.
const MAX_NAME: usize = 256;

/// The actions Sigma watched or took, in order. `None` marks an action that changed nothing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ActionTrace {
    steps: VecDeque<Option<String>>,
}

impl ActionTrace {
    /// Adds an action; `worked` says whether anything changed when it was taken.
    pub fn push(&mut self, action: &str, worked: bool) {
        if worked && action.len() <= MAX_NAME {
            self.steps.push_back(Some(action.to_string()));
        } else if self.steps.back().is_some_and(Option::is_some) {
            self.steps.push_back(None);
        }
        while self.steps.len() > MAX_TRACE {
            self.steps.pop_front();
        }
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The actions in order, `None` where the trace breaks.
    pub fn iter(&self) -> impl Iterator<Item = Option<&str>> {
        self.steps.iter().map(|s| s.as_deref())
    }

    /// Bounded decoding of a stored trace; anything malformed gives an empty one.
    pub fn decode(bytes: &[u8]) -> Self {
        let mut t: Self = postcard::from_bytes(bytes).unwrap_or_default();
        t.steps.retain(|s| s.as_ref().is_none_or(|a| !a.is_empty() && a.len() <= MAX_NAME));
        while t.steps.len() > MAX_TRACE {
            t.steps.pop_front();
        }
        t
    }
}

/// The actions Sigma has schemas for, by name and number of arguments, with their arguments.
type ByName<'a> = HashMap<(&'a str, usize), Vec<(&'a ActionSchema, Vec<&'a str>)>>;
/// For a name, a number of arguments, a position and an object: the actions of that name
/// with that object in that position, by index into their list in [`ByName`].
type ByArg<'a> = HashMap<(&'a str, usize, usize, &'a str), Vec<usize>>;

/// One action of a block: its name and, for each argument, the block's variable (0 for `?1`).
pub type BlockStep = (String, Vec<usize>);

/// An action sequence Sigma keeps reusing, over variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub steps: Vec<BlockStep>,
    /// Number of variables.
    pub variables: usize,
    /// Times it occurred on the trace.
    pub uses: usize,
    /// Different bindings of its variables it occurred with.
    pub groundings: usize,
}

impl Block {
    /// Steps a plan saves each time it uses the block.
    pub fn saving(&self) -> usize {
        self.uses * (self.steps.len() - 1)
    }

    /// Its actions with `binding` put in for its variables.
    pub fn instantiate(&self, binding: &[&str]) -> Vec<String> {
        self.steps.iter().map(|(name, vars)| call(name, vars.iter().map(|&v| binding[v]))).collect()
    }
}

impl fmt::Display for Block {
    /// `take(?1) ; wash(?1) ; chop(?1)`
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<String> = (1..=self.variables).map(|i| format!("?{i}")).collect();
        let binding: Vec<&str> = names.iter().map(String::as_str).collect();
        write!(f, "{}", self.instantiate(&binding).join(SEPARATOR))
    }
}

fn call<'a>(name: &str, args: impl Iterator<Item = &'a str>) -> String {
    let args: Vec<&str> = args.collect();
    if args.is_empty() {
        name.to_string()
    } else {
        format!("{name}({})", args.join(","))
    }
}

/// An action's name and arguments (none for a name without them).
fn parts(action: &str) -> (&str, Vec<&str>) {
    split_call(action).unwrap_or((action, Vec::new()))
}

/// A stretch of actions with each object made a variable by its first appearance, and the
/// objects in that order.
fn variablize(window: &[&str]) -> (Vec<BlockStep>, Vec<String>) {
    let mut objects: Vec<String> = Vec::new();
    let steps = window
        .iter()
        .map(|a| {
            let (name, args) = parts(a);
            let vars = args
                .iter()
                .map(|x| {
                    objects.iter().position(|o| o == x).unwrap_or_else(|| {
                        objects.push(x.to_string());
                        objects.len() - 1
                    })
                })
                .collect();
            (name.to_string(), vars)
        })
        .collect();
    (steps, objects)
}

/// The blocks on `trace`, most steps saved first. `schema` gives each action's learned schema;
/// an action without one ends every stretch it is in.
pub fn mine<'a>(trace: &'a ActionTrace, schema: impl Fn(&str) -> Option<&'a ActionSchema>) -> Vec<Block> {
    let actions: Vec<Option<&str>> = trace.iter().collect();
    struct Seen {
        steps: Vec<BlockStep>,
        variables: usize,
        at: Vec<(usize, usize)>,
        groundings: BTreeSet<Vec<String>>,
    }
    let mut seen: HashMap<Vec<BlockStep>, Seen> = HashMap::new();
    for i in 0..actions.len() {
        let Some(first) = actions[i].and_then(&schema) else { continue };
        let mut produced: BTreeMap<&str, usize> = first.effects.iter().map(|(a, x)| (a.as_str(), *x)).collect();
        for len in 2..=MAX_BLOCK_STEPS {
            let j = i + len - 1;
            let Some(s) = actions.get(j).copied().flatten().and_then(&schema) else { break };
            // It needs something an earlier step brought about, and nothing one undid.
            let linked = s.preconditions.iter().any(|(a, x)| produced.get(a.as_str()) == Some(x));
            let undone = s.preconditions.iter().any(|(a, x)| produced.get(a.as_str()).is_some_and(|y| y != x));
            if !linked || undone {
                break;
            }
            produced.extend(s.effects.iter().map(|(a, x)| (a.as_str(), *x)));
            let window: Vec<&str> = actions[i..=j].iter().map(|a| a.expect("checked")).collect();
            let (steps, objects) = variablize(&window);
            let entry = seen.entry(steps.clone()).or_insert_with(|| Seen {
                steps,
                variables: objects.len(),
                at: Vec::new(),
                groundings: BTreeSet::new(),
            });
            entry.at.push((i, len));
            entry.groundings.insert(objects);
        }
    }
    let mut found: Vec<Seen> =
        seen.into_values().filter(|s| s.at.len() >= MIN_USES && s.groundings.len() >= 2).collect();
    // A block that only ever occurred inside longer ones adds nothing to them.
    let inside = |(i, len): (usize, usize), (j, l): (usize, usize)| l > len && j <= i && i + len <= j + l;
    let all_at: Vec<(usize, usize)> = found.iter().flat_map(|s| s.at.iter().copied()).collect();
    found.retain(|s| !s.at.iter().all(|&o| all_at.iter().any(|&p| inside(o, p))));
    let mut blocks: Vec<Block> = found
        .into_iter()
        .map(|s| Block { steps: s.steps, variables: s.variables, uses: s.at.len(), groundings: s.groundings.len() })
        .collect();
    blocks.sort_by(|a, b| b.saving().cmp(&a.saving()).then_with(|| a.to_string().cmp(&b.to_string())));
    blocks.truncate(MAX_BLOCKS);
    blocks
}

/// The name of the step that stands for `actions`, in a plan before it is unfolded.
fn step_name(actions: &[String]) -> String {
    format!("{BLOCK_PREFIX}{}", actions.join(SEPARATOR))
}

/// The actions a block's step stands for; `None` for any other step.
pub fn unfold_name(step: &str) -> Option<Vec<&str>> {
    step.strip_prefix(BLOCK_PREFIX).map(|s| s.split(SEPARATOR).collect())
}

/// What `steps`, taken in order, need and do, as one step that costs what they cost. `None`
/// when the sequence can never be taken as a whole (a step needs something an earlier one
/// undid, or two need one thing held two ways; see [`crate::hierarchy::regress`]) or changes
/// nothing.
fn compose(steps: &[&ActionSchema]) -> Option<ActionSchema> {
    let (preconditions, effects) = crate::hierarchy::regress(steps)?;
    if effects.is_empty()
        || preconditions.len() > crate::planner::MAX_FACTS
        || effects.len() > crate::planner::MAX_FACTS
    {
        return None;
    }
    let names: Vec<String> = steps.iter().map(|s| s.action.clone()).collect();
    let pre: Vec<(&str, usize)> = preconditions.iter().map(|(a, x)| (a.as_str(), *x)).collect();
    let eff: Vec<(&str, usize)> = effects.iter().map(|(a, x)| (a.as_str(), *x)).collect();
    let mut schema = ActionSchema::new(&step_name(&names), &pre, &eff);
    schema.extra_cost = steps.iter().map(|s| s.cost()).sum::<f32>() - schema.cost();
    Some(schema)
}

/// Every grounding of `block` over the actions of `schemas` (at most [`MAX_INSTANCES`]), as
/// one step each. Different variables stand for different objects, as they did on the trace.
///
/// The search is depth first, one step of the block at a time, and stops after looking at
/// [`MAX_GROUNDING_WORK`] actions, whatever it has found by then. So that the bound is spent
/// on groundings that can fit: a step with an object already bound looks only at the actions
/// that have it in that place, a sequence that can no longer be taken as a whole (a step needs
/// what an earlier one undid) is dropped at the step that breaks it, and a binding is dropped
/// as soon as a later step whose objects it binds has no action to match.
pub fn instances(block: &Block, schemas: &[&ActionSchema]) -> Vec<ActionSchema> {
    let mut by_name: ByName = HashMap::new();
    for s in schemas {
        if s.action.starts_with(BLOCK_PREFIX) {
            continue;
        }
        let (name, args) = parts(&s.action);
        by_name.entry((name, args.len())).or_default().push((s, args));
    }
    let mut by_arg: ByArg = HashMap::new();
    for (&(name, arity), actions) in &by_name {
        for (i, (_, args)) in actions.iter().enumerate() {
            for (position, &x) in args.iter().enumerate() {
                by_arg.entry((name, arity, position, x)).or_default().push(i);
            }
        }
    }
    let mut g = Grounding {
        block,
        by_name: &by_name,
        by_arg: &by_arg,
        binding: vec![None; block.variables],
        chosen: Vec::new(),
        out: Vec::new(),
        work: 0,
    };
    g.ground(0);
    g.out
}

/// The actions one step of a block may be: all those of its name, and, when one of its objects
/// is bound, the indices among them of those with it in its place.
type Candidates<'a> = (&'a [(&'a ActionSchema, Vec<&'a str>)], Option<&'a [usize]>);

/// One search for the groundings of a block (see [`instances`]).
struct Grounding<'a> {
    block: &'a Block,
    by_name: &'a ByName<'a>,
    by_arg: &'a ByArg<'a>,
    binding: Vec<Option<&'a str>>,
    chosen: Vec<&'a ActionSchema>,
    out: Vec<ActionSchema>,
    /// Actions looked at so far.
    work: usize,
}

impl<'a> Grounding<'a> {
    fn done(&self) -> bool {
        self.out.len() >= MAX_INSTANCES || self.work >= MAX_GROUNDING_WORK
    }

    /// The actions step `(name, vars)` of the block may be under the binding so far: all of
    /// its name, or, when one of its objects is bound, those with that object in its place
    /// (the fewest such). `None` when there are none.
    fn candidates(&self, name: &'a str, vars: &[usize]) -> Option<Candidates<'a>> {
        let by_name = self.by_name;
        let by_arg = self.by_arg;
        let (&(key, arity), all) = by_name.get_key_value(&(name, vars.len()))?;
        let mut narrowest: Option<&'a [usize]> = None;
        for (position, &v) in vars.iter().enumerate() {
            let Some(x) = self.binding[v] else { continue };
            let these = by_arg.get(&(key, arity, position, x)).map_or(&[][..], Vec::as_slice);
            if narrowest.is_none_or(|n| these.len() < n.len()) {
                narrowest = Some(these);
            }
        }
        if narrowest.is_some_and(<[usize]>::is_empty) {
            return None;
        }
        Some((all.as_slice(), narrowest))
    }

    /// Whether action `args` fits step `vars` under the binding so far.
    fn matches(&self, vars: &[usize], args: &[&'a str]) -> bool {
        vars.iter().zip(args).all(|(&v, &x)| match self.binding[v] {
            Some(b) => b == x,
            None => !self.binding.contains(&Some(x)),
        })
    }

    /// Whether every step after `k` that the binding so far reaches has an action that fits it.
    fn rest_can_fit(&mut self, k: usize) -> bool {
        let block = self.block;
        for (name, vars) in &block.steps[k + 1..] {
            if vars.iter().all(|&v| self.binding[v].is_none()) {
                continue;
            }
            let Some((all, narrowed)) = self.candidates(name, vars) else { return false };
            let Some(narrowed) = narrowed else { continue };
            let mut fits = false;
            for &i in narrowed {
                self.work += 1;
                if self.matches(vars, &all[i].1) {
                    fits = true;
                    break;
                }
                if self.done() {
                    return false;
                }
            }
            if !fits {
                return false;
            }
        }
        true
    }

    fn ground(&mut self, k: usize) {
        if self.done() {
            return;
        }
        let block = self.block;
        let Some((name, vars)) = block.steps.get(k) else {
            self.out.extend(compose(&self.chosen));
            return;
        };
        let Some((all, narrowed)) = self.candidates(name, vars) else { return };
        let count = narrowed.map_or(all.len(), <[usize]>::len);
        // The variables this step binds, to unbind before the next candidate.
        let mut bound: Vec<usize> = Vec::with_capacity(vars.len());
        for c in 0..count {
            if self.done() {
                return;
            }
            self.work += 1;
            let (schema, args) = &all[narrowed.map_or(c, |n| n[c])];
            if !self.matches(vars, args) {
                continue;
            }
            for (&v, &x) in vars.iter().zip(args) {
                if self.binding[v].is_none() {
                    self.binding[v] = Some(x);
                    bound.push(v);
                }
            }
            self.chosen.push(schema);
            if crate::hierarchy::regress(&self.chosen).is_some() && self.rest_can_fit(k) {
                self.ground(k + 1);
            }
            self.chosen.pop();
            for v in bound.drain(..) {
                self.binding[v] = None;
            }
        }
    }
}

/// `plan` with each block's step replaced by the steps it stands for, as `schemas` have them.
/// `None` when one of them is missing. Also returns how many steps came from blocks.
pub fn unfold(plan: Plan, schemas: &[&ActionSchema]) -> Option<(Plan, usize)> {
    let mut steps = Vec::new();
    let mut from_blocks = 0;
    for step in plan.steps {
        let Some(actions) = unfold_name(&step.action) else {
            steps.push(step);
            continue;
        };
        for a in actions {
            let s = schemas.iter().find(|s| s.action == a)?;
            steps.push(PlanStep {
                action: a.to_string(),
                preconditions: s.preconditions.clone(),
                effects: s.effects.clone(),
            });
            from_blocks += 1;
        }
    }
    Some((Plan { steps, ..plan }, from_blocks))
}
