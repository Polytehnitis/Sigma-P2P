//! A world model beyond the desktop: what everyday things are like, where things are, what
//! takes time and what follows from what, used when Sigma plans and when it learns.
//!
//! Sigma learns what its actions do by watching what changes (see [`crate::planner`]). On its
//! own that leaves three gaps, which the world model fills:
//!
//! * **What things are like (physical knowledge).** A learned action can need different
//!   things for different kinds of object (a fragile thing must be wrapped before it is
//!   packed; see [`crate::lifted`]). Sigma could tell which kind a new object is only when it
//!   was shown. Now it knows: [`properties`] says what an everyday thing is like (fragile,
//!   liquid, sharp, a container, edible, perishable, electric, heavy, hot, flammable, soft,
//!   absorbent, waterproof) from a table written for Sigma (`knowledge/world/things.txt`) and,
//!   for things the table does not list, from the nearest kind above them in WordNet: a
//!   wineglass is a glass, so it is fragile; wine is a beverage, so it is a liquid; a chisel
//!   is an edge tool, so it is sharp. [`knows`] answers one atom such as `fragile(vase)` or
//!   `container(mug)` (the second through WordNet's kinds too). When the host has such an
//!   atom and does not observe it, planning takes what the world model knows of it, as it
//!   takes what the user told (see [`crate::told_plans`]); what is observed always wins.
//! * **Laws (spatial and causal knowledge).** Some facts are not what an action does but
//!   what follows from what it did: push a box into the hall and what is inside it is in the
//!   hall too, however deep it is packed. A [`Law`] says a fact holds in every state where
//!   others do (`within(?x,?r) :- inside(?x,?c), within(?c,?r).`). Sigma starts with laws of
//!   space (`knowledge/world/laws.txt`: where a thing is, in rooms, inside containers, on
//!   things and in hand), and the host can declare its own ([`WorldModel::declare_law`]). A
//!   predicate that heads a law is *derived*: the planner recomputes it after every step it
//!   imagines, so it predicts what a step does to everything it was not about, and learning
//!   leaves derived facts out of what an action does (pushing the box does not *do* anything
//!   to the cup in it; the cup is where the box is).
//! * **Processes (temporal knowledge).** Some changes take time and no action: water boils a
//!   few minutes after the kettle is switched on, bread toasts while it is in the toaster.
//!   Sigma learns these by watching. A change about things the last action was not about
//!   (`boiled(kettle)` after `wait`) is not that action's doing when something about the same
//!   things had held for a while (`on(kettle)`, `full(kettle)`); it is a [`Process`]: the
//!   facts that held every time it happened (with the things as variables, so it carries to a
//!   new kettle), and how many steps they had held, the fewest seen. A process is trusted
//!   once seen [`MIN_PROCESS_OBSERVATIONS`] times, and as long as it happened at least as
//!   often as it was due and did not. Planning then runs processes forward as it imagines
//!   steps: the kettle boils three steps after it is switched on, whatever Sigma does
//!   meanwhile, so the best plan switches it on first and makes the toast while it heats,
//!   and waits (the host's [`WAIT`] action) only when nothing else is left to do.
//!
//! The world model is on by default; [`WorldModel::on`] turns it off (for comparison: the
//! benchmark's `--no-world-model`).
//!
//! What it learns is kept: the laws the host declared and the processes seen are persisted
//! with the memories ([`crate::FactorStore::save_memories`], restored at start) and synced to
//! the user's paired devices, one register per law (`world/law/…`, a grow-only set) and one per
//! process (`world/process/…`, newest wins), so a kettle watched on the phone boils on the PC
//! too. What arrives from elsewhere is checked ([`WorldMemory::is_valid`]) before it is used.

use crate::lifted::split_call;
use crate::planner::{Fact, State};
use crate::wordnet::{wordnet, Pos};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{OnceLock, RwLock};

/// The properties of everyday things (see the module docs).
pub const THINGS_SOURCE: &str = include_str!("../knowledge/world/things.txt");
/// The laws Sigma starts with.
pub const LAWS_SOURCE: &str = include_str!("../knowledge/world/laws.txt");
/// The host's action for letting time pass, used by planning when a process is under way.
pub const WAIT: &str = "wait";
/// Times a process must be seen before it is trusted.
pub const MIN_PROCESS_OBSERVATIONS: usize = 2;
/// States remembered to tell how long facts have held.
const HISTORY: usize = 64;
/// Observations kept per process.
const MAX_OBSERVATIONS: usize = 16;
/// Senses of a word looked through for one the table knows.
const SENSES: usize = 4;
/// Prefix of a planning-state atom counting the steps a process has run.
const TIMER: &str = "@t:";
/// Most laws the host may declare (and that are accepted from paired devices).
pub const MAX_LAWS: usize = 256;
/// Most processes kept (and accepted from paired devices).
pub const MAX_PROCESSES: usize = 1024;
/// Longest atom a persisted or synced law or process may hold.
const MAX_ATOM: usize = 256;
/// Most conditions one observation of a process may hold.
const MAX_CONDITIONS: usize = 64;

/// The table of things: kind -> (property -> whether it has it).
fn table() -> &'static HashMap<String, BTreeMap<String, bool>> {
    static TABLE: OnceLock<HashMap<String, BTreeMap<String, bool>>> = OnceLock::new();
    TABLE.get_or_init(|| parse_things(THINGS_SOURCE))
}

/// Reads the format of `knowledge/world/things.txt`.
pub fn parse_things(source: &str) -> HashMap<String, BTreeMap<String, bool>> {
    let mut out: HashMap<String, BTreeMap<String, bool>> = HashMap::new();
    for line in source.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let Some((kind, props)) = line.split_once(':') else { continue };
        let entry = out.entry(kind.trim().replace('_', " ")).or_default();
        for p in props.split_whitespace() {
            match p.strip_prefix('-') {
                Some(p) => entry.insert(p.to_string(), false),
                None => entry.insert(p.to_string(), true),
            };
        }
    }
    out
}

/// Every property the table uses.
pub fn known_properties() -> BTreeSet<&'static str> {
    table().values().flat_map(|m| m.keys().map(String::as_str)).collect()
}

/// A thing's name as a WordNet noun: lowercase, `_` and `-` as spaces, digits dropped
/// (`cup2` is a cup).
fn noun(thing: &str) -> String {
    let s: String = thing.trim().to_lowercase().replace(['_', '-'], " ");
    s.trim_end_matches(|c: char| c.is_ascii_digit()).trim().to_string()
}

/// What the world model knows of `thing`'s properties: each property it has (true) or lacks
/// although its kind has it (false). The table's own entry for the thing comes first; then,
/// for the first of its common WordNet senses that reaches a kind the table lists, each kind
/// above it, nearest first; for each property, the nearest kind that mentions it decides.
/// Empty when nothing is known of the thing.
pub fn properties(thing: &str) -> BTreeMap<String, bool> {
    let table = table();
    let word = noun(thing);
    let mut out: BTreeMap<String, bool> = BTreeMap::new();
    let take = |m: &BTreeMap<String, bool>, out: &mut BTreeMap<String, bool>| {
        for (p, &v) in m {
            out.entry(p.clone()).or_insert(v);
        }
    };
    let bases: Vec<String> = {
        let mut b = wordnet().base_forms(&word, Pos::Noun);
        if !b.contains(&word) {
            b.insert(0, word.clone());
        }
        b
    };
    for b in &bases {
        if let Some(m) = table.get(b) {
            take(m, &mut out);
        }
    }
    let wn = wordnet();
    for s in wn.senses(&word, Pos::Noun).into_iter().take(SENSES) {
        let chain: Vec<usize> = std::iter::once(s).chain(wn.ancestors(s)).collect();
        let hits: Vec<&BTreeMap<String, bool>> =
            chain.iter().flat_map(|&a| wn.lemmas(a)).filter_map(|l| table.get(l.as_str())).collect();
        if hits.is_empty() {
            continue;
        }
        for m in hits {
            take(m, &mut out);
        }
        break;
    }
    out
}

/// Whether `thing` has `property` (`fragile`, `liquid`, …), as far as the world model knows.
pub fn has_property(thing: &str, property: &str) -> Option<bool> {
    properties(thing).get(property).copied()
}

/// What the world model knows of the atom `p(x)`: whether `x` has the property `p`, or else
/// whether `x` is a kind of `p` in WordNet (`container(mug)`, `lamp(desklamp)`). `None` for
/// anything else, and for an atom with no argument or more than one.
pub fn knows(atom: &str) -> Option<bool> {
    let (p, args) = split_call(atom)?;
    let [x] = args.as_slice() else { return None };
    let p = p.trim().to_lowercase();
    if known_properties().contains(p.as_str()) {
        return Some(has_property(x, &p).unwrap_or(false));
    }
    let (x, class) = (noun(x), p.replace('_', " "));
    if !wordnet().has(&class, Pos::Noun) || wordnet().senses(&x, Pos::Noun).is_empty() {
        return None;
    }
    Some(x == class || wordnet().base_forms(&x, Pos::Noun).contains(&class) || wordnet().is_a(&x, &class))
}

/// A term of a pattern: a variable (`?x`) or a constant.
fn is_var(t: &str) -> bool {
    t.starts_with('?')
}

/// Bindings of variables to constants.
pub type Binding = BTreeMap<String, String>;

/// `pattern` matched against `atom`, extending `b`. False when they do not match.
fn unify(pattern: &str, atom: &str, b: &mut Binding) -> bool {
    let (Some((pf, pa)), Some((af, aa))) = (split_call(pattern), split_call(atom)) else {
        return pattern == atom;
    };
    if pf != af || pa.len() != aa.len() {
        return false;
    }
    let mut added = Vec::new();
    for (p, a) in pa.iter().zip(&aa) {
        if is_var(p) {
            match b.get(*p) {
                Some(v) if v != a => {
                    added.iter().for_each(|k: &String| {
                        b.remove(k);
                    });
                    return false;
                }
                Some(_) => {}
                None => {
                    b.insert(p.to_string(), a.to_string());
                    added.push(p.to_string());
                }
            }
        } else if p != a {
            added.iter().for_each(|k: &String| {
                b.remove(k);
            });
            return false;
        }
    }
    true
}

/// `pattern` with `b`'s values put in. `None` when a variable is unbound.
pub fn ground(pattern: &str, b: &Binding) -> Option<String> {
    let Some((f, args)) = split_call(pattern) else { return Some(pattern.to_string()) };
    let args: Option<Vec<&str>> =
        args.iter().map(|a| if is_var(a) { b.get(*a).map(String::as_str) } else { Some(*a) }).collect();
    Some(format!("{f}({})", args?.join(",")))
}

/// The functor and arity of an atom or pattern.
fn signature(atom: &str) -> (String, usize) {
    split_call(atom).map_or((atom.to_string(), 0), |(f, a)| (f.to_string(), a.len()))
}

/// Every binding under which all of `body` holds in `facts` (atom -> value).
fn matches(body: &[Fact], facts: &HashMap<(String, usize), Vec<(&str, usize)>>) -> Vec<Binding> {
    let mut out = vec![Binding::new()];
    for (pattern, value) in body {
        let Some(candidates) = facts.get(&signature(pattern)) else { return Vec::new() };
        let mut next = Vec::new();
        for b in &out {
            for &(atom, x) in candidates {
                if x != *value {
                    continue;
                }
                let mut b2 = b.clone();
                if unify(pattern, atom, &mut b2) {
                    next.push(b2);
                }
            }
        }
        out = next;
        if out.is_empty() {
            break;
        }
    }
    out
}

/// The facts of `state`, by functor and arity.
fn index<'a>(
    facts: impl IntoIterator<Item = (&'a String, &'a usize)>,
) -> HashMap<(String, usize), Vec<(&'a str, usize)>> {
    let mut out: HashMap<(String, usize), Vec<(&str, usize)>> = HashMap::new();
    for (a, &x) in facts {
        if !a.starts_with(TIMER) {
            out.entry(signature(a)).or_default().push((a.as_str(), x));
        }
    }
    out
}

/// A fact that holds in every state where others do: `head :- body.`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Law {
    pub head: Fact,
    pub body: Vec<Fact>,
}

impl std::fmt::Display for Law {
    /// The law as [`Law::parse`] reads it.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let body: Vec<&str> = self.body.iter().map(|b| b.0.as_str()).collect();
        write!(f, "{} :- {}.", self.head.0, body.join(", "))
    }
}

impl Law {
    /// Reads `within(?x,?r) :- inside(?x,?c), within(?c,?r).` Every fact holds 1.
    pub fn parse(line: &str) -> Option<Law> {
        let line = line.trim().trim_end_matches('.');
        let (head, body) = line.split_once(":-")?;
        let head = head.trim();
        split_call(head)?;
        // Split the body on the commas between atoms, not those inside them.
        let mut body_atoms = Vec::new();
        let (mut depth, mut start) = (0, 0);
        let body = body.trim();
        for (i, c) in body.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                ',' if depth == 0 => {
                    body_atoms.push(body[start..i].trim().to_string());
                    start = i + 1;
                }
                _ => {}
            }
        }
        body_atoms.push(body[start..].trim().to_string());
        if body_atoms.iter().any(|a| a.is_empty() || split_call(a).is_none()) {
            return None;
        }
        // Every variable of the head must be bound by the body.
        let mut bound = Binding::new();
        for a in &body_atoms {
            for v in split_call(a)?.1.into_iter().filter(|t| is_var(t)) {
                bound.insert(v.to_string(), v.to_string());
            }
        }
        ground(head, &bound)?;
        Some(Law { head: (head.to_string(), 1), body: body_atoms.into_iter().map(|a| (a, 1)).collect() })
    }
}

/// Reads every law of `source` (one per line; `#` starts a comment).
pub fn parse_laws(source: &str) -> Vec<Law> {
    source.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).filter_map(Law::parse).collect()
}

/// Something that happens by itself once facts have held for a while: `effect` holds after
/// `conditions` have held for `duration` steps. Over variables (`boiled(?1)` after `on(?1)`
/// and `full(?1)` for 3 steps).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Process {
    pub conditions: Vec<Fact>,
    pub effect: Fact,
    pub duration: u32,
}

/// What a world model predicts: its laws and its processes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dynamics {
    pub laws: Vec<Law>,
    pub processes: Vec<Process>,
}

/// The planning-state atom counting the steps the process giving `effect` has run.
fn timer(effect: &str) -> String {
    format!("{TIMER}{effect}")
}

/// Whether `atom` is bookkeeping of the world model (a process's timer).
pub fn internal(atom: &str) -> bool {
    atom.starts_with(TIMER)
}

fn holds(state: &State, (atom, value): &Fact) -> bool {
    state.get(atom).copied().unwrap_or(0) == *value
}

fn set(state: &mut State, (atom, value): &Fact) {
    if *value == 0 {
        state.remove(atom);
    } else {
        state.insert(atom.clone(), *value);
    }
}

impl Dynamics {
    pub fn is_empty(&self) -> bool {
        self.laws.is_empty() && self.processes.is_empty()
    }

    /// The functors and arities that head a law.
    fn derived_signatures(&self) -> BTreeSet<(String, usize)> {
        self.laws.iter().map(|l| signature(&l.head.0)).collect()
    }

    /// Whether `atom` heads a law, so it is recomputed rather than done by actions.
    pub fn derived(&self, atom: &str) -> bool {
        let sig = signature(atom);
        self.laws.iter().any(|l| signature(&l.head.0) == sig)
    }

    /// What brings `fact` about without an action: the conditions of every process whose
    /// effect it is and the body of every law whose head it is, grounded by `fact` (the kettle
    /// on and full, for `boiled(kettle)`). `None` when one of them has a variable `fact` does
    /// not bind (a law that chains through something else), so what it needs is not known.
    pub fn causes(&self, fact: &Fact) -> Option<Vec<Fact>> {
        let mut out = Vec::new();
        let processes = self.processes.iter().map(|p| (&p.effect, &p.conditions));
        let laws = self.laws.iter().map(|l| (&l.head, &l.body));
        for (effect, conditions) in processes.chain(laws) {
            let mut b = Binding::new();
            if effect.1 != fact.1 || !unify(&effect.0, &fact.0, &mut b) {
                continue;
            }
            for (a, x) in conditions {
                out.push((ground(a, &b)?, *x));
            }
        }
        Some(out)
    }

    /// Recomputes the derived facts of `state` from the others: drops them, then applies the
    /// laws until nothing new follows.
    pub fn close(&self, state: &mut State) {
        if self.laws.is_empty() {
            return;
        }
        let derived = self.derived_signatures();
        state.retain(|a, _| !derived.contains(&signature(a)));
        loop {
            let mut new = Vec::new();
            {
                let facts = index(state.iter());
                for law in &self.laws {
                    for b in matches(&law.body, &facts) {
                        if let Some(h) = ground(&law.head.0, &b) {
                            if !state.contains_key(&h) {
                                new.push(h);
                            }
                        }
                    }
                }
            }
            if new.is_empty() {
                return;
            }
            for h in new {
                state.insert(h, 1);
            }
        }
    }

    /// Ground instances of the processes in `state`: (effect, conditions).
    fn running(&self, state: &State) -> Vec<(Fact, Vec<Fact>, u32)> {
        let facts = index(state.iter());
        let mut out = Vec::new();
        for p in &self.processes {
            for b in matches(&p.conditions, &facts) {
                let Some(e) = ground(&p.effect.0, &b) else { continue };
                let e = (e, p.effect.1);
                if holds(state, &e) {
                    continue;
                }
                let conds: Option<Vec<Fact>> = p.conditions.iter().map(|(a, x)| Some((ground(a, &b)?, *x))).collect();
                if let Some(c) = conds {
                    out.push((e, c, p.duration));
                }
            }
        }
        out
    }

    /// The state after a step: `after` is `before` with the step's own effects applied. Laws
    /// are applied; each process whose conditions held before and still hold runs one step
    /// longer, one whose conditions start to hold starts, and one that has run its duration
    /// brings its effect about.
    pub fn advance(&self, before: &State, mut after: State) -> State {
        if self.is_empty() {
            return after;
        }
        after.retain(|a, _| !internal(a));
        self.close(&mut after);
        let mut fired = Vec::new();
        for (effect, conditions, duration) in self.running(&after) {
            let key = timer(&effect.0);
            let t = if conditions.iter().all(|c| holds(before, c)) {
                before.get(&key).map_or(0, |&v| v.saturating_sub(1)) + 1
            } else {
                0
            };
            if t as u32 >= duration {
                fired.push(effect);
            } else {
                after.insert(key, t + 1);
            }
        }
        if !fired.is_empty() {
            for f in &fired {
                set(&mut after, f);
            }
            self.close(&mut after);
        }
        after
    }

    /// Adds to the relaxed costs of facts (see [`crate::planner`]) what laws and processes
    /// bring about from facts already reachable: a law's head costs its body, a process's
    /// effect its conditions and its duration. True when a cost went down.
    ///
    /// With `max`, for the admissible h_max (see [`crate::planner::Heuristic::Max`]): a law's
    /// head or a process's effect costs its dearest condition, and a process's duration is not
    /// added (part of it may have run already, and steps taken meanwhile pay for the time), so
    /// no cost is overestimated.
    pub(crate) fn relax_with(&self, cost: &mut HashMap<Fact, f32>, max: bool) -> bool {
        if self.is_empty() {
            return false;
        }
        let keys: Vec<(String, usize)> = cost.keys().cloned().collect();
        let facts = index(keys.iter().map(|(a, x)| (a, x)));
        let mut changed = false;
        let mut offer = |f: Fact, c: f32, cost: &mut HashMap<Fact, f32>| {
            if cost.get(&f).is_none_or(|&old| c < old - 1e-6) {
                cost.insert(f, c);
                changed = true;
            }
        };
        let body_cost = |body: &[Fact], b: &Binding, cost: &HashMap<Fact, f32>| -> Option<f32> {
            body.iter().try_fold(0.0, |acc: f32, (a, x)| {
                let c = *cost.get(&(ground(a, b)?, *x))?;
                Some(if max { acc.max(c) } else { acc + c })
            })
        };
        let mut offers = Vec::new();
        for law in &self.laws {
            for b in matches(&law.body, &facts) {
                if let (Some(h), Some(c)) = (ground(&law.head.0, &b), body_cost(&law.body, &b, cost)) {
                    offers.push(((h, 1), c));
                }
            }
        }
        for p in &self.processes {
            for b in matches(&p.conditions, &facts) {
                if let (Some(e), Some(c)) = (ground(&p.effect.0, &b), body_cost(&p.conditions, &b, cost)) {
                    let duration = if max { 0.0 } else { p.duration as f32 };
                    offers.push(((e, p.effect.1), c + duration));
                }
            }
        }
        for (f, c) in offers {
            offer(f, c, cost);
        }
        changed
    }
}

/// One time a process was seen: its conditions (over variables), each with the steps it had
/// held by then.
type ProcessObservation = BTreeMap<Fact, u32>;

/// What Sigma has seen of one process: its effect over variables, the times it happened, and
/// the times it was due and did not.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessLearning {
    observations: Vec<ProcessObservation>,
    misses: usize,
}

impl ProcessLearning {
    /// Whether this is something [`WorldModel::observe`] could have learned: at most
    /// [`MAX_OBSERVATIONS`] observations of bounded atoms (see [`WorldMemory::is_valid`]).
    pub fn is_valid(&self) -> bool {
        self.observations.len() <= MAX_OBSERVATIONS
            && self.observations.iter().all(|o| {
                !o.is_empty()
                    && o.len() <= MAX_CONDITIONS
                    && o.keys().all(|f| atom_ok(&f.0))
                    && o.values().all(|&d| d > 0)
            })
    }

    fn process(&self, effect: &Fact) -> Option<Process> {
        let first = self.observations.first()?;
        let conditions: Vec<Fact> =
            first.keys().filter(|f| self.observations.iter().all(|o| o.contains_key(*f))).cloned().collect();
        // Every variable of the effect must be bound by a condition.
        let mut bound = Binding::new();
        for (a, _) in &conditions {
            for v in split_call(a).map(|c| c.1).unwrap_or_default().into_iter().filter(|t| is_var(t)) {
                bound.insert(v.to_string(), v.to_string());
            }
        }
        if conditions.is_empty() || ground(&effect.0, &bound).is_none() {
            return None;
        }
        let duration = self
            .observations
            .iter()
            .map(|o| conditions.iter().filter_map(|c| o.get(c)).copied().min().unwrap_or(1))
            .min()?;
        Some(Process { conditions, effect: effect.clone(), duration })
    }

    fn trusted(&self) -> bool {
        self.observations.len() >= MIN_PROCESS_OBSERVATIONS && self.misses <= self.observations.len()
    }
}

/// `atom` with each of `args` replaced by its variable (`?1` for the first).
fn variablize(atom: &str, args: &[&str]) -> String {
    let Some((f, own)) = split_call(atom) else { return atom.to_string() };
    let own: Vec<String> = own
        .iter()
        .map(|a| args.iter().position(|x| x == a).map_or_else(|| a.to_string(), |i| format!("?{}", i + 1)))
        .collect();
    format!("{f}({})", own.join(","))
}

/// Whether `atom` may be kept in a persisted or synced law or process: a bounded atom
/// `f(a,…)` that is not bookkeeping.
fn atom_ok(atom: &str) -> bool {
    !atom.is_empty() && atom.len() <= MAX_ATOM && !internal(atom) && split_call(atom).is_some()
}

/// What a world model has learned, as it is persisted: the laws the host declared (as text,
/// read again with [`Law::parse`]) and what was seen of each process, by its effect.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldMemory {
    pub laws: Vec<String>,
    pub processes: BTreeMap<Fact, ProcessLearning>,
}

impl WorldMemory {
    /// Whether a world memory read from disk or received from a paired device is well formed:
    /// bounded, every law readable, every process one that watching could have learned.
    pub fn is_valid(&self) -> bool {
        self.laws.len() <= MAX_LAWS
            && self.laws.iter().all(|l| l.len() <= 4 * MAX_ATOM && Law::parse(l).is_some())
            && self.processes.len() <= MAX_PROCESSES
            && self.processes.iter().all(|(e, l)| atom_ok(&e.0) && l.is_valid())
    }
}

/// The world model of one engine: what it knows and what it has learned (see the module docs).
#[derive(Debug)]
pub struct WorldModel {
    /// Whether the world model is used at all. On by default.
    pub on: bool,
    /// The laws: Sigma's own, then the host's.
    laws: Vec<Law>,
    /// How many of `laws` are Sigma's own (the rest the host declared).
    builtin: usize,
    /// What has been seen of each process, by its effect over variables.
    processes: BTreeMap<Fact, ProcessLearning>,
    /// The latest states, oldest first, to tell how long facts have held.
    history: VecDeque<State>,
    /// What [`knows`] said of each atom asked.
    known: RwLock<HashMap<String, Option<bool>>>,
}

impl Default for WorldModel {
    fn default() -> Self {
        let laws = parse_laws(LAWS_SOURCE);
        WorldModel {
            on: true,
            builtin: laws.len(),
            laws,
            processes: BTreeMap::new(),
            history: VecDeque::new(),
            known: RwLock::new(HashMap::new()),
        }
    }
}

impl WorldModel {
    /// Adds a law (see [`Law::parse`] for the form). Err when it cannot be read, or when the
    /// host already declared [`MAX_LAWS`].
    pub fn declare_law(&mut self, law: &str) -> Result<(), &'static str> {
        let law = Law::parse(law).ok_or("a law is `head(?x) :- body(?x), …`")?;
        if !self.laws.contains(&law) {
            if self.laws.len() - self.builtin >= MAX_LAWS {
                return Err("too many laws");
            }
            self.laws.push(law);
        }
        Ok(())
    }

    /// The laws the host declared (Sigma's own are not kept: they come with Sigma).
    pub fn declared_laws(&self) -> &[Law] {
        &self.laws[self.builtin..]
    }

    /// What this world model has learned, to persist and sync (see [`WorldMemory`]).
    pub fn memory(&self) -> WorldMemory {
        WorldMemory {
            laws: self.declared_laws().iter().map(Law::to_string).collect(),
            processes: self.processes.clone(),
        }
    }

    /// Takes in a persisted or synced [`WorldMemory`]: its laws are declared and its processes
    /// replace what was seen of the same effects here. An invalid memory is refused whole.
    /// Returns whether it was taken.
    pub fn restore(&mut self, memory: &WorldMemory) -> bool {
        if !memory.is_valid() {
            return false;
        }
        for law in &memory.laws {
            let _ = self.declare_law(law);
        }
        for (effect, learning) in &memory.processes {
            self.adopt_process(effect.clone(), learning.clone());
        }
        true
    }

    /// Takes what a paired device has seen of the process giving `effect` (the newest write
    /// wins, as for every synced register). Returns whether it was kept: it must be valid, and
    /// a new effect is kept only below [`MAX_PROCESSES`].
    pub fn adopt_process(&mut self, effect: Fact, learning: ProcessLearning) -> bool {
        if !atom_ok(&effect.0)
            || !learning.is_valid()
            || (!self.processes.contains_key(&effect) && self.processes.len() >= MAX_PROCESSES)
        {
            return false;
        }
        self.processes.insert(effect, learning);
        true
    }

    pub fn laws(&self) -> &[Law] {
        &self.laws
    }

    /// The processes learned and trusted so far.
    pub fn processes(&self) -> Vec<Process> {
        self.processes.iter().filter(|(_, l)| l.trusted()).filter_map(|(e, l)| l.process(e)).collect()
    }

    /// The laws and trusted processes, for planning; empty when the world model is off.
    pub fn dynamics(&self) -> Dynamics {
        if !self.on {
            return Dynamics::default();
        }
        Dynamics { laws: self.laws.clone(), processes: self.processes() }
    }

    /// [`knows`], remembered.
    pub fn knows(&self, atom: &str) -> Option<bool> {
        if let Some(&k) = self.known.read().ok().and_then(|m| m.get(atom).copied()).as_ref() {
            return k;
        }
        let k = knows(atom);
        if let Ok(mut m) = self.known.write() {
            m.insert(atom.to_string(), k);
        }
        k
    }

    /// Steps all of `conditions` have held, in `now` and the states remembered before it
    /// (at least 1: `now`).
    fn held_for(&self, now: &State, conditions: &[Fact]) -> u32 {
        if !conditions.iter().all(|c| holds(now, c)) {
            return 0;
        }
        let latest = self.history.back() == Some(now);
        let before = if latest { 0 } else { 1 };
        before + self.history.iter().rev().take_while(|s| conditions.iter().all(|c| holds(s, c))).count().max(1) as u32
    }

    /// `state` with the timers of the processes under way in it, from how long their
    /// conditions have held. `state` should hold derived facts already.
    pub fn with_timers(&self, state: &mut State) {
        let d = self.dynamics();
        if d.processes.is_empty() {
            return;
        }
        let now = state.clone();
        for (effect, conditions, _) in d.running(&now) {
            let run = self.held_for(&now, &conditions);
            state.insert(timer(&effect.0), run as usize);
        }
    }

    /// Learns from `action` having led from `before` to `after` (planning states, derived
    /// facts included), and returns the atoms whose change was not the action's doing: the
    /// derived ones and those a process brought about (see the module docs).
    pub fn observe(&mut self, action: &str, before: &State, after: &State) -> BTreeSet<String> {
        let mut not_done = BTreeSet::new();
        if !self.on {
            return not_done;
        }
        let dynamics = Dynamics { laws: self.laws.clone(), processes: Vec::new() };
        let mut before = before.clone();
        let mut after = after.clone();
        before.retain(|a, _| !internal(a));
        after.retain(|a, _| !internal(a));
        for a in before.keys().chain(after.keys()) {
            if dynamics.derived(a) {
                not_done.insert(a.clone());
            }
        }
        if self.history.back() != Some(&before) {
            self.history.clear();
            self.history.push_back(before.clone());
        }
        let action_args: Vec<&str> = split_call(action).map(|c| c.1).unwrap_or_default();
        let changed: BTreeSet<&String> =
            before.keys().chain(after.keys()).filter(|a| before.get(*a) != after.get(*a)).collect();
        // Processes that were due and did not happen.
        let learned: Vec<(Fact, Process)> =
            self.processes.iter().filter_map(|(e, l)| Some((e.clone(), l.process(e)?))).collect();
        let d = Dynamics { laws: Vec::new(), processes: learned.iter().map(|p| p.1.clone()).collect() };
        for (effect, conditions, duration) in d.running(&before) {
            let still = conditions.iter().all(|c| holds(&after, c));
            if still && self.held_for(&before, &conditions) >= duration && !holds(&after, &effect) {
                if let Some((key, _)) = learned.iter().find(|(_, p)| {
                    let mut b = Binding::new();
                    unify(&p.effect.0, &effect.0, &mut b) && p.effect.1 == effect.1
                }) {
                    if let Some(l) = self.processes.get_mut(key) {
                        l.misses += 1;
                    }
                }
            }
        }
        for atom in changed.iter().copied() {
            if dynamics.derived(atom) || internal(atom) {
                continue;
            }
            let Some((name, args)) = split_call(atom) else { continue };
            if args.iter().any(|a| action_args.contains(a)) {
                continue;
            }
            // One thing taking another's place (Sigma brings Sheets to the front, and WordPad is
            // no longer in front) is the action's doing, not a process: the same predicate
            // changed the other way for the action's own argument at that moment (see
            // [`crate::causes`]).
            let displaced = changed.iter().any(|o| {
                split_call(o).is_some_and(|(n, own)| n == name && own.iter().any(|a| action_args.contains(a)))
                    && before.contains_key(*o) != before.contains_key(atom)
            });
            if displaced {
                continue;
            }
            // What held of the same things before, and for how long: facts about them, and
            // about the things those facts relate them to (the toaster the bread is in).
            let near: BTreeSet<&str> = before
                .keys()
                .filter(|f| *f != atom && !internal(f))
                .filter_map(|f| split_call(f).map(|c| c.1))
                .filter(|own| own.iter().any(|a| args.contains(a)))
                .flatten()
                .chain(args.iter().copied())
                .collect();
            let mut seen: ProcessObservation = BTreeMap::new();
            for (f, &x) in &before {
                if f == atom || internal(f) {
                    continue;
                }
                let Some((_, own)) = split_call(f) else { continue };
                if !own.iter().all(|a| near.contains(a)) || !own.iter().any(|a| args.contains(a) || own.len() == 1) {
                    continue;
                }
                let run = self.held_for(&before, &[(f.clone(), x)]);
                seen.insert((variablize(f, &args), x), run);
            }
            if seen.is_empty() {
                continue;
            }
            not_done.insert(atom.clone());
            let effect = (variablize(atom, &args), after.get(atom).copied().unwrap_or(0));
            if !self.processes.contains_key(&effect) && self.processes.len() >= MAX_PROCESSES {
                continue;
            }
            let l = self.processes.entry(effect).or_default();
            if l.observations.len() >= MAX_OBSERVATIONS {
                l.observations.remove(0);
            }
            l.observations.push(seen);
        }
        self.history.push_back(after);
        while self.history.len() > HISTORY {
            self.history.pop_front();
        }
        not_done
    }
}
