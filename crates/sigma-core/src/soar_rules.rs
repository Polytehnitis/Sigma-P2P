//! Soar productions as Sigma skills.
//!
//! A Soar agent's procedural knowledge is a set of productions (`sp { … }`) that propose
//! operators, prefer some over others, elaborate the state and apply the selected operator.
//! [`SoarAgent::parse`] reads a subset of Soar's rule language and turns it into data the
//! engine already understands, so a Soar agent runs inside the decision cycle without any rule
//! ever being executed:
//!
//! * **State.** Every attribute path below the top state becomes a predicate with one argument,
//!   its value: `(<s> ^light on)` is the atom `Light(on)`, `(<s> ^io.input-link.x 3)` is
//!   `IoInputLinkX(3)`. Values are the constants the rules mention for that path. As in Soar's
//!   working memory, what is not there is false (closed world), except for attributes that
//!   elaborations derive, which are inferred. Preferences, applications and halts test both
//!   kinds alike: an absent closed-world attribute is false, and a derived one holds when
//!   message passing infers it from working memory.
//! * **Proposals** (`(<s> ^operator <o> +) (<o> ^name switch ^to on)`) become conditionals from
//!   the agent's goal and the rule's conditions to an `Action` atom, `Switch(on)`. Each Soar
//!   operator is a Sigma operator, so several proposals without preferences tie, as in Soar.
//! * **Preferences** (`+ >`, `+ <`, `+ =`, `-`, `> <o2>`, `= <o2>`, `<o> >` in evaluation
//!   rules) become [`Preference`]s that hold when the rule's conditions do.
//! * **Elaborations** (rules that test no selected operator) become conditionals that write
//!   the attributes they add through action patterns, so they are message passing (Soar's
//!   instantiation support: the result holds while the conditions do).
//! * **Applications** (rules that test the selected operator) are kept as data,
//!   [`ApplyRule`]s, and [`SoarAgent::apply`] makes their changes to working memory once the
//!   host has taken the action (Soar's operator support).
//! * **Halts.** `(halt)` marks the agent's goal achieved: in an application, when the operator
//!   is applied; in a rule that tests no operator, as soon as its conditions hold
//!   ([`SoarAgent::halt_if_done`], which [`SoarAgent::apply`] and
//!   [`SigmaEngine::run_soar_agent`] call). A rule that changes the state or halts on a
//!   *proposed* operator (`^operator <o> +`) is skipped, since nothing in working memory tells
//!   which operators are proposed.
//!
//! Variables are grounded over the values the rules mention, so `(<s> ^light <old>)` stands
//! for `Light(on)` and `Light(off)`. Rules outside the subset (math on the right-hand side,
//! value tests such as `<> x` or `> 3`, conjunctive negations, substate tests) are not
//! guessed at: they are listed in [`SoarAgent::skipped`] with the reason. `(write …)` and
//! `(crlf)` are ignored.

use crate::decision::{Preference, PreferenceKind, Situation};
use crate::program::{atom_name, Conditional, Function, Pattern, PatternKind, PredicateDef, PredicateOptions, Program};
use crate::program::{Skill, Term, TypeDef};
use crate::{CycleOutcome, NodeIdentity, PredicateRole, SigmaEngine};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Weight a proposal gives its operator when its conditions hold.
pub const PROPOSE_WEIGHT: f32 = 8.0;
/// Weight a proposal gives its operator when they do not (below 1, so an operator nothing
/// proposes is never a candidate).
pub const UNPROPOSED_WEIGHT: f32 = 0.5;
/// Prior odds against a derived attribute, before any elaboration adds it.
pub const DERIVED_PRIOR: f32 = 50.0;
/// Most conditions one ground rule may test.
pub const MAX_RULE_CONDITIONS: usize = 12;
/// Most ground instances of one rule.
pub const MAX_RULE_BINDINGS: usize = 512;
/// The value of an operator parameter a proposal leaves out.
pub const NIL: &str = "nil";

/// A ground atom: a predicate and its arguments.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Atom {
    pub predicate: String,
    pub args: Vec<String>,
}

impl Atom {
    pub fn name(&self) -> String {
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        atom_name(&self.predicate, &args)
    }
}

/// An operator application rule: when `operator` (a Soar operator name, with these parameter
/// values) is the action taken and `conditions` hold, `effects` change working memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyRule {
    pub rule: String,
    pub operator: String,
    pub params: Vec<(String, String)>,
    pub conditions: Vec<(Atom, bool)>,
    /// `(atom, true)` adds the value, `(atom, false)` removes it.
    pub effects: Vec<(Atom, bool)>,
    pub halt: bool,
}

/// A rule that halts the agent without a selected operator: as soon as `conditions` hold, the
/// agent's goal is achieved.
#[derive(Clone, Debug, PartialEq)]
pub struct HaltRule {
    pub rule: String,
    pub conditions: Vec<(Atom, bool)>,
}

/// A Soar agent read into Sigma's terms.
#[derive(Clone, Debug)]
pub struct SoarAgent {
    pub name: String,
    /// The goal the agent's proposals serve (a 0-ary `Goal` predicate).
    pub goal: String,
    pub program: Program,
    pub options: Vec<(String, PredicateOptions)>,
    pub preferences: Vec<Preference>,
    pub applications: Vec<ApplyRule>,
    /// Rules that halt without a selected operator.
    pub halts: Vec<HaltRule>,
    /// Action atom name -> (Soar operator name, parameters).
    pub operators: BTreeMap<String, (String, Vec<(String, String)>)>,
    /// Rules that were read: proposals, preferences, elaborations, applications and halts.
    pub rules: Vec<String>,
    /// Rules outside the supported subset, with the reason.
    pub skipped: Vec<Skipped>,
}

// ---------------------------------------------------------------------------------------
// Parsing

/// A rule's name and why it was skipped.
type Skipped = (String, String);
/// Variable bindings of one ground instance of a rule.
type Binding = BTreeMap<String, String>;
/// Operator parameters, unbound: `(attribute, value)`.
type Params = Vec<(String, Value)>;
/// Operator parameters, ground.
type GroundParams = Vec<(String, String)>;

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Value {
    Const(String),
    Var(String),
}

#[derive(Clone, Debug)]
struct Cond {
    id: String,
    attr: String,
    value: Value,
    negated: bool,
    acceptable: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum Pref {
    Acceptable,
    Best,
    Worst,
    Indifferent,
    Remove,
    Better(Value),
    Worse(Value),
    IndifferentTo(Value),
}

#[derive(Clone, Debug)]
struct Act {
    id: String,
    attr: String,
    value: Value,
    prefs: Vec<Pref>,
}

#[derive(Clone, Debug, Default)]
struct Rule {
    name: String,
    state: Option<String>,
    conds: Vec<Cond>,
    acts: Vec<Act>,
    halt: bool,
}

fn tokenize(source: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut chars = source.chars().peekable();
    while let Some(&c) = chars.peek() {
        match c {
            _ if c.is_whitespace() => _ = chars.next(),
            '#' => while chars.next().is_some_and(|c| c != '\n') {},
            '"' => {
                // A documentation string.
                chars.next();
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => _ = chars.next(),
                        Some(_) => {}
                        None => return Err("unterminated \"string\"".into()),
                    }
                }
            }
            '(' | ')' | '{' | '}' => {
                chars.next();
                out.push(c.to_string());
            }
            _ => {
                let mut s = String::new();
                while let Some(&c) = chars.peek() {
                    if c == '|' {
                        chars.next();
                        s.push('|');
                        loop {
                            match chars.next() {
                                Some('|') => break,
                                Some(c) => s.push(c),
                                None => return Err("unterminated |string|".into()),
                            }
                        }
                        s.push('|');
                        continue;
                    }
                    if c.is_whitespace() || "(){}".contains(c) {
                        break;
                    }
                    s.push(c);
                    chars.next();
                }
                out.push(s);
            }
        }
    }
    Ok(out)
}

fn var_name(t: &str) -> Option<String> {
    let v = t.strip_prefix('<')?.strip_suffix('>')?;
    (!v.is_empty() && !v.contains(['<', '>'])).then(|| v.to_string())
}

/// A constant as it may appear in an atom name.
fn constant(t: &str) -> String {
    t.trim_matches('|').replace(['(', ')', ','], "_").replace(char::is_whitespace, "_")
}

fn value_of(t: &str) -> Result<Value, String> {
    if let Some(v) = var_name(t) {
        return Ok(Value::Var(v));
    }
    match t {
        "<>" | "<" | ">" | "=" | "<=" | ">=" | "<=>" | "<<" | ">>" | "{" | "}" | "(" => {
            Err(format!("value test `{t}`"))
        }
        _ if t.starts_with('^') => Err("missing value".into()),
        _ => Ok(Value::Const(constant(t))),
    }
}

struct Parser<'a> {
    t: &'a [String],
    i: usize,
    fresh: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&str> {
        self.t.get(self.i).map(String::as_str)
    }
    fn next(&mut self) -> Result<String, String> {
        let t = self.t.get(self.i).cloned().ok_or("unexpected end of rule")?;
        self.i += 1;
        Ok(t)
    }
    fn fresh(&mut self) -> String {
        self.fresh += 1;
        format!("#{}", self.fresh)
    }

    /// `^a.b.c` from `id`: the chain of (id, attr) steps, with fresh variables in between.
    fn path(&mut self, id: &str, attr: &str) -> Vec<(String, String, Option<String>)> {
        let parts: Vec<&str> = attr.split('.').collect();
        let mut out = Vec::new();
        let mut cur = id.to_string();
        for (k, p) in parts.iter().enumerate() {
            let next = (k + 1 < parts.len()).then(|| self.fresh());
            out.push((cur.clone(), constant(p), next.clone()));
            if let Some(n) = next {
                cur = n;
            }
        }
        out
    }

    /// One condition group after `(`; `negated` for `-( … )`.
    fn condition(&mut self, rule: &mut Rule, negated: bool) -> Result<(), String> {
        let mut first = self.next()?;
        if first == "state" || first == "impasse" {
            if first == "impasse" {
                return Err("tests an impasse".into());
            }
            first = self.next()?;
            let s = var_name(&first).ok_or("state without a variable")?;
            if rule.state.as_ref().is_some_and(|x| *x != s) {
                return Err("tests more than one state".into());
            }
            rule.state = Some(s);
        }
        let id = var_name(&first).ok_or_else(|| format!("condition on `{first}`"))?;
        let before = rule.conds.len();
        loop {
            let t = self.next()?;
            if t == ")" {
                break;
            }
            let (neg, attr) = match t.strip_prefix("-^") {
                Some(a) => (true, a.to_string()),
                None => (false, t.strip_prefix('^').ok_or_else(|| format!("unexpected `{t}`"))?.to_string()),
            };
            let steps = self.path(&id, &attr);
            let (last_id, last_attr, _) = steps.last().cloned().expect("a step");
            for (sid, sattr, next) in &steps[..steps.len() - 1] {
                let v = next.clone().expect("an inner step");
                rule.conds.push(Cond {
                    id: sid.clone(),
                    attr: sattr.clone(),
                    value: Value::Var(v),
                    negated: false,
                    acceptable: false,
                });
            }
            // Values: none (existence), one, and `+` for an acceptable operator.
            let mut values = Vec::new();
            let mut acceptable = false;
            while let Some(p) = self.peek() {
                if p == ")" || p.starts_with('^') || p.starts_with("-^") {
                    break;
                }
                let p = self.next()?;
                if p == "+" {
                    acceptable = true;
                } else {
                    values.push(value_of(&p)?);
                }
            }
            if values.is_empty() {
                values.push(Value::Var(self.fresh()));
            }
            for value in values {
                rule.conds.push(Cond { id: last_id.clone(), attr: last_attr.clone(), value, negated: neg, acceptable });
            }
        }
        if negated {
            if rule.conds.len() - before != 1 {
                return Err("conjunctive negation".into());
            }
            rule.conds.last_mut().expect("one").negated = true;
        }
        Ok(())
    }

    /// One action group after `(`.
    fn action(&mut self, rule: &mut Rule) -> Result<(), String> {
        let first = self.next()?;
        let Some(id) = var_name(&first) else {
            // A right-hand-side function.
            match first.as_str() {
                "halt" => rule.halt = true,
                "write" | "crlf" | "log" | "interrupt" | "cmd" => {}
                f => return Err(format!("right-hand-side function `{f}`")),
            }
            let mut depth = 1;
            while depth > 0 {
                match self.next()?.as_str() {
                    "(" => depth += 1,
                    ")" => depth -= 1,
                    _ => {}
                }
            }
            return Ok(());
        };
        loop {
            let t = self.next()?;
            if t == ")" {
                return Ok(());
            }
            let attr = t.strip_prefix('^').ok_or_else(|| format!("unexpected `{t}`"))?.to_string();
            let steps = self.path(&id, &attr);
            let (last_id, last_attr, _) = steps.last().cloned().expect("a step");
            for (sid, sattr, next) in &steps[..steps.len() - 1] {
                let v = next.clone().expect("an inner step");
                rule.acts.push(Act { id: sid.clone(), attr: sattr.clone(), value: Value::Var(v), prefs: vec![] });
            }
            // `^attr value [prefs…] [value [prefs…]]…`
            let mut current: Option<Act> = None;
            while let Some(p) = self.peek() {
                if p == ")" || p.starts_with('^') {
                    break;
                }
                if p == "(" {
                    return Err("right-hand-side function in a value".into());
                }
                let p = self.next()?;
                let pref = match p.as_str() {
                    "+" => Some(Pref::Acceptable),
                    "-" => Some(Pref::Remove),
                    "!" => Some(Pref::Best),
                    "~" => return Err("prohibit preference".into()),
                    "@" => return Err("prohibit preference".into()),
                    ">" | "<" | "=" => {
                        // Binary when followed by a value on the same attribute.
                        let binary = self.peek().and_then(var_name).is_some() && current.is_some();
                        if binary {
                            let other = Value::Var(var_name(&self.next()?).expect("checked"));
                            Some(match p.as_str() {
                                ">" => Pref::Better(other),
                                "<" => Pref::Worse(other),
                                _ => Pref::IndifferentTo(other),
                            })
                        } else {
                            Some(match p.as_str() {
                                ">" => Pref::Best,
                                "<" => Pref::Worst,
                                _ => Pref::Indifferent,
                            })
                        }
                    }
                    _ => None,
                };
                match pref {
                    Some(pref) => current.as_mut().ok_or("preference without a value")?.prefs.push(pref),
                    None => {
                        if let Some(a) = current.take() {
                            rule.acts.push(a);
                        }
                        current = Some(Act {
                            id: last_id.clone(),
                            attr: last_attr.clone(),
                            value: value_of(&p)?,
                            prefs: vec![],
                        });
                    }
                }
            }
            rule.acts.push(current.ok_or("attribute without a value")?);
        }
    }

    /// The body of `sp { name … }` after the name, up to and including the closing `}`.
    fn rule(&mut self, name: String) -> Result<Rule, String> {
        let mut rule = Rule { name, ..Rule::default() };
        while self.peek().is_some_and(|t| t.starts_with(':')) {
            self.i += 1;
        }
        loop {
            match self.next()?.as_str() {
                "-->" => break,
                "(" => self.condition(&mut rule, false)?,
                "-" if self.peek() == Some("(") => {
                    self.i += 1;
                    self.condition(&mut rule, true)?
                }
                "-" if self.peek() == Some("{") => return Err("conjunctive negation".into()),
                "{" => return Err("conjunctive condition".into()),
                t => return Err(format!("unexpected `{t}` in conditions")),
            }
        }
        loop {
            match self.next()?.as_str() {
                "}" => break,
                "(" => self.action(&mut rule)?,
                t => return Err(format!("unexpected `{t}` in actions")),
            }
        }
        Ok(rule)
    }
}

/// Skips to after the `}` that closes a rule body starting at `i` (inside the `{`).
fn skip_body(t: &[String], mut i: usize) -> usize {
    let mut depth = 1;
    while i < t.len() && depth > 0 {
        match t[i].as_str() {
            "{" => depth += 1,
            "}" => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    i
}

fn parse_rules(source: &str) -> Result<(Vec<Rule>, Vec<Skipped>), String> {
    let t = tokenize(source)?;
    let mut rules = Vec::new();
    let mut skipped = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if t[i] == "sp" && t.get(i + 1).map(String::as_str) == Some("{") {
            let name = t.get(i + 2).cloned().ok_or("rule without a name")?;
            let start = i + 3;
            let end = skip_body(&t, start);
            let mut p = Parser { t: &t[..end], i: start, fresh: 0 };
            match p.rule(name.clone()) {
                Ok(r) if r.state.is_none() => skipped.push((name, "no state condition".into())),
                Ok(r) => rules.push(r),
                Err(e) => skipped.push((name, e)),
            }
            i = end;
        } else {
            i += 1;
        }
    }
    Ok((rules, skipped))
}

// ---------------------------------------------------------------------------------------
// Analysis

/// Where a variable sits: a state object reached by an attribute path, or an operator.
#[derive(Clone, Debug, PartialEq)]
enum Place {
    State(Vec<String>),
    /// An operator: selected (`false`) or acceptable (`true`).
    Operator(bool),
}

fn camel(path: &[String]) -> String {
    path.iter()
        .flat_map(|p| p.split(['-', '_', '*']))
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            c.next().map(|f| f.to_uppercase().chain(c).collect::<String>()).unwrap_or_default()
        })
        .collect()
}

/// What one rule says, with variables still unbound.
#[derive(Debug, Default)]
struct Analysed {
    /// (path, value, positive) of every state test.
    tests: Vec<(Vec<String>, Value, bool)>,
    /// Operators the conditions mention: var -> (selected?, name, params).
    ops: BTreeMap<String, (bool, Option<String>, Params)>,
    /// New operators the actions propose: var -> (name, params, prefs).
    proposed: BTreeMap<String, (Option<String>, Params, Vec<Pref>)>,
    /// Preferences on operators bound in the conditions: (op var, prefs).
    prefs: Vec<(String, Vec<Pref>)>,
    /// State changes: (path, value, add?).
    writes: Vec<(Vec<String>, Value, bool)>,
    /// `(halt)`.
    halt: bool,
}

fn analyse(rule: &Rule) -> Result<Analysed, String> {
    let s = rule.state.clone().expect("checked");
    let mut places: HashMap<String, Place> = HashMap::from([(s.clone(), Place::State(vec![]))]);
    let ids: HashSet<&str> =
        rule.conds.iter().map(|c| c.id.as_str()).chain(rule.acts.iter().map(|x| x.id.as_str())).collect();
    // Resolve places along positive links, to a fixpoint.
    loop {
        let mut changed = false;
        for c in rule.conds.iter().filter(|c| !c.negated) {
            let (Some(Place::State(p)), Value::Var(v)) = (places.get(&c.id).cloned(), &c.value) else { continue };
            if places.contains_key(v) {
                continue;
            }
            if c.attr == "operator" && p.is_empty() {
                places.insert(v.clone(), Place::Operator(c.acceptable));
                changed = true;
            } else if ids.contains(v.as_str()) {
                let mut q = p.clone();
                q.push(c.attr.clone());
                places.insert(v.clone(), Place::State(q));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut a = Analysed { halt: rule.halt, ..Analysed::default() };
    for c in &rule.conds {
        let place = places.get(&c.id).ok_or_else(|| format!("condition on unbound <{}>", c.id))?;
        match place {
            Place::State(p) => {
                if p.is_empty() && c.attr == "superstate" {
                    if c.value == Value::Const("nil".into()) && !c.negated {
                        continue;
                    }
                    return Err("tests a substate".into());
                }
                if p.is_empty() && c.attr == "type" && c.value == Value::Const("state".into()) {
                    continue;
                }
                if c.attr == "operator" && p.is_empty() {
                    if c.negated {
                        return Err("negated operator test".into());
                    }
                    continue;
                }
                if let Value::Var(v) = &c.value {
                    if places.contains_key(v) && !c.negated {
                        continue; // a link to an object, not a value
                    }
                }
                let mut q = p.clone();
                q.push(c.attr.clone());
                a.tests.push((q, c.value.clone(), !c.negated));
            }
            Place::Operator(acceptable) => {
                if c.negated {
                    return Err("negated test on an operator".into());
                }
                let e = a.ops.entry(c.id.clone()).or_insert((!acceptable, None, vec![]));
                match (c.attr.as_str(), &c.value) {
                    ("name", Value::Const(n)) => e.1 = Some(n.clone()),
                    ("name", Value::Var(_)) => return Err("operator name is a variable".into()),
                    (attr, v) => e.2.push((attr.to_string(), v.clone())),
                }
            }
        }
    }
    // Operators bound by `^operator <o>` with no other test still count.
    for (v, p) in &places {
        if let Place::Operator(acc) = p {
            a.ops.entry(v.clone()).or_insert((!acc, None, vec![]));
        }
    }
    // Actions. New identifiers get places from the links that create them.
    let mut new_places: HashMap<String, Place> = HashMap::new();
    let place_of = |id: &str, new: &HashMap<String, Place>| places.get(id).or_else(|| new.get(id)).cloned();
    let created: HashSet<&str> = rule.acts.iter().map(|x| x.id.as_str()).collect();
    loop {
        let mut changed = false;
        for x in &rule.acts {
            let (Some(Place::State(p)), Value::Var(v)) = (place_of(&x.id, &new_places), &x.value) else { continue };
            if places.contains_key(v) || new_places.contains_key(v) {
                continue;
            }
            if x.attr == "operator" && p.is_empty() {
                new_places.insert(v.clone(), Place::Operator(true));
                changed = true;
            } else if created.contains(v.as_str()) {
                let mut q = p;
                q.push(x.attr.clone());
                new_places.insert(v.clone(), Place::State(q));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for x in &rule.acts {
        let place = place_of(&x.id, &new_places).ok_or_else(|| format!("action on unbound <{}>", x.id))?;
        let remove = x.prefs.contains(&Pref::Remove);
        match place {
            Place::State(p) if x.attr == "operator" && p.is_empty() => {
                let Value::Var(o) = &x.value else { return Err("operator is a constant".into()) };
                if new_places.contains_key(o) {
                    a.proposed.entry(o.clone()).or_insert((None, vec![], vec![])).2.extend(x.prefs.clone());
                } else if a.ops.contains_key(o) {
                    a.prefs.push((o.clone(), x.prefs.clone()));
                } else {
                    return Err("operator preference on an unknown variable".into());
                }
            }
            Place::State(p) => {
                if let Value::Var(v) = &x.value {
                    if new_places.contains_key(v) {
                        continue; // a link to a new object
                    }
                }
                let mut q = p;
                q.push(x.attr.clone());
                a.writes.push((q, x.value.clone(), !remove));
            }
            Place::Operator(true) if new_places.contains_key(&x.id) => {
                let e = a.proposed.entry(x.id.clone()).or_insert((None, vec![], vec![]));
                match (x.attr.as_str(), &x.value) {
                    ("name", Value::Const(n)) => e.0 = Some(n.clone()),
                    ("name", _) => return Err("operator name is a variable".into()),
                    (attr, v) => e.1.push((attr.to_string(), v.clone())),
                }
            }
            Place::Operator(_) => return Err("changes an existing operator".into()),
        }
    }
    if a.proposed.values().any(|p| p.0.is_none()) {
        return Err("proposed operator without a ^name".into());
    }
    // A proposed operator is not in working memory, so state changes conditioned on one would
    // hold whatever is proposed.
    if (!a.writes.is_empty() || a.halt) && a.ops.values().any(|o| !o.0) {
        return Err("changes the state or halts on a proposed operator".into());
    }
    if !a.ops.is_empty() && a.ops.values().any(|o| o.1.is_none()) && a.prefs.is_empty() && a.writes.is_empty() {
        return Err("operator without a ^name".into());
    }
    Ok(a)
}

fn const_values(v: &Value) -> Option<&str> {
    match v {
        Value::Const(c) => Some(c),
        Value::Var(_) => None,
    }
}

impl SoarAgent {
    /// Reads every `sp { … }` of `source` into an agent whose proposals serve `goal`.
    pub fn parse(name: &str, goal: &str, source: &str) -> Result<SoarAgent, String> {
        let (rules, mut skipped) = parse_rules(source)?;
        let mut analysed = Vec::new();
        for r in rules {
            match analyse(&r) {
                Ok(a) => analysed.push((r, a)),
                Err(e) => skipped.push((r.name.clone(), e)),
            }
        }

        // Domains: constants of every state path and operator parameter, then the values that
        // rules copy into them, to a fixpoint.
        let mut paths: BTreeMap<Vec<String>, BTreeSet<String>> = BTreeMap::new();
        let mut params: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
        let mut derived: BTreeSet<Vec<String>> = BTreeSet::new();
        for (_, a) in &analysed {
            for (p, v, _) in a.tests.iter().chain(&a.writes) {
                let e = paths.entry(p.clone()).or_default();
                if let Some(c) = const_values(v) {
                    e.insert(c.to_string());
                }
            }
            if a.ops.values().all(|o| !o.0) {
                derived.extend(a.writes.iter().filter(|w| w.2).map(|w| w.0.clone()));
            }
            let ops = a.ops.values().map(|o| (&o.1, &o.2)).chain(a.proposed.values().map(|p| (&p.0, &p.1)));
            for (n, ps) in ops {
                let Some(n) = n else { continue };
                for (attr, v) in ps {
                    let e = params.entry((n.clone(), attr.clone())).or_default();
                    if let Some(c) = const_values(v) {
                        e.insert(c.to_string());
                    }
                }
            }
        }
        let var_domain =
            |a: &Analysed, v: &str, paths: &BTreeMap<_, BTreeSet<String>>, params: &BTreeMap<_, BTreeSet<String>>| {
                let mut d: Option<BTreeSet<String>> = None;
                let mut meet = |s: &BTreeSet<String>| d = Some(d.take().map_or_else(|| s.clone(), |x| &x & s));
                for (p, val, positive) in &a.tests {
                    if *positive && *val == Value::Var(v.into()) {
                        meet(paths.get(p).unwrap_or(&BTreeSet::new()));
                    }
                }
                for (_, n, ps) in a.ops.values() {
                    for (attr, val) in ps {
                        if *val == Value::Var(v.into()) {
                            if let Some(n) = n {
                                meet(params.get(&(n.clone(), attr.clone())).unwrap_or(&BTreeSet::new()));
                            }
                        }
                    }
                }
                d
            };
        for _ in 0..64 {
            let mut changed = false;
            for (_, a) in &analysed {
                for (p, v, _) in &a.writes {
                    if let Value::Var(x) = v {
                        if let Some(d) = var_domain(a, x, &paths, &params) {
                            let e = paths.get_mut(p).expect("a path");
                            let n = e.len();
                            e.extend(d);
                            changed |= e.len() != n;
                        }
                    }
                }
                for (n, ps, _) in a.proposed.values() {
                    for (attr, v) in ps {
                        if let Value::Var(x) = v {
                            if let Some(d) = var_domain(a, x, &paths, &params) {
                                let e = params.get_mut(&(n.clone().expect("named"), attr.clone())).expect("a param");
                                let k = e.len();
                                e.extend(d);
                                changed |= e.len() != k;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Predicates.
        // Paths with too many values are left out (rules that need them do not match).
        paths.retain(|_, v| v.len() <= crate::program::MAX_TYPE_VALUES);
        params.retain(|_, v| v.len() < crate::program::MAX_TYPE_VALUES);
        // A predicate name per path, unique even where two paths camel-case alike.
        let mut names: BTreeMap<Vec<String>, String> = BTreeMap::new();
        let mut taken: BTreeSet<String> = BTreeSet::from([goal.to_string()]);
        for p in paths.keys() {
            let base = camel(p);
            let base = if base.is_empty() { "Attr".to_string() } else { base };
            let mut name = base.clone();
            let mut k = 2;
            while !taken.insert(name.clone()) {
                name = format!("{base}{k}");
                k += 1;
            }
            names.insert(p.clone(), name);
        }
        let pred_of = |p: &Vec<String>| names[p].clone();
        let state_preds = taken.clone();
        let mut op_params: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (n, attr) in params.keys() {
            op_params.entry(n.clone()).or_default().insert(attr.clone());
        }
        for (_, a) in &analysed {
            for (n, _, _) in a.proposed.values() {
                op_params.entry(n.clone().expect("named")).or_default();
            }
        }
        let mut action_names: BTreeMap<String, String> = BTreeMap::new();
        let mut taken = state_preds;
        for n in op_params.keys() {
            let c = camel(std::slice::from_ref(n));
            let base = if c.is_empty() || taken.contains(&c) { format!("Do{c}") } else { c };
            let mut name = base.clone();
            let mut k = 2;
            while !taken.insert(name.clone()) {
                name = format!("{base}{k}");
                k += 1;
            }
            action_names.insert(n.clone(), name);
        }
        let action_pred = |n: &str| action_names[n].clone();

        let mut agent = SoarAgent {
            name: name.into(),
            goal: goal.into(),
            program: Program::default(),
            options: vec![],
            preferences: vec![],
            applications: vec![],
            halts: vec![],
            operators: BTreeMap::new(),
            rules: vec![],
            skipped,
        };
        agent.program.predicates.push(PredicateDef {
            name: goal.into(),
            role: PredicateRole::Goal,
            args: vec![],
            value_type: None,
        });
        for (p, values) in &paths {
            if values.is_empty() {
                continue;
            }
            let ty = format!("soar:{}", p.join("."));
            agent.program.types.push(TypeDef::symbolic(&ty, &values.iter().map(String::as_str).collect::<Vec<_>>()));
            agent.program.predicates.push(PredicateDef {
                name: pred_of(p),
                role: PredicateRole::Context,
                args: vec![ty],
                value_type: None,
            });
            if !derived.contains(p) {
                agent
                    .options
                    .push((pred_of(p), PredicateOptions { closed_world: true, ..PredicateOptions::default() }));
            }
        }
        for (n, attrs) in &op_params {
            let mut args = Vec::new();
            for attr in attrs {
                let ty = format!("soar-op:{n}.{attr}");
                let mut values = params[&(n.clone(), attr.clone())].clone();
                values.insert(NIL.into());
                agent
                    .program
                    .types
                    .push(TypeDef::symbolic(&ty, &values.iter().map(String::as_str).collect::<Vec<_>>()));
                args.push(ty);
            }
            agent.program.predicates.push(PredicateDef {
                name: action_pred(n),
                role: PredicateRole::Action,
                args,
                value_type: None,
            });
        }
        let state_atom = |p: &Vec<String>, v: &str| Atom { predicate: pred_of(p), args: vec![v.to_string()] };
        let action_atom = |n: &str, ps: &[(String, String)]| {
            let attrs = &op_params[n];
            let args = attrs
                .iter()
                .map(|attr| ps.iter().find(|(a, _)| a == attr).map_or(NIL.to_string(), |(_, v)| v.clone()))
                .collect();
            Atom { predicate: action_pred(n), args }
        };

        // Ground every rule over its variables' domains.
        type Proposal = (String, Vec<(Atom, bool)>, Atom, Vec<Pref>);
        let mut proposals: Vec<Proposal> = Vec::new();
        let mut later: Vec<(String, Analysed, Vec<Binding>)> = Vec::new();
        for (rule, a) in analysed {
            let mut vars: BTreeSet<String> = BTreeSet::new();
            for (_, v, positive) in &a.tests {
                if let (Value::Var(x), true) = (v, positive) {
                    vars.insert(x.clone());
                }
            }
            for (_, _, ps) in a.ops.values() {
                vars.extend(ps.iter().filter_map(|(_, v)| match v {
                    Value::Var(x) => Some(x.clone()),
                    _ => None,
                }));
            }
            let mut domains = Vec::new();
            let mut ok = true;
            for v in &vars {
                match var_domain(&a, v, &paths, &params) {
                    Some(d) if !d.is_empty() => domains.push((v.clone(), d.into_iter().collect::<Vec<_>>())),
                    _ => ok = false,
                }
            }
            if !ok {
                agent.skipped.push((rule.name.clone(), "a variable no value can bind".into()));
                continue;
            }
            // Variables read only on the right-hand side, or negated without a positive test,
            // are left out of the bindings.
            let total =
                domains.iter().try_fold(1usize, |n, d| n.checked_mul(d.1.len())).filter(|&n| n <= MAX_RULE_BINDINGS);
            let Some(_) = total else {
                agent.skipped.push((rule.name.clone(), "too many ground instances".into()));
                continue;
            };
            let mut bindings = vec![BTreeMap::new()];
            for (v, d) in &domains {
                bindings = bindings
                    .into_iter()
                    .flat_map(|b| {
                        d.iter().map(move |x| {
                            let mut b = b.clone();
                            b.insert(v.clone(), x.clone());
                            b
                        })
                    })
                    .collect();
            }
            agent.rules.push(rule.name.clone());
            if a.proposed.is_empty() {
                later.push((rule.name.clone(), a, bindings));
                continue;
            }
            for b in &bindings {
                let Some(conds) = ground_tests(&a, b, &paths, &state_atom) else { continue };
                for (n, ps, prefs) in a.proposed.values() {
                    let n = n.as_deref().expect("named");
                    let Some(ps) = ground_params(ps, b) else { continue };
                    proposals.push((rule.name.clone(), conds.clone(), action_atom(n, &ps), prefs.clone()));
                    agent.operators.insert(action_atom(n, &ps).name(), (n.to_string(), ps));
                }
            }
        }

        // Proposals: goal and conditions to the operator.
        let mut conditionals = Vec::new();
        for (k, (rule, conds, op, prefs)) in proposals.iter().enumerate() {
            if conds.len() > MAX_RULE_CONDITIONS {
                agent.skipped.push((rule.clone(), "too many conditions".into()));
                continue;
            }
            let mut patterns = vec![Pattern { kind: PatternKind::Condition, predicate: goal.into(), args: vec![] }];
            let mut want = vec![true];
            for (atom, positive) in conds {
                patterns.push(pattern(PatternKind::Condition, atom));
                want.push(*positive);
            }
            patterns.push(pattern(PatternKind::Action, op));
            let table = rule_table(&want, [1.0, PROPOSE_WEIGHT], [1.0, UNPROPOSED_WEIGHT]);
            conditionals.push(conditional(&format!("{rule}#{k}"), patterns, table));
            let when: Vec<(String, usize)> = conds.iter().map(|(a, p)| (a.name(), usize::from(*p))).collect();
            for pref in prefs {
                if let Some(kind) = unary(pref) {
                    agent.preferences.push(Preference { operator: op.name(), kind, when: when.clone() });
                }
            }
        }

        // Preferences, elaborations and applications.
        let all_ops: Vec<(String, String, GroundParams)> =
            agent.operators.iter().map(|(atom, (n, ps))| (atom.clone(), n.clone(), ps.clone())).collect();
        let matching = |n: &Option<String>, ps: &[(String, Value)], b: &BTreeMap<String, String>| -> Vec<String> {
            all_ops
                .iter()
                .filter(|(_, on, ops)| {
                    n.as_ref().is_none_or(|n| n == on)
                        && ps.iter().all(|(attr, v)| {
                            let want = match v {
                                Value::Const(c) => Some(c.clone()),
                                Value::Var(x) => b.get(x).cloned(),
                            };
                            want.is_none_or(|w| ops.iter().any(|(a, x)| a == attr && *x == w))
                        })
                })
                .map(|o| o.0.clone())
                .collect()
        };
        let mut seen_derived = BTreeSet::new();
        for (rule, a, bindings) in later {
            for (k, b) in bindings.iter().enumerate() {
                let Some(conds) = ground_tests(&a, b, &paths, &state_atom) else { continue };
                let when: Vec<(String, usize)> = conds.iter().map(|(x, p)| (x.name(), usize::from(*p))).collect();
                // Preferences between operators bound in the conditions.
                for (o, prefs) in &a.prefs {
                    let (_, n, ps) = &a.ops[o];
                    for op in matching(n, ps, b) {
                        for pref in prefs {
                            let other = match pref {
                                Pref::Better(Value::Var(x))
                                | Pref::Worse(Value::Var(x))
                                | Pref::IndifferentTo(Value::Var(x)) => x,
                                p => {
                                    if let Some(kind) = unary(p) {
                                        agent.preferences.push(Preference {
                                            operator: op.clone(),
                                            kind,
                                            when: when.clone(),
                                        });
                                    }
                                    continue;
                                }
                            };
                            let Some((_, n2, ps2)) = a.ops.get(other) else { continue };
                            // One preference per pair of distinct operators.
                            for o2 in matching(n2, ps2, b).into_iter().filter(|o2| *o2 != op) {
                                let (operator, kind) = match pref {
                                    Pref::Better(_) => (op.clone(), PreferenceKind::Better { other: o2 }),
                                    // `<o1> < <o2>`: o2 is better than o1.
                                    Pref::Worse(_) => (o2, PreferenceKind::Better { other: op.clone() }),
                                    _ => (op.clone(), PreferenceKind::Indifferent { other: Some(o2) }),
                                };
                                agent.preferences.push(Preference { operator, kind, when: when.clone() });
                            }
                        }
                    }
                }
                if a.writes.is_empty() && !a.halt {
                    continue;
                }
                let Some(writes) = ground_writes(&a, b, &paths, &state_atom) else { continue };
                let selected: Vec<_> = a.ops.values().filter(|o| o.0).collect();
                if let Some((_, n, ps)) = selected.first() {
                    // An application rule.
                    let Some(n) = n.clone() else { continue };
                    let params = ps
                        .iter()
                        .filter_map(|(attr, v)| match v {
                            Value::Const(c) => Some((attr.clone(), c.clone())),
                            Value::Var(x) => b.get(x).map(|x| (attr.clone(), x.clone())),
                        })
                        .collect();
                    agent.applications.push(ApplyRule {
                        rule: rule.clone(),
                        operator: n,
                        params,
                        conditions: conds,
                        effects: writes,
                        halt: a.halt,
                    });
                } else {
                    // An elaboration: conditions write the attributes, by message passing; a
                    // `(halt)` halts the agent as soon as they hold.
                    if !writes.is_empty() && conds.len() + writes.len() > MAX_RULE_CONDITIONS {
                        agent.skipped.push((rule.clone(), "too many conditions".into()));
                        continue;
                    }
                    if a.halt {
                        agent.halts.push(HaltRule { rule: rule.clone(), conditions: conds.clone() });
                    }
                    for (w, add) in &writes {
                        if *add && seen_derived.insert(w.clone()) {
                            conditionals.push(conditional(
                                &format!("{}-absent", w.name()),
                                vec![pattern(PatternKind::Condact, w)],
                                vec![DERIVED_PRIOR, 1.0],
                            ));
                        }
                    }
                    for (j, (w, add)) in writes.iter().enumerate() {
                        let mut patterns: Vec<Pattern> =
                            conds.iter().map(|(x, _)| pattern(PatternKind::Condition, x)).collect();
                        let want: Vec<bool> = conds.iter().map(|(_, p)| *p).collect();
                        patterns.push(pattern(PatternKind::Action, w));
                        let on = if *add { [0.01, 100.0] } else { [100.0, 0.01] };
                        conditionals.push(conditional(
                            &format!("{rule}#{k}.{j}"),
                            patterns,
                            rule_table(&want, on, [1.0, 1.0]),
                        ));
                    }
                }
            }
        }
        agent.program.conditionals = conditionals;
        agent.program.ground().map_err(|e| format!("the rules do not make a valid program: {e}"))?;
        agent.rules.sort();
        agent.rules.dedup();
        Ok(agent)
    }

    /// The agent's rules as a v3 skill (`soar:<name>`) signed by `author`.
    pub fn skill(&self, author: &NodeIdentity) -> Skill {
        let mut skill =
            Skill::program_with_options(&format!("soar:{}", self.name), 1, self.program.clone(), self.options.clone());
        author.sign(&mut skill);
        skill
    }

    /// Makes the changes of every application rule of `action` whose conditions hold in the
    /// engine (an absent closed-world attribute is false, a derived one holds when inferred).
    /// Removals come before additions, as in Soar. The agent then halts if an application or a
    /// state-level `(halt)` rule says so. Returns the changes, as `(atom, value)`.
    pub fn apply(&self, engine: &mut SigmaEngine, action: &str) -> Vec<(String, usize)> {
        let Some((n, ps)) = self.operators.get(action) else { return vec![] };
        let mut changes: Vec<(Atom, bool)> = Vec::new();
        let mut halt = false;
        {
            let now = Situation::new(engine);
            for r in &self.applications {
                if r.operator == *n && r.params.iter().all(|p| ps.contains(p)) && all_hold(&now, &r.conditions) {
                    changes.extend(r.effects.iter().cloned());
                    halt |= r.halt;
                }
            }
        }
        changes.sort_by_key(|(_, add)| *add);
        let mut out = Vec::new();
        for (a, add) in changes {
            if engine.set_evidence(&a.name(), usize::from(add)).is_ok() {
                out.push((a.name(), usize::from(add)));
            }
        }
        if (halt && engine.set_evidence(&self.goal, 1).is_ok()) || self.halt_if_done(engine) {
            out.push((self.goal.clone(), 1));
        }
        out
    }

    /// Halts the agent (marks its goal achieved) when the conditions of one of its state-level
    /// `(halt)` rules hold in the engine. Returns whether it did.
    pub fn halt_if_done(&self, engine: &mut SigmaEngine) -> bool {
        if self.halts.is_empty() {
            return false;
        }
        let now = Situation::new(engine);
        let done = self.halts.iter().any(|h| all_hold(&now, &h.conditions));
        done && engine.set_evidence(&self.goal, 1).is_ok()
    }
}

/// Whether every condition holds in `now`: `(atom, true)` that the atom is there, `(atom,
/// false)` that it is not.
fn all_hold(now: &Situation, conditions: &[(Atom, bool)]) -> bool {
    conditions.iter().all(|(a, positive)| now.holds(&a.name(), usize::from(*positive)))
}

fn ground_tests(
    a: &Analysed,
    b: &BTreeMap<String, String>,
    paths: &BTreeMap<Vec<String>, BTreeSet<String>>,
    state_atom: &impl Fn(&Vec<String>, &str) -> Atom,
) -> Option<Vec<(Atom, bool)>> {
    let mut out: Vec<(Atom, bool)> = Vec::new();
    for (p, v, positive) in &a.tests {
        let value = match v {
            Value::Const(c) => Some(c),
            Value::Var(x) => b.get(x),
        };
        let Some(domain) = paths.get(p) else {
            // A path with no declared values: never there.
            if *positive {
                return None;
            }
            continue;
        };
        match value {
            // A value outside the path's domain is never there.
            Some(x) if !domain.contains(x) => {
                if *positive {
                    return None;
                }
            }
            Some(x) => out.push((state_atom(p, x), *positive)),
            // `-^attr`: no value at all.
            None if !positive => out.extend(domain.iter().map(|x| (state_atom(p, x), false))),
            None => return None,
        }
    }
    out.sort();
    out.dedup();
    // A binding that tests one atom both ways can never match.
    if out.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    Some(out)
}

fn ground_params(ps: &[(String, Value)], b: &BTreeMap<String, String>) -> Option<Vec<(String, String)>> {
    ps.iter()
        .map(|(attr, v)| match v {
            Value::Const(c) => Some((attr.clone(), c.clone())),
            Value::Var(x) => b.get(x).map(|x| (attr.clone(), x.clone())),
        })
        .collect()
}

fn ground_writes(
    a: &Analysed,
    b: &BTreeMap<String, String>,
    paths: &BTreeMap<Vec<String>, BTreeSet<String>>,
    state_atom: &impl Fn(&Vec<String>, &str) -> Atom,
) -> Option<Vec<(Atom, bool)>> {
    a.writes
        .iter()
        .map(|(p, v, add)| {
            let x = match v {
                Value::Const(c) => Some(c),
                Value::Var(x) => b.get(x),
            }?;
            paths.get(p)?.contains(x).then(|| (state_atom(p, x), *add))
        })
        .collect()
}

fn unary(p: &Pref) -> Option<PreferenceKind> {
    match p {
        Pref::Best => Some(PreferenceKind::Best),
        Pref::Worst => Some(PreferenceKind::Worst),
        Pref::Remove => Some(PreferenceKind::Reject),
        Pref::Indifferent => Some(PreferenceKind::Indifferent { other: None }),
        _ => None,
    }
}

fn pattern(kind: PatternKind, a: &Atom) -> Pattern {
    Pattern { kind, predicate: a.predicate.clone(), args: a.args.iter().map(|x| Term::Const(x.clone())).collect() }
}

fn conditional(name: &str, patterns: Vec<Pattern>, table: Vec<f32>) -> Conditional {
    Conditional {
        name: name.into(),
        patterns,
        function_vars: vec![],
        function: Function::Table(table),
        learnable: false,
        normal: None,
    }
}

/// A table over boolean `want.len()` conditions and one written atom (last): `on` where every
/// condition has its wanted value, `off` elsewhere.
fn rule_table(want: &[bool], on: [f32; 2], off: [f32; 2]) -> Vec<f32> {
    let n = want.len();
    let mut t = Vec::with_capacity(1 << (n + 1));
    for i in 0..(1usize << n) {
        let matched = (0..n).all(|k| ((i >> (n - 1 - k)) & 1 == 1) == want[k]);
        t.extend(if matched { on } else { off });
    }
    t
}

impl SigmaEngine {
    /// Compiles a Soar agent's rules (signed by `author`), adds its preferences and stacks its
    /// goal.
    pub fn install_soar_agent(&mut self, agent: &SoarAgent, author: &NodeIdentity) -> Result<(), &'static str> {
        self.compile_skill(agent.skill(author))?;
        for p in &agent.preferences {
            self.add_preference(p.clone())?;
        }
        self.push_goal(&agent.goal);
        Ok(())
    }

    /// Runs a Soar agent for up to `max_cycles` decision cycles: each cycle's action is taken
    /// at once (drained from the motor buffer) and its application rules change working
    /// memory. Stops when the goal is achieved (the agent halts, before a cycle when a
    /// state-level `(halt)` rule already holds) or a cycle selects nothing.
    pub fn run_soar_agent(&mut self, agent: &SoarAgent, max_cycles: usize) -> Vec<CycleOutcome> {
        let mut out = Vec::new();
        for _ in 0..max_cycles {
            if self.goal_stack.contains(&agent.goal) && agent.halt_if_done(self) {
                self.pop_satisfied_goals();
            }
            if !self.goal_stack.contains(&agent.goal) {
                break;
            }
            let o = self.cognitive_cycle();
            let taken = self.take_motor_commands();
            let stop = o.selected_action.is_none();
            out.push(o);
            for a in taken {
                agent.apply(self, &a);
            }
            self.pop_satisfied_goals();
            if stop {
                break;
            }
        }
        out
    }
}
