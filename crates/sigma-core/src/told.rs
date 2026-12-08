//! Knowledge the user tells Sigma in plain English, and reasoning over it, as AD-CASPAR does.
//!
//! AD-CASPAR turns each sentence it is told into first-order logic and answers questions by
//! deduction over the clauses. Sigma does the same here, in four steps:
//!
//! * **Reading.** A sentence is parsed into a subject, a verb (or a copula) and its
//!   complements, with WordNet ([`crate::wordnet`]) giving base forms ("sold" -> "sell"),
//!   parts of speech and names ("Cuba"). The parse becomes atoms in a neo-Davidsonian form:
//!   "Colonel West sells missiles to Cuba." is `sell(e) ∧ agent(e, colonel west) ∧ theme(e, m)
//!   ∧ missile(m) ∧ to(e, cuba)`. "Cuba is a hostile nation." is `nation(cuba) ∧ hostile(cuba)`.
//!   Things introduced with "a", "some" or a bare plural become new constants (Skolem
//!   constants); names and "the …" become named constants; "not" makes a negative fact, the
//!   denial of the sentence as a whole: "Cuba is not a hostile nation." answers "Is Cuba a
//!   hostile nation?" (no) but not "Is Cuba a nation?". "He", "she", "it" are the subject of
//!   the fact told before, a thing and never the event of its verb.
//! * **Hedges.** A sentence said with "might", "may", "could", "should", "must", or with
//!   "rarely", "sometimes", "usually", "probably", "perhaps" and the like, is kept as what it
//!   is: something that may not hold. Nothing is deduced from it as if it did, and a question
//!   it alone would answer gets "Maybe", with the sentence it rests on.
//! * **Rules.** "When an American sells weapons to a hostile nation, that American is a
//!   criminal." becomes a definite clause: its condition's indefinites are variables, "that
//!   American", "the American", "he", "it" refer back to them, and the consequence holds for
//!   them. Generic sentences are rules too: "Missiles are weapons." (every missile is a weapon),
//!   "All dogs bark.", "An American who sells weapons is a dealer.". Something the consequence
//!   introduces ("…, she gets a reward") is a new constant per match.
//! * **Deduction.** Rules are applied forwards to the told facts until nothing new follows
//!   (bounded), and each derived fact remembers the rule that gave it. Matching is
//!   lexical as well as exact: a fact `missile(m)` also answers `weapon(?)`, because WordNet
//!   says a missile is a weapon, and `purchase(e)` matches `buy(e)` (a shared common sense).
//! * **Questions.** A question is shifted into the statement it asks about, as AD-CASPAR's
//!   `qa_shifter` does, with a variable for what is asked: polar questions ("Is Colonel West a
//!   criminal?", "Does West sell missiles to Cuba?"), who/what questions on the subject or the
//!   object ("Who sells missiles?", "What does West sell?", "Who does West sell missiles to?"),
//!   where/when questions over the location and time prepositions ("Where are the keys?",
//!   "When did Obama become president?"), "Which nation …?", "What is Cuba?" and "What do you
//!   know about Cuba?". A question with no answer gets the closest things the user said,
//!   scored by how many of the question's words they share (AD-CASPAR's confidence), when
//!   that is at least [`MIN_CONFIDENCE`]; otherwise the answer is that Sigma does not know
//!   (the closed world).
//!
//! AD-CASPAR keeps a second, larger clause store and retrieves into working memory only the
//! clauses whose words match the question's (its abductive pre-phase). Facts here are
//! indexed by predicate, so a question only ever touches the facts that share its
//! predicates, which serves the same purpose at the sizes a person tells.
//!
//! Told sentences are kept, as sentences, in the sync state (`told/` registers), so they
//! follow the user to their paired devices and nowhere else; each device reads them again.

use crate::wordnet::{wordnet, Pos};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Most sentences kept.
pub const MAX_TOLD: usize = 5000;
/// Longest sentence read (characters).
pub const MAX_SENTENCE: usize = 300;
/// Share of a question's words a told sentence must have to be offered as the closest one.
pub const MIN_CONFIDENCE: f32 = 0.6;
/// Rounds of forward chaining.
const MAX_ROUNDS: usize = 8;
/// Most facts the closure holds.
const MAX_FACTS: usize = 50_000;
/// Most solutions a match collects.
const MAX_SOLUTIONS: usize = 200;
/// Steps a match may take.
const MAX_STEPS: usize = 200_000;
/// Two unary predicates mean the same when WordNet scores them at least this.
const SAME_MEANING: f32 = 0.8;

/// A term of an atom.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Term {
    /// A constant: a name ("cuba"), "the …" ("the key"), or a Skolem constant ("#3.1").
    Const(String),
    Var(u32),
}

/// `pred(args…)`. Unary predicates are kinds and properties (`nation(x)`, `hostile(x)`) or
/// events (`sell(e)`); binary ones are roles (`agent(e, x)`, `theme(e, y)`) and prepositions
/// (`to(e, z)`, `in(x, y)`, `of(x, y)`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Atom {
    pub pred: String,
    pub args: Vec<Term>,
}

impl Atom {
    fn new(pred: &str, args: Vec<Term>) -> Self {
        Self { pred: pred.to_string(), args }
    }
}

impl std::fmt::Display for Atom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let args: Vec<String> = self
            .args
            .iter()
            .map(|t| match t {
                Term::Const(c) => c.clone(),
                Term::Var(v) => format!("?{v}"),
            })
            .collect();
        write!(f, "{}({})", self.pred, args.join(", "))
    }
}

/// What one told sentence became.
#[derive(Clone, Debug, PartialEq)]
pub enum Clause {
    /// Atoms that hold (or, when `negative`, do not hold together).
    Fact { atoms: Vec<Atom>, negative: bool },
    /// Whenever `body` matches, `head` holds. Head variables not in the body are new
    /// constants per match.
    Rule { body: Vec<Atom>, head: Vec<Atom> },
    /// A fact or rule said with a hedge (`hedge`: "might", "rarely"): it may not hold, so it is
    /// not deduced from; questions it would answer get "Maybe", citing it.
    Hedged { hedge: String, clause: Box<Clause> },
}

impl Clause {
    /// Its atoms, hedged or not.
    fn atoms(&self) -> Vec<&Atom> {
        match self {
            Clause::Fact { atoms, .. } => atoms.iter().collect(),
            Clause::Rule { body, head } => body.iter().chain(head).collect(),
            Clause::Hedged { clause, .. } => clause.atoms(),
        }
    }

    /// What kind of clause it is, and its logic, as [`ToldKb::to_csv`] writes them.
    fn logic(&self) -> (String, String) {
        match self {
            Clause::Fact { atoms, negative: false } => ("fact".into(), conjunction(atoms)),
            Clause::Fact { atoms, negative: true } => ("negative fact".into(), format!("¬({})", conjunction(atoms))),
            Clause::Rule { body, head } => ("rule".into(), format!("{} → {}", conjunction(body), conjunction(head))),
            Clause::Hedged { hedge, clause } => {
                let (kind, logic) = clause.logic();
                (format!("hedged {kind} ({hedge})"), logic)
            }
        }
    }
}

/// One told sentence.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub sentence: String,
    pub clause: Clause,
}

/// An answer from told knowledge.
#[derive(Clone, Debug, PartialEq)]
pub enum Reply {
    /// The answer, as a sentence.
    Answer(String),
    /// No answer. The closest told sentences, with the share of the question's words each has.
    Unknown { closest: Vec<(String, f32)> },
}

impl Reply {
    /// The reply as a sentence.
    pub fn text(&self) -> String {
        match self {
            Reply::Answer(a) => a.clone(),
            Reply::Unknown { closest } => match closest.first() {
                Some((s, c)) => format!(
                    "I don't know. The closest thing you told me is \"{s}\" ({:.0}% of your question's words).",
                    c * 100.0
                ),
                None => "I don't know.".to_string(),
            },
        }
    }
}

/// The told sentences, their clauses, and what follows from them.
#[derive(Debug, Default)]
pub struct ToldKb {
    entries: Vec<Entry>,
    /// How each constant is said ("cuba" -> "Cuba", "#2.1" -> "missiles").
    display: HashMap<String, String>,
    /// Unary predicates said as nouns (the rest are adjectives or verbs).
    nouns: BTreeSet<String>,
    closure: Closure,
    /// What would follow were the hedged sentences true too; `None` without any.
    maybe: Option<Closure>,
    /// The subject of the fact told last, and its head word: who "he", "she", "it" mean in
    /// the next sentence.
    referent: Option<(String, Term)>,
    /// Common-sense knowledge whose `IsA` links also let one told kind stand for another
    /// (see [`crate::commonsense`]).
    background: Option<std::sync::Arc<crate::commonsense::Store>>,
}

/// Facts: told and derived.
#[derive(Debug, Default)]
struct Closure {
    facts: Vec<Atom>,
    /// For a derived fact, the entry of the rule that gave it.
    why: Vec<Option<usize>>,
    /// For each fact, the first hedged sentence it rests on (only when hedges count).
    hedged_by: Vec<Option<usize>>,
    by_pred: HashMap<(String, usize), Vec<usize>>,
    seen: BTreeSet<Atom>,
    /// Negative facts: each told denial as a whole (`¬(A ∧ B)`), with its entry.
    negative: Vec<(Vec<Atom>, usize)>,
}

impl Closure {
    fn add(&mut self, atom: Atom, why: Option<usize>, hedged_by: Option<usize>) -> bool {
        if self.facts.len() >= MAX_FACTS || !self.seen.insert(atom.clone()) {
            return false;
        }
        self.by_pred.entry((atom.pred.clone(), atom.args.len())).or_default().push(self.facts.len());
        self.facts.push(atom);
        self.why.push(why);
        self.hedged_by.push(hedged_by);
        true
    }
}

// ---------------------------------------------------------------------------------------
// Words

const DEF_DETS: &[&str] = &["the", "this", "that", "these", "those", "my", "your", "our", "his", "her", "their", "its"];
const INDEF_DETS: &[&str] = &["a", "an", "some", "another"];
const UNIVERSAL_DETS: &[&str] = &["every", "all", "each", "any"];
const PRONOUNS: &[&str] = &["i", "me", "myself", "you", "he", "him", "she", "her", "it", "they", "them", "we", "us"];
const COPULAS: &[&str] = &["is", "are", "was", "were", "am", "be", "been", "being"];
const AUX: &[&str] = &[
    "do", "does", "did", "has", "have", "had", "will", "would", "can", "could", "should", "may", "might", "must",
    "shall",
];
const NEG: &[&str] = &["not", "never"];
const PREPS: &[&str] = &[
    "in",
    "on",
    "at",
    "to",
    "from",
    "with",
    "by",
    "for",
    "of",
    "into",
    "onto",
    "about",
    "under",
    "over",
    "near",
    "after",
    "before",
    "during",
    "since",
    "through",
    "behind",
    "between",
    "inside",
    "outside",
    "across",
    "against",
    "among",
    "around",
    "without",
    "within",
    "upon",
    "toward",
    "towards",
    "beside",
    "like",
    "along",
    "above",
    "below",
    "beyond",
    "past",
    "throughout",
    "underneath",
    "beneath",
    "per",
    "via",
];
const WH: &[&str] = &["who", "whom", "what", "which", "where", "when", "whose"];
const REL: &[&str] = &["who", "that", "which", "whom"];
const CONDITIONALS: &[&str] = &["when", "if", "whenever", "once"];
const PARTICLES: &[&str] = &["on", "off", "up", "down", "out", "in", "away", "back", "over"];
const IGNORED: &[&str] = &[
    "also",
    "too",
    "really",
    "always",
    "now",
    "already",
    "still",
    "just",
    "yesterday",
    "today",
    "tomorrow",
    "recently",
    "again",
    "then",
    "indeed",
    "actually",
    "certainly",
    "very",
    "please",
    "so",
];
/// Auxiliaries that say something may hold, or ought to, not that it does.
const MODAL_HEDGES: &[&str] = &["might", "may", "could", "would", "should", "must"];
/// Adverbs that say something holds only now and then, or perhaps.
const ADVERB_HEDGES: &[&str] = &[
    "rarely",
    "seldom",
    "sometimes",
    "occasionally",
    "often",
    "usually",
    "generally",
    "mostly",
    "normally",
    "typically",
    "frequently",
    "probably",
    "possibly",
    "perhaps",
    "maybe",
    "apparently",
    "supposedly",
    "allegedly",
    "hardly",
    "barely",
    "scarcely",
    "almost",
];
/// Prepositions that say where, and when.
const LOCATION_PREPS: &[&str] = &[
    "in", "at", "on", "near", "inside", "under", "behind", "from", "to", "into", "along", "across", "through", "around",
];
const TIME_PREPS: &[&str] = &["in", "on", "at", "during", "after", "before", "since"];
/// Verbs that make a first-person sentence a request rather than a fact ("I want to …").
const REQUEST_VERBS: &[&str] = &["want", "need", "wish", "like", "would", "let", "love", "prefer", "hope"];

fn is(set: &[&str], w: &str) -> bool {
    set.contains(&w)
}

fn closed(w: &str) -> bool {
    [
        DEF_DETS,
        INDEF_DETS,
        UNIVERSAL_DETS,
        PRONOUNS,
        COPULAS,
        AUX,
        NEG,
        PREPS,
        WH,
        REL,
        IGNORED,
        ADVERB_HEDGES,
        &["and", "or", "but", ",", "'s", "no", "there"],
    ]
    .iter()
    .any(|s| s.contains(&w))
}

#[derive(Clone, Debug)]
struct Tok {
    text: String,
    low: String,
    cap: bool,
}

/// Splits a sentence into tokens: words (with contractions undone), commas, and `'s` for
/// possessives.
fn tokenize(text: &str) -> Vec<Tok> {
    let text: String = text.chars().take(MAX_SENTENCE).collect();
    let text = text.replace(['’', '‘'], "'");
    let mut words: Vec<String> = Vec::new();
    for raw in text.split_whitespace() {
        let mut w = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != ',' && c != '-').to_string();
        let comma = w.ends_with(',');
        w = w.trim_end_matches(',').trim_matches('\'').to_string();
        if w.is_empty() {
            if comma {
                words.push(",".into());
            }
            continue;
        }
        let low = w.to_lowercase();
        let expanded: Vec<String> = match low.as_str() {
            "can't" | "cannot" => vec!["can".into(), "not".into()],
            "won't" => vec!["will".into(), "not".into()],
            _ if low.ends_with("n't") => vec![w[..w.len() - 3].to_string(), "not".into()],
            _ if low.ends_with("'re") => vec![w[..w.len() - 3].to_string(), "are".into()],
            _ if low.ends_with("'m") => vec![w[..w.len() - 2].to_string(), "am".into()],
            _ if low.ends_with("'ve") => vec![w[..w.len() - 3].to_string(), "have".into()],
            _ if low.ends_with("'ll") => vec![w[..w.len() - 3].to_string(), "will".into()],
            _ if low.ends_with("'s") => {
                let stem = &w[..w.len() - 2];
                if is(&["it", "he", "she", "that", "what", "who", "where", "there", "here"], &stem.to_lowercase()) {
                    vec![stem.to_string(), "is".into()]
                } else {
                    vec![stem.to_string(), "'s".into()]
                }
            }
            _ => vec![w.clone()],
        };
        words.extend(expanded.into_iter().filter(|x| !x.is_empty()));
        if comma {
            words.push(",".into());
        }
    }
    words
        .into_iter()
        .map(|w| Tok { cap: w.chars().next().is_some_and(char::is_uppercase), low: w.to_lowercase(), text: w })
        .collect()
}

fn verb_lemma(w: &str) -> Option<String> {
    if closed(w) && !is(&["have", "has", "had", "do", "does", "did"], w) {
        return None;
    }
    wordnet().lemma(w, Pos::Verb)
}

/// A verb form that can only be finite or a participle: "sells", "sold", "became".
fn marked_verb(w: &str) -> bool {
    !w.ends_with("ing") && verb_lemma(w).is_some_and(|l| l != w)
}

fn noun_lemma(w: &str) -> String {
    let wn = wordnet();
    wn.lemma(w, Pos::Noun).or_else(|| wn.lemma(w, Pos::Adjective)).unwrap_or_else(|| w.to_string())
}

fn modifier_lemma(w: &str) -> String {
    let wn = wordnet();
    wn.lemma(w, Pos::Adjective).or_else(|| wn.lemma(w, Pos::Noun)).unwrap_or_else(|| w.to_string())
}

fn known(w: &str) -> bool {
    !wordnet().parts_of_speech(w).is_empty()
}

/// A word WordNet only knows as an adverb ("slowly", "bravely"): left out.
fn adverb_only(w: &str) -> bool {
    !w.is_empty() && !closed(w) && wordnet().parts_of_speech(w) == [Pos::Adverb]
}

/// The word that hedges a statement, if one does: a modal auxiliary used as one ("West
/// might sell missiles", not "born in May") or an adverb such as "rarely" or "probably".
fn hedge_of(t: &[Tok]) -> Option<String> {
    t.iter().enumerate().find_map(|(k, x)| {
        let modal = is(MODAL_HEDGES, &x.low)
            && !(x.cap && k > 0)
            && t.get(k + 1).is_some_and(|n| {
                is(NEG, &n.low) || is(COPULAS, &n.low) || n.low == "have" || verb_lemma(&n.low).is_some()
            });
        (modal || is(ADVERB_HEDGES, &x.low)).then(|| x.low.clone())
    })
}

fn is_number(w: &str) -> bool {
    w.chars().all(|c| c.is_ascii_digit())
}

/// Can be part of a noun phrase.
fn nominal(t: &Tok) -> bool {
    if closed(&t.low) {
        // "in May" is the month, not the modal.
        return t.cap && t.low == "may";
    }
    if is_number(&t.low) || t.cap || !known(&t.low) {
        return true;
    }
    let wn = wordnet();
    wn.lemma(&t.low, Pos::Noun).is_some() || wn.lemma(&t.low, Pos::Adjective).is_some()
}

fn plural(w: &str, lemma: &str) -> bool {
    w != lemma && w.ends_with('s')
}

// ---------------------------------------------------------------------------------------
// Parsing

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Kind {
    #[default]
    Bare,
    Name,
    Pronoun,
    Definite,
    Indefinite,
    Universal,
    /// What a question asks for.
    Wh,
}

#[derive(Clone, Debug, Default)]
struct Np {
    kind: Kind,
    det: String,
    /// Head lemma, or a name's key.
    head: String,
    mods: Vec<String>,
    plural: bool,
    display: String,
    of: Option<Box<Np>>,
    rel: Option<Box<Vp>>,
}

impl Np {
    fn wh(head: String) -> Self {
        Np { kind: Kind::Wh, head, ..Default::default() }
    }
}

#[derive(Clone, Debug)]
enum Complement {
    Np(Np),
    Words(Vec<String>),
    Prep(String, Np),
    Missing,
}

#[derive(Clone, Debug)]
enum VpKind {
    /// The complement, and prepositional phrases after it ("is a seller on the market").
    Copula(Complement, Vec<(String, Np)>),
    Verb {
        lemma: String,
        object: Option<Np>,
        preps: Vec<(String, Np)>,
        passive: bool,
        /// "tried to conquer the island": what was tried.
        then: Option<Box<Vp>>,
    },
}

#[derive(Clone, Debug)]
struct Vp {
    neg: bool,
    kind: VpKind,
}

#[derive(Clone, Debug)]
struct Sentence {
    subject: Np,
    vp: Vp,
}

struct Parser<'a> {
    t: &'a [Tok],
    i: usize,
    /// Prefer a later copula or auxiliary as the main verb over a word that could be a verb.
    prefer_copula: bool,
    /// After a fronted auxiliary ("does West sell …"), a base-form verb ends the subject.
    after_aux: bool,
    /// A question: a missing object or a dangling preposition is what is asked.
    question: bool,
}

impl<'a> Parser<'a> {
    fn new(t: &'a [Tok], prefer_copula: bool, after_aux: bool, question: bool) -> Self {
        Self { t, i: 0, prefer_copula, after_aux, question }
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.t.get(self.i)
    }

    fn low(&self) -> &'a str {
        self.t.get(self.i).map_or("", |t| t.low.as_str())
    }

    fn at(&self, j: usize) -> &'a str {
        self.t.get(j).map_or("", |t| t.low.as_str())
    }

    fn skip_ignored(&mut self) {
        while is(IGNORED, self.low()) || is(ADVERB_HEDGES, self.low()) || adverb_only(self.low()) {
            self.i += 1;
        }
    }

    fn done(&mut self) -> bool {
        self.skip_ignored();
        self.i >= self.t.len()
    }

    fn copula_after(&self, j: usize) -> bool {
        self.t[j..].iter().any(|t| is(COPULAS, &t.low) || is(AUX, &t.low))
    }

    /// Whether the word at `j` is the verb that ends a noun phrase whose words so far are
    /// `run` (as written).
    fn verb_at(&self, j: usize, run: &[&Tok], det: bool) -> bool {
        let Some(t) = self.t.get(j) else { return false };
        if run.is_empty() || verb_lemma(&t.low).is_none() {
            return false;
        }
        // A capital inside a name is not a verb: "the United States".
        if t.cap && j > 0 && run.last().is_some_and(|r| r.cap) {
            return false;
        }
        if self.prefer_copula && self.copula_after(j + 1) {
            return false;
        }
        let last = run.last().unwrap();
        let last_plural = plural(&last.low, &noun_lemma(&last.low));
        // After a name, a lowercase word that can be a verb is one: "Donald Trump rules".
        let after_name = !det && !t.cap && run.iter().all(|r| r.cap);
        marked_verb(&t.low) || self.after_aux || last_plural || after_name
    }

    fn np(&mut self) -> Option<Np> {
        self.skip_ignored();
        let t = self.peek()?;
        let first = self.i == 0;
        if is(WH, &t.low) && !is(&["where", "when"], &t.low) {
            self.i += 1;
            // "which nation", "what weapons"
            let mut np = Np::wh(String::new());
            if is(&["which", "what"], &t.low) && self.peek().is_some_and(nominal) {
                if let Some(typed) = self.np() {
                    np.head = typed.head;
                    np.mods = typed.mods;
                }
            }
            return Some(np);
        }
        if is(PRONOUNS, &t.low) {
            self.i += 1;
            return Some(Np {
                kind: Kind::Pronoun,
                head: t.low.clone(),
                display: t.text.clone(),
                ..Default::default()
            });
        }
        let mut np = Np::default();
        let mut display = Vec::new();
        if is(DEF_DETS, &t.low) || is(INDEF_DETS, &t.low) || is(UNIVERSAL_DETS, &t.low) {
            np.kind = if is(DEF_DETS, &t.low) {
                Kind::Definite
            } else if is(INDEF_DETS, &t.low) {
                Kind::Indefinite
            } else {
                Kind::Universal
            };
            np.det = t.low.clone();
            display.push(t.text.clone());
            self.i += 1;
        }
        let start = self.i;
        let mut run: Vec<&Tok> = Vec::new();
        let mut owner: Option<Np> = None;
        while let Some(t) = self.peek() {
            if t.low == "'s" && !run.is_empty() {
                // "Brenna's office": the office of Brenna.
                let words: Vec<&Tok> = std::mem::take(&mut run);
                owner = Some(self.make_np(Np::default(), &words, start == 0 && np.det.is_empty(), vec![]));
                self.i += 1;
                continue;
            }
            if !nominal(t) || self.verb_at(self.i, &run, !np.det.is_empty()) {
                break;
            }
            run.push(t);
            self.i += 1;
        }
        if run.is_empty() {
            return None;
        }
        let mut np = self.make_np(np, &run, first || (start == 1 && self.at(0) == "the" && first), display);
        if let Some(o) = owner {
            if np.kind == Kind::Bare {
                np.kind = Kind::Definite;
            }
            np.of = Some(Box::new(o));
        }
        if self.low() == "of" {
            let save = self.i;
            self.i += 1;
            match self.np() {
                Some(o) => {
                    np.display = format!("{} of {}", np.display, o.display);
                    np.of = Some(Box::new(o));
                }
                None => self.i = save,
            }
        }
        if is(REL, self.low()) && self.i + 1 < self.t.len() {
            let save = self.i;
            self.i += 1;
            match self.vp() {
                Some(vp) => np.rel = Some(Box::new(vp)),
                None => self.i = save,
            }
        }
        Some(np)
    }

    /// Builds a noun phrase from its words (after any determiner).
    fn make_np(&self, mut np: Np, run: &[&Tok], sentence_start: bool, mut display: Vec<String>) -> Np {
        let wn = wordnet();
        display.extend(run.iter().map(|t| t.text.clone()));
        np.display = display.join(" ");
        let joined: String = run.iter().map(|t| t.low.as_str()).collect::<Vec<_>>().join(" ");
        let cap_ok = |k: usize, t: &Tok| {
            t.cap && (k > 0 || !sentence_start || run.len() > 1 || wn.is_name(&t.low) || !known(&t.low))
        };
        let all_caps = run.iter().enumerate().all(|(k, t)| cap_ok(k, t));
        let name = (np.det.is_empty() || np.det == "the")
            && (all_caps
                || wn.is_name(&joined)
                || (np.det.is_empty() && run.len() == 1 && (is_number(&run[0].low) || !known(&run[0].low))));
        if name {
            np.kind = Kind::Name;
            np.head = joined;
            return np;
        }
        let last = run.last().unwrap();
        if wn.has(&joined, Pos::Noun) && run.len() > 1 {
            np.head = joined;
        } else {
            np.head = noun_lemma(&last.low);
            np.mods = run[..run.len() - 1].iter().map(|t| modifier_lemma(&t.low)).collect();
            if let Some(l) = wn.lemma(&joined, Pos::Noun) {
                if run.len() > 1 {
                    np.head = l;
                    np.mods.clear();
                }
            }
        }
        np.plural = plural(&last.low, &noun_lemma(&last.low));
        np
    }

    fn vp(&mut self) -> Option<Vp> {
        self.skip_ignored();
        let mut neg = false;
        // Auxiliaries: "does not sell", "has sold", "will be".
        while is(AUX, self.low()) {
            let next = self.at(self.i + 1);
            let main_have = is(&["has", "have", "had"], self.low())
                && !is(NEG, next)
                && !is(COPULAS, next)
                && verb_lemma(next).is_none_or(|_| !marked_verb(next) && nominal_word(next));
            if main_have {
                break;
            }
            self.i += 1;
            if is(NEG, self.low()) {
                neg = true;
                self.i += 1;
            }
        }
        if is(NEG, self.low()) {
            neg = true;
            self.i += 1;
        }
        let t = self.peek()?;
        if is(COPULAS, &t.low) {
            self.i += 1;
            while is(COPULAS, self.low()) {
                self.i += 1; // "has been"
            }
            if is(NEG, self.low()) {
                neg = true;
                self.i += 1;
            }
            self.skip_ignored();
            // Passive: "was sold to Cuba by West", "was born in Hawaii".
            if let Some(t) = self.peek() {
                let wn = wordnet();
                let next_prep = is(PREPS, self.at(self.i + 1)) || self.i + 1 >= self.t.len();
                if marked_verb(&t.low) && (wn.lemma(&t.low, Pos::Adjective).is_none() || next_prep) && !t.cap {
                    let save = self.i;
                    let lemma = verb_lemma(&t.low).unwrap();
                    self.i += 1;
                    if let Some(preps) = self.preps() {
                        let kind = VpKind::Verb { lemma, object: None, preps, passive: true, then: None };
                        return Some(Vp { neg, kind });
                    }
                    self.i = save;
                }
            }
            let complement = self.complement()?;
            let preps = if matches!(complement, Complement::Missing) { vec![] } else { self.preps()? };
            return Some(Vp { neg, kind: VpKind::Copula(complement, preps) });
        }
        let mut lemma = verb_lemma(&t.low)?;
        self.i += 1;
        let wn = wordnet();
        if is(PARTICLES, self.low()) && wn.has(&format!("{lemma} {}", self.low()), Pos::Verb) {
            lemma = format!("{lemma} {}", self.low());
            self.i += 1;
        }
        self.skip_ignored();
        // "tried to conquer …", "wants to sell …"
        if self.low() == "to" && verb_lemma(self.at(self.i + 1)).is_some() && !marked_verb(self.at(self.i + 1)) {
            let save = self.i;
            self.i += 1;
            if let Some(inner) = self.vp() {
                let kind =
                    VpKind::Verb { lemma, object: None, preps: vec![], passive: false, then: Some(Box::new(inner)) };
                return Some(Vp { neg, kind });
            }
            self.i = save;
        }
        let mut object = None;
        if self
            .peek()
            .is_some_and(|t| !is(PREPS, &t.low) && !is(REL, &t.low) && t.low != "," && !is(CONDITIONALS, &t.low))
        {
            object = Some(self.np()?);
        }
        // "turn the light on"
        if is(PARTICLES, self.low()) && wn.has(&format!("{lemma} {}", self.low()), Pos::Verb) {
            lemma = format!("{lemma} {}", self.low());
            self.i += 1;
        }
        let preps = self.preps()?;
        Some(Vp { neg, kind: VpKind::Verb { lemma, object, preps, passive: false, then: None } })
    }

    fn preps(&mut self) -> Option<Vec<(String, Np)>> {
        let mut preps = Vec::new();
        loop {
            self.skip_ignored();
            let p = self.low();
            if !is(PREPS, p) {
                break;
            }
            self.i += 1;
            if self.done() && self.question {
                preps.push((p.to_string(), Np::wh(String::new())));
                break;
            }
            let np = self.np()?;
            preps.push((p.to_string(), np));
        }
        Some(preps)
    }

    fn complement(&mut self) -> Option<Complement> {
        if self.done() {
            return Some(Complement::Missing);
        }
        let t = self.peek()?;
        if is(PREPS, &t.low) && t.low != "of" {
            let p = t.low.clone();
            self.i += 1;
            if self.done() && self.question {
                return Some(Complement::Prep(p, Np::wh(String::new())));
            }
            return Some(Complement::Prep(p, self.np()?));
        }
        let det = is(DEF_DETS, &t.low) || is(INDEF_DETS, &t.low) || is(UNIVERSAL_DETS, &t.low);
        let np = self.np()?;
        // "is American", "is French": a name that is also an adjective says what it is.
        if !det && np.kind == Kind::Name && !np.head.contains(' ') && wordnet().has(&np.head, Pos::Adjective) {
            return Some(Complement::Words(vec![np.head]));
        }
        if det || np.kind == Kind::Name || np.kind == Kind::Wh || np.kind == Kind::Pronoun {
            return Some(Complement::Np(np));
        }
        // "is American", "are hostile", "is old and red"
        let mut words: Vec<String> = np.mods.clone();
        words.push(np.head.clone());
        while self.low() == "and" {
            self.i += 1;
            let more = self.np()?;
            words.extend(more.mods);
            words.push(more.head);
        }
        Some(Complement::Words(words))
    }

    fn sentence(&mut self) -> Option<Sentence> {
        let subject = self.np()?;
        let vp = self.vp()?;
        Some(Sentence { subject, vp })
    }
}

fn nominal_word(w: &str) -> bool {
    nominal(&Tok { text: w.to_string(), low: w.to_string(), cap: false }) || is(DEF_DETS, w) || is(INDEF_DETS, w)
}

/// Parses a whole token list as one sentence.
fn parse_sentence(t: &[Tok], after_aux: bool, question: bool) -> Option<Sentence> {
    for prefer_copula in [true, false] {
        let mut p = Parser::new(t, prefer_copula, after_aux, question);
        if let Some(s) = p.sentence() {
            if p.done() {
                return Some(s);
            }
        }
    }
    None
}

fn without_end(text: &str) -> &str {
    text.trim().trim_end_matches(['.', '!', '?', ';', ':']).trim()
}

// ---------------------------------------------------------------------------------------
// From parses to atoms

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Fact,
    Query,
    Rule,
}

struct Env<'a> {
    mode: Mode,
    next_var: u32,
    entry: usize,
    next_constant: u32,
    /// Things mentioned so far: head word, term, whether introduced by a name.
    referents: Vec<(String, Term)>,
    /// Subjects of the sentences read so far (the last one is what "he" or "it" means).
    subjects: Vec<Term>,
    display: &'a mut HashMap<String, String>,
    nouns: &'a mut BTreeSet<String>,
    /// What a question asks for.
    answer: Option<Term>,
    error: Option<String>,
}

impl Env<'_> {
    fn var(&mut self) -> Term {
        self.next_var += 1;
        Term::Var(self.next_var)
    }

    fn constant(&mut self, display: &str) -> Term {
        self.next_constant += 1;
        let key = format!("#{}.{}", self.entry, self.next_constant);
        self.display.insert(key.clone(), display.to_string());
        Term::Const(key)
    }

    fn named(&mut self, key: &str, display: &str) -> Term {
        self.display.entry(key.to_string()).or_insert_with(|| display.to_string());
        Term::Const(key.to_string())
    }

    fn types(&mut self, np: &Np, t: &Term, atoms: &mut Vec<Atom>) {
        if !np.head.is_empty() {
            self.nouns.insert(np.head.clone());
            atoms.push(Atom::new(&np.head, vec![t.clone()]));
        }
        for m in &np.mods {
            atoms.push(Atom::new(m, vec![t.clone()]));
        }
    }

    fn np(&mut self, np: &Np, subject: bool, atoms: &mut Vec<Atom>) -> Term {
        let t = match np.kind {
            Kind::Wh => {
                let v = self.var();
                self.types(np, &v, atoms);
                self.answer = Some(v.clone());
                return v;
            }
            Kind::Pronoun => match np.head.as_str() {
                "i" | "me" | "myself" | "we" | "us" => self.named("user", "you"),
                "you" => self.named("sigma", "me"),
                // "he", "it": the subject of the sentence before, or of the rule's condition.
                _ => match self.subjects.last().or(self.referents.last().map(|r| &r.1)).cloned() {
                    Some(t) => t,
                    None => {
                        self.error = Some(format!("I don't know who \"{}\" is.", np.display));
                        self.var()
                    }
                },
            },
            Kind::Name => self.named(&np.head, &np.display),
            Kind::Bare if subject && !np.plural => {
                let key =
                    std::iter::once(np.head.as_str()).chain(np.mods.iter().map(String::as_str)).collect::<Vec<_>>();
                let key = key.join(" ");
                let t = self.named(&key, &np.display);
                self.types(np, &t, atoms);
                t
            }
            Kind::Definite => {
                let earlier = self.referents.iter().rev().find(|(h, _)| *h == np.head).map(|r| r.1.clone());
                let t = match (self.mode, earlier) {
                    (Mode::Rule, Some(t)) => t,
                    (Mode::Fact, _) => {
                        let det = if is(&["my", "your", "our", "his", "her", "their", "its"], &np.det) {
                            np.det.as_str()
                        } else {
                            "the"
                        };
                        let words: Vec<&str> = np.mods.iter().map(String::as_str).chain([np.head.as_str()]).collect();
                        let key = format!("{det} {}", words.join(" "));
                        self.named(&key, &np.display)
                    }
                    _ => self.var(),
                };
                self.types(np, &t, atoms);
                t
            }
            _ => {
                let t = if self.mode == Mode::Fact { self.constant(&np.display) } else { self.var() };
                self.types(np, &t, atoms);
                t
            }
        };
        if let Some(of) = &np.of {
            let o = self.np(of, false, atoms);
            atoms.push(Atom::new("of", vec![t.clone(), o]));
        }
        self.referents.push((np.head.clone(), t.clone()));
        if let Some(rel) = &np.rel {
            self.vp(&t, rel, atoms);
        }
        t
    }

    fn vp(&mut self, subject: &Term, vp: &Vp, atoms: &mut Vec<Atom>) {
        match &vp.kind {
            VpKind::Copula(c, preps) => {
                self.complement(subject, c, atoms);
                for (p, np) in preps {
                    let o = self.np(np, false, atoms);
                    atoms.push(Atom::new(p, vec![subject.clone(), o]));
                }
            }
            VpKind::Verb { lemma, object, preps, passive, then } => {
                let e = if self.mode == Mode::Fact { self.constant(lemma) } else { self.var() };
                atoms.push(Atom::new(lemma, vec![e.clone()]));
                if *passive {
                    atoms.push(Atom::new("theme", vec![e.clone(), subject.clone()]));
                } else {
                    atoms.push(Atom::new("agent", vec![e.clone(), subject.clone()]));
                }
                if let Some(o) = object {
                    let o = self.np(o, false, atoms);
                    atoms.push(Atom::new("theme", vec![e.clone(), o]));
                }
                for (p, np) in preps {
                    let o = self.np(np, false, atoms);
                    let role = if *passive && p == "by" { "agent" } else { p.as_str() };
                    atoms.push(Atom::new(role, vec![e.clone(), o]));
                }
                if let Some(inner) = then {
                    // What was tried is an event of its own, with the same agent.
                    let before = atoms.len();
                    self.vp(subject, inner, atoms);
                    if let Some(e2) = atoms.get(before).map(|a| a.args[0].clone()) {
                        atoms.push(Atom::new("theme", vec![e, e2]));
                    }
                }
            }
        }
    }

    fn complement(&mut self, subject: &Term, c: &Complement, atoms: &mut Vec<Atom>) {
        match c {
            Complement::Np(np) if np.kind == Kind::Name || np.kind == Kind::Pronoun => {
                let o = self.np(np, false, atoms);
                atoms.push(Atom::new("be", vec![subject.clone(), o]));
            }
            Complement::Np(np) if np.kind == Kind::Wh => {
                let v = self.np(np, false, atoms);
                atoms.push(Atom::new("be", vec![subject.clone(), v]));
            }
            Complement::Np(np) => {
                // "is a hostile nation": the subject's kinds; "is the president of …"
                self.types(np, subject, atoms);
                if let Some(of) = &np.of {
                    let o = self.np(of, false, atoms);
                    atoms.push(Atom::new("of", vec![subject.clone(), o]));
                }
            }
            Complement::Words(words) => {
                for w in words {
                    atoms.push(Atom::new(w, vec![subject.clone()]));
                }
            }
            Complement::Prep(p, np) => {
                let o = self.np(np, false, atoms);
                atoms.push(Atom::new(p, vec![subject.clone(), o]));
            }
            Complement::Missing => {}
        }
    }

    fn sentence(&mut self, s: &Sentence, atoms: &mut Vec<Atom>) -> Term {
        let t = self.np(&s.subject, true, atoms);
        self.vp(&t, &s.vp, atoms);
        self.subjects.push(t.clone());
        t
    }
}

/// Whether a sentence the parser read with a verb as its subject is really a command:
/// "Turn off the lights" is not a fact about a "turn" that offs the lights, nor "Back up my
/// files" one about a "back". The subject is then the first word alone, bare and singular,
/// a verb in WordNet, and the word after it is not a verb agreeing with a singular subject
/// ("Rain falls", "Water boiled" are facts; "off", "up" and base forms are not).
fn imperative(t: &[Tok], s: &Sentence) -> bool {
    let np = &s.subject;
    let (Some(first), Some(second)) = (t.first(), t.get(1)) else { return false };
    if np.kind != Kind::Bare || np.plural || !np.mods.is_empty() || np.of.is_some() || np.rel.is_some() {
        return false;
    }
    if np.head != first.low || !matches!(s.vp.kind, VpKind::Verb { .. }) || !wordnet().has(&first.low, Pos::Verb) {
        return false;
    }
    let inflected = wordnet().lemma(&second.low, Pos::Verb).is_some_and(|l| l != second.low);
    !inflected
}

/// Whether a subject makes the sentence general: "missiles", "all dogs", "every American",
/// "an American who sells weapons", "a dog is an animal".
fn generic(s: &Sentence) -> bool {
    let np = &s.subject;
    match np.kind {
        Kind::Universal => true,
        Kind::Bare => np.plural,
        Kind::Indefinite => {
            np.rel.is_some() || matches!(s.vp.kind, VpKind::Copula(Complement::Np(_) | Complement::Words(_), _))
        }
        _ => false,
    }
}

/// Splits "When A, B" / "If A then B" / "B when A" into (conditions, consequence).
fn split_conditional(t: &[Tok]) -> Option<(Vec<Tok>, Vec<Tok>)> {
    let first = t.first()?;
    if is(CONDITIONALS, &first.low) {
        let rest = &t[1..];
        let cut = rest.iter().position(|x| x.low == "," || x.low == "then")?;
        let mut head = rest[cut + 1..].to_vec();
        if head.first().is_some_and(|x| x.low == "then") {
            head.remove(0);
        }
        return Some((rest[..cut].to_vec(), head));
    }
    let mid = t.iter().position(|x| is(&["if", "when", "whenever"], &x.low))?;
    (mid > 1).then(|| (t[mid + 1..].to_vec(), t[..mid].iter().filter(|x| x.low != ",").cloned().collect()))
}

/// Splits clauses joined by "and" where both halves read as sentences.
fn conjuncts(t: &[Tok], question: bool) -> Option<Vec<Sentence>> {
    if let Some(s) = parse_sentence(t, false, question) {
        return Some(vec![s]);
    }
    for (k, x) in t.iter().enumerate() {
        if x.low == "and" && k > 0 {
            if let (Some(a), Some(mut b)) = (parse_sentence(&t[..k], false, question), conjuncts(&t[k + 1..], question))
            {
                b.insert(0, a);
                return Some(b);
            }
        }
    }
    None
}

impl ToldKb {
    /// Sets the common-sense knowledge told rules also match through, and derives again.
    pub fn set_background(&mut self, store: Option<std::sync::Arc<crate::commonsense::Store>>) {
        self.background = store;
        self.rebuild_closure();
    }

    /// How a told thing is said ("rex" -> "Rex"), if something was told about it.
    pub fn display_of(&self, name: &str) -> Option<String> {
        let name = name.trim().to_lowercase();
        self.display.iter().find(|(k, d)| **k == name || d.to_lowercase() == name).map(|(_, d)| d.clone())
    }

    /// The kinds a told thing is said to be, told or derived ("Rex is a dog." -> rex -> dog).
    pub fn kinds_of(&self, name: &str) -> Vec<String> {
        let name = name.trim().to_lowercase();
        let mut out: Vec<String> = Vec::new();
        for a in self.closure.facts.iter() {
            if let [Term::Const(k)] = a.args.as_slice() {
                let said = self.display.get(k).map(|d| d.to_lowercase());
                if (*k == name || said.as_deref() == Some(name.as_str()))
                    && self.nouns.contains(&a.pred)
                    && !out.contains(&a.pred)
                {
                    out.push(a.pred.clone());
                }
            }
        }
        out
    }

    /// The told sentences, oldest first.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Reads one sentence as a fact or a rule, hedged when it says it may not hold. `entry`
    /// numbers its new constants.
    fn read(&mut self, sentence: &str, entry: usize, referents: &mut Vec<(String, Term)>) -> Result<Clause, String> {
        let text = without_end(sentence);
        if text.is_empty() {
            return Err("There is nothing to remember.".into());
        }
        let t = tokenize(text);
        if t.first().is_some_and(|x| is(WH, &x.low) && !is(CONDITIONALS, &x.low)) {
            return Err("That is a question.".into());
        }
        let clause = self.read_tokens(&t, entry, referents)?;
        Ok(match hedge_of(&t) {
            Some(hedge) => Clause::Hedged { hedge, clause: Box::new(clause) },
            None => clause,
        })
    }

    fn read_tokens(&mut self, t: &[Tok], entry: usize, referents: &mut Vec<(String, Term)>) -> Result<Clause, String> {
        let t = t.to_vec();
        let mut env = Env {
            mode: Mode::Rule,
            next_var: 0,
            entry,
            next_constant: 0,
            referents: Vec::new(),
            subjects: Vec::new(),
            display: &mut self.display,
            nouns: &mut self.nouns,
            answer: None,
            error: None,
        };
        if let Some((cond, head)) = split_conditional(&t) {
            if let (Some(cs), Some(hs)) = (conjuncts(&cond, false), conjuncts(&head, false)) {
                let mut body = Vec::new();
                for c in &cs {
                    env.sentence(c, &mut body);
                }
                let mut head_atoms = Vec::new();
                for h in &hs {
                    env.sentence(h, &mut head_atoms);
                }
                if let Some(e) = env.error {
                    return Err(e);
                }
                if hs.iter().chain(&cs).any(|s| s.vp.neg) {
                    return Err("I can't use a rule with \"not\" in it yet.".into());
                }
                return Ok(Clause::Rule { body, head: head_atoms });
            }
        }
        let s = parse_sentence(&t, false, false).ok_or_else(|| "I couldn't read that as a statement.".to_string())?;
        if s.subject.kind == Kind::Pronoun
            && is(&["i", "we", "you"], &s.subject.head)
            && match &s.vp.kind {
                VpKind::Verb { lemma, .. } => is(REQUEST_VERBS, lemma),
                _ => false,
            }
        {
            return Err("That sounds like a request, not a fact.".into());
        }
        if imperative(&t, &s) {
            return Err("That sounds like something to do, not a fact.".into());
        }
        if generic(&s) && !s.vp.neg {
            let mut body = Vec::new();
            let subject = env.np(&s.subject, true, &mut body);
            let mut head = Vec::new();
            env.vp(&subject, &s.vp, &mut head);
            if let Some(e) = env.error {
                return Err(e);
            }
            return Ok(Clause::Rule { body, head });
        }
        env.mode = Mode::Fact;
        env.referents = referents.clone();
        env.subjects = referents.iter().map(|r| r.1.clone()).collect();
        let mut atoms = Vec::new();
        let subject = env.sentence(&s, &mut atoms);
        if let Some(e) = env.error {
            return Err(e);
        }
        // The next sentence's "he", "she", "it" is this one's subject.
        referents.push((s.subject.head.clone(), subject));
        Ok(Clause::Fact { atoms, negative: s.vp.neg })
    }

    /// Reads the sentence and keeps it. Returns what it became.
    pub fn tell(&mut self, sentence: &str) -> Result<&Entry, String> {
        let sentence = without_end(sentence).to_string();
        if sentence.chars().count() > MAX_SENTENCE {
            return Err("That sentence is too long for me.".into());
        }
        if self.entries.len() >= MAX_TOLD {
            return Err("I can't remember any more.".into());
        }
        if let Some(i) = self.entries.iter().position(|e| same_sentence(&e.sentence, &sentence)) {
            return Ok(&self.entries[i]);
        }
        let mut referents: Vec<(String, Term)> = self.referent.iter().cloned().collect();
        let clause = self.read(&sentence, self.entries.len(), &mut referents)?;
        self.referent = Self::next_referent(&clause, &referents);
        self.entries.push(Entry { sentence, clause });
        self.rebuild_closure();
        Ok(self.entries.last().unwrap())
    }

    /// Who "he", "she", "it" mean after `clause`: a fact's subject (as reading it noted, a
    /// thing, not its verb's event); nobody after a rule.
    fn next_referent(clause: &Clause, referents: &[(String, Term)]) -> Option<(String, Term)> {
        match clause {
            Clause::Rule { .. } => None,
            Clause::Hedged { clause, .. } => Self::next_referent(clause, referents),
            Clause::Fact { .. } => referents.last().cloned(),
        }
    }

    /// Forgets a told sentence. False if it was not told.
    pub fn forget(&mut self, sentence: &str) -> bool {
        let sentence = without_end(sentence);
        let before = self.entries.len();
        let kept: Vec<String> =
            self.entries.iter().filter(|e| !same_sentence(&e.sentence, sentence)).map(|e| e.sentence.clone()).collect();
        if kept.len() == before {
            return false;
        }
        self.load(&kept);
        true
    }

    /// Replaces everything with these sentences (oldest first). Returns the ones that could
    /// not be read, with why.
    pub fn load(&mut self, sentences: &[String]) -> Vec<(String, String)> {
        let background = self.background.take();
        *self = ToldKb { background, ..ToldKb::default() };
        let mut failed = Vec::new();
        for s in sentences.iter().take(MAX_TOLD) {
            let s = without_end(s).to_string();
            if self.entries.iter().any(|e| same_sentence(&e.sentence, &s)) {
                continue;
            }
            let mut referents: Vec<(String, Term)> = self.referent.iter().cloned().collect();
            match self.read(&s, self.entries.len(), &mut referents) {
                Ok(clause) => {
                    self.referent = Self::next_referent(&clause, &referents);
                    self.entries.push(Entry { sentence: s, clause });
                }
                Err(e) => failed.push((s, e)),
            }
        }
        self.rebuild_closure();
        failed
    }

    /// Applies the rules forwards to the facts until nothing new follows: once over what was
    /// told outright, and once more counting the hedged sentences too, when there are any.
    fn rebuild_closure(&mut self) {
        let lex = Lexicon::new(&self.entries, self.background.as_deref());
        let c = derive(&self.entries, &lex, false);
        let hedged = self.entries.iter().any(|e| matches!(e.clause, Clause::Hedged { .. }));
        let maybe = hedged.then(|| derive(&self.entries, &lex, true));
        // How rule-made constants are said: by their kind.
        for a in c.facts.iter().chain(maybe.iter().flat_map(|m| &m.facts)) {
            if a.args.len() == 1 {
                if let Term::Const(k) = &a.args[0] {
                    if k.starts_with("#r") && !self.display.contains_key(k) && self.nouns.contains(&a.pred) {
                        self.display.insert(k.clone(), format!("a {}", a.pred));
                    }
                }
            }
        }
        self.closure = c;
        self.maybe = maybe;
    }

    /// Every fact that holds, told or derived.
    pub fn facts(&self) -> impl Iterator<Item = &Atom> {
        self.closure.facts.iter()
    }

    fn say(&self, t: &Term) -> String {
        match t {
            Term::Const(k) => self.display.get(k).cloned().unwrap_or_else(|| k.clone()),
            Term::Var(_) => "something".into(),
        }
    }

    /// Answers a question from what was told. None when the question is not one this
    /// understands, or nothing was told.
    pub fn answer(&self, question: &str) -> Option<Reply> {
        if self.entries.is_empty() {
            return None;
        }
        let text = question.trim();
        let t = tokenize(without_end(text));
        if let Some(r) = self.answer_about(&t) {
            return Some(r);
        }
        let q = self.shift(&t)?;
        let lex = Lexicon::new(&self.entries, self.background.as_deref());
        let reply = match self.find(&q, &self.closure, &lex) {
            Some((Found::Yes(Some(k)), _)) => Some(format!("Yes. That follows from \"{}\".", self.entries[k].sentence)),
            Some((Found::Yes(None), _)) => Some("Yes.".to_string()),
            Some((Found::No, _)) => Some("No.".to_string()),
            Some((Found::Said(said), _)) => Some(format!("{}.", capitalize(&join_and(&said)))),
            // Only a hedged sentence answers it: a maybe, and what it rests on.
            None => self.maybe.as_ref().and_then(|m| self.find(&q, m, &lex)).map(|(found, hedges)| {
                let cited: Vec<String> = hedges.iter().map(|&k| format!("\"{}\"", self.entries[k].sentence)).collect();
                let lead = match found {
                    Found::Yes(_) => "Maybe".to_string(),
                    Found::No => "Maybe not".to_string(),
                    Found::Said(said) => format!("Maybe {}", join_and(&said)),
                };
                format!("{lead}. You told me {}.", join_and(&cited))
            }),
        };
        Some(match reply {
            Some(a) => Reply::Answer(a),
            None => Reply::Unknown { closest: self.closest(&t) },
        })
    }

    /// What `q` finds in `c`, and the hedged sentences that rests on (none in what holds for
    /// certain).
    fn find(&self, q: &Shifted, c: &Closure, lex: &Lexicon) -> Option<(Found, Vec<usize>)> {
        let mut hedges: Vec<usize> = Vec::new();
        let rests_on = |used: &[usize], hedges: &mut Vec<usize>| {
            for k in used.iter().filter_map(|&f| c.hedged_by[f]) {
                if !hedges.contains(&k) {
                    hedges.push(k);
                }
            }
        };
        let found = match q {
            Shifted::Polar(atoms) => {
                if let Some(s) = solve(atoms, c, lex, 1).into_iter().next() {
                    rests_on(&s.used, &mut hedges);
                    Found::Yes(s.used.iter().find_map(|&f| c.why[f]))
                } else {
                    let k = refuted_by(atoms, c, lex)?;
                    if matches!(self.entries[k].clause, Clause::Hedged { .. }) {
                        hedges.push(k);
                    }
                    Found::No
                }
            }
            Shifted::Wh { atoms, answer, preps } => {
                let mut said: Vec<String> = Vec::new();
                let mut add = |s: String| {
                    if !said.contains(&s) {
                        said.push(s);
                    }
                };
                if preps.is_empty() {
                    let solutions = solve(atoms, c, lex, MAX_SOLUTIONS);
                    let found: Vec<(&Term, &[usize])> =
                        solutions.iter().filter_map(|s| s.subst.get(answer).map(|t| (t, s.used.as_slice()))).collect();
                    // Names before things only described ("a president of the United States").
                    let named = found.iter().any(|(t, _)| !is_new_constant(t));
                    for (t, used) in found.iter().filter(|(t, _)| !named || !is_new_constant(t)) {
                        rests_on(used, &mut hedges);
                        add(self.say(t));
                    }
                } else {
                    for (target, list) in preps {
                        for p in list {
                            let mut with = atoms.clone();
                            with.push(Atom::new(p, vec![target.clone(), Term::Var(*answer)]));
                            for s in solve(&with, c, lex, MAX_SOLUTIONS) {
                                if let Some(t) = s.subst.get(answer) {
                                    rests_on(&s.used, &mut hedges);
                                    add(format!("{} {}", capitalize(p), self.say(t)));
                                }
                            }
                        }
                    }
                }
                if said.is_empty() {
                    return None;
                }
                Found::Said(said)
            }
            // A description is of what holds for certain only.
            Shifted::Describe(t) if std::ptr::eq(c, &self.closure) => {
                Found::Said(vec![self.describe(t)?.trim_end_matches('.').to_string()])
            }
            Shifted::Describe(_) => return None,
        };
        Some((found, hedges))
    }

    /// "What do you know about Cuba?", "Tell me about Cuba": the told sentences about it.
    fn answer_about(&self, t: &[Tok]) -> Option<Reply> {
        let words: Vec<&str> = t.iter().map(|x| x.low.as_str()).collect();
        let rest = match words.as_slice() {
            ["what", "do", "you", "know", "about", rest @ ..] | ["tell", "me", "about", rest @ ..] => rest,
            _ => return None,
        };
        let rest: Vec<&str> = rest.iter().copied().filter(|w| !closed(w)).collect();
        if rest.is_empty() {
            return None;
        }
        let about: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| {
                let lw: Vec<String> = tokenize(&e.sentence).into_iter().map(|t| t.low).collect();
                rest.iter().all(|w| lw.iter().any(|x| x == w || noun_lemma(x) == noun_lemma(w)))
            })
            .collect();
        if about.is_empty() {
            return Some(Reply::Unknown { closest: vec![] });
        }
        let said: Vec<String> = about.iter().take(5).map(|e| format!("{}.", e.sentence)).collect();
        Some(Reply::Answer(format!("You told me: {}", said.join(" "))))
    }

    /// "What is Cuba?": its kinds and properties.
    fn describe(&self, t: &Term) -> Option<String> {
        let mut nouns = Vec::new();
        let mut adjectives = Vec::new();
        for &f in self.closure.by_pred.iter().filter(|((_, n), _)| *n == 1).flat_map(|(_, fs)| fs) {
            let a = &self.closure.facts[f];
            if a.args[0] == *t {
                if wordnet().has(&a.pred, Pos::Verb) && !self.nouns.contains(&a.pred) {
                    continue;
                }
                let list = if self.nouns.contains(&a.pred) { &mut nouns } else { &mut adjectives };
                if !list.contains(&a.pred) {
                    list.push(a.pred.clone());
                }
            }
        }
        if nouns.is_empty() && adjectives.is_empty() {
            return None;
        }
        nouns.sort();
        adjectives.sort();
        let who = capitalize(&self.say(t));
        // "Cuba is a hostile nation.": the properties go before the first kind.
        let mut kinds: Vec<String> = nouns.clone();
        if let Some(first) = kinds.first_mut() {
            if !adjectives.is_empty() {
                *first = format!("{} {first}", adjectives.join(" "));
            }
        }
        let kinds: Vec<String> = kinds.iter().map(|k| format!("{} {k}", article(k))).collect();
        Some(if kinds.is_empty() {
            format!("{who} is {}.", join_and(&adjectives))
        } else {
            format!("{who} is {}.", join_and(&kinds))
        })
    }

    /// Told sentences sharing most of the question's words, best first, at least
    /// [`MIN_CONFIDENCE`].
    fn closest(&self, t: &[Tok]) -> Vec<(String, f32)> {
        let wn = wordnet();
        let content = |toks: &[Tok]| -> Vec<String> {
            toks.iter().filter(|x| !closed(&x.low) && x.low != "'s").map(|x| x.low.clone()).collect()
        };
        let q = content(t);
        if q.is_empty() {
            return vec![];
        }
        let mut scored: Vec<(String, f32)> = self
            .entries
            .iter()
            .map(|e| {
                let words = content(&tokenize(&e.sentence));
                let hits = q
                    .iter()
                    .filter(|w| {
                        words.iter().any(|x| {
                            x == *w
                                || Pos::ALL.into_iter().any(|p| {
                                    let (a, b) = (wn.lemma(x, p), wn.lemma(w, p));
                                    a.is_some() && a == b
                                })
                                || wn.same_meaning_any(x, w) >= SAME_MEANING
                        })
                    })
                    .count();
                (e.sentence.clone(), hits as f32 / q.len() as f32)
            })
            .filter(|(_, c)| *c >= MIN_CONFIDENCE)
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(3);
        scored
    }

    /// Shifts a question into the statement it asks about (AD-CASPAR's `qa_shifter`).
    fn shift(&self, t: &[Tok]) -> Option<Shifted> {
        let first = t.first()?.low.as_str();
        let mut display = HashMap::new();
        let mut nouns = BTreeSet::new();
        let mut env = Env {
            mode: Mode::Query,
            next_var: 0,
            entry: usize::MAX,
            next_constant: 0,
            referents: Vec::new(),
            subjects: Vec::new(),
            display: &mut display,
            nouns: &mut nouns,
            answer: None,
            error: None,
        };
        let mut atoms = Vec::new();
        // Polar: "Is Colonel West a criminal?", "Does West sell missiles?"
        if is(COPULAS, first) || is(AUX, first) {
            let s = reorder(t, false)?;
            if s.vp.neg {
                return None;
            }
            env.sentence(&s, &mut atoms);
            return Some(Shifted::Polar(atoms));
        }
        // "To whom does West sell missiles?"
        let (fronted, t) = if is(PREPS, first) && t.get(1).is_some_and(|x| is(WH, &x.low)) {
            (Some(first.to_string()), &t[1..])
        } else {
            (None, t)
        };
        let wh = t.first()?.low.as_str();
        if !is(WH, wh) {
            // A statement asked as a question: "Barack Obama became president in 2009?"
            let s = parse_sentence(t, false, true).filter(|s| !s.vp.neg)?;
            env.sentence(&s, &mut atoms);
            return Some(Shifted::Polar(atoms));
        }
        let place_or_time = is(&["where", "when"], wh);
        // A typed wh: "Which nation does West sell missiles to?"
        let (wh_np, rest) = if is(&["which", "what"], wh) && t.get(1).is_some_and(nominal) {
            let mut p = Parser::new(t, true, false, true);
            let np = p.np()?;
            (np, &t[p.i..])
        } else {
            (Np::wh(String::new()), &t[1..])
        };
        let next = rest.first().map_or("", |x| x.low.as_str());
        // Subject questions: "Who sells missiles?", "Which nation buys weapons?"
        if !place_or_time && !is(COPULAS, next) && !is(AUX, next) {
            let s = parse_sentence(t, false, true)?;
            env.sentence(&s, &mut atoms);
            let Term::Var(answer) = env.answer.clone()? else { return None };
            return Some(Shifted::Wh { atoms, answer, preps: vec![] });
        }
        let copular = rest.first().is_some_and(|x| is(COPULAS, &x.low));
        let s = reorder(rest, true)?;
        if place_or_time {
            // "Where are the keys?", "When did Obama become president?"
            let preps = if wh == "where" { LOCATION_PREPS } else { TIME_PREPS };
            let target = match &s.vp.kind {
                VpKind::Copula(Complement::Missing, _) => env.np(&s.subject, true, &mut atoms),
                _ => {
                    let subject = env.np(&s.subject, true, &mut atoms);
                    env.vp(&subject, &s.vp, &mut atoms);
                    // The event: the verb's own atom is the first one with its variable.
                    match &s.vp.kind {
                        VpKind::Verb { .. } => atoms
                            .iter()
                            .rev()
                            .find(|a| a.pred == "agent" || a.pred == "theme")
                            .map(|a| a.args[0].clone())?,
                        _ => subject,
                    }
                }
            };
            let answer = env.next_var + 1;
            return Some(Shifted::Wh {
                atoms,
                answer,
                preps: vec![(target, preps.iter().map(|p| p.to_string()).collect())],
            });
        }
        match &s.vp.kind {
            // "Who is Colonel West?", "What is Cuba?"; "Who is a criminal?"
            VpKind::Copula(Complement::Missing, _) if copular => {
                let subject = &s.subject;
                if subject.kind == Kind::Indefinite && subject.rel.is_none() {
                    let v = env.np(&wh_np, true, &mut atoms);
                    env.types(subject, &v, &mut atoms);
                    let Term::Var(answer) = v else { return None };
                    return Some(Shifted::Wh { atoms, answer, preps: vec![] });
                }
                // "Who is Colonel West?" describes him; "Who was the president of the
                // United States?" asks who the president was.
                return Some(match env.np(subject, true, &mut atoms) {
                    Term::Var(answer) => Shifted::Wh { atoms, answer, preps: vec![] },
                    t => Shifted::Describe(t),
                });
            }
            _ => {}
        }
        // Object questions: "What does West sell?", "Who does West sell missiles to?"
        let mut s = s;
        if let VpKind::Verb { object, preps, .. } = &mut s.vp.kind {
            let dangling = preps.iter().any(|(_, np)| np.kind == Kind::Wh);
            if let Some(p) = fronted {
                preps.push((p, wh_np.clone()));
            } else if !dangling {
                match object {
                    None => *object = Some(wh_np.clone()),
                    Some(_) => return None,
                }
            } else if let Some((_, np)) = preps.iter_mut().find(|(_, np)| np.kind == Kind::Wh) {
                np.head = wh_np.head.clone();
                np.mods = wh_np.mods.clone();
            }
        } else if let VpKind::Copula(Complement::Prep(_, np), _) = &mut s.vp.kind {
            np.head = wh_np.head.clone();
        }
        env.sentence(&s, &mut atoms);
        let Term::Var(answer) = env.answer.clone()? else { return None };
        Some(Shifted::Wh { atoms, answer, preps: vec![] })
    }
}

/// What follows from `entries`: their facts, then their rules applied forwards until nothing
/// new follows (bounded). With `hedges`, hedged sentences count as if they held, and each fact
/// remembers the first hedged sentence it rests on; without, they are left out.
fn derive(entries: &[Entry], lex: &Lexicon, hedges: bool) -> Closure {
    let plain = |k: usize| -> Option<(&Clause, Option<usize>)> {
        match &entries[k].clause {
            Clause::Hedged { clause, .. } if hedges => Some((clause.as_ref(), Some(k))),
            Clause::Hedged { .. } => None,
            other => Some((other, None)),
        }
    };
    let mut c = Closure::default();
    for k in 0..entries.len() {
        if let Some((Clause::Fact { atoms, negative }, hedge)) = plain(k) {
            if *negative {
                c.negative.push((atoms.clone(), k));
            } else {
                for a in atoms {
                    c.add(a.clone(), None, hedge);
                }
            }
        }
    }
    for _ in 0..MAX_ROUNDS {
        let mut new = Vec::new();
        for k in 0..entries.len() {
            let Some((Clause::Rule { body, head }, hedge)) = plain(k) else { continue };
            let body_vars: BTreeSet<u32> = vars(body);
            for s in solve(body, &c, lex, MAX_SOLUTIONS) {
                let rests_on = hedge.or_else(|| s.used.iter().find_map(|&f| c.hedged_by[f]));
                // A new constant per match for what only the consequence introduces.
                let mut subst = s.subst;
                let binding: Vec<String> =
                    body_vars.iter().map(|v| subst.get(v).map(|t| format!("{t:?}")).unwrap_or_default()).collect();
                let tag = blake3::hash(binding.join("|").as_bytes()).to_hex()[..8].to_string();
                for v in vars(head) {
                    if !body_vars.contains(&v) {
                        let key = format!("#r{k}.{v}.{tag}");
                        subst.insert(v, Term::Const(key));
                    }
                }
                for a in head {
                    new.push((substitute(a, &subst), k, rests_on));
                }
            }
        }
        let mut changed = false;
        for (a, k, rests_on) in new {
            if a.args.iter().all(|t| matches!(t, Term::Const(_))) {
                changed |= c.add(a, Some(k), rests_on);
            }
        }
        if !changed {
            break;
        }
    }
    c
}

/// The told denial a question would contradict, if any. A denial is of its sentence as a
/// whole: "West does not sell missiles to Cuba" is `¬∃e,m (sell(e) ∧ agent(e, west) ∧
/// theme(e, m) ∧ missile(m) ∧ to(e, cuba))`. The answer is no when what the question says,
/// with what holds, makes all of it true: "Does West sell missiles to Cuba?" does, "Does West
/// sell missiles?" does not (to someone else, perhaps).
fn refuted_by(question: &[Atom], c: &Closure, lex: &Lexicon) -> Option<usize> {
    // The question's unknowns are things of their own, which the denial's "a missile" can be.
    let asked: Vec<Atom> = question
        .iter()
        .map(|a| {
            let args = a
                .args
                .iter()
                .map(|t| match t {
                    Term::Var(v) => Term::Const(format!("?{v}")),
                    t => t.clone(),
                })
                .collect();
            Atom { pred: a.pred.clone(), args }
        })
        .collect();
    for (denied, k) in &c.negative {
        let mut skolems: HashMap<String, u32> = HashMap::new();
        let goals: Vec<Atom> = denied
            .iter()
            .map(|a| {
                let args = a
                    .args
                    .iter()
                    .map(|t| match t {
                        Term::Const(n) if n.starts_with('#') => {
                            let next = skolems.len() as u32;
                            Term::Var(*skolems.entry(n.clone()).or_insert(next))
                        }
                        t => t.clone(),
                    })
                    .collect();
                Atom { pred: a.pred.clone(), args }
            })
            .collect();
        let wanted: BTreeSet<String> = goals
            .iter()
            .flat_map(|g| if g.args.len() == 1 { lex.alternatives(&g.pred) } else { vec![g.pred.clone()] })
            .collect();
        let mut world = Closure::default();
        for a in c.facts.iter().filter(|a| wanted.contains(&a.pred)) {
            world.add(a.clone(), None, None);
        }
        let from_question = world.facts.len();
        for a in &asked {
            world.add(a.clone(), None, None);
        }
        // The question must be what makes it true (not what was told alone).
        if solve(&goals, &world, lex, MAX_SOLUTIONS).iter().any(|s| s.used.iter().any(|&f| f >= from_question)) {
            return Some(*k);
        }
    }
    None
}

/// What a question found, before it is said.
enum Found {
    /// It holds; with the rule it follows from.
    Yes(Option<usize>),
    /// It was denied.
    No,
    /// The things asked for, as said ("Cuba", "In the kitchen"), or a description.
    Said(Vec<String>),
}

/// A question as the statement it asks about.
enum Shifted {
    /// Holds or not.
    Polar(Vec<Atom>),
    /// The values of `answer` that make `atoms` hold; with `preps`, the values of
    /// `p(target, answer)` for each preposition `p`.
    Wh { atoms: Vec<Atom>, answer: u32, preps: Vec<(Term, Vec<String>)> },
    /// What is known about a thing.
    Describe(Term),
}

/// Reads question words after the fronted verb as a statement: "Is Colonel West a criminal"
/// -> "Colonel West is a criminal"; "Does West sell missiles" -> "West sell missiles".
/// `missing` allows the copula's complement to be missing ("Where is the key").
fn reorder(t: &[Tok], missing: bool) -> Option<Sentence> {
    let verb = t.first()?;
    if is(AUX, &verb.low) && !is(COPULAS, &verb.low) {
        // Not "Has West a missile?" (rare): drop the auxiliary.
        let rest = &t[1..];
        let neg = rest.first().is_some_and(|x| is(NEG, &x.low));
        let rest = if neg { &rest[1..] } else { rest };
        if let Some(mut s) = parse_sentence(rest, true, true) {
            s.vp.neg |= neg;
            return Some(s);
        }
        return None;
    }
    if !is(COPULAS, &verb.low) {
        return None;
    }
    reorder_copula(t, missing)
}

fn reorder_copula(t: &[Tok], missing: bool) -> Option<Sentence> {
    let verb = t.first()?;
    let read = |k: usize| -> Option<Sentence> {
        // Never inside a name: not "Donald | is Trump".
        if k < t.len() && t[k - 1].cap && t[k].cap {
            return None;
        }
        let mut words: Vec<Tok> = t[1..k].to_vec();
        words.push(verb.clone());
        words.extend_from_slice(&t[k..]);
        let mut p = Parser::new(&words, true, false, true);
        let subject = p.np()?;
        if p.i != k - 1 {
            return None;
        }
        let vp = p.vp()?;
        p.done().then_some(Sentence { subject, vp })
    };
    // A passive first ("Where was Brenna born" is "Brenna was born"), then the longest subject.
    let splits = || (2..=t.len()).rev();
    splits().filter_map(read).find(|s| matches!(s.vp.kind, VpKind::Verb { passive: true, .. })).or_else(|| {
        splits().filter_map(read).find(|s| missing || !matches!(s.vp.kind, VpKind::Copula(Complement::Missing, _)))
    })
}

/// A constant made for "a …", "some …" or a rule's consequence, not a name.
fn is_new_constant(t: &Term) -> bool {
    matches!(t, Term::Const(k) if k.starts_with('#'))
}

fn same_sentence(a: &str, b: &str) -> bool {
    crate::language::normalize(a) == crate::language::normalize(b)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

fn article(word: &str) -> &'static str {
    if word.starts_with(['a', 'e', 'i', 'o', 'u']) {
        "an"
    } else {
        "a"
    }
}

fn join_and(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [a] => a.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

// ---------------------------------------------------------------------------------------
// Matching

fn vars(atoms: &[Atom]) -> BTreeSet<u32> {
    atoms
        .iter()
        .flat_map(|a| a.args.iter())
        .filter_map(|t| match t {
            Term::Var(v) => Some(*v),
            Term::Const(_) => None,
        })
        .collect()
}

fn substitute(a: &Atom, s: &BTreeMap<u32, Term>) -> Atom {
    Atom {
        pred: a.pred.clone(),
        args: a
            .args
            .iter()
            .map(|t| match t {
                Term::Var(v) => s.get(v).cloned().unwrap_or(Term::Var(*v)),
                c => c.clone(),
            })
            .collect(),
    }
}

/// Which told unary predicates can stand for another: the same word, a kind of it (WordNet
/// hypernyms) or a word with a shared common sense.
struct Lexicon<'a> {
    unary: BTreeSet<String>,
    background: Option<&'a crate::commonsense::Store>,
    /// Common-sense ancestors of each told kind, read once.
    ancestors: std::cell::RefCell<HashMap<String, BTreeSet<String>>>,
}

impl<'a> Lexicon<'a> {
    fn new(entries: &[Entry], background: Option<&'a crate::commonsense::Store>) -> Self {
        let mut unary = BTreeSet::new();
        for e in entries {
            let atoms = e.clause.atoms();
            unary.extend(atoms.into_iter().filter(|a| a.args.len() == 1).map(|a| a.pred.clone()));
        }
        Self { unary, background, ancestors: Default::default() }
    }

    /// Whether common sense says `q` is a kind of `pred`.
    fn background_is_a(&self, q: &str, pred: &str) -> bool {
        let Some(cs) = self.background else { return false };
        let mut memo = self.ancestors.borrow_mut();
        let found = memo.entry(q.to_string()).or_insert_with(|| {
            let mut set: BTreeSet<String> = cs.ancestors(q).into_iter().map(|(a, _)| a).collect();
            set.extend(cs.outgoing(q, crate::commonsense::Rel::IsA).into_iter().map(|(a, _)| a));
            set
        });
        found.contains(pred)
    }

    /// Predicates whose facts also answer `pred` (it first).
    fn alternatives(&self, pred: &str) -> Vec<String> {
        let wn = wordnet();
        let mut out = vec![pred.to_string()];
        for q in &self.unary {
            if q != pred
                && (wn.is_a(q, pred) || wn.same_meaning_any(q, pred) >= SAME_MEANING || self.background_is_a(q, pred))
            {
                out.push(q.clone());
            }
        }
        out
    }
}

struct Solution {
    subst: BTreeMap<u32, Term>,
    /// Facts used.
    used: Vec<usize>,
}

/// Every way `goals` match the facts, up to `limit`.
fn solve(goals: &[Atom], c: &Closure, lex: &Lexicon, limit: usize) -> Vec<Solution> {
    let mut alternatives: HashMap<String, Vec<String>> = HashMap::new();
    for g in goals {
        if g.args.len() == 1 && !alternatives.contains_key(&g.pred) {
            alternatives.insert(g.pred.clone(), lex.alternatives(&g.pred));
        }
    }
    let mut out = Vec::new();
    let mut steps = 0;
    let mut used = Vec::new();
    let mut s = BTreeMap::new();
    let remaining: Vec<&Atom> = goals.iter().collect();
    search(&remaining, c, &alternatives, &mut s, &mut used, &mut out, limit, &mut steps);
    out
}

#[allow(clippy::too_many_arguments)]
fn search(
    goals: &[&Atom],
    c: &Closure,
    alternatives: &HashMap<String, Vec<String>>,
    s: &mut BTreeMap<u32, Term>,
    used: &mut Vec<usize>,
    out: &mut Vec<Solution>,
    limit: usize,
    steps: &mut usize,
) {
    if out.len() >= limit || *steps > MAX_STEPS {
        return;
    }
    if goals.is_empty() {
        out.push(Solution { subst: s.clone(), used: used.clone() });
        return;
    }
    let (facts, index) = (&c.facts, &c.by_pred);
    // The goal with the most bound arguments first.
    let bound = |a: &Atom| {
        a.args.iter().filter(|t| matches!(t, Term::Const(_)) || matches!(t, Term::Var(v) if s.contains_key(v))).count()
    };
    let Some((gi, _)) = goals.iter().enumerate().max_by_key(|(i, a)| (bound(a) * 10 + a.args.len(), usize::MAX - i))
    else {
        return;
    };
    let goal = goals[gi];
    let rest: Vec<&Atom> = goals.iter().enumerate().filter(|(i, _)| *i != gi).map(|(_, a)| *a).collect();
    let preds = alternatives.get(&goal.pred).cloned().unwrap_or_else(|| vec![goal.pred.clone()]);
    for p in preds {
        let Some(list) = index.get(&(p, goal.args.len())) else { continue };
        for &f in list {
            *steps += 1;
            if *steps > MAX_STEPS {
                return;
            }
            let fact = &facts[f];
            let mut bound_now = Vec::new();
            let mut ok = true;
            for (ga, fa) in goal.args.iter().zip(&fact.args) {
                match ga {
                    Term::Const(_) if ga != fa => {
                        ok = false;
                        break;
                    }
                    Term::Var(v) => match s.get(v) {
                        Some(t) if t != fa => {
                            ok = false;
                            break;
                        }
                        Some(_) => {}
                        None => {
                            s.insert(*v, fa.clone());
                            bound_now.push(*v);
                        }
                    },
                    _ => {}
                }
            }
            if ok {
                used.push(f);
                search(&rest, c, alternatives, s, used, out, limit, steps);
                used.pop();
            }
            for v in bound_now {
                s.remove(&v);
            }
            if out.len() >= limit {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Files

/// Splits a text into sentences: one per line, and several on a line where one ends with
/// ".", "!" or ";" before the next starts with a capital or a digit. Blank lines and lines
/// starting with "#" are left out.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut start = 0;
        for k in 0..chars.len() {
            let end = matches!(chars[k], '.' | '!' | ';' | '?');
            let next =
                chars.get(k + 1..).and_then(|rest| rest.iter().position(|c| !c.is_whitespace()).map(|p| rest[p]));
            let spaced = chars.get(k + 1).is_some_and(|c| c.is_whitespace());
            // Not after "Mr." or an initial ("J. R. R. Tolkien").
            let word: String = chars[start..k].iter().rev().take_while(|c| c.is_alphabetic()).collect();
            let abbreviation = chars[k] == '.'
                && (word.chars().count() == 1
                    || is(
                        &["rm", "srm", "sm", "rd", "ts", "forp", "rj", "rs", "sv", "cte", "tm"],
                        &word.to_lowercase(),
                    ));
            if end && spaced && !abbreviation && next.is_some_and(|c| c.is_uppercase() || c.is_ascii_digit()) {
                out.push(chars[start..=k].iter().collect::<String>().trim().to_string());
                start = k + 1;
            }
        }
        let rest: String = chars[start..].iter().collect();
        if !rest.trim().is_empty() {
            out.push(rest.trim().to_string());
        }
    }
    out
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn conjunction(atoms: &[Atom]) -> String {
    atoms.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(" ∧ ")
}

impl ToldKb {
    /// Everything told, and what follows from it, as a spreadsheet (CSV, which Excel,
    /// LibreOffice and Numbers open): one row per sentence with its logic, then one row per
    /// derived fact with the rule it came from, as AD-CASPAR exports its clauses.
    pub fn to_csv(&self) -> String {
        let mut out = String::from("\u{feff}kind,sentence,logic\r\n");
        for e in &self.entries {
            let (kind, logic) = e.clause.logic();
            out.push_str(&format!("{kind},{},{}\r\n", csv_field(&e.sentence), csv_field(&logic)));
        }
        for (a, why) in self.closure.facts.iter().zip(&self.closure.why) {
            if let Some(k) = why {
                let rule = &self.entries[*k].sentence;
                out.push_str(&format!(
                    "derived,{},{}\r\n",
                    csv_field(&format!("from: {rule}")),
                    csv_field(&a.to_string())
                ));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------
// The engine

impl crate::SigmaEngine {
    /// What the user has told Sigma.
    pub fn told(&self) -> &ToldKb {
        &self.told
    }

    /// Reads a sentence the user said and remembers it as a fact or a rule. Returns how
    /// Sigma acknowledges it, or why it could not read it.
    pub fn tell(&mut self, sentence: &str) -> Result<String, String> {
        let e = self.told.tell(sentence)?;
        Ok(match &e.clause {
            Clause::Rule { .. } => format!("Got it. From now on: {}.", e.sentence),
            Clause::Fact { .. } => format!("Got it: {}.", e.sentence),
            Clause::Hedged { hedge, .. } => {
                format!(
                    "Got it: {}. Since you said \"{hedge}\", I'll keep it as something that may not hold.",
                    e.sentence
                )
            }
        })
    }

    /// Forgets a told sentence. False if it was not told.
    pub fn forget_told(&mut self, sentence: &str) -> bool {
        self.told.forget(sentence)
    }

    /// Replaces what was told with these sentences, oldest first (see [`ToldKb::load`]).
    pub fn load_told(&mut self, sentences: &[String]) -> Vec<(String, String)> {
        self.told.load(sentences)
    }
}
