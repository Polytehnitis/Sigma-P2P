//! Naming a thing from its description, as DUAL-PECCS does, without a language model.
//!
//! "What is a big carnivore with orange fur and black stripes?" names no concept: it describes
//! one, and the answer is the concept the description fits best. DUAL-PECCS (Lieto, Radicioni
//! and Rho, IJCAI 2015) does this in two steps, and so does this module:
//!
//! * **A fast guess by typicality (its System 1).** Every concept has a *prototype*, its typical
//!   case, and may have *exemplars*, remembered cases that are not typical (a white tiger, a
//!   black swan, a polar bear). The description is read into cues ([`Description`]), and every
//!   prototype and exemplar is scored by how well it fits each cue, in a space with distances:
//!   colors are compared in CIELAB, sizes on a log scale, habitats by humidity, temperature,
//!   altitude and vegetation, so "dark orange" is close to "orange" and a desert is far from
//!   the arctic. Cues the description does not give are not held against anyone. An exemplar
//!   wins a tie with a prototype (and only a tie), as DUAL-PECCS lets the exemplars answer
//!   first.
//! * **A check against the ontology (its System 2).** A description may say what kind of
//!   thing it is ("a bird that …", "a fish …"). A concept the ontology says is one of those
//!   fits that cue fully, one it does not know about fits it halfway, and the best guess is
//!   then checked with OpenCyc's disjoint classes (as [`SigmaEngine::cyc_disjoint`] does, over
//!   the bundled taxonomy); a guess the ontology rules out is dropped, with its reason, and
//!   the next one is tried.
//!
//! The knowledge is in `knowledge/categories/`, written for Sigma (DUAL-PECCS's own files are
//! under a non-commercial license and were not used): `concepts.tsv` (the prototypes and
//! exemplars and their features), `colors.tsv` (color words in CIELAB), `habitats.tsv` (places
//! on the four climate scales) and `lexicon.tsv` (the words of a description and the cue each
//! one gives).

use crate::language::normalize;
use crate::opencyc::{bundled_disjoint, bundled_is_a};
use crate::SigmaEngine;
use std::collections::HashMap;
use std::sync::OnceLock;

const CONCEPTS: &str = include_str!("../knowledge/categories/concepts.tsv");
const COLORS: &str = include_str!("../knowledge/categories/colors.tsv");
const HABITATS: &str = include_str!("../knowledge/categories/habitats.tsv");
const LEXICON: &str = include_str!("../knowledge/categories/lexicon.tsv");

/// Fewest cues a description needs before it is read as one ("what is a big dog?" is not).
const MIN_CUES: usize = 2;
/// Lowest fit an answer may have.
const MIN_FIT: f32 = 0.5;
/// Most guesses the check may drop before giving up (DUAL-PECCS retries three times).
const MAX_DROPPED: usize = 3;
/// Color difference (CIELAB ΔE) at which two colors are judged about a third alike.
const COLOR_SCALE: f32 = 30.0;

/// A thing as the knowledge describes it: a prototype, or an exemplar of one.
#[derive(Clone, Debug, Default)]
pub struct Concept {
    pub name: String,
    /// The concept this is an unusual case of; `None` for a prototype.
    pub exemplar_of: Option<String>,
    /// The OpenCyc concept it is checked against (itself, or its nearest kind there).
    pub cyc: String,
    /// Typical longest side, in cm.
    pub size: Option<f32>,
    pub colors: Vec<String>,
    pub habitats: Vec<String>,
    pub diet: Option<String>,
    pub moves: Vec<String>,
    pub parts: Vec<Part>,
    pub traits: Vec<String>,
}

/// A part of a thing, with how many it has and their color when known.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    pub name: String,
    pub count: Option<u32>,
    pub color: Option<String>,
}

/// The knowledge the categorizer works with.
#[derive(Debug, Default)]
pub struct Knowledge {
    pub concepts: Vec<Concept>,
    /// Color word -> (L*, a*, b*).
    pub colors: HashMap<String, [f32; 3]>,
    /// Habitat -> (humidity %, temperature °C, altitude m, vegetation %).
    pub habitats: HashMap<String, [f32; 4]>,
    /// Word or phrase -> what it may say: (slot, value), in the table's order.
    pub lexicon: HashMap<String, Vec<(String, String)>>,
}

fn rows(source: &str) -> impl Iterator<Item = (usize, Vec<&str>)> {
    source
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|(n, l)| (n + 1, l.split('\t').map(str::trim).collect()))
}

fn list(cell: &str) -> Vec<String> {
    cell.split(',').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

fn number(cell: &str, n: usize) -> Result<f32, String> {
    cell.parse().ok().filter(|x: &f32| x.is_finite()).ok_or_else(|| format!("line {n}: {cell:?} is not a number"))
}

/// A size: a number above 0 (a size is compared by its logarithm).
fn size(cell: &str, n: usize) -> Result<f32, String> {
    number(cell, n).ok().filter(|&x| positive(x)).ok_or_else(|| format!("line {n}: {cell:?} is not a size above 0"))
}

fn positive(x: f32) -> bool {
    x.is_finite() && x > 0.0
}

impl Knowledge {
    /// Reads the four tables.
    pub fn parse(concepts: &str, colors: &str, habitats: &str, lexicon: &str) -> Result<Knowledge, String> {
        let mut k = Knowledge::default();
        for (n, c) in rows(colors) {
            let [word, l, a, b, ..] = c[..] else { return Err(format!("colors line {n}: expected 4 columns")) };
            k.colors.insert(word.into(), [number(l, n)?, number(a, n)?, number(b, n)?]);
        }
        for (n, c) in rows(habitats) {
            let [place, h, t, a, v] = c[..] else { return Err(format!("habitats line {n}: expected 5 columns")) };
            k.habitats.insert(place.into(), [number(h, n)?, number(t, n)?, number(a, n)?, number(v, n)?]);
        }
        for (n, c) in rows(lexicon) {
            let [word, slot, value] = c[..] else { return Err(format!("lexicon line {n}: expected 3 columns")) };
            if slot == "size" {
                size(value, n).map_err(|e| format!("lexicon {e}"))?;
            }
            k.lexicon.entry(word.into()).or_default().push((slot.into(), value.into()));
        }
        for (n, c) in rows(concepts) {
            let [name, of, cyc, size_cell, colors, habitats, diet, moves, parts, traits] = c[..] else {
                return Err(format!("concepts line {n}: expected 10 columns"));
            };
            let mut parsed = Vec::new();
            for p in list(parts) {
                let mut bits = p.split(':').map(str::trim);
                let mut part = Part { name: bits.next().unwrap_or_default().to_string(), ..Default::default() };
                for b in bits {
                    match b.parse::<u32>() {
                        Ok(count) => part.count = Some(count),
                        Err(_) => part.color = Some(b.to_string()),
                    }
                }
                parsed.push(part);
            }
            let concept = Concept {
                name: name.into(),
                exemplar_of: (!of.is_empty()).then(|| of.to_string()),
                cyc: cyc.into(),
                size: (!size_cell.is_empty()).then(|| self::size(size_cell, n)).transpose()?,
                colors: list(colors),
                habitats: list(habitats),
                diet: (!diet.is_empty()).then(|| diet.to_string()),
                moves: list(moves),
                parts: parsed,
                traits: list(traits),
            };
            let colored = concept.colors.iter().chain(concept.parts.iter().filter_map(|p| p.color.as_ref()));
            if let Some(c) = colored.into_iter().find(|c| !k.colors.contains_key(*c)) {
                return Err(format!("concepts line {n}: unknown color {c:?}"));
            }
            if let Some(h) = concept.habitats.iter().find(|h| !k.habitats.contains_key(*h)) {
                return Err(format!("concepts line {n}: unknown habitat {h:?}"));
            }
            k.concepts.push(concept);
        }
        if let Some(c) = k.concepts.iter().find(|c| {
            c.exemplar_of
                .as_ref()
                .is_some_and(|of| !k.concepts.iter().any(|p| p.exemplar_of.is_none() && p.name == *of))
        }) {
            return Err(format!("{} is an exemplar of an unknown prototype", c.name));
        }
        Ok(k)
    }

    /// Every part name the concepts use.
    fn part_names(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.concepts.iter().flat_map(|c| c.parts.iter().map(|p| p.name.as_str())).collect();
        out.sort();
        out.dedup();
        out
    }

    /// Every trait the concepts have.
    fn trait_names(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.concepts.iter().flat_map(|c| c.traits.iter().map(String::as_str)).collect();
        out.sort();
        out.dedup();
        out
    }
}

/// The bundled knowledge, read once.
pub fn knowledge() -> &'static Knowledge {
    static K: OnceLock<Knowledge> = OnceLock::new();
    K.get_or_init(|| Knowledge::parse(CONCEPTS, COLORS, HABITATS, LEXICON).expect("bundled knowledge is valid"))
}

/// One thing a description says.
#[derive(Clone, Debug, PartialEq)]
pub enum Cue {
    Size(f32),
    Color(String),
    Habitat(String),
    Diet(String),
    Moves(String),
    CannotMove(String),
    Part(Part),
    Trait(String),
}

impl Cue {
    /// How the cue is named when an answer says what matched: the user's own words for a
    /// size, a part or a trait, a plain phrase for the rest.
    fn say(&self, said: &str) -> String {
        match self {
            Cue::Habitat(h) => format!("lives in the {h}"),
            Cue::Diet(d) => d.clone(),
            Cue::Moves(m) => m.clone(),
            Cue::CannotMove(m) => format!("cannot {m}"),
            Cue::Color(c) => c.clone(),
            Cue::Size(_) | Cue::Part(_) | Cue::Trait(_) => said.to_string(),
        }
    }
}

/// What a description says: its cues, and the kinds of thing it says it is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Description {
    pub cues: Vec<Cue>,
    /// The words that gave each cue, as the user said them ("black stripes", "huge").
    pub said: Vec<String>,
    /// "a bird that …": kinds the answer must not be ruled out of.
    pub kinds: Vec<String>,
}

const NUMBERS: &[(&str, u32)] = &[
    ("one", 1),
    ("two", 2),
    ("three", 3),
    ("four", 4),
    ("five", 5),
    ("six", 6),
    ("seven", 7),
    ("eight", 8),
    ("nine", 9),
    ("ten", 10),
    ("twelve", 12),
];

/// Plural part names that adding or dropping an `s` does not reach.
const IRREGULAR: &[(&str, &str)] = &[("teeth", "tooth"), ("feet", "foot"), ("webbed feet", "webbed foot")];

/// The verbs after which a thing's food is named.
const EAT: &[&str] = &["eat", "eats", "eating", "feeds", "feed", "hunts", "catches"];
/// The words that turn a following movement into one the thing cannot do.
const NOT: &[&str] = &["not", "never", "cannot"];

/// Reads a description into cues. Words it has no use for are skipped.
pub fn read_description(text: &str, k: &Knowledge) -> Description {
    let words: Vec<String> = normalize(text).split(' ').filter(|w| !w.is_empty()).map(String::from).collect();
    let parts = k.part_names();
    let traits = k.trait_names();
    let part_of = |phrase: &str| -> Option<String> {
        if let Some((_, s)) = IRREGULAR.iter().find(|(p, _)| *p == phrase) {
            return Some(s.to_string());
        }
        [Some(phrase), phrase.strip_suffix("es"), phrase.strip_suffix('s')]
            .into_iter()
            .flatten()
            .find(|p| parts.contains(p))
            .map(String::from)
    };
    let mut d = Description::default();
    let (mut count, mut color): (Option<u32>, Option<String>) = (None, None);
    let (mut negated, mut after_eat) = (false, false);
    let mut pending_from: Option<usize> = None;
    let mut i = 0;
    while i < words.len() {
        let before = d.cues.len();
        // The longest phrase (up to three words) that means something, read in this order:
        // food after an eating verb, a part, a color, a habitat, a lexicon entry, a trait.
        let mut consumed = 1;
        let mut was_food = false;
        for len in (1..=3.min(words.len() - i)).rev() {
            let phrase = words[i..i + len].join(" ");
            let says = k.lexicon.get(&phrase).map_or(&[][..], Vec::as_slice);
            let food = says.iter().find(|(slot, _)| slot == "food").filter(|_| after_eat);
            let lexical = says.iter().find(|(slot, _)| slot != "food");
            if let Some((_, diet)) = food {
                d.cues.push(Cue::Diet(diet.clone()));
                if traits.contains(&phrase.as_str()) {
                    d.cues.push(Cue::Trait(phrase.clone()));
                }
                was_food = true;
            } else if let Some(p) = part_of(&phrase) {
                d.cues.push(Cue::Part(Part { name: p, count: count.take(), color: color.take() }));
            } else if k.colors.contains_key(&phrase) {
                // A color before a part is the part's ("black stripes"); otherwise the thing's.
                let next = &words[i + len..];
                let before_part = (1..=2.min(next.len())).any(|l| part_of(&next[..l].join(" ")).is_some());
                if let Some(earlier) = color.take() {
                    // "black and white stripes": the thing's colors, both of them.
                    pending_from = None;
                    d.cues.push(Cue::Color(earlier));
                    d.cues.push(Cue::Color(phrase.clone()));
                } else if before_part || next.first().is_some_and(|w| w == "and") {
                    color = Some(phrase.clone());
                    pending_from.get_or_insert(i);
                } else {
                    d.cues.push(Cue::Color(phrase.clone()));
                }
            } else if k.habitats.contains_key(&phrase) {
                d.cues.push(Cue::Habitat(phrase.clone()));
            } else if let Some((slot, value)) = lexical {
                match slot.as_str() {
                    "size" => match value.parse() {
                        Ok(s) if positive(s) => d.cues.push(Cue::Size(s)),
                        _ => continue,
                    },
                    "diet" => d.cues.push(Cue::Diet(value.clone())),
                    "move" if negated => d.cues.push(Cue::CannotMove(value.clone())),
                    "move" => d.cues.push(Cue::Moves(value.clone())),
                    "class" => d.kinds.push(value.clone()),
                    "trait" => d.cues.push(Cue::Trait(value.clone())),
                    _ => continue,
                }
            } else if traits.contains(&phrase.as_str()) && phrase.len() > 2 {
                d.cues.push(Cue::Trait(phrase.clone()));
            } else if len == 1 {
                if let Some((_, n)) = NUMBERS.iter().find(|(w, _)| *w == phrase) {
                    count = Some(*n);
                    pending_from.get_or_insert(i);
                } else if let Ok(n) = phrase.parse::<u32>() {
                    count = Some(n);
                    pending_from.get_or_insert(i);
                }
                break;
            } else {
                continue;
            }
            consumed = len;
            break;
        }
        let w = words[i..i + consumed].join(" ");
        for cue in &d.cues[before..] {
            d.said.push(match cue {
                Cue::Part(_) => words[pending_from.take().unwrap_or(i)..i + consumed].join(" "),
                Cue::Color(c) => c.clone(),
                _ => w.clone(),
            });
        }
        after_eat = EAT.contains(&w.as_str())
            || (after_eat
                && (was_food || ["on", "only", "mostly", "other", "and", "some", "small"].contains(&w.as_str())));
        negated =
            NOT.contains(&w.as_str()) || (negated && ["can", "does", "do", "is", "able", "to"].contains(&w.as_str()));
        i += consumed;
    }
    if let Some(c) = color {
        d.cues.push(Cue::Color(c.clone()));
        d.said.push(c);
    }
    // "flightless" and "cannot fly" say the same thing.
    if d.cues.contains(&Cue::Trait("flightless".into())) && !d.cues.contains(&Cue::CannotMove("fly".into())) {
        d.cues.push(Cue::CannotMove("fly".into()));
        d.said.push("cannot fly".into());
    }
    d
}

fn lab_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// How alike two colors are, 1 for the same.
fn color_fit(k: &Knowledge, a: &str, b: &str) -> f32 {
    match (k.colors.get(a), k.colors.get(b)) {
        (Some(x), Some(y)) => (-lab_distance(*x, *y) / COLOR_SCALE).exp(),
        _ => 0.0,
    }
}

/// How alike two habitats are, on the four climate scales.
fn habitat_fit(k: &Knowledge, a: &str, b: &str) -> f32 {
    let (Some(x), Some(y)) = (k.habitats.get(a), k.habitats.get(b)) else { return 0.0 };
    let scale = [100.0, 60.0, 3000.0, 100.0];
    let d: f32 = (0..4).map(|i| ((x[i] - y[i]) / scale[i]).powi(2)).sum::<f32>().sqrt();
    (1.0 - d).max(0.0)
}

/// Whether a cue says anything: a size that is not above 0 has no logarithm to compare.
fn informative(cue: &Cue) -> bool {
    !matches!(cue, Cue::Size(s) if !positive(*s))
}

/// A fit as a number from 0 to 1; not a number is no fit.
fn bounded(f: f32) -> f32 {
    if f.is_nan() {
        0.0
    } else {
        f.clamp(0.0, 1.0)
    }
}

/// How well a concept fits one cue, from 0 to 1. A feature the concept does not record fits
/// halfway: not known is not the same as wrong. So does a cue that says nothing (a size that
/// is not above 0), which [`rank`] leaves out.
pub fn fit(k: &Knowledge, c: &Concept, cue: &Cue) -> f32 {
    bounded(raw_fit(k, c, cue))
}

fn raw_fit(k: &Knowledge, c: &Concept, cue: &Cue) -> f32 {
    let best = |it: &mut dyn Iterator<Item = f32>| it.fold(0.0f32, f32::max);
    match cue {
        Cue::Size(s) => match c.size {
            Some(size) if positive(size) && positive(*s) => (-(size / s).ln().abs() / 1.5).exp(),
            _ => 0.5,
        },
        Cue::Color(want) => {
            let all = c.colors.iter().chain(c.parts.iter().filter_map(|p| p.color.as_ref()));
            best(&mut all.map(|have| color_fit(k, want, have)))
        }
        Cue::Habitat(h) => best(&mut c.habitats.iter().map(|have| habitat_fit(k, h, have))),
        Cue::Diet(d) => match c.diet.as_deref() {
            None => 0.5,
            Some(have) if have == d => 1.0,
            Some("omnivore") => 0.7,
            Some(_) if d == "omnivore" => 0.5,
            Some(_) => 0.0,
        },
        Cue::Moves(m) => {
            if c.moves.contains(m) {
                1.0
            } else {
                0.0
            }
        }
        Cue::CannotMove(m) => {
            if c.moves.contains(m) {
                0.0
            } else {
                1.0
            }
        }
        Cue::Part(want) => {
            let Some(have) = c.parts.iter().find(|p| p.name == want.name) else { return 0.0 };
            let mut f = 1.0;
            if let (Some(a), Some(b)) = (want.count, have.count) {
                if a != b {
                    f *= 0.3;
                }
            }
            if let Some(color) = &want.color {
                f *= match &have.color {
                    Some(hc) => color_fit(k, color, hc),
                    // A part with no color of its own has the thing's colors.
                    None => 0.9 * best(&mut c.colors.iter().map(|cc| color_fit(k, color, cc))),
                };
            }
            f
        }
        Cue::Trait(t) => {
            if c.traits.contains(t) {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// A concept and how well it fits a description.
#[derive(Clone, Debug)]
pub struct Guess<'a> {
    pub concept: &'a Concept,
    /// The mean fit over the cues (and the kinds the description names), from 0 to 1.
    pub score: f32,
    /// The cues it fits well, as indexes into the description's cues.
    pub matched: Vec<usize>,
}

/// Every concept, best fit first. `kind_fit` says how well a concept fits a kind the
/// description names ("a bird that …"): 1 when the ontology says it is one, less when it does
/// not know (a value that is not a number counts as 0).
///
/// An exemplar is put before a prototype only when they tie: when their scores are the same.
/// The fits are added smallest first (in `f64`), so the order the cues were given in never
/// makes a tie out of a near one, or the other way round.
pub fn rank<'a>(k: &'a Knowledge, d: &Description, kind_fit: &dyn Fn(&Concept, &str) -> f32) -> Vec<Guess<'a>> {
    let mut out: Vec<Guess> = k
        .concepts
        .iter()
        .map(|c| {
            // A cue that says nothing is left out, rather than counted as a half fit.
            let fits: Vec<(usize, f32)> = d
                .cues
                .iter()
                .enumerate()
                .filter(|(_, cue)| informative(cue))
                .map(|(n, cue)| (n, fit(k, c, cue)))
                .collect();
            let mut all: Vec<f64> = fits.iter().map(|(_, f)| f64::from(*f)).collect();
            all.extend(d.kinds.iter().map(|kind| f64::from(bounded(kind_fit(c, kind)))));
            all.sort_by(f64::total_cmp);
            let mean = if all.is_empty() { 0.0 } else { all.iter().sum::<f64>() / all.len() as f64 };
            let matched = fits.iter().filter(|(_, f)| *f >= 0.6).map(|(n, _)| *n).collect();
            Guess { concept: c, score: mean as f32, matched }
        })
        .collect();
    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.concept.exemplar_of.is_some().cmp(&a.concept.exemplar_of.is_some()))
            .then_with(|| a.concept.name.cmp(&b.concept.name))
    });
    out
}

fn with_article(w: &str) -> String {
    if w.starts_with(['a', 'e', 'i', 'o', 'u']) {
        format!("an {w}")
    } else {
        format!("a {w}")
    }
}

fn and_list(items: &[String]) -> String {
    match items.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, init)) => format!("{} and {last}", init.join(", ")),
        None => String::new(),
    }
}

/// Whether a question asks to name the thing it describes.
fn asks_to_name(text: &str) -> bool {
    let n = normalize(text);
    let starts = [
        "what is",
        "what are",
        "what animal",
        "which animal",
        "what creature",
        "what bird",
        "what do you call",
        "what am i",
        "guess",
        "name the",
        "i am thinking of",
        "what has",
        "what lives",
        "what eats",
        "what can",
    ];
    starts.iter().any(|s| n == *s || n.starts_with(&format!("{s} ")))
}

/// A guess the ontology ruled out, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Dropped {
    pub name: String,
    pub reason: String,
}

impl SigmaEngine {
    /// Why OpenCyc rules `concept` out of being a `kind` (nothing is both), if it does.
    fn ruled_out(&self, concept: &Concept, kind: &str) -> Option<String> {
        let (up_a, up_b) = bundled_disjoint(&concept.cyc, kind)?;
        let (a, b) = (up_a.last()?, up_b.last()?);
        Some(format!("nothing is both {} and {}", with_article(a), with_article(b)))
    }

    /// The best guess at what a description names, after the check; with the guesses the
    /// check dropped. `None` when nothing fits well enough.
    pub fn name_described<'a>(&self, k: &'a Knowledge, d: &Description) -> Option<(Guess<'a>, Vec<Dropped>)> {
        // The bundled taxonomy is read directly: the kinds are asked of every concept, and
        // a retrieval per link would be too slow for that.
        let kind_fit = |c: &Concept, kind: &str| if bundled_is_a(&c.cyc, kind).is_some() { 1.0 } else { 0.5 };
        let ranked = rank(k, d, &kind_fit);
        let mut dropped = Vec::new();
        for g in ranked {
            if !g.score.is_finite() || g.score < MIN_FIT || dropped.len() > MAX_DROPPED {
                return None;
            }
            match d.kinds.iter().find_map(|kind| self.ruled_out(g.concept, kind)) {
                Some(reason) => dropped.push(Dropped { name: g.concept.name.clone(), reason }),
                None => return Some((g, dropped)),
            }
        }
        None
    }

    /// Answers "what is a big carnivore with orange fur and black stripes?": the concept the
    /// description fits best, what it matched, and any guess the ontology ruled out.
    pub fn answer_categorize(&self, text: &str) -> Option<String> {
        if !asks_to_name(text) {
            return None;
        }
        let k = knowledge();
        let d = read_description(text, k);
        if d.cues.len() + d.kinds.len().min(1) < MIN_CUES || d.cues.is_empty() {
            return None;
        }
        let (g, dropped) = self.name_described(k, &d)?;
        let c = g.concept;
        let what = match &c.exemplar_of {
            Some(of) => format!("{}, an unusual kind of {of}", with_article(&c.name)),
            None => with_article(&c.name),
        };
        let mut matched: Vec<String> = Vec::new();
        for &n in &g.matched {
            let said = d.cues[n].say(d.said.get(n).map_or("", String::as_str));
            if !matched.contains(&said) {
                matched.push(said);
            }
        }
        let mut out = if matched.is_empty() {
            format!("It may be {what}.")
        } else {
            format!("It sounds like {what}: it fits {}.", and_list(&matched))
        };
        for x in dropped {
            out.push_str(&format!(" Not {}: {}.", with_article(&x.name), x.reason));
        }
        Some(out)
    }
}
