//! Knowledge imported from OWL 2 ontologies.
//!
//! [`parse_ontology`] reads an ontology in any of the common OWL 2 serializations: RDF/XML
//! (what Protégé saves by default, `.owl`/`.rdf`), Turtle and N-Triples (`.ttl`/`.nt`), OWL/XML
//! (`.owx`) and the functional-style syntax (`.ofn`). The format is recognized from the content.
//! What Sigma keeps of it is what it can answer questions about:
//!
//! * **named classes**, each with its named superclasses (`SubClassOf`, `rdfs:subClassOf`);
//! * **named individuals**, each with the named classes it belongs to (`ClassAssertion`,
//!   `rdf:type`);
//! * **property assertions** on them (object, data and annotation properties): `France
//!   hasCapital Paris`, `Margherita hasTopping Mozzarella`, `Paris population 2100000`;
//! * **labels** (`rdfs:label`, `skos:prefLabel`, English preferred) and **comments**
//!   (`rdfs:comment`, `skos:definition`). Without a label, an entity is named from its IRI
//!   (`MargheritaPizza` -> "margherita pizza").
//!
//! Class expressions (restrictions, unions, intersections), property characteristics and
//! domains, ranges and disjointness are not kept: Sigma does not reason with description
//! logic, and answers only from what the file states. Equivalent named classes become an
//! "equivalent to" fact, and the same individual under two names (`owl:sameAs`,
//! `SameIndividual`) a "same as" fact.
//!
//! An [`Ontology`] is compiled as Sigma knowledge, as the built-in knowledge is (see
//! [`crate::knowledge`]): its classes and individuals are the identifiers of semantic memory,
//! with a `genls` attribute (superclasses), an `isa` attribute (an individual's classes), a
//! `comment` and one attribute per property. A type holds at most 256 values, so a large
//! ontology is split into several knowledge bases of up to [`CHUNK`] identifiers each, and
//! reasoning walks across them. Everything is answered by retrievals (message passing):
//! superclasses one link at a time, the kinds and instances of a class retrieved with it as
//! the cue, and property values retrieved for an identifier. [`SigmaEngine::answer_owl`] reads
//! English questions: "what is a margherita?", "is a margherita a pizza?", "what kinds of pizza
//! do you know?", "what is the capital of France?", "what has topping mozzarella?".
//!
//! Imported ontologies are kept in the store (see [`crate::storage::FactorStore::save_ontology`])
//! and follow the user to their paired devices; they are never offered to swarm peers.

mod functional;
mod rdfxml;
mod turtle;

use crate::knowledge::{KnowledgeBase, SmemGraph};
use crate::{NodeIdentity, SigmaEngine};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

pub(crate) const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
pub(crate) const RDFS: &str = "http://www.w3.org/2000/01/rdf-schema#";
pub(crate) const OWL: &str = "http://www.w3.org/2002/07/owl#";
pub(crate) const XSD: &str = "http://www.w3.org/2001/XMLSchema#";
const SKOS: &str = "http://www.w3.org/2004/02/skos/core#";

/// Largest file read.
pub const MAX_SOURCE_BYTES: usize = 32 * 1024 * 1024;
/// Most classes and individuals one ontology may bring.
pub const MAX_ENTITIES: usize = 2048;
/// Most identifiers in one knowledge base (a type holds at most 256 values, and a
/// single-valued attribute adds `none`).
pub const CHUNK: usize = 250;
/// Most values one entity keeps for one property.
const MAX_VALUES_PER_FACT: usize = 32;
/// Longest literal and comment kept, in characters.
const MAX_LITERAL: usize = 160;
const MAX_COMMENT: usize = 400;
/// Longest label kept, in characters.
const MAX_LABEL: usize = 2 * MAX_LITERAL;
/// Most properties one entity keeps.
const MAX_PROPERTIES: usize = 256;
/// Longest ontology name.
const MAX_NAME: usize = 64;
/// Most ontologies installed at once.
pub const MAX_ONTOLOGIES: usize = 32;
/// Most entities visited when walking the hierarchy.
const MAX_VISITS: usize = 512;
/// Longest entity name matched in a question, in words.
const MAX_WORDS: usize = 6;
/// Deepest nesting a file may have: of parentheses in functional syntax, of elements in
/// RDF/XML and OWL/XML, of blank nodes and lists in Turtle. Real ontologies nest a few levels
/// (a restriction in an intersection in a restriction); this bounds the parsers' recursion,
/// so a hostile or broken file is refused instead of overflowing the stack.
pub const MAX_NESTING: usize = 256;

/// The attribute of a class's superclasses.
pub const GENLS: &str = "genls";
/// The attribute of an individual's classes.
pub const ISA: &str = "isa";
/// The attribute of an entity's comment.
pub const COMMENT: &str = "comment";
/// Property attributes are named `p:<property>`, so they never meet the ones above.
const PROPERTY: &str = "p:";

/// The OWL 2 serializations [`parse_ontology`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    RdfXml,
    Turtle,
    OwlXml,
    Functional,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::RdfXml => "RDF/XML",
            Format::Turtle => "Turtle",
            Format::OwlXml => "OWL/XML",
            Format::Functional => "functional syntax",
        }
    }
}

/// One class or individual of an imported ontology.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    /// Lowercase words, as questions are matched (`margherita pizza`). Unique in the ontology.
    pub word: String,
    /// How it is written in answers (`Margherita pizza`, `France`).
    pub label: String,
    pub iri: String,
    pub individual: bool,
    /// Words of its superclasses (a class) or of its classes (an individual).
    pub parents: Vec<String>,
    pub comment: Option<String>,
    /// Property word -> values: entity words, or the text of literals.
    pub facts: Vec<(String, Vec<String>)>,
}

/// What Sigma keeps of an OWL ontology (see the module docs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ontology {
    /// A short name, unique among installed ontologies (from its label or IRI, or the file).
    pub name: String,
    pub iri: Option<String>,
    pub entities: Vec<Entity>,
}

/// A summary of an ontology, for the app and the command line.
#[derive(Clone, Debug, PartialEq)]
pub struct OntologySummary {
    pub name: String,
    pub iri: Option<String>,
    pub classes: usize,
    pub individuals: usize,
    pub facts: usize,
}

/// An RDF term.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Term {
    Iri(String),
    Blank(String),
    Literal { text: String, lang: Option<String> },
}

pub(crate) type Triple = (Term, String, Term);

/// A functional-syntax (or OWL/XML) tree.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Sx {
    Node(String, Vec<Sx>),
    Iri(String),
    Lit(String, Option<String>),
    Blank(String),
}

/// Why a file nested deeper than [`MAX_NESTING`] is refused.
pub(crate) fn too_deep() -> String {
    format!("nested more than {MAX_NESTING} levels deep")
}

/// Resolves a relative IRI reference against `base`.
pub(crate) fn resolve(base: &str, rel: &str) -> String {
    let rel = rel.trim();
    let scheme = rel.find(':').filter(|&i| !rel[..i].contains(['/', '?', '#']) && i > 0);
    if scheme.is_some() {
        return rel.to_string();
    }
    let no_fragment = base.split('#').next().unwrap_or(base);
    if rel.is_empty() {
        return no_fragment.to_string();
    }
    if rel.starts_with('#') {
        return format!("{no_fragment}{rel}");
    }
    if let Some(r) = rel.strip_prefix("//") {
        let scheme = base.split(':').next().unwrap_or("http");
        return format!("{scheme}://{r}");
    }
    if rel.starts_with('/') {
        // scheme://authority + path
        if let Some(i) = base.find("://") {
            let rest = &base[i + 3..];
            let end = rest.find('/').map_or(base.len(), |j| i + 3 + j);
            return format!("{}{rel}", &base[..end]);
        }
        return rel.to_string();
    }
    let dir = match no_fragment.rfind('/') {
        Some(i) if no_fragment[..i].ends_with(':') || no_fragment[..i].ends_with(":/") => format!("{no_fragment}/"),
        Some(i) => no_fragment[..=i].to_string(),
        None => format!("{no_fragment}/"),
    };
    format!("{dir}{}", rel.trim_start_matches("./"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Class,
    Individual,
    ObjectProperty,
    DataProperty,
    AnnotationProperty,
}

#[derive(Clone, Debug)]
enum Value {
    Iri(String),
    Literal(String),
}

/// The axioms Sigma keeps, collected from any serialization.
#[derive(Default)]
struct Builder {
    ontology: Option<String>,
    kinds: HashMap<String, Kind>,
    labels: HashMap<String, Vec<(Option<String>, String)>>,
    comments: HashMap<String, Vec<(Option<String>, String)>>,
    sub_class: Vec<(String, String)>,
    equivalent: Vec<(String, String)>,
    same: Vec<(String, String)>,
    types: Vec<(String, String)>,
    facts: Vec<(String, String, Value)>,
}

fn builtin(iri: &str) -> bool {
    [RDF, RDFS, OWL, XSD].iter().any(|ns| iri.starts_with(ns))
}

fn is_label(p: &str) -> bool {
    p == format!("{RDFS}label") || p == format!("{SKOS}prefLabel")
}

fn is_comment(p: &str) -> bool {
    p == format!("{RDFS}comment")
        || p == format!("{SKOS}definition")
        || p == "http://purl.org/dc/elements/1.1/description"
        || p == "http://purl.org/dc/terms/description"
}

fn is_title(p: &str) -> bool {
    p == "http://purl.org/dc/elements/1.1/title" || p == "http://purl.org/dc/terms/title"
}

impl Builder {
    fn declare(&mut self, iri: &str, kind: Kind) {
        if builtin(iri) {
            return;
        }
        // A class stays a class; a property's kind is refined by a later, more exact one.
        match self.kinds.get(iri) {
            Some(Kind::Class) => {}
            Some(Kind::DataProperty | Kind::AnnotationProperty) if kind == Kind::ObjectProperty => {}
            _ => _ = self.kinds.insert(iri.to_string(), kind),
        }
    }

    fn annotation(&mut self, subject: &str, p: &str, value: Value) {
        match (&value, is_label(p), is_comment(p)) {
            (Value::Literal(_), true, _) | (Value::Literal(_), _, true) => {}
            _ => {
                if !builtin(p) {
                    self.facts.push((subject.to_string(), p.to_string(), value));
                }
                return;
            }
        }
        let Value::Literal(text) = value else { return };
        let (text, lang) = match text.split_once('\u{0}') {
            Some((t, l)) => (t.to_string(), Some(l.to_string())),
            None => (text, None),
        };
        let map = if is_label(p) { &mut self.labels } else { &mut self.comments };
        map.entry(subject.to_string()).or_default().push((lang, text));
    }

    // ---- RDF triples (RDF/XML, Turtle) ----

    fn triples(&mut self, triples: Vec<Triple>) {
        let ty = format!("{RDF}type");
        let lit = |text: &str, lang: &Option<String>| match lang {
            Some(l) => Value::Literal(format!("{text}\u{0}{l}")),
            None => Value::Literal(text.to_string()),
        };
        for (s, p, o) in triples {
            let Term::Iri(s) = s else { continue };
            if p == ty {
                let Term::Iri(o) = o else { continue };
                let local = o.strip_prefix(OWL).or_else(|| o.strip_prefix(RDFS)).or_else(|| o.strip_prefix(RDF));
                match local {
                    Some("Class") if !o.starts_with(RDF) => self.declare(&s, Kind::Class),
                    Some("NamedIndividual") => self.declare(&s, Kind::Individual),
                    Some("DatatypeProperty") => self.declare(&s, Kind::DataProperty),
                    Some("AnnotationProperty") => self.declare(&s, Kind::AnnotationProperty),
                    Some(
                        "ObjectProperty"
                        | "Property"
                        | "TransitiveProperty"
                        | "SymmetricProperty"
                        | "AsymmetricProperty"
                        | "ReflexiveProperty"
                        | "IrreflexiveProperty"
                        | "InverseFunctionalProperty",
                    ) => self.declare(&s, Kind::ObjectProperty),
                    Some("Ontology") => self.ontology = self.ontology.take().or(Some(s)),
                    Some(_) => {}
                    None => self.types.push((s, o)),
                }
                continue;
            }
            match (p.as_str(), o) {
                (q, Term::Iri(o)) if q == format!("{RDFS}subClassOf") => self.sub_class.push((s, o)),
                (q, Term::Iri(o)) if q == format!("{OWL}equivalentClass") => self.equivalent.push((s, o)),
                (q, Term::Iri(o)) if q == format!("{OWL}sameAs") => self.same.push((s, o)),
                (_, Term::Blank(_)) => {}
                (q, Term::Iri(o)) => self.annotation(&s, q, Value::Iri(o)),
                (q, Term::Literal { text, lang }) => self.annotation(&s, q, lit(&text, &lang)),
            }
        }
    }

    // ---- Functional syntax and OWL/XML ----

    fn axioms(&mut self, items: &[Sx]) {
        for item in items {
            self.axiom(item);
        }
    }

    fn axiom(&mut self, sx: &Sx) {
        let Sx::Node(kind, all) = sx else { return };
        // Axiom annotations come first; they are not facts about the entities.
        let args: Vec<&Sx> = all.iter().filter(|a| !matches!(a, Sx::Node(k, _) if k == "Annotation")).collect();
        let named = |x: &Sx| -> Option<String> {
            match x {
                Sx::Iri(i) => Some(i.clone()),
                Sx::Node(k, kids)
                    if matches!(
                        k.as_str(),
                        "Class"
                            | "NamedIndividual"
                            | "ObjectProperty"
                            | "DataProperty"
                            | "AnnotationProperty"
                            | "Datatype"
                    ) =>
                {
                    match kids.first() {
                        Some(Sx::Iri(i)) => Some(i.clone()),
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        let value = |x: &Sx| -> Option<Value> {
            match x {
                Sx::Lit(t, Some(l)) => Some(Value::Literal(format!("{t}\u{0}{l}"))),
                Sx::Lit(t, None) => Some(Value::Literal(t.clone())),
                other => named(other).map(Value::Iri),
            }
        };
        match (kind.as_str(), &args[..]) {
            ("Ontology", rest) => {
                if let Some(Sx::Iri(i)) = rest.first() {
                    self.ontology = Some(i.clone());
                }
                // Ontology annotations name it.
                for a in all {
                    if let Sx::Node(k, kids) = a {
                        if k == "Annotation" {
                            if let (Some(p), Some(Sx::Lit(t, l))) = (kids.first().and_then(named), kids.get(1)) {
                                if is_label(&p) || is_title(&p) {
                                    let iri = self.ontology.clone().unwrap_or_default();
                                    self.labels.entry(iri).or_default().push((l.clone(), t.clone()));
                                }
                            }
                        }
                    }
                }
                for r in rest.iter() {
                    self.axiom(r);
                }
            }
            ("Declaration", [Sx::Node(k, kids)]) => {
                let Some(Sx::Iri(i)) = kids.first() else { return };
                let kind = match k.as_str() {
                    "Class" => Kind::Class,
                    "NamedIndividual" => Kind::Individual,
                    "ObjectProperty" => Kind::ObjectProperty,
                    "DataProperty" => Kind::DataProperty,
                    "AnnotationProperty" => Kind::AnnotationProperty,
                    _ => return,
                };
                self.declare(i, kind);
            }
            ("SubClassOf", [a, b]) => {
                if let (Some(a), Some(b)) = (named(a), named(b)) {
                    self.sub_class.push((a, b));
                }
            }
            ("EquivalentClasses", list) => {
                let names: Vec<String> = list.iter().filter_map(|x| named(x)).collect();
                for w in names.windows(2) {
                    self.equivalent.push((w[0].clone(), w[1].clone()));
                }
            }
            ("SameIndividual", list) => {
                let names: Vec<String> = list.iter().filter_map(|x| named(x)).collect();
                for w in names.windows(2) {
                    self.same.push((w[0].clone(), w[1].clone()));
                }
            }
            ("ClassAssertion", [c, i]) => {
                if let (Some(c), Some(i)) = (named(c), named(i)) {
                    self.types.push((i, c));
                }
            }
            ("ObjectPropertyAssertion" | "DataPropertyAssertion", [p, s, o]) => {
                if let (Some(p), Some(s), Some(o)) = (named(p), named(s), value(o)) {
                    if kind == "ObjectPropertyAssertion" {
                        self.declare(&p, Kind::ObjectProperty);
                    } else {
                        self.declare(&p, Kind::DataProperty);
                    }
                    self.facts.push((s, p, o));
                }
            }
            ("AnnotationAssertion", [p, s, o]) => {
                if let (Some(p), Some(s), Some(o)) = (named(p), named(s), value(o)) {
                    self.annotation(&s, &p, o);
                }
            }
            _ => {}
        }
    }

    // ---- What is kept ----

    fn finish(self, fallback_name: &str) -> Result<Ontology, String> {
        let mut classes: BTreeSet<String> = BTreeSet::new();
        let mut individuals: BTreeSet<String> = BTreeSet::new();
        for (iri, kind) in &self.kinds {
            match kind {
                Kind::Class => _ = classes.insert(iri.clone()),
                Kind::Individual => _ = individuals.insert(iri.clone()),
                _ => {}
            }
        }
        for (a, b) in self.sub_class.iter().chain(&self.equivalent) {
            for x in [a, b] {
                if !builtin(x) {
                    classes.insert(x.clone());
                }
            }
        }
        for (i, c) in &self.types {
            if !builtin(c) {
                classes.insert(c.clone());
            }
            individuals.insert(i.clone());
        }
        for (a, b) in &self.same {
            individuals.extend([a.clone(), b.clone()].into_iter().filter(|x| !builtin(x)));
        }
        let is_property = |i: &str| {
            matches!(self.kinds.get(i), Some(Kind::ObjectProperty | Kind::DataProperty | Kind::AnnotationProperty))
        };
        let ontology_iri = self.ontology.clone().unwrap_or_default();
        for (s, p, o) in &self.facts {
            if *s != ontology_iri && !is_property(s) && !builtin(s) {
                individuals.insert(s.clone());
            }
            // The object of an object property (or of an undeclared one) is an individual too.
            let object_property = !matches!(self.kinds.get(p), Some(Kind::DataProperty | Kind::AnnotationProperty));
            if let (Value::Iri(o), true) = (o, object_property) {
                if !is_property(o) && !builtin(o) {
                    individuals.insert(o.clone());
                }
            }
        }
        // A punned name (both a class and an individual) is kept as the class.
        individuals.retain(|i| !classes.contains(i) && !is_property(i) && *i != ontology_iri);
        let total = classes.len() + individuals.len();
        if total == 0 {
            return Err("no named classes or individuals found".into());
        }
        if total > MAX_ENTITIES {
            return Err(format!(
                "it has {} classes and {} individuals; Sigma imports at most {MAX_ENTITIES} in one ontology",
                classes.len(),
                individuals.len()
            ));
        }
        let pick_english = |values: Option<&Vec<(Option<String>, String)>>| -> Option<String> {
            let v = values?;
            let english = |l: &Option<String>| l.as_deref().is_none_or(|l| l == "en" || l.starts_with("en-"));
            v.iter()
                .filter(|(l, _)| english(l))
                .min_by_key(|(l, _)| l.is_none())
                .map(|(_, t)| t.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|t| !t.is_empty())
        };
        let pick = |values: Option<&Vec<(Option<String>, String)>>| -> Option<String> {
            let v = values?;
            let english = |l: &Option<String>| l.as_deref().is_some_and(|l| l == "en" || l.starts_with("en-"));
            v.iter()
                .find(|(l, _)| english(l))
                .or_else(|| v.iter().find(|(l, _)| l.is_none()))
                .or_else(|| v.first())
                .map(|(_, t)| t.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|t| !t.is_empty())
        };
        // Words, unique per ontology.
        let mut word_of: HashMap<String, String> = HashMap::new();
        let mut label_of: HashMap<String, String> = HashMap::new();
        let mut taken: HashSet<String> = HashSet::new();
        for (iri, individual) in classes.iter().map(|c| (c, false)).chain(individuals.iter().map(|i| (i, true))) {
            // An English (or untagged) label, else the IRI's own name, else a label in another
            // language when the IRI is only a code (`GO_0008150`).
            let local = local_words(iri, individual);
            let label = pick_english(self.labels.get(iri)).unwrap_or_else(|| {
                if opaque(&local) {
                    pick(self.labels.get(iri)).unwrap_or(local)
                } else {
                    local
                }
            });
            // Class names are common nouns ("Named Pizza" -> "named pizza"); acronyms keep their capitals.
            let label = if individual { label } else { lower_words(&label) };
            let label = clean_value(&label);
            let mut word = to_word(&label);
            if word.is_empty() {
                word = to_word(&local_words(iri, individual));
            }
            if word.is_empty() {
                word = "entity".into();
            }
            // Within the bounds `validate` checks, and unique, with room for the number that
            // tells apart two that read alike.
            let base = clip_words(&word, MAX_LITERAL);
            let mut word = base.clone();
            let mut n = 2;
            while !taken.insert(word.clone()) {
                let number = format!(" {n}");
                word = format!("{}{number}", clip_words(&base, MAX_LITERAL - number.len()));
                n += 1;
            }
            let label = if label.is_empty() { word.clone() } else { truncate(&label, MAX_LABEL) };
            word_of.insert(iri.clone(), word);
            label_of.insert(iri.clone(), label);
        }
        let property_word = |p: &str| -> String {
            let w = to_word(&pick_english(self.labels.get(p)).unwrap_or_else(|| local_words(p, false)));
            let w = clip_words(&w, MAX_LITERAL);
            if w.is_empty() {
                "related to".into()
            } else {
                w
            }
        };
        let value_text = |v: &Value| -> Option<String> {
            match v {
                Value::Iri(i) => word_of.get(i).cloned().or_else(|| {
                    let w = clean_value(&local_words(i, true));
                    (!w.is_empty()).then(|| truncate(&w, MAX_LITERAL))
                }),
                Value::Literal(t) => {
                    let t = t.split('\u{0}').next().unwrap_or("");
                    let t = clean_value(&t.split_whitespace().collect::<Vec<_>>().join(" "));
                    (!t.is_empty()).then(|| truncate(&t, MAX_LITERAL))
                }
            }
        };
        let mut parents: HashMap<&str, BTreeSet<String>> = HashMap::new();
        for (a, b) in &self.sub_class {
            if let (Some(_), Some(wb)) = (word_of.get(a), word_of.get(b)) {
                if a != b && classes.contains(a) && classes.contains(b) {
                    parents.entry(a).or_default().insert(wb.clone());
                }
            }
        }
        for (i, c) in &self.types {
            if let (true, Some(wc)) = (individuals.contains(i), word_of.get(c)) {
                parents.entry(i).or_default().insert(wc.clone());
            }
        }
        let mut facts: HashMap<&str, BTreeMap<String, BTreeSet<String>>> = HashMap::new();
        for (pairs, relation) in [(&self.equivalent, "equivalent to"), (&self.same, "same as")] {
            for (a, b) in pairs {
                if let (Some(wa), Some(wb)) = (word_of.get(a), word_of.get(b)) {
                    if wa != wb {
                        facts.entry(a).or_default().entry(relation.into()).or_default().insert(wb.clone());
                        facts.entry(b).or_default().entry(relation.into()).or_default().insert(wa.clone());
                    }
                }
            }
        }
        for (s, p, o) in &self.facts {
            if !word_of.contains_key(s) {
                continue;
            }
            if let Some(v) = value_text(o) {
                facts.entry(s).or_default().entry(property_word(p)).or_default().insert(v);
            }
        }
        let mut entities = Vec::with_capacity(total);
        for (iri, individual) in classes.iter().map(|c| (c, false)).chain(individuals.iter().map(|i| (i, true))) {
            let comment = pick(self.comments.get(iri)).map(|c| truncate(&c, MAX_COMMENT));
            let facts = facts
                .remove(iri.as_str())
                .unwrap_or_default()
                .into_iter()
                .take(MAX_PROPERTIES)
                .map(|(p, vs)| (p, vs.into_iter().take(MAX_VALUES_PER_FACT).collect()))
                .collect();
            entities.push(Entity {
                word: word_of[iri].clone(),
                label: label_of[iri].clone(),
                iri: iri.clone(),
                individual,
                parents: parents
                    .remove(iri.as_str())
                    .unwrap_or_default()
                    .into_iter()
                    .take(MAX_VALUES_PER_FACT)
                    .collect(),
                comment,
                facts,
            });
        }
        entities.sort_by(|a, b| a.word.cmp(&b.word));
        let name = pick(self.labels.get(&ontology_iri))
            .or_else(|| {
                let tail = ontology_iri.trim_end_matches(['/', '#']).rsplit(['/', '#', ':']).next()?.to_string();
                Some(tail.trim_end_matches(".owl").trim_end_matches(".ttl").trim_end_matches(".rdf").to_string())
            })
            .filter(|n| !clean_name(n).is_empty())
            .unwrap_or_else(|| fallback_name.to_string());
        let mut name = clean_name(&name);
        if name.is_empty() {
            name = "ontology".into();
        }
        Ok(Ontology { name, iri: self.ontology.filter(|i| !i.is_empty()), entities })
    }
}

/// The words of an IRI's local name: `MargheritaPizza` -> "margherita pizza" (a class) or
/// "Margherita Pizza" (an individual, whose name keeps its capitals).
fn local_words(iri: &str, keep_case: bool) -> String {
    let local = iri.trim_end_matches(['/', '#']).rsplit(['#', '/', ':']).next().unwrap_or(iri);
    let local = percent_decode(local);
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = local.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_alphanumeric() {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            continue;
        }
        let prev = i.checked_sub(1).map(|j| chars[j]);
        let next = chars.get(i + 1);
        // A new word at a capital after a lowercase letter, or at the last capital of an
        // acronym followed by lowercase (`HTTPServer` -> HTTP Server).
        let boundary = c.is_uppercase()
            && prev.is_some_and(|p| p.is_lowercase() || (p.is_uppercase() && next.is_some_and(|n| n.is_lowercase())));
        if boundary && !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
        .into_iter()
        .map(
            |w| {
                if keep_case || w.chars().all(|c| c.is_uppercase() || c.is_ascii_digit()) {
                    w
                } else {
                    w.to_lowercase()
                }
            },
        )
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a local name is a code rather than words (`GO_0008150`, `C12345`).
fn opaque(words: &str) -> bool {
    let letters = words.chars().filter(|c| c.is_alphabetic()).count();
    let digits = words.chars().filter(|c| c.is_ascii_digit()).count();
    letters < 3 || digits >= letters
}

/// Lowercase, except words written all in capitals (`DNA`).
fn lower_words(text: &str) -> String {
    text.split(' ')
        .map(|w| {
            let caps = w.chars().filter(|c| c.is_alphabetic()).count() > 1 && !w.chars().any(char::is_lowercase);
            if caps {
                w.to_string()
            } else {
                w.to_lowercase()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Some(b) = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok())
            {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Lowercase words, as questions are matched.
pub fn to_word(text: &str) -> String {
    crate::language::normalize(text)
}

/// Atom names cannot hold `(`, `,` or `)`.
fn clean_value(text: &str) -> String {
    let t = text.replace('(', "[").replace(')', "]").replace(',', " ");
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clean_name(text: &str) -> String {
    let t: String =
        text.chars().map(|c| if c.is_alphanumeric() || " -_.".contains(c) { c } else { ' ' }).take(MAX_NAME).collect();
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The first words of `text` (words as [`to_word`] makes them) that fit in `max` characters;
/// a first word longer than that is cut.
fn clip_words(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out = String::new();
    let mut len = 0;
    for w in text.split(' ') {
        let more = w.chars().count() + usize::from(!out.is_empty());
        if len + more > max {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(w);
        len += more;
    }
    if out.is_empty() {
        out = text.chars().take(max).collect();
    }
    out
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut t: String = text.chars().take(max - 1).collect();
    t.push('…');
    t
}

/// Recognizes the serialization from the content.
pub fn detect_format(source: &str) -> Result<Format, String> {
    let head = source.trim_start_matches('\u{feff}').trim_start();
    if head.starts_with('<') && !head.starts_with("<http") && !head.starts_with("<urn") {
        let probe: String = head.chars().take(8192).collect();
        // The root element's name, after the prolog, doctype and comments.
        let root = probe
            .match_indices('<')
            .map(|(i, _)| &probe[i + 1..])
            .find(|s| !s.starts_with('?') && !s.starts_with('!'))
            .unwrap_or("");
        let tag: String = root.chars().take_while(|c| !c.is_whitespace() && *c != '>' && *c != '/').collect();
        let local = tag.rsplit(':').next().unwrap_or("");
        return Ok(if local == "Ontology" { Format::OwlXml } else { Format::RdfXml });
    }
    // Functional syntax: `Prefix(…)` and `Ontology(…)` at the top level.
    let code: String = head.lines().filter(|l| !l.trim_start().starts_with('#')).collect::<Vec<_>>().join("\n");
    let code = code.trim_start();
    if code.starts_with("Prefix(") || code.starts_with("Ontology(") || code.starts_with("Prefix (") {
        return Ok(Format::Functional);
    }
    if code.starts_with("Prefix:") || code.starts_with("Ontology:") {
        return Err("this is Manchester syntax, which Sigma does not read; save it as RDF/XML, Turtle, OWL/XML or functional syntax (Protégé: File > Save as)".into());
    }
    Ok(Format::Turtle)
}

/// Reads an OWL 2 ontology in any supported serialization. `file_name` names the ontology if
/// the file itself does not.
pub fn parse_ontology(source: &str, file_name: &str) -> Result<(Ontology, Format), String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(format!("the file is larger than {} MB", MAX_SOURCE_BYTES / (1024 * 1024)));
    }
    let stem = std::path::Path::new(file_name).file_stem().and_then(|s| s.to_str()).unwrap_or("ontology");
    let base = format!("urn:sigma:import:{}", clean_name(stem).replace(' ', "-"));
    let format = detect_format(source)?;
    let mut b = Builder::default();
    match format {
        Format::Turtle => b.triples(turtle::parse(source, &base)?),
        Format::Functional => b.axioms(&functional::parse(source, &base)?),
        Format::RdfXml | Format::OwlXml => {
            let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
            let doc = roxmltree::Document::parse_with_options(source, opts).map_err(|e| format!("XML: {e}"))?;
            if format == Format::RdfXml {
                b.triples(rdfxml::parse(&doc, &base).map_err(|e| format!("RDF/XML: {e}"))?);
            } else {
                b.axioms(&functional::parse_owl_xml(&doc, &base)?);
            }
        }
    }
    let ontology = b.finish(stem).map_err(|e| format!("{}: {e}", format.name()))?;
    Ok((ontology, format))
}

impl Ontology {
    pub fn summary(&self) -> OntologySummary {
        OntologySummary {
            name: self.name.clone(),
            iri: self.iri.clone(),
            classes: self.entities.iter().filter(|e| !e.individual).count(),
            individuals: self.entities.iter().filter(|e| e.individual).count(),
            facts: self.entities.iter().map(|e| e.facts.iter().map(|f| f.1.len()).sum::<usize>()).sum(),
        }
    }

    /// Checks an ontology that came from storage or a paired device: bounded and consistent.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() || self.name.chars().count() > MAX_NAME || clean_name(&self.name) != self.name {
            return Err("bad ontology name".into());
        }
        if self.entities.is_empty() || self.entities.len() > MAX_ENTITIES {
            return Err("too many or no entities".into());
        }
        let words: HashSet<&str> = self.entities.iter().map(|e| e.word.as_str()).collect();
        if words.len() != self.entities.len() {
            return Err("repeated entity".into());
        }
        let ok = |v: &str, max: usize| !v.is_empty() && v.chars().count() <= max && !v.contains(['(', ')', ',']);
        for e in &self.entities {
            if !ok(&e.word, MAX_LITERAL) || to_word(&e.word) != e.word || !ok(&e.label, MAX_LABEL) {
                return Err(format!("bad entity {:?}", e.word));
            }
            if e.parents.len() > MAX_VALUES_PER_FACT
                || e.parents.iter().any(|p| !words.contains(p.as_str()) || *p == e.word)
            {
                return Err(format!("{}: unknown parent", e.word));
            }
            if e.comment.as_ref().is_some_and(|c| c.chars().count() > MAX_COMMENT) || e.facts.len() > MAX_PROPERTIES {
                return Err(format!("{}: too long", e.word));
            }
            for (p, vs) in &e.facts {
                if !ok(p, MAX_LITERAL) || vs.len() > MAX_VALUES_PER_FACT || vs.iter().any(|v| !ok(v, MAX_LITERAL)) {
                    return Err(format!("{}: bad fact", e.word));
                }
            }
        }
        Ok(())
    }

    /// The prefix of its knowledge bases' names (`owl-<slug>-<n>`): the words of its name, to
    /// read, and a hash of the exact name, so names that differ only in case or punctuation
    /// ("Geo", "geo", "ge-o", "-") never share knowledge bases. (A clash of the hashes too is
    /// refused when it is installed.)
    fn slug(&self) -> String {
        let s: String = self.name.to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
        let hash = blake3::hash(self.name.as_bytes()).to_hex();
        s.split('-').filter(|w| !w.is_empty()).chain([&hash[..8]]).collect::<Vec<_>>().join("-")
    }

    /// The ontology as knowledge bases of up to [`CHUNK`] identifiers each.
    pub fn knowledge(&self) -> Result<Vec<KnowledgeBase>, String> {
        let slug = self.slug();
        // Predicates are named after the content too, so a changed ontology of the same name never
        // meets the variables of the old one.
        let bytes = postcard::to_allocvec(self).map_err(|e| e.to_string())?;
        let hash = blake3::hash(&bytes).to_hex();
        let mut chunks: Vec<SmemGraph> = Vec::new();
        // Per attribute of the current chunk: its values and whether a node holds several.
        let mut values: HashMap<String, (HashSet<String>, bool)> = HashMap::new();
        for e in &self.entities {
            let mut attrs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            if !e.parents.is_empty() {
                let a = if e.individual { ISA } else { GENLS };
                attrs.insert(a.into(), e.parents.iter().cloned().collect());
            }
            if let Some(c) = &e.comment {
                attrs.insert(COMMENT.into(), BTreeSet::from([clean_value(c)]));
            }
            for (p, vs) in &e.facts {
                attrs.insert(format!("{PROPERTY}{p}"), vs.iter().cloned().collect());
            }
            // A new knowledge base when this one is full, or when an attribute's table (nodes by
            // values, by two for a multi-valued one) or type would outgrow its bounds.
            let fits = |values: &HashMap<String, (HashSet<String>, bool)>, n: usize| {
                let keys: BTreeSet<&String> = values.keys().chain(attrs.keys()).collect();
                n <= CHUNK
                    && keys.into_iter().all(|a| {
                        let (have, multi) = values.get(a).map_or((0, false), |(h, m)| (h.len(), *m));
                        let mine = attrs.get(a);
                        let new = mine.map_or(0, |vs| {
                            vs.iter().filter(|v| !values.get(a).is_some_and(|(h, _)| h.contains(*v))).count()
                        });
                        let multi = multi || mine.is_some_and(|vs| vs.len() > 1);
                        let v = have + new;
                        v <= CHUNK && n * (v + 1) * if multi { 2 } else { 1 } <= crate::MAX_TABLE_LEN
                    })
            };
            let n = chunks.last().map_or(0, |c| c.len()) + 1;
            if chunks.is_empty() || !fits(&values, n) {
                chunks.push(SmemGraph::new());
                values.clear();
            }
            for (a, vs) in &attrs {
                let slot = values.entry(a.clone()).or_default();
                slot.0.extend(vs.iter().cloned());
                slot.1 |= vs.len() > 1;
            }
            chunks.last_mut().expect("a chunk").insert(e.word.clone(), attrs);
        }
        chunks
            .into_iter()
            .enumerate()
            .map(|(i, g)| {
                let mut kb = KnowledgeBase::from_graph(
                    &format!("owl-{slug}-{i}"),
                    &format!("Owl{}{}C{i}", crate::knowledge::camel(&slug), &hash[..6]),
                    g,
                )?;
                // Questions about it go through `answer_owl`, which knows what its attributes mean.
                kb.english = false;
                Ok(kb)
            })
            .collect()
    }
}

/// An ontology installed in an engine: its knowledge bases and where each entity is.
#[derive(Debug)]
pub struct InstalledOntology {
    pub ontology: Ontology,
    /// Names of its knowledge bases.
    pub bases: Vec<String>,
    /// Entity word -> (knowledge base, index in `ontology.entities`).
    at: HashMap<String, (usize, usize)>,
    /// Property word -> its content words ("has topping" -> ["topping"]).
    properties: BTreeMap<String, Vec<String>>,
}

impl InstalledOntology {
    pub fn entity(&self, word: &str) -> Option<&Entity> {
        self.at.get(word).map(|&(_, i)| &self.ontology.entities[i])
    }

    fn label(&self, word: &str) -> String {
        self.entity(word).map_or_else(|| word.to_string(), |e| e.label.clone())
    }
}

/// Words a property's name has that a question need not repeat.
const PROPERTY_FILLER: &[&str] = &["has", "have", "is", "are", "was", "of", "the", "a", "an", "to", "in", "by", "for"];

/// Plurals that adding or dropping an `s` does not reach.
const IRREGULAR: &[(&str, &str)] = &[
    ("people", "person"),
    ("men", "man"),
    ("women", "woman"),
    ("children", "child"),
    ("mice", "mouse"),
    ("feet", "foot"),
    ("teeth", "tooth"),
    ("geese", "goose"),
    ("knives", "knife"),
    ("wolves", "wolf"),
    ("leaves", "leaf"),
];

fn singulars(w: &str) -> Vec<String> {
    let last = w.rsplit(' ').next().unwrap_or(w);
    let head = &w[..w.len() - last.len()];
    let mut out: Vec<String> =
        IRREGULAR.iter().filter(|(p, _)| *p == last).map(|(_, s)| format!("{head}{s}")).collect();
    if let Some(s) = last.strip_suffix("ies") {
        out.push(format!("{head}{s}y"));
    }
    if let Some(s) = last.strip_suffix("es") {
        out.push(format!("{head}{s}"));
    }
    if let Some(s) = last.strip_suffix('s') {
        out.push(format!("{head}{s}"));
    }
    out
}

fn capitalize(w: &str) -> String {
    let mut c = w.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

fn list(items: &[String]) -> String {
    match items.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, init)) => format!("{} and {last}", init.join(", ")),
        None => String::new(),
    }
}

/// A mention of an entity in a question.
struct Mention {
    onto: usize,
    word: String,
    plural: bool,
}

impl SigmaEngine {
    /// Installs an ontology's knowledge, signed by `author` (the node itself), replacing an
    /// installed one of the same name.
    pub fn install_ontology(&mut self, ontology: Ontology, author: &NodeIdentity) -> Result<(), String> {
        ontology.validate()?;
        if !self.ontologies.iter().any(|o| o.ontology.name == ontology.name) && self.ontologies.len() >= MAX_ONTOLOGIES
        {
            return Err(format!("at most {MAX_ONTOLOGIES} ontologies can be imported"));
        }
        let bases = ontology.knowledge()?;
        // Its knowledge bases replace only its own older version's.
        let own: HashSet<&str> =
            self.installed(&ontology.name).map(|o| o.bases.iter().map(String::as_str).collect()).unwrap_or_default();
        if let Some(kb) =
            bases.iter().find(|kb| !own.contains(kb.name.as_str()) && self.knowledge.iter().any(|k| k.name == kb.name))
        {
            return Err(format!("its knowledge base {} clashes with one already installed", kb.name));
        }
        self.remove_ontology(&ontology.name);
        let mut at = HashMap::new();
        let index: HashMap<&str, usize> =
            ontology.entities.iter().enumerate().map(|(i, e)| (e.word.as_str(), i)).collect();
        for (b, kb) in bases.iter().enumerate() {
            for n in &kb.nodes {
                at.insert(n.clone(), (b, index[n.as_str()]));
            }
        }
        let mut properties = BTreeMap::new();
        for e in &ontology.entities {
            for (p, _) in &e.facts {
                properties.entry(p.clone()).or_insert_with(|| {
                    let content: Vec<String> =
                        p.split(' ').filter(|w| !PROPERTY_FILLER.contains(w)).map(String::from).collect();
                    if content.is_empty() {
                        p.split(' ').map(String::from).collect()
                    } else {
                        content
                    }
                });
            }
        }
        let names: Vec<String> = bases.iter().map(|kb| kb.name.clone()).collect();
        for kb in bases {
            if let Err(e) = self.install_knowledge(kb, author) {
                for n in &names {
                    self.uninstall_knowledge(n);
                }
                return Err(e.to_string());
            }
        }
        self.ontologies.push(Arc::new(InstalledOntology { ontology, bases: names, at, properties }));
        Ok(())
    }

    /// Removes an imported ontology's knowledge. Returns whether it was installed.
    pub fn remove_ontology(&mut self, name: &str) -> bool {
        let Some(i) = self.ontologies.iter().position(|o| o.ontology.name == name) else { return false };
        let o = self.ontologies.remove(i);
        for kb in &o.bases {
            self.uninstall_knowledge(kb);
        }
        true
    }

    /// The imported ontologies, oldest first.
    pub fn ontologies(&self) -> Vec<&InstalledOntology> {
        self.ontologies.iter().map(|o| o.as_ref()).collect()
    }

    fn installed(&self, name: &str) -> Option<&InstalledOntology> {
        self.ontologies.iter().find(|o| o.ontology.name == name).map(|o| o.as_ref())
    }

    /// The retrieval of entity `word` of ontology `onto`: its attributes, as the graph predicts.
    fn owl_retrieve(&self, onto: &InstalledOntology, word: &str) -> Option<crate::knowledge::Retrieval> {
        let &(b, _) = onto.at.get(word)?;
        self.ask(&onto.bases[b], &[("@node".into(), word.into())])
    }

    /// The superclasses of a class, or the classes of an individual, by retrieval.
    pub fn owl_parents(&self, ontology: &str, word: &str) -> Vec<String> {
        let Some(o) = self.installed(ontology) else { return Vec::new() };
        self.owl_retrieve(o, word).map_or_else(Vec::new, |r| [r.get(GENLS), r.get(ISA)].concat())
    }

    /// The entities whose `attribute` holds `value`, retrieved with it as the cue in every
    /// knowledge base of the ontology.
    fn owl_holders(&self, onto: &InstalledOntology, attribute: &str, value: &str) -> Vec<String> {
        let mut out: Vec<String> = onto
            .bases
            .iter()
            .filter_map(|kb| self.ask(kb, &[(attribute.into(), value.into())]))
            .flat_map(|r| r.matches.into_iter().map(|m| m.0))
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// The direct subclasses and the individuals of a class, by retrieval.
    pub fn owl_kinds(&self, ontology: &str, class: &str) -> (Vec<String>, Vec<String>) {
        let Some(o) = self.installed(ontology) else { return (Vec::new(), Vec::new()) };
        (self.owl_holders(o, GENLS, class), self.owl_holders(o, ISA, class))
    }

    /// Every class above an entity, nearest first, each with the entity it was reached from.
    pub fn owl_ancestors(&self, ontology: &str, word: &str) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        let mut queue = VecDeque::from([word.to_string()]);
        while let Some(c) = queue.pop_front() {
            if out.len() >= MAX_VISITS {
                break;
            }
            for p in self.owl_parents(ontology, &c) {
                if p != word && !out.iter().any(|(a, _)| *a == p) {
                    out.push((p.clone(), c.clone()));
                    queue.push_back(p);
                }
            }
        }
        out
    }

    /// Whether `word` is `class` or below it, with the chain that shows it.
    pub fn owl_is_a(&self, ontology: &str, word: &str, class: &str) -> Option<Vec<String>> {
        if word == class {
            return Some(vec![word.into()]);
        }
        let found = self.owl_ancestors(ontology, word);
        let from: HashMap<&str, &str> = found.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let mut chain = vec![class.to_string()];
        let mut at = *from.get(class)?;
        while at != word {
            chain.push(at.to_string());
            at = from[at];
        }
        chain.push(word.into());
        chain.reverse();
        Some(chain)
    }

    /// Every class and individual below a class, by retrievals one level at a time.
    pub fn owl_descendants(&self, ontology: &str, class: &str) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut queue = vec![class.to_string()];
        while let Some(c) = queue.pop() {
            if found.len() >= MAX_VISITS {
                break;
            }
            let (kinds, members) = self.owl_kinds(ontology, &c);
            for k in kinds.into_iter().chain(members) {
                if found.insert(k.clone()) {
                    queue.push(k);
                }
            }
        }
        found
    }

    /// The values of a property of an entity, by retrieval.
    pub fn owl_property(&self, ontology: &str, word: &str, property: &str) -> Vec<String> {
        let Some(o) = self.installed(ontology) else { return Vec::new() };
        self.owl_retrieve(o, word).map_or_else(Vec::new, |r| r.get(&format!("{PROPERTY}{property}")).to_vec())
    }

    /// The entities of the imported ontologies a question names (longest names first), and
    /// the words left over.
    fn owl_mentions(&self, text: &str) -> (Vec<Mention>, Vec<String>) {
        let words: Vec<String> =
            crate::language::normalize(text).split(' ').filter(|w| !w.is_empty()).map(String::from).collect();
        let known = |w: &str| -> Option<(usize, String)> {
            self.ontologies.iter().enumerate().rev().find_map(|(i, o)| o.at.contains_key(w).then(|| (i, w.to_string())))
        };
        let (mut mentions, mut rest) = (Vec::new(), Vec::new());
        let mut i = 0;
        while i < words.len() {
            let hit = (i + 1..=words.len().min(i + MAX_WORDS)).rev().find_map(|j| {
                let phrase = words[i..j].join(" ");
                known(&phrase).map(|(o, w)| (j, Mention { onto: o, word: w, plural: false })).or_else(|| {
                    singulars(&phrase)
                        .iter()
                        .find_map(|s| known(s))
                        .map(|(o, w)| (j, Mention { onto: o, word: w, plural: true }))
                })
            });
            match hit {
                Some((j, m)) => {
                    mentions.push(m);
                    i = j;
                }
                None => {
                    rest.push(words[i].clone());
                    i += 1;
                }
            }
        }
        (mentions, rest)
    }

    /// Answers an English question from the imported ontologies, or `None`:
    ///
    /// * "what is a margherita?", "tell me about France": its classes (and the classes above
    ///   them), its comment and its facts;
    /// * "is a margherita a pizza?", "is France a country?": whether one is below the other,
    ///   with the chain that shows it;
    /// * "what kinds of pizza do you know?", "name some countries": the subclasses and
    ///   individuals of a class;
    /// * "what is the capital of France?", "what toppings does a margherita have?": the values
    ///   of a property;
    /// * "what has topping mozzarella?": the entities that have a value.
    pub fn answer_owl(&self, text: &str) -> Option<String> {
        if self.ontologies.is_empty() {
            return None;
        }
        let (mut mentions, mut rest) = self.owl_mentions(text);
        if mentions.is_empty() {
            return None;
        }
        // "what toppings does tonights pizza have?": a class named like a property ("topping",
        // of "has topping") is the property here, when something else is named too.
        let first_word = crate::language::normalize(text);
        let is_question = matches!(first_word.split(' ').next(), Some("is" | "are" | "does" | "do"));
        if mentions.len() >= 2 && !(is_question && mentions.len() == 2) {
            let names_property = |m: &Mention| {
                let o = &self.ontologies[m.onto];
                o.properties.values().any(|c| c.join(" ") == m.word)
            };
            let (props, others): (Vec<Mention>, Vec<Mention>) = mentions.into_iter().partition(|m| names_property(m));
            if others.is_empty() {
                mentions = props;
            } else {
                rest.extend(props.into_iter().flat_map(|m| m.word.split(' ').map(String::from).collect::<Vec<_>>()));
                mentions = others;
            }
        }
        let has = |ws: &[&str]| rest.iter().any(|w| ws.contains(&w.as_str()));
        let normalized = crate::language::normalize(text);
        let first = normalized.split(' ').next().unwrap_or("");
        let listing = has(&["kinds", "types", "sorts", "examples", "name", "list", "subclasses", "instances"])
            || (has(&["know", "there"]) && mentions.len() == 1 && mentions[0].plural);
        let asks_is_a = matches!(first, "is" | "are" | "does" | "do") && mentions.len() == 2;
        // A property the leftover words name, of the first entity that has it.
        let rest_set: HashSet<String> =
            rest.iter().flat_map(|w| std::iter::once(w.clone()).chain(singulars(w))).collect();
        let property = |o: &InstalledOntology| -> Option<String> {
            let mut best: Option<(usize, String)> = None;
            for (p, content) in &o.properties {
                if content.iter().all(|w| rest_set.contains(w)) && best.as_ref().is_none_or(|(n, _)| content.len() > *n)
                {
                    best = Some((content.len(), p.clone()));
                }
            }
            best.map(|b| b.1)
        };
        let o = &self.ontologies[mentions[0].onto];
        let name = o.ontology.name.as_str();
        let article = |w: &str| -> String {
            let e = o.entity(w);
            let label = o.label(w);
            if e.is_some_and(|e| e.individual) {
                label
            } else if label.to_lowercase().starts_with(['a', 'e', 'i', 'o', 'u']) {
                format!("an {label}")
            } else {
                format!("a {label}")
            }
        };
        let show = |v: &str| if o.at.contains_key(v) { o.label(v) } else { v.to_string() };
        match mentions.as_slice() {
            [m] if listing && !o.entity(&m.word).is_some_and(|e| e.individual) => {
                let (kinds, members) = self.owl_kinds(name, &m.word);
                let label = o.label(&m.word);
                if kinds.is_empty() && members.is_empty() {
                    return Some(format!("I know no kinds of {label}."));
                }
                let mut out = String::new();
                if !kinds.is_empty() {
                    let all = self.owl_descendants(name, &m.word).len();
                    let direct = kinds.len() + members.len();
                    let more = if all > direct { format!(" ({all} counting their own kinds)") } else { String::new() };
                    let ks: Vec<String> = kinds.iter().map(|k| show(k)).collect();
                    out.push_str(&format!("Kinds of {label} I know{more}: {}.", list(&ks)));
                }
                if !members.is_empty() {
                    let ms: Vec<String> = members.iter().map(|k| show(k)).collect();
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(&format!("Examples of {label} I know: {}.", list(&ms)));
                }
                Some(out)
            }
            [x, y] if asks_is_a && x.onto == y.onto && x.word != y.word => {
                let subject = article(&x.word);
                Some(match self.owl_is_a(name, &x.word, &y.word) {
                    Some(chain) if chain.len() <= 2 => format!("Yes, {subject} is {}.", article(&y.word)),
                    Some(chain) => {
                        let steps: Vec<String> = chain[1..].iter().map(|c| article(c)).collect();
                        format!("Yes: {} is {}.", capitalize(&subject), steps.join(", which is "))
                    }
                    None => format!("No, {subject} is not {} that I know of.", article(&y.word)),
                })
            }
            [m] => {
                if let Some(p) = property(o) {
                    let values = self.owl_property(name, &m.word, &p);
                    let subject = o.label(&m.word);
                    if !values.is_empty() {
                        let vs: Vec<String> = values.iter().map(|v| show(v)).collect();
                        return Some(say_fact(&subject, &p, &vs));
                    }
                    // The entity is the value: who has it?
                    let holders = self.owl_holders(o, &format!("{PROPERTY}{p}"), &m.word);
                    if !holders.is_empty() {
                        let hs: Vec<String> = holders.iter().map(|h| show(h)).collect();
                        let verb = if p.starts_with("has ") || p.starts_with("is ") { "" } else { "has " };
                        return Some(format!("{} {verb}{p} {}.", capitalize(&list(&hs)), subject));
                    }
                    let noun = p.strip_prefix("has ").unwrap_or(&p);
                    return Some(format!("I don't know the {noun} of {subject}."));
                }
                let asks_what = matches!(first, "what" | "who" | "tell" | "describe" | "define" | "explain")
                    || has(&["about", "is", "are"]);
                if !asks_what {
                    return None;
                }
                Some(self.owl_describe(o, &m.word))
            }
            _ => None,
        }
    }

    /// "A margherita is a named pizza. So it is also a pizza and food. …"
    fn owl_describe(&self, o: &InstalledOntology, word: &str) -> String {
        let name = o.ontology.name.as_str();
        let e = o.entity(word);
        let individual = e.is_some_and(|e| e.individual);
        let label = o.label(word);
        let a = |w: &str| {
            let l = o.label(w);
            if o.entity(w).is_some_and(|e| e.individual) {
                l
            } else if l.to_lowercase().starts_with(['a', 'e', 'i', 'o', 'u']) {
                format!("an {l}")
            } else {
                format!("a {l}")
            }
        };
        let subject = if individual { label.clone() } else { capitalize(&a(word)) };
        let retrieval = self.owl_retrieve(o, word);
        let parents: Vec<String> = retrieval.as_ref().map_or_else(Vec::new, |r| [r.get(GENLS), r.get(ISA)].concat());
        let mut out = if parents.is_empty() {
            let kind = if individual { "an individual" } else { "a class" };
            format!("{subject} is {kind} in {name}.")
        } else {
            let direct: Vec<String> = parents.iter().map(|p| a(p)).collect();
            let mut s = format!("{subject} is {}.", list(&direct));
            let above: Vec<String> = self
                .owl_ancestors(name, word)
                .into_iter()
                .filter(|(c, _)| !parents.contains(c))
                .take(8)
                .map(|(c, _)| a(&c))
                .collect();
            if !above.is_empty() {
                s.push_str(&format!(" So it is also {}.", list(&above)));
            }
            s
        };
        if let Some(r) = &retrieval {
            if let Some(c) = r.get(COMMENT).first() {
                let c = c.trim_end();
                out.push(' ');
                out.push_str(&capitalize(c));
                if !c.ends_with(['.', '!', '?', '…']) {
                    out.push('.');
                }
            }
            let facts: Vec<String> = r
                .attributes
                .iter()
                .filter_map(|(a, vs)| Some((a.strip_prefix(PROPERTY)?, vs)))
                .take(6)
                .map(|(p, vs)| {
                    let vs: Vec<String> =
                        vs.iter().map(|v| if o.at.contains_key(v) { o.label(v) } else { v.clone() }).collect();
                    say_fact(if individual { &label } else { "It" }, p, &vs)
                })
                .collect();
            if !facts.is_empty() {
                out.push(' ');
                out.push_str(&facts.join(" "));
            }
        }
        out
    }
}

/// A property and its values as a sentence: "The capital of France is Paris.", "France is
/// located in Europe.", "France borders Spain and Italy."
fn say_fact(subject: &str, property: &str, values: &[String]) -> String {
    let vs = list(values);
    let words: Vec<&str> = property.split(' ').collect();
    let s = capitalize(subject);
    if let Some(noun) = property.strip_prefix("has ") {
        let be = if values.len() > 1 { "are" } else { "is" };
        return format!("The {noun} of {} {be} {vs}.", if subject == "It" { "it" } else { subject });
    }
    if property == "same as" {
        return format!("{s} is the same as {vs}.");
    }
    if words[0] == "is" || words[0] == "was" {
        return format!("{s} {property} {vs}.");
    }
    let last = words.last().copied().unwrap_or("");
    if matches!(last, "of" | "in" | "by" | "to" | "with" | "from" | "at" | "on" | "for" | "as") {
        return format!("{s} is {property} {vs}.");
    }
    if words.len() == 1 && last.ends_with('s') && !last.ends_with("ss") {
        return format!("{s} {property} {vs}.");
    }
    if words.len() > 1 && words[0].ends_with('s') && !words[0].ends_with("ss") {
        return format!("{s} {property} {vs}.");
    }
    let be = if values.len() > 1 { "are" } else { "is" };
    format!("The {property} of {} {be} {vs}.", if subject == "It" { "it" } else { subject })
}
