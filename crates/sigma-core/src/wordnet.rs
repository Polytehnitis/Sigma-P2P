//! Word meanings from [WordNet](https://wordnet.princeton.edu/) 3.0, as AD-CASPAR uses them.
//!
//! WordNet groups English words into *synsets*: sets of words that share one meaning ("turn
//! on", "switch on" and "turn on" are one synset of verbs). Each synset of nouns and verbs
//! has hypernyms, more general synsets ("dog" is a kind of "canine", which is a kind of
//! "carnivore", up to "entity"). A word's senses are ordered by how often each is used.
//!
//! Sigma ships the everyday part of WordNet (`knowledge/wordnet/`): every synset with a sense
//! tagged in the SemCor corpus, plus their hypernyms, about 30,000 synsets in all, and
//! WordNet's lists of irregular forms. It is read once, the first time it is needed.
//!
//! * [`WordNet::base_forms`] is WordNet's *morphy*: "sold" -> "sell", "missiles" ->
//!   "missile", "hostilest" -> "hostile".
//! * [`WordNet::senses`] lists a word's synsets, most common first.
//! * [`WordNet::same_meaning`] tells whether two words (or phrases such as "turn on") can mean
//!   the same thing, scored by how common the shared sense is for each.
//! * [`WordNet::is_a`] follows hypernyms: a dog is an animal.
//! * [`WordNet::disambiguate`] picks a word's sense in context, by how many context words
//!   its synset, its hypernyms and their words share (a simplified Lesk), falling back to the
//!   most common sense.
//!
//! The language layer ([`crate::language`]) uses it so that a command said with another
//! word for the same thing still matches the predicate it means.
//!
//! WordNet 3.0 is © 2006 Princeton University, under the WordNet license (see
//! `knowledge/wordnet/LICENSE`).

use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

/// The WordNet subset Sigma ships (see `knowledge/wordnet/build.py`).
pub const WORDNET_SOURCE: &str = include_str!("../knowledge/wordnet/wordnet.txt");

/// A part of speech, as WordNet has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Pos {
    Noun,
    Verb,
    Adjective,
    Adverb,
}

impl Pos {
    pub const ALL: [Pos; 4] = [Pos::Noun, Pos::Verb, Pos::Adjective, Pos::Adverb];

    fn from_letter(c: &str) -> Option<Self> {
        Some(match c {
            "n" => Pos::Noun,
            "v" => Pos::Verb,
            "a" => Pos::Adjective,
            "r" => Pos::Adverb,
            _ => return None,
        })
    }
}

/// One meaning: the words that can say it.
#[derive(Clone, Debug, PartialEq)]
pub struct Synset {
    /// WordNet's id: part-of-speech letter and data-file offset (`v01410223`).
    pub id: String,
    pub pos: Pos,
    /// How often its senses are tagged in SemCor.
    pub count: u32,
    /// Its words, with spaces ("turn on").
    pub lemmas: Vec<String>,
    /// Indices of its hypernyms (more general meanings).
    pub hypernyms: Vec<usize>,
}

/// The loaded WordNet subset.
#[derive(Debug, Default)]
pub struct WordNet {
    pub synsets: Vec<Synset>,
    /// (part of speech, lemma) -> synset indices, most common sense first.
    index: HashMap<(Pos, String), Vec<usize>>,
    /// (part of speech, inflected form) -> base forms.
    exceptions: HashMap<(Pos, String), Vec<String>>,
    /// Lowercased lemmas that WordNet only spells with a capital: names ("cuba").
    names: std::collections::HashSet<String>,
}

/// The shipped WordNet, read the first time it is asked for.
pub fn wordnet() -> &'static WordNet {
    static WN: OnceLock<WordNet> = OnceLock::new();
    WN.get_or_init(|| WordNet::parse(WORDNET_SOURCE))
}

/// Suffix rules of WordNet's morphy, per part of speech.
const NOUN_RULES: &[(&str, &str)] = &[
    ("s", ""),
    ("ses", "s"),
    ("xes", "x"),
    ("zes", "z"),
    ("ches", "ch"),
    ("shes", "sh"),
    ("men", "man"),
    ("ies", "y"),
];
const VERB_RULES: &[(&str, &str)] =
    &[("s", ""), ("ies", "y"), ("es", "e"), ("es", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", "")];
const ADJ_RULES: &[(&str, &str)] = &[("er", ""), ("est", ""), ("er", "e"), ("est", "e")];

/// Words that share a sense with each other only through one of these many-meaning verbs do
/// not count as the same ("get" is in dozens of synsets).
const SENSES_COMPARED: usize = 3;

impl WordNet {
    /// Reads the format `build.py` writes. Malformed lines are skipped.
    pub fn parse(source: &str) -> Self {
        let mut wn = WordNet::default();
        let mut ids: HashMap<&str, usize> = HashMap::new();
        let mut pending: Vec<Vec<&str>> = Vec::new();
        let mut senses: HashMap<(Pos, String), Vec<(u32, usize)>> = HashMap::new();
        let (mut capitalized, mut lowercase) = (BTreeSet::new(), BTreeSet::new());
        for line in source.lines() {
            let mut parts = line.split(' ');
            match parts.next() {
                Some("s") => {
                    let (Some(id), Some(count), Some(lemmas)) = (parts.next(), parts.next(), parts.next()) else {
                        continue;
                    };
                    let Some(pos) = id.get(..1).and_then(Pos::from_letter) else { continue };
                    let i = wn.synsets.len();
                    let mut words = Vec::new();
                    for l in lemmas.split(',') {
                        let (word, rank) = l.rsplit_once(':').unwrap_or((l, "99"));
                        let word = word.replace('_', " ");
                        if word.chars().next().is_some_and(char::is_uppercase) {
                            capitalized.insert(word.to_lowercase());
                        } else {
                            lowercase.insert(word.clone());
                        }
                        let word = word.to_lowercase();
                        senses.entry((pos, word.clone())).or_default().push((rank.parse().unwrap_or(99), i));
                        words.push(word);
                    }
                    ids.insert(id, i);
                    pending.push(parts.next().unwrap_or("").split(',').filter(|h| !h.is_empty()).collect());
                    wn.synsets.push(Synset {
                        id: id.to_string(),
                        pos,
                        count: count.parse().unwrap_or(0),
                        lemmas: words,
                        hypernyms: Vec::new(),
                    });
                }
                Some("x") => {
                    let (Some(pos), Some(form), Some(base)) = (parts.next(), parts.next(), parts.next()) else {
                        continue;
                    };
                    let Some(pos) = Pos::from_letter(pos) else { continue };
                    wn.exceptions.entry((pos, form.replace('_', " "))).or_default().push(base.replace('_', " "));
                }
                _ => {}
            }
        }
        for (s, hs) in wn.synsets.iter_mut().zip(pending) {
            s.hypernyms = hs.iter().filter_map(|h| ids.get(h).copied()).collect();
        }
        wn.names = capitalized.difference(&lowercase).cloned().collect();
        for (key, mut list) in senses {
            list.sort();
            wn.index.insert(key, list.into_iter().map(|(_, i)| i).collect());
        }
        wn
    }

    /// Whether `lemma` (exactly, spaces between words) is a WordNet word of `pos`.
    pub fn has(&self, lemma: &str, pos: Pos) -> bool {
        self.index.contains_key(&(pos, lemma.to_string()))
    }

    /// Whether WordNet only knows `word` as a name, always capitalized ("Cuba", "Barack Obama").
    pub fn is_name(&self, word: &str) -> bool {
        self.names.contains(&word.trim().to_lowercase())
    }

    /// WordNet's morphy: the base forms of `word` as `pos` that WordNet knows, the word itself
    /// first when it is one. Multi-word phrases inflect their first word ("turned on").
    pub fn base_forms(&self, word: &str, pos: Pos) -> Vec<String> {
        let word = word.trim().to_lowercase().replace('_', " ");
        let mut out: Vec<String> = Vec::new();
        let push = |w: String, out: &mut Vec<String>| {
            if self.has(&w, pos) && !out.contains(&w) {
                out.push(w);
            }
        };
        push(word.clone(), &mut out);
        if let Some(bases) = self.exceptions.get(&(pos, word.clone())) {
            for b in bases {
                push(b.clone(), &mut out);
            }
        }
        let rules = match pos {
            Pos::Noun => NOUN_RULES,
            Pos::Verb => VERB_RULES,
            Pos::Adjective => ADJ_RULES,
            Pos::Adverb => &[],
        };
        for &(suffix, ending) in rules {
            if let Some(stem) = word.strip_suffix(suffix) {
                if !stem.is_empty() {
                    push(format!("{stem}{ending}"), &mut out);
                }
            }
        }
        if out.is_empty() {
            if let Some((first, rest)) = word.split_once(' ') {
                for base in self.base_forms(first, pos) {
                    push(format!("{base} {rest}"), &mut out);
                }
            }
        }
        out
    }

    /// The base form of `word` as `pos`, if WordNet knows the word as one.
    pub fn lemma(&self, word: &str, pos: Pos) -> Option<String> {
        self.base_forms(word, pos).into_iter().next()
    }

    /// The parts of speech `word` (in any inflection) can be.
    pub fn parts_of_speech(&self, word: &str) -> Vec<Pos> {
        Pos::ALL.into_iter().filter(|&p| !self.base_forms(word, p).is_empty()).collect()
    }

    /// The synsets of `word` as `pos`, most common first (over its base forms).
    pub fn senses(&self, word: &str, pos: Pos) -> Vec<usize> {
        let mut out = Vec::new();
        for base in self.base_forms(word, pos) {
            for &i in self.index.get(&(pos, base)).map(Vec::as_slice).unwrap_or(&[]) {
                if !out.contains(&i) {
                    out.push(i);
                }
            }
        }
        out
    }

    /// Other words for the common senses of `word` as `pos`, most common sense first.
    pub fn synonyms(&self, word: &str, pos: Pos) -> Vec<String> {
        let bases = self.base_forms(word, pos);
        let mut out = Vec::new();
        for i in self.senses(word, pos).into_iter().take(SENSES_COMPARED) {
            for l in &self.synsets[i].lemmas {
                if !bases.contains(l) && !out.contains(l) {
                    out.push(l.clone());
                }
            }
        }
        out
    }

    /// How well `a` and `b` can mean the same thing as `pos`: 1 for the same word, otherwise
    /// the best shared synset among the first senses of each, discounted by how far down
    /// either word's senses it is (0.9 when it is both words' most common sense). 0 when
    /// they share none.
    pub fn same_meaning(&self, a: &str, b: &str, pos: Pos) -> f32 {
        let (ba, bb) = (self.base_forms(a, pos), self.base_forms(b, pos));
        if ba.is_empty() || bb.is_empty() {
            return 0.0;
        }
        if ba.iter().any(|x| bb.contains(x)) {
            return 1.0;
        }
        let (sa, sb) = (self.senses(a, pos), self.senses(b, pos));
        let mut best: f32 = 0.0;
        for (ra, x) in sa.iter().take(SENSES_COMPARED).enumerate() {
            if let Some(rb) = sb.iter().take(SENSES_COMPARED).position(|y| y == x) {
                best = best.max(0.9 - 0.05 * (ra + rb) as f32);
            }
        }
        best
    }

    /// [`same_meaning`](Self::same_meaning) over every part of speech.
    pub fn same_meaning_any(&self, a: &str, b: &str) -> f32 {
        Pos::ALL.into_iter().map(|p| self.same_meaning(a, b, p)).fold(0.0, f32::max)
    }

    /// The words of `synset`, most common first.
    pub fn lemmas(&self, synset: usize) -> &[String] {
        self.synsets.get(synset).map_or(&[], |s| s.lemmas.as_slice())
    }

    /// Every synset above `synset` (its hypernyms, theirs, and so on), nearest first.
    pub fn ancestors(&self, synset: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        let mut frontier = vec![synset];
        while !frontier.is_empty() {
            let mut next = Vec::new();
            for s in frontier {
                for &h in &self.synsets[s].hypernyms {
                    if seen.insert(h) {
                        out.push(h);
                        next.push(h);
                    }
                }
            }
            frontier = next;
        }
        out
    }

    /// Whether some common sense of the noun `word` is a kind of some sense of the noun
    /// `class` ("dog" is an "animal"). A word is not a kind of itself.
    pub fn is_a(&self, word: &str, class: &str) -> bool {
        let classes = self.senses(class, Pos::Noun);
        if classes.is_empty() {
            return false;
        }
        self.senses(word, Pos::Noun)
            .into_iter()
            .take(SENSES_COMPARED)
            .any(|s| self.ancestors(s).iter().any(|a| classes.contains(a)))
    }

    /// The more general words for the most common sense of the noun `word`, nearest first
    /// ("dog" -> "canine", "domestic animal", ...).
    pub fn kinds_of(&self, word: &str) -> Vec<String> {
        let Some(&s) = self.senses(word, Pos::Noun).first() else { return Vec::new() };
        self.ancestors(s).into_iter().filter_map(|a| self.synsets[a].lemmas.first().cloned()).collect()
    }

    /// The sense of `word` as `pos` that best fits the `context` words: the one whose words,
    /// and its hypernyms' words, share most with the context. Ties, and no overlap at all,
    /// go to the most common sense. None when WordNet does not know the word as `pos`.
    pub fn disambiguate(&self, word: &str, pos: Pos, context: &[String]) -> Option<usize> {
        let senses = self.senses(word, pos);
        let bases = self.base_forms(word, pos);
        let context: BTreeSet<String> = context
            .iter()
            .flat_map(|w| {
                let mut forms: Vec<String> = Pos::ALL.into_iter().flat_map(|p| self.base_forms(w, p)).collect();
                forms.push(w.to_lowercase());
                forms
            })
            .filter(|w| !bases.contains(w))
            .collect();
        let overlap = |s: usize| {
            let mut words: BTreeSet<&str> = self.synsets[s].lemmas.iter().map(String::as_str).collect();
            for a in self.ancestors(s).into_iter().take(4) {
                words.extend(self.synsets[a].lemmas.iter().map(String::as_str));
            }
            words.iter().filter(|w| context.contains(**w)).count()
        };
        let mut best: Option<(usize, usize)> = None;
        for &s in &senses {
            let o = overlap(s);
            if best.is_none_or(|(_, bo)| o > bo) {
                best = Some((s, o));
            }
        }
        best.map(|(s, _)| s)
    }

    /// The synset with WordNet id `id` (`v01410223`).
    pub fn synset(&self, id: &str) -> Option<&Synset> {
        self.synsets.iter().find(|s| s.id == id)
    }
}
