//! Open-ended conversation: understanding what people say beyond fixed patterns, and replying
//! in sentences composed for the occasion, without a language model.
//!
//! The rest of Sigma's language layer understands utterances of known shapes: commands
//! ([`crate::language`], [`crate::rephrase`]), facts and rules it can reason over
//! ([`crate::told`]), and questions its knowledge bases answer. Everything else got "I didn't
//! understand that". This module sits in front of them and adds what a conversation needs:
//!
//! * **An open reader.** Any sentence is read into clauses: a subject, a verb group (tense,
//!   modal, negation, passive), objects (two for "gave Alice a book"), a complement after
//!   "be", prepositional phrases, time expressions ("last summer"), manner adverbs, a reason
//!   ("because the boss was sick", "so …"), and what a thought or a want is about ("I think
//!   that …", "Mary wants to visit Rome"). It reads by word classes from WordNet
//!   ([`crate::wordnet`]) and English's closed classes, so a sentence nobody wrote a pattern
//!   for still becomes structure. What cannot be placed is skipped, not fatal.
//! * **A memory of what was said.** Each statement's clauses are kept ([`MAX_SAID`]), on top
//!   of what [`crate::told`] makes of it for deduction. Questions are read the same way, with a
//!   gap where the answer goes (who, what, whom, where, when, why, how, which preposition),
//!   and matched against the clauses: verbs and nouns match through WordNet's shared senses
//!   ("purchased" answers "bought"), and every argument the question names must be there.
//! * **Discourse.** Pronouns are resolved against what the conversation has been about
//!   ("Mary went to Paris." / "Who did she go with?"); "what about Bob?" and "and Carol?" ask
//!   the last question again about someone else; "why?" asks for the reason behind the last
//!   answer; and when Sigma asks something ("What is a quokka?"), the next reply is read as
//!   the answer ("a small marsupial" becomes "A quokka is a small marsupial.").
//! * **Composed replies.** Answers are the remembered clauses said back from Sigma's side
//!   ("I like coffee" comes back as "You like coffee"), with "Yes"/"No"/"Because …" where the
//!   question asks for it. When Sigma does not know, it says exactly what it does not know
//!   ("I don't know where Mary went.", built from the question by undoing its inversion and
//!   do-support), what it does know about the same things, and asks about a word it has never
//!   seen. Greetings, thanks, feelings and opinions get replies of their own.
//!
//! [`crate::SigmaEngine::converse`] runs the whole exchange for hosts that only pass text
//! (the Telegram bot); the app uses the parts ([`crate::SigmaEngine::resolve_in_conversation`]
//! and friends) around its own command and web handling.

use crate::wordnet::{wordnet, Pos};
use std::collections::{BTreeMap, VecDeque};

mod rich;
pub use rich::{read_rich, Ambiguity};

/// Most statements kept in the memory of what was said.
pub const MAX_SAID: usize = 2000;
/// Longest utterance read (characters).
pub const MAX_UTTERANCE: usize = 1000;
/// Entities kept in the discourse focus.
const MAX_FOCUS: usize = 12;
/// Turns kept.
const MAX_TURNS: usize = 16;
/// Two content words match when WordNet scores them at least this.
const SAME: f32 = 0.8;

// ---------------------------------------------------------------------------------------
// Words

const DETS: &[&str] = &[
    "the", "a", "an", "this", "that", "these", "those", "some", "any", "every", "each", "all", "no", "another", "both",
    "many", "much", "few", "several", "most", "other",
];
const POSSESSIVES: &[(&str, &str)] = &[
    ("my", "@user"),
    ("your", "@sigma"),
    ("his", "his"),
    ("her", "her"),
    ("its", "its"),
    ("our", "our"),
    ("their", "their"),
];
const PRONOUNS: &[&str] = &[
    "i",
    "me",
    "myself",
    "you",
    "yourself",
    "he",
    "him",
    "himself",
    "she",
    "her",
    "herself",
    "it",
    "itself",
    "we",
    "us",
    "they",
    "them",
    "themselves",
    "someone",
    "somebody",
    "something",
    "everyone",
    "everybody",
    "everything",
    "nobody",
    "nothing",
    "anyone",
    "anything",
    "this",
    "that",
    "mine",
    "yours",
];
const BE: &[&str] = &["am", "is", "are", "was", "were", "be", "been", "being"];
const HAVE: &[&str] = &["have", "has", "had", "having"];
const DO: &[&str] = &["do", "does", "did"];
const MODALS: &[&str] = &["can", "could", "will", "would", "shall", "should", "may", "might", "must"];
const NEG: &[&str] = &["not", "never"];
const PREPS: &[&str] = &[
    "in", "on", "at", "to", "from", "with", "without", "by", "for", "of", "about", "into", "onto", "under", "over",
    "behind", "near", "between", "among", "through", "across", "around", "after", "before", "during", "since", "until",
    "inside", "outside", "beside", "towards", "toward", "along", "above", "below", "against", "past", "via", "per",
    "within", "upon", "off",
];
const LOCATION: &[&str] = &[
    "in", "at", "on", "near", "inside", "outside", "under", "behind", "beside", "between", "above", "below", "to",
    "into", "from", "across", "around", "along", "through", "over",
];
const TIME_PREPS: &[&str] = &["in", "on", "at", "during", "after", "before", "since", "until", "by"];
const TIME_WORDS: &[&str] = &[
    "yesterday",
    "today",
    "tomorrow",
    "tonight",
    "now",
    "recently",
    "soon",
    "later",
    "earlier",
    "already",
    "once",
    "twice",
    "ago",
    "lately",
    "nowadays",
];
const TIME_NOUNS: &[&str] = &[
    "morning",
    "afternoon",
    "evening",
    "night",
    "day",
    "week",
    "weekend",
    "month",
    "year",
    "summer",
    "winter",
    "spring",
    "autumn",
    "fall",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "time",
    "hour",
    "minute",
    "century",
    "decade",
    "christmas",
    "birthday",
    "holiday",
    "holidays",
];
const TIME_LEAD: &[&str] = &["last", "next", "this", "every", "each", "that", "one"];
/// Words that link two clauses, and what the second is to the first.
const LINKS: &[(&str, Link)] = &[
    ("because", Link::Because),
    ("since", Link::Because),
    ("so", Link::So),
    ("therefore", Link::So),
    ("but", Link::And),
    ("although", Link::And),
    ("though", Link::And),
    ("while", Link::When),
    ("whereas", Link::And),
    ("and", Link::And),
    ("when", Link::When),
    ("whenever", Link::When),
    ("after", Link::When),
    ("before", Link::When),
    ("until", Link::When),
    ("if", Link::If),
];
const WH: &[&str] = &["who", "whom", "what", "which", "where", "when", "why", "how", "whose"];
/// Verbs whose object is a clause: "I think (that) …".
const ATTITUDE: &[&str] = &[
    "think", "believe", "know", "say", "guess", "feel", "hope", "suppose", "hear", "expect", "doubt", "realize",
    "remember", "forget", "suspect", "imagine", "wish", "claim", "tell", "learn", "notice", "fear", "worry",
];
const PARTICLES: &[&str] = &["up", "off", "out", "down", "away", "back", "on"];
/// Words that only soften or stress ("really", "just").
const FILLER: &[&str] = &[
    "really",
    "just",
    "actually",
    "also",
    "too",
    "very",
    "so",
    "quite",
    "pretty",
    "basically",
    "honestly",
    "literally",
    "definitely",
    "certainly",
    "probably",
    "maybe",
    "perhaps",
    "even",
    "still",
    "only",
    "always",
    "usually",
    "often",
    "sometimes",
    "rarely",
    "please",
    "well",
    "oh",
    "um",
    "uh",
    "hmm",
    "anyway",
    "then",
];
const MANNER_SKIP: &[&str] = &["not", "never", "also", "too", "really", "just", "very", "so"];

/// Feelings people tell Sigma, by valence.
const GOOD_FEELINGS: &[&str] = &[
    "happy",
    "glad",
    "great",
    "good",
    "fine",
    "excited",
    "proud",
    "relaxed",
    "calm",
    "cheerful",
    "delighted",
    "grateful",
    "thankful",
    "joyful",
    "content",
    "hopeful",
    "pleased",
    "thrilled",
    "well",
    "amazing",
    "awesome",
    "wonderful",
    "fantastic",
    "optimistic",
    "confident",
    "rested",
    "better",
    "energetic",
    "relieved",
];
const BAD_FEELINGS: &[&str] = &[
    "sad",
    "tired",
    "angry",
    "upset",
    "bored",
    "sick",
    "ill",
    "stressed",
    "worried",
    "anxious",
    "lonely",
    "depressed",
    "unhappy",
    "exhausted",
    "frustrated",
    "scared",
    "afraid",
    "nervous",
    "annoyed",
    "hungry",
    "sleepy",
    "confused",
    "lost",
    "hurt",
    "miserable",
    "terrible",
    "awful",
    "desperate",
    "bad",
    "down",
    "overwhelmed",
    "disappointed",
    "jealous",
    "ashamed",
    "embarrassed",
    "cold",
    "thirsty",
    "busy",
    "sore",
    "worse",
];
/// Verbs of liking, by valence.
const LIKING: &[(&str, i8)] = &[
    ("like", 1),
    ("love", 1),
    ("enjoy", 1),
    ("adore", 1),
    ("prefer", 1),
    ("hate", -1),
    ("dislike", -1),
    ("detest", -1),
];

/// English verbs whose past or participle is not `-ed`: base, past, participle.
const IRREGULAR: &[(&str, &str, &str)] = &[
    ("be", "was", "been"),
    ("have", "had", "had"),
    ("do", "did", "done"),
    ("go", "went", "gone"),
    ("get", "got", "gotten"),
    ("make", "made", "made"),
    ("say", "said", "said"),
    ("see", "saw", "seen"),
    ("know", "knew", "known"),
    ("take", "took", "taken"),
    ("come", "came", "come"),
    ("think", "thought", "thought"),
    ("give", "gave", "given"),
    ("find", "found", "found"),
    ("tell", "told", "told"),
    ("become", "became", "become"),
    ("leave", "left", "left"),
    ("feel", "felt", "felt"),
    ("bring", "brought", "brought"),
    ("begin", "began", "begun"),
    ("keep", "kept", "kept"),
    ("hold", "held", "held"),
    ("write", "wrote", "written"),
    ("stand", "stood", "stood"),
    ("hear", "heard", "heard"),
    ("let", "let", "let"),
    ("mean", "meant", "meant"),
    ("set", "set", "set"),
    ("meet", "met", "met"),
    ("run", "ran", "run"),
    ("pay", "paid", "paid"),
    ("sit", "sat", "sat"),
    ("speak", "spoke", "spoken"),
    ("lie", "lay", "lain"),
    ("lead", "led", "led"),
    ("read", "read", "read"),
    ("grow", "grew", "grown"),
    ("lose", "lost", "lost"),
    ("fall", "fell", "fallen"),
    ("send", "sent", "sent"),
    ("build", "built", "built"),
    ("understand", "understood", "understood"),
    ("draw", "drew", "drawn"),
    ("break", "broke", "broken"),
    ("spend", "spent", "spent"),
    ("cut", "cut", "cut"),
    ("rise", "rose", "risen"),
    ("drive", "drove", "driven"),
    ("buy", "bought", "bought"),
    ("wear", "wore", "worn"),
    ("choose", "chose", "chosen"),
    ("seek", "sought", "sought"),
    ("throw", "threw", "thrown"),
    ("catch", "caught", "caught"),
    ("deal", "dealt", "dealt"),
    ("win", "won", "won"),
    ("forget", "forgot", "forgotten"),
    ("sell", "sold", "sold"),
    ("fight", "fought", "fought"),
    ("teach", "taught", "taught"),
    ("eat", "ate", "eaten"),
    ("drink", "drank", "drunk"),
    ("sing", "sang", "sung"),
    ("swim", "swam", "swum"),
    ("fly", "flew", "flown"),
    ("sleep", "slept", "slept"),
    ("put", "put", "put"),
    ("hit", "hit", "hit"),
    ("hurt", "hurt", "hurt"),
    ("shut", "shut", "shut"),
    ("cost", "cost", "cost"),
    ("feed", "fed", "fed"),
    ("bite", "bit", "bitten"),
    ("hide", "hid", "hidden"),
    ("ride", "rode", "ridden"),
    ("ring", "rang", "rung"),
    ("shake", "shook", "shaken"),
    ("steal", "stole", "stolen"),
    ("strike", "struck", "struck"),
    ("swear", "swore", "sworn"),
    ("tear", "tore", "torn"),
    ("wake", "woke", "woken"),
    ("blow", "blew", "blown"),
    ("freeze", "froze", "frozen"),
    ("lend", "lent", "lent"),
    ("light", "lit", "lit"),
    ("shoot", "shot", "shot"),
    ("bend", "bent", "bent"),
    ("bind", "bound", "bound"),
    ("dig", "dug", "dug"),
    ("hang", "hung", "hung"),
    ("slide", "slid", "slid"),
    ("spin", "spun", "spun"),
    ("stick", "stuck", "stuck"),
    ("sting", "stung", "stung"),
    ("swing", "swung", "swung"),
    ("forgive", "forgave", "forgiven"),
    ("arise", "arose", "arisen"),
    ("show", "showed", "shown"),
];

fn is(set: &[&str], w: &str) -> bool {
    set.contains(&w)
}

fn link_of(w: &str) -> Option<Link> {
    LINKS.iter().find(|(x, _)| *x == w).map(|(_, l)| *l)
}

fn possessive(w: &str) -> Option<&'static str> {
    POSSESSIVES.iter().find(|(x, _)| *x == w).map(|(_, o)| *o)
}

fn closed(w: &str) -> bool {
    [DETS, PRONOUNS, BE, HAVE, DO, MODALS, NEG, PREPS, WH, TIME_WORDS, &["and", "or", "but", "because", "so", "to"]]
        .iter()
        .any(|s| s.contains(&w))
        || possessive(w).is_some()
}

fn verb_base(w: &str) -> Option<String> {
    if is(BE, w) {
        return Some("be".into());
    }
    if is(HAVE, w) {
        return Some("have".into());
    }
    if is(DO, w) {
        return Some("do".into());
    }
    if let Some(&(b, _, _)) = IRREGULAR.iter().find(|(_, p, pp)| *p == w || *pp == w) {
        return Some(b.to_string());
    }
    if closed(w) {
        return None;
    }
    wordnet().lemma(w, Pos::Verb)
}

fn can_be_verb(w: &str) -> bool {
    verb_base(w).is_some()
}

/// A verb form that is not the base: "likes", "gave", "lived", "taken".
fn marked_verb(w: &str) -> bool {
    !is(BE, w)
        && verb_base(w).is_some_and(|b| b != w)
        && (w.ends_with('s') || w.ends_with("ed") || IRREGULAR.iter().any(|(_, p, pp)| *p == w || *pp == w))
}

fn past_or_participle(w: &str) -> bool {
    w.ends_with("ed") || IRREGULAR.iter().any(|(b, p, pp)| (*p == w || *pp == w) && *b != w)
}

fn noun_lemma(w: &str) -> String {
    let wn = wordnet();
    wn.lemma(w, Pos::Noun).or_else(|| wn.lemma(w, Pos::Adjective)).unwrap_or_else(|| w.to_string())
}

fn known(w: &str) -> bool {
    !wordnet().parts_of_speech(w).is_empty() || closed(w)
}

fn adverb_like(w: &str) -> bool {
    let pos = wordnet().parts_of_speech(w);
    (w.ends_with("ly") && w.len() > 4 && pos.is_empty()) || (!pos.is_empty() && pos.iter().all(|p| *p == Pos::Adverb))
}

fn is_number(w: &str) -> bool {
    !w.is_empty() && w.chars().all(|c| c.is_ascii_digit())
}

/// The third person singular present of a verb: "go" -> "goes".
pub fn third_person(base: &str) -> String {
    match base {
        "be" => return "is".into(),
        "have" => return "has".into(),
        "do" => return "does".into(),
        "go" => return "goes".into(),
        _ => {}
    }
    let (first, rest) = base.split_once(' ').map_or((base, ""), |(a, b)| (a, b));
    let inflected =
        if first.ends_with('y') && !first.ends_with("ay") && !first.ends_with("ey") && !first.ends_with("oy") {
            format!("{}ies", &first[..first.len() - 1])
        } else if ["s", "sh", "ch", "x", "z", "o"].iter().any(|e| first.ends_with(e)) {
            format!("{first}es")
        } else {
            format!("{first}s")
        };
    if rest.is_empty() {
        inflected
    } else {
        format!("{inflected} {rest}")
    }
}

/// The simple past of a verb: "give" -> "gave", "live" -> "lived".
pub fn past_tense(base: &str) -> String {
    let (first, rest) = base.split_once(' ').map_or((base, ""), |(a, b)| (a, b));
    let inflected = if let Some(&(_, p, _)) = IRREGULAR.iter().find(|(b, _, _)| *b == first) {
        p.to_string()
    } else if first.ends_with('e') {
        format!("{first}d")
    } else if first.ends_with('y') && !first.ends_with("ay") && !first.ends_with("ey") && !first.ends_with("oy") {
        format!("{}ied", &first[..first.len() - 1])
    } else {
        format!("{first}ed")
    };
    if rest.is_empty() {
        inflected
    } else {
        format!("{inflected} {rest}")
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

fn article(word: &str) -> &'static str {
    match word.chars().next() {
        Some('a' | 'e' | 'i' | 'o' | 'u') if !word.starts_with("uni") && !word.starts_with("use") => "an",
        _ => "a",
    }
}

fn sentence(s: &str) -> String {
    let s = s.trim();
    let s = capitalize(s);
    if s.ends_with(['.', '!', '?']) {
        s
    } else {
        format!("{s}.")
    }
}

// ---------------------------------------------------------------------------------------
// Tokens

#[derive(Clone, Debug, PartialEq)]
struct Tok {
    text: String,
    low: String,
    cap: bool,
}

impl Tok {
    fn new(text: &str) -> Self {
        Tok {
            text: text.to_string(),
            low: text.to_lowercase(),
            cap: text.chars().next().is_some_and(char::is_uppercase),
        }
    }
}

/// Words, with contractions undone and possessive `'s` kept as its own token. Commas are
/// kept; other punctuation is dropped.
fn tokenize(text: &str) -> Vec<Tok> {
    let text: String = text.chars().take(MAX_UTTERANCE).collect();
    let text = text.replace(['’', '‘'], "'");
    let mut out: Vec<Tok> = Vec::new();
    for raw in text.split_whitespace() {
        // Dashes and brackets set an aside off, as commas do.
        if is(&["-", "--", "–", "—"], raw) {
            if !out.is_empty() && out.last().is_some_and(|x| x.text != ",") {
                out.push(Tok::new(","));
            }
            continue;
        }
        if raw.starts_with('(') && out.last().is_some_and(|x| x.text != ",") {
            out.push(Tok::new(","));
        }
        let comma = raw.trim_end_matches(['.', '!', '?', '"']).ends_with([',', ';', ':', ')']);
        let w = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-').trim_matches('\'');
        if w.is_empty() {
            if comma && !out.is_empty() {
                out.push(Tok::new(","));
            }
            continue;
        }
        let low = w.to_lowercase();
        let parts: Vec<String> = match low.as_str() {
            "can't" | "cannot" => vec!["can".into(), "not".into()],
            "won't" => vec!["will".into(), "not".into()],
            "shan't" => vec!["shall".into(), "not".into()],
            "ain't" => vec!["is".into(), "not".into()],
            "let's" => vec!["let".into(), "us".into()],
            "i'm" => vec![w[..1].to_string(), "am".into()],
            _ if low.ends_with("n't") => vec![w[..w.len() - 3].to_string(), "not".into()],
            _ if low.ends_with("'re") => vec![w[..w.len() - 3].to_string(), "are".into()],
            _ if low.ends_with("'ve") => vec![w[..w.len() - 3].to_string(), "have".into()],
            _ if low.ends_with("'ll") => vec![w[..w.len() - 3].to_string(), "will".into()],
            _ if low.ends_with("'d") => vec![w[..w.len() - 2].to_string(), "would".into()],
            _ if low.ends_with("'s") => {
                let stem = &w[..w.len() - 2];
                let s = stem.to_lowercase();
                if is(&["it", "he", "she", "that", "what", "who", "where", "there", "here", "how", "when", "why"], &s) {
                    vec![stem.to_string(), "is".into()]
                } else {
                    vec![stem.to_string(), "'s".into()]
                }
            }
            _ if low.ends_with("s'") => vec![w.trim_end_matches('\'').to_string(), "'s".into()],
            _ => vec![w.to_string()],
        };
        out.extend(parts.into_iter().filter(|p| !p.is_empty()).map(|p| Tok::new(&p)));
        if comma {
            out.push(Tok::new(","));
        }
    }
    out
}

fn join(t: &[Tok]) -> String {
    let mut s = String::new();
    for (k, x) in t.iter().enumerate() {
        if k > 0 && x.text != "," && x.text != "'s" && !(x.low == "not" && t[k - 1].low == "can") {
            s.push(' ');
        }
        s.push_str(&x.text);
    }
    s.replace("can not", "cannot")
}

// ---------------------------------------------------------------------------------------
// Reading

/// How a clause relates to the one it is linked to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Link {
    And,
    /// The second clause is the reason for the first.
    Because,
    /// The first clause is the reason for the second.
    So,
    When,
    If,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tense {
    Past,
    Present,
    Future,
}

/// A noun phrase (or an adjective phrase after "be").
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Phrase {
    /// As it was said.
    pub text: String,
    /// The head's base form, lower case. `@user` for "I", `@sigma` for "you".
    pub head: String,
    /// Base forms of the other content words, owners (`@user` for "my") included.
    pub mods: Vec<String>,
    pub name: bool,
    pub plural: bool,
    pub pronoun: bool,
    /// An adjective phrase rather than a noun phrase.
    pub adjective: bool,
}

/// One clause of a sentence.
#[derive(Clone, Debug, PartialEq)]
pub struct Clause {
    /// The clause as it was said.
    pub text: String,
    pub subject: Option<Phrase>,
    /// The main verb's base form; "be" for a copula.
    pub verb: String,
    pub tense: Tense,
    pub modal: Option<String>,
    pub neg: bool,
    pub passive: bool,
    pub objects: Vec<Phrase>,
    /// After "be": what the subject is.
    pub complement: Option<Phrase>,
    pub preps: Vec<(String, Phrase)>,
    /// Time expressions, as said.
    pub when: Vec<String>,
    /// Manner adverbs.
    pub manner: Vec<String>,
    /// Why it is so, as said ("because the boss was sick", "because of the rain").
    pub because: Option<Box<Clause>>,
    /// What a thought or a want is about ("I think that …", "wants to visit Rome").
    pub content: Option<Box<Clause>>,
}

impl Clause {
    fn new(text: String, verb: String) -> Self {
        Clause {
            text,
            subject: None,
            verb,
            tense: Tense::Present,
            modal: None,
            neg: false,
            passive: false,
            objects: Vec::new(),
            complement: None,
            preps: Vec::new(),
            when: Vec::new(),
            manner: Vec::new(),
            because: None,
            content: None,
        }
    }

    /// Every phrase the clause names (subject first).
    fn phrases(&self) -> Vec<&Phrase> {
        let mut out: Vec<&Phrase> = self.subject.iter().collect();
        out.extend(&self.objects);
        out.extend(self.complement.iter().filter(|c| !c.adjective));
        out.extend(self.preps.iter().map(|(_, p)| p));
        out
    }
}

/// What a question asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gap {
    /// Yes or no.
    Polar,
    Subject,
    Object,
    /// What the subject is ("what is a quokka?", "who is Bob?").
    Complement,
    /// The object of this preposition ("who did Mary go with?").
    Prep(String),
    Where,
    When,
    Why,
    How,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub clause: Clause,
    pub gap: Gap,
    /// The question word ("who", "what", …), empty for a polar question.
    pub wh: String,
    /// The noun after "which"/"what" ("which city …").
    pub kind: Option<String>,
}

struct Reader<'a> {
    t: &'a [Tok],
}

impl<'a> Reader<'a> {
    fn low(&self, i: usize) -> &'a str {
        self.t.get(i).map_or("", |x| x.low.as_str())
    }

    /// Whether position `i` could start a noun phrase.
    fn np_start(&self, i: usize) -> bool {
        let w = self.low(i);
        if w.is_empty() || w == "," || link_of(w).is_some() && w != "that" {
            return false;
        }
        is(DETS, w)
            || possessive(w).is_some()
            || is(PRONOUNS, w)
            || is_number(w)
            || self.t[i].cap
            || (!closed(w)
                && (wordnet().lemma(w, Pos::Noun).is_some()
                    || wordnet().lemma(w, Pos::Adjective).is_some()
                    || !known(w)))
    }

    /// A noun phrase from `i`: `(phrase, end)`. In subject position (`subject`), a word that
    /// could be a verb ends it when something that could follow a verb comes after it.
    fn np(&self, start: usize, subject: bool) -> Option<(Phrase, usize)> {
        let t = self.t;
        let mut i = start;
        let w = self.low(i);
        if w.is_empty() {
            return None;
        }
        // Pronouns ("her" may be a possessive: "her sister").
        if is(PRONOUNS, w) && !(w == "her" && self.np_continues(i + 1)) && !(w == "that" || w == "this") {
            let head = match w {
                "i" | "me" | "myself" | "mine" => "@user".to_string(),
                "you" | "yourself" | "yours" => "@sigma".to_string(),
                _ => w.to_string(),
            };
            let plural = is(&["we", "us", "they", "them", "themselves"], w);
            return Some((
                Phrase { text: t[i].text.clone(), head, pronoun: true, plural, ..Default::default() },
                i + 1,
            ));
        }
        if (w == "that" || w == "this") && !self.np_continues(i + 1) {
            return Some((
                Phrase { text: t[i].text.clone(), head: w.to_string(), pronoun: true, ..Default::default() },
                i + 1,
            ));
        }
        let mut mods: Vec<String> = Vec::new();
        if let Some(o) = possessive(w) {
            mods.push(o.to_string());
            i += 1;
        } else if is(DETS, w) {
            if !is(&["the", "a", "an"], w) {
                mods.push(w.to_string());
            }
            i += 1;
        }
        let mut words: Vec<usize> = Vec::new();
        let mut name = false;
        while i < t.len() {
            let x = &t[i];
            let w = x.low.as_str();
            if w == "," || (closed(w) && !is_number(w)) {
                break;
            }
            if !words.is_empty() && (is(TIME_WORDS, w) || adverb_like(w) && !x.cap) {
                break;
            }
            // "a red car last week": the time is not part of the car.
            if !words.is_empty() && is(TIME_LEAD, w) && is(TIME_NOUNS, self.low(i + 1)) {
                break;
            }
            // A capitalized word after a common noun starts a new phrase ("gave Alice a book"
            // is two, but "New York" is one).
            if !words.is_empty() && x.cap != t[*words.last().unwrap()].cap && !subject && x.cap {
                break;
            }
            if !words.is_empty() && t[*words.last().unwrap()].cap && !x.cap && !subject && !is_number(w) {
                // "Alice a book" ended at "a"; "Alice book" is unusual: stop at a lower-case
                // word after a name when it could start a new phrase.
                if wordnet().lemma(w, Pos::Adjective).is_some() || self.np_start(i) {
                    break;
                }
            }
            if !words.is_empty() && subject && can_be_verb(w) && !x.cap {
                let next = self.low(i + 1);
                let verbish = marked_verb(w) || is(&["to"], next);
                let after_ok = next.is_empty()
                    || is(DETS, next)
                    || possessive(next).is_some()
                    || is(PRONOUNS, next)
                    || is(PREPS, next)
                    || next == ","
                    || is(TIME_WORDS, next)
                    || is(PARTICLES, next)
                    || self.t.get(i + 1).is_some_and(|n| n.cap)
                    || is_number(next)
                    || link_of(next).is_some()
                    || adverb_like(next);
                let aux_next = is(BE, next) || is(HAVE, next) || is(DO, next) || is(MODALS, next);
                if (verbish || after_ok) && !aux_next {
                    break;
                }
            }
            if !words.is_empty()
                && !subject
                && can_be_verb(w)
                && marked_verb(w)
                && wordnet().lemma(w, Pos::Noun).is_none()
            {
                break;
            }
            if !x.cap
                && !is_number(w)
                && known(w)
                && wordnet().lemma(w, Pos::Noun).is_none()
                && wordnet().lemma(w, Pos::Adjective).is_none()
            {
                // A known word that is neither noun nor adjective (a verb, an adverb). The
                // shipped WordNet may lack a word's noun sense ("jazz"): after a determiner, or
                // as an object, an unmarked word still names a thing.
                let as_noun = words.is_empty() && !marked_verb(w) && !adverb_like(w) && (i > start || !subject);
                if !as_noun {
                    if words.is_empty() {
                        return None;
                    }
                    break;
                }
            }
            name |= x.cap && i > 0;
            words.push(i);
            i += 1;
            // "Mary's sister": the owner becomes a modifier.
            if self.low(i) == "'s" {
                let owner: Vec<String> = words.iter().map(|&k| t[k].low.clone()).collect();
                mods.push(owner.join(" "));
                words.clear();
                name = false;
                i += 1;
            }
        }
        if words.is_empty() {
            return None;
        }
        let last = *words.last().unwrap();
        let head_word = &t[last].low;
        let lemma = if t[last].cap || is_number(head_word) { head_word.clone() } else { noun_lemma(head_word) };
        // A name is said whole ("New York"): its words together are the head.
        let head = if name && words.iter().all(|&k| t[k].cap) {
            words.iter().map(|&k| t[k].low.clone()).collect::<Vec<_>>().join(" ")
        } else {
            for &k in &words[..words.len() - 1] {
                mods.push(noun_lemma(&t[k].low));
            }
            lemma.clone()
        };
        let plural = !name && head_word != &lemma && head_word.ends_with('s');
        let mut end = i;
        let mut text_end = i;
        // "the capital of France": the "of" phrase belongs to the noun.
        if self.low(end) == "of" && !is(&["@user", "@sigma"], head.as_str()) {
            if let Some((of, e)) = self.np(end + 1, subject) {
                mods.push(of.head.clone());
                mods.extend(of.mods);
                end = e;
                text_end = e;
            }
        }
        let adjective = words.len() == 1
            && !name
            && wordnet().lemma(head_word, Pos::Adjective).is_some()
            && wordnet().lemma(head_word, Pos::Noun).is_none();
        Some((
            Phrase {
                text: join(&t[start..text_end]),
                head,
                mods,
                name: name && words.iter().all(|&k| t[k].cap),
                plural,
                pronoun: false,
                adjective,
            },
            end,
        ))
    }

    /// Whether a noun phrase's words go on at `i` ("her" + "sister").
    fn np_continues(&self, i: usize) -> bool {
        let w = self.low(i);
        !w.is_empty()
            && !closed(w)
            && w != ","
            && (self.t[i].cap
                || wordnet().lemma(w, Pos::Noun).is_some()
                || wordnet().lemma(w, Pos::Adjective).is_some()
                || !known(w))
            && !(marked_verb(w) && wordnet().lemma(w, Pos::Noun).is_none())
    }

    /// A time expression at `i`: `(text, end)`.
    fn time(&self, i: usize) -> Option<(String, usize)> {
        let w = self.low(i);
        if is(TIME_WORDS, w) {
            return Some((self.t[i].text.clone(), i + 1));
        }
        if is(TIME_LEAD, w) && is(TIME_NOUNS, self.low(i + 1)) {
            return Some((join(&self.t[i..i + 2]), i + 2));
        }
        // "two days ago", "a week ago".
        if (is_number(w) || is(&["a", "an", "one", "two", "three", "four", "five", "six", "ten", "few"], w))
            && is(TIME_NOUNS, &noun_lemma(self.low(i + 1)))
            && self.low(i + 2) == "ago"
        {
            return Some((join(&self.t[i..i + 3]), i + 3));
        }
        None
    }

    /// Whether the phrase after a time preposition is a time ("in 2009", "on Monday").
    fn is_time_phrase(p: &Phrase) -> bool {
        is_number(&p.head) || is(TIME_NOUNS, &p.head) || p.mods.iter().any(|m| is(TIME_NOUNS, m))
    }

    /// Reads the clause in `t` (no linking words). `gap_subject`: the subject is the
    /// question's gap, and the verb group comes first.
    fn clause(&self, gap_subject: bool) -> Option<Clause> {
        let t = self.t;
        let mut i = 0;
        while i < t.len() && (is(FILLER, self.low(i)) || self.low(i) == ",") {
            i += 1;
        }
        let subject = if gap_subject {
            None
        } else {
            let (s, e) = self.np(i, true)?;
            i = e;
            Some(s)
        };
        while i < t.len()
            && (is(FILLER, self.low(i)) && !is(BE, self.low(i)) || self.low(i) == ",")
            && !is(NEG, self.low(i))
        {
            i += 1;
        }
        let mut c = Clause::new(join(t), String::new());
        c.subject = subject;
        // The verb group: auxiliaries, negation, adverbs, then the main verb.
        let mut auxes: Vec<String> = Vec::new();
        let mut verb: Option<(String, String)> = None;
        while i < t.len() {
            let w = self.low(i);
            if is(NEG, w) {
                c.neg = true;
                i += 1;
            } else if is(MODALS, w) || is(BE, w) || is(HAVE, w) || is(DO, w) {
                auxes.push(w.to_string());
                i += 1;
            } else if w == "going" && self.low(i + 1) == "to" && auxes.iter().any(|a| is(BE, a)) {
                auxes.push("will".into());
                i += 2;
            } else if w == "used" && self.low(i + 1) == "to" {
                auxes.push("did".into());
                i += 2;
            } else if (is(FILLER, w) || adverb_like(w)) && !can_be_verb(w) {
                if !is(MANNER_SKIP, w) && adverb_like(w) {
                    c.manner.push(w.to_string());
                }
                i += 1;
            } else if let Some(b) = verb_base(w).filter(|_| !t[i].cap || i == 0) {
                verb = Some((b, w.to_string()));
                i += 1;
                break;
            } else {
                break;
            }
        }
        let (lemma, form) = match verb {
            Some(v) => v,
            None => {
                // "is", "has", "does" alone: the last auxiliary is the main verb.
                let last = auxes.pop()?;
                let b = verb_base(&last).unwrap_or(last.clone());
                (b, last)
            }
        };
        // Tense, modal and voice from the auxiliaries.
        for a in &auxes {
            match a.as_str() {
                "will" | "shall" => c.tense = Tense::Future,
                "was" | "were" | "did" | "had" => c.tense = Tense::Past,
                m if is(MODALS, m) => c.modal = Some(m.to_string()),
                _ => {}
            }
        }
        if auxes.is_empty()
            && (is(&["was", "were", "did", "had"], form.as_str()) || (form != lemma && past_or_participle(&form)))
        {
            c.tense = Tense::Past;
        }
        if auxes.iter().any(|a| is(&["would", "could", "might", "should", "must", "may", "can"], a)) {
            c.modal = auxes.iter().find(|a| is(MODALS, a)).cloned();
        }
        let be_last = auxes.last().is_some_and(|a| is(BE, a));
        if be_last && lemma != "be" && wordnet().has(&form, Pos::Adjective) && self.low(i) != "by" {
            // "I am tired", "the door was closed": a state, said with "be".
            c.verb = "be".into();
            c.complement = Some(Phrase {
                text: self.t[i - 1].text.clone(),
                head: form.clone(),
                adjective: true,
                ..Default::default()
            });
            if auxes.iter().any(|a| a == "was" || a == "were") {
                c.tense = Tense::Past;
            }
            return Some(self.rest(c, i));
        }
        if be_last && lemma != "be" && past_or_participle(&form) && !form.ends_with("ing") {
            c.passive = true;
            if auxes.iter().any(|a| a == "was" || a == "were") {
                c.tense = Tense::Past;
            }
        }
        // A particle ("give up", "turn off") when WordNet knows the phrasal verb.
        let mut lemma = lemma;
        if is(PARTICLES, self.low(i)) && wordnet().has(&format!("{lemma} {}", self.low(i)), Pos::Verb) {
            lemma = format!("{lemma} {}", self.low(i));
            i += 1;
        }
        c.verb = lemma.clone();
        // "I think (that) …", "she said …": the rest is what it is about.
        let attitude = is(ATTITUDE, &lemma) && !c.passive;
        if attitude {
            let mut j = i;
            if self.low(j) == "that" {
                j += 1;
            }
            // "tell Bob that …": the hearer first.
            let mut hearer = None;
            if lemma == "tell" && self.low(j) != "that" {
                if let Some((h, e)) = self.np(j, false) {
                    if self.low(e) == "that" {
                        hearer = Some(h);
                        j = e + 1;
                    }
                }
            }
            if j < t.len() && self.np_start(j) {
                let rest = Reader { t: &t[j..] };
                if let Some(inner) = rest.clause(false) {
                    if let Some(h) = hearer {
                        c.objects.push(h);
                    }
                    c.content = Some(Box::new(inner));
                    return Some(c);
                }
            }
        }
        // The complements.
        Some(self.rest(c, i))
    }

    /// The complements after the verb group, from `i`.
    fn rest(&self, mut c: Clause, mut i: usize) -> Clause {
        let t = self.t;
        while i < t.len() {
            let w = self.low(i);
            if w == "," || is(FILLER, w) && !is(PREPS, w) {
                i += 1;
                continue;
            }
            if is(NEG, w) {
                c.neg = true;
                i += 1;
                continue;
            }
            if let Some((time, e)) = self.time(i) {
                c.when.push(time);
                i = e;
                continue;
            }
            if w == "because" && self.low(i + 1) == "of" {
                if let Some((p, e)) = self.np(i + 2, false) {
                    let mut reason = Clause::new(format!("because of {}", p.text), String::new());
                    reason.objects.push(p);
                    c.because = Some(Box::new(reason));
                    i = e;
                    continue;
                }
            }
            if w == "to" && !self.low(i + 1).is_empty() && can_be_verb(self.low(i + 1)) && !self.np_start_strict(i + 1)
            {
                // "wants to visit Rome", "went to Paris to see the tower".
                let rest = Reader { t: &t[i + 1..] };
                if let Some(mut inner) = rest.clause(true) {
                    inner.subject = c.subject.clone();
                    inner.text = join(&t[i..]);
                    c.content = Some(Box::new(inner));
                    break;
                }
            }
            if is(PREPS, w) {
                if let Some((p, e)) = self.np(i + 1, false) {
                    if is(TIME_PREPS, w) && Self::is_time_phrase(&p) {
                        c.when.push(join(&t[i..e]));
                    } else if w == "by" && c.passive {
                        c.preps.push(("by".into(), p));
                    } else {
                        c.preps.push((w.to_string(), p));
                    }
                    i = e;
                    continue;
                }
                // A stranded preposition: what a question asks for.
                c.preps.push((w.to_string(), Phrase { head: "?".into(), ..Default::default() }));
                i += 1;
                continue;
            }
            if adverb_like(w) && !self.t[i].cap {
                if !is(MANNER_SKIP, w) {
                    c.manner.push(w.to_string());
                }
                i += 1;
                continue;
            }
            if c.verb == "be" && c.complement.is_none() {
                // "is happy", "is a dog", "is very tall", "was in Paris" (above).
                if let Some((p, e)) = self.np(i, false) {
                    c.complement = Some(p);
                    i = e;
                    continue;
                }
            }
            if c.objects.len() < 2 {
                if let Some((p, e)) = self.np(i, false) {
                    if e > i {
                        c.objects.push(p);
                        i = e;
                        continue;
                    }
                }
            }
            i += 1;
        }
        // "was cancelled by the boss": the subject is what it was done to.
        c
    }

    /// Past "and Alice" after a subject ("did Bob and Alice go …?"): a question about several
    /// is asked of the first; each was said to do it.
    fn also_named(&self, e: usize) -> usize {
        if self.low(e) == "and" {
            if let Some((p, e2)) = self.np(e + 1, true) {
                if !p.pronoun && e2 < self.t.len() {
                    return e2;
                }
            }
        }
        e
    }

    /// A noun phrase that cannot be a verb ("to Paris", not "to visit").
    fn np_start_strict(&self, i: usize) -> bool {
        let w = self.low(i);
        is(DETS, w) || possessive(w).is_some() || self.t.get(i).is_some_and(|x| x.cap)
    }
}

/// Splits a sentence at the words that link clauses, where both sides read as clauses.
/// Returns the clauses with how each is linked to the one before it.
fn split_clauses(t: &[Tok]) -> Vec<(Option<Link>, Vec<Tok>)> {
    // "Because X, Y" and "When X, Y": the fronted clause.
    if let Some(first) = t.first() {
        if let Some(link) =
            link_of(&first.low).filter(|_| first.low != "and" && first.low != "so" && first.low != "but")
        {
            if let Some(comma) = t.iter().position(|x| x.text == ",") {
                let fronted = t[1..comma].to_vec();
                let main = t[comma + 1..].to_vec();
                if !fronted.is_empty() && !main.is_empty() {
                    let mut out = split_clauses(&main);
                    let tail = out.split_off(1);
                    out.push((Some(link), fronted));
                    out.extend(tail);
                    return out;
                }
            }
        }
    }
    let mut out: Vec<(Option<Link>, Vec<Tok>)> = Vec::new();
    let mut start = 0;
    let mut link: Option<Link> = None;
    for k in 1..t.len() {
        let w = t[k].low.as_str();
        let Some(l) = link_of(w) else { continue };
        if (w == "since" || w == "after" || w == "before" || w == "until") && !clause_ahead(&t[k + 1..]) {
            continue;
        }
        if w == "so" && !clause_ahead(&t[k + 1..]) {
            continue;
        }
        if w == "because" && t.get(k + 1).is_some_and(|x| x.low == "of") {
            continue;
        }
        // "and"/"but" join clauses only when a clause follows; otherwise they join phrases.
        if !clause_ahead(&t[k + 1..]) {
            continue;
        }
        let mut left: Vec<Tok> = t[start..k].to_vec();
        while left.last().is_some_and(|x| x.text == ",") {
            left.pop();
        }
        if left.is_empty() {
            continue;
        }
        out.push((link, left));
        link = Some(l);
        start = k + 1;
    }
    let rest: Vec<Tok> = t[start..].to_vec();
    if !rest.is_empty() {
        out.push((link, rest));
    }
    out
}

/// Whether the words start a clause of their own: a subject, then a verb.
fn clause_ahead(t: &[Tok]) -> bool {
    if t.is_empty() {
        return false;
    }
    let lead = t.iter().take_while(|x| is(FILLER, &x.low) && !can_be_verb(&x.low) || x.text == ",").count();
    let t = &t[lead..];
    if t.is_empty() {
        return false;
    }
    let r = Reader { t };
    let Some((_, e)) = r.np(0, true) else { return false };
    let mut i = e;
    while i < t.len() && (is(FILLER, &t[i].low) || adverb_like(&t[i].low)) && !can_be_verb(&t[i].low) {
        i += 1;
    }
    let w = t.get(i).map_or("", |x| x.low.as_str());
    is(BE, w) || is(HAVE, w) || is(DO, w) || is(MODALS, w) || is(NEG, w) || (can_be_verb(w) && !t[i].cap)
}

/// Reads a statement into its clauses, linked: a reason ("because …", "…, so …") is put
/// on the clause it explains. Empty when nothing reads as a clause.
pub fn read_statement(text: &str) -> Vec<Clause> {
    let t = tokenize(text.trim_end_matches(['.', '!', '?']));
    if t.is_empty() {
        return Vec::new();
    }
    let parts = split_clauses(&t);
    let mut out: Vec<Clause> = Vec::new();
    for (k, (link, words)) in parts.iter().enumerate() {
        let Some(mut c) = (Reader { t: words }).clause(false) else { continue };
        match link {
            Some(Link::Because) if !out.is_empty() => {
                let reason = c.clone();
                let last = out.last_mut().unwrap();
                last.because = Some(Box::new(Clause { text: format!("because {}", reason.text), ..reason }));
                continue;
            }
            Some(Link::So) if !out.is_empty() => {
                let reason = out.last().unwrap().clone();
                c.because = Some(Box::new(Clause { text: format!("because {}", reason.text), ..reason }));
            }
            Some(Link::When) if !out.is_empty() => {
                // "Y when X": X is when Y happened. Fronted, it came second in `parts`.
                let first = t.first().is_some_and(|x| link_of(&x.low) == Some(Link::When));
                if first && k == 1 {
                    out.last_mut().unwrap().when.push(format!("{} {}", t[0].low, c.text));
                } else {
                    let word = original_link_word(&t, &c.text).unwrap_or("when");
                    out.last_mut().unwrap().when.push(format!("{word} {}", c.text));
                }
                continue;
            }
            Some(Link::If) => continue,
            _ => {}
        }
        out.push(c);
    }
    // A fronted "Because X, Y": `parts` is [Y, (Because, X)], handled above.
    out
}

fn original_link_word<'a>(t: &'a [Tok], clause: &str) -> Option<&'a str> {
    let first = clause.split_whitespace().next()?.to_lowercase();
    t.windows(2).find(|w| w[1].low == first && link_of(&w[0].low).is_some()).map(|w| w[0].low.as_str())
}

/// Reads a question: the clause it asks about, with a gap where the answer goes. None when
/// the words are not a question.
pub fn read_question(text: &str) -> Option<Question> {
    let mut t = tokenize(text.trim_end_matches(['?', '.', '!']));
    while t.first().is_some_and(|x| is(&["so", "and", "but", "well", "ok", "okay", "hey", "sigma", "please"], &x.low)) {
        t.remove(0);
        if t.first().is_some_and(|x| x.text == ",") {
            t.remove(0);
        }
    }
    let first = t.first()?.low.clone();
    // "Tell me who …", "do you know where …": the embedded question.
    for lead in [&["do", "you", "know"][..], &["tell", "me"], &["can", "you", "tell", "me"], &["i", "wonder"]] {
        if t.len() > lead.len() + 1 && t.iter().zip(lead.iter()).all(|(x, l)| x.low == *l) && is(WH, &t[lead.len()].low)
        {
            let rest = join(&t[lead.len()..]);
            return read_embedded(&rest);
        }
    }
    if is(WH, &first) {
        return read_wh(&t);
    }
    if is(BE, &first) || is(DO, &first) || is(HAVE, &first) || is(MODALS, &first) {
        // "Did Bob give Alice a book?" -> "Bob did give Alice a book".
        let r = Reader { t: &t };
        let mut i = 1;
        let neg = r.low(i) == "not";
        if neg {
            i += 1;
        }
        let (_, e) = r.np(i, !is(BE, &first))?;
        let mut words: Vec<Tok> = t[i..e].to_vec();
        words.push(t[0].clone());
        if neg {
            words.push(Tok::new("not"));
        }
        words.extend_from_slice(&t[r.also_named(e)..]);
        let clause = Reader { t: &words }.clause(false)?;
        return Some(Question {
            clause: Clause { text: join(&words), ..clause },
            gap: Gap::Polar,
            wh: String::new(),
            kind: None,
        });
    }
    None
}

/// "where Mary went" (from "tell me where Mary went"): a wh question in statement order.
fn read_embedded(text: &str) -> Option<Question> {
    let t = tokenize(text);
    let wh = t.first()?.low.clone();
    let rest = &t[1..];
    let r = Reader { t: rest };
    // Subject questions keep their order: "who sold the house".
    let subject_first = r.np(0, true).is_none()
        || is(&["who", "what"], wh.as_str()) && rest.first().is_some_and(|x| can_be_verb(&x.low) && !x.cap);
    if subject_first {
        let clause = Reader { t: rest }.clause(true)?;
        return Some(Question { clause, gap: Gap::Subject, wh, kind: None });
    }
    let clause = r.clause(false)?;
    let gap = gap_for(&wh, &clause);
    Some(Question { clause, gap, wh, kind: None })
}

fn gap_for(wh: &str, c: &Clause) -> Gap {
    if let Some((p, _)) = c.preps.iter().find(|(_, ph)| ph.head == "?") {
        return Gap::Prep(p.clone());
    }
    match wh {
        "where" => Gap::Where,
        "when" => Gap::When,
        "why" => Gap::Why,
        "how" => Gap::How,
        _ if c.verb == "be" && c.complement.is_none() => Gap::Complement,
        _ => Gap::Object,
    }
}

fn read_wh(t: &[Tok]) -> Option<Question> {
    let wh = t[0].low.clone();
    let mut i = 1;
    // "which city …", "what colour is …", "whose book …".
    let mut kind = None;
    if is(&["which", "what", "whose"], wh.as_str())
        && t.get(1).is_some_and(|x| !closed(&x.low) && wordnet().lemma(&x.low, Pos::Noun).is_some())
        && t.get(2).is_some_and(|x| {
            is(BE, &x.low) || is(DO, &x.low) || is(MODALS, &x.low) || is(HAVE, &x.low) || can_be_verb(&x.low)
        })
    {
        kind = Some(noun_lemma(&t[1].low));
        i = 2;
    }
    // "how many", "how much", "how old": asked as how.
    if wh == "how" && t.get(1).is_some_and(|x| is(&["many", "much", "old", "long", "far", "big", "often"], &x.low)) {
        i = 2;
    }
    let w = t.get(i).map_or("", |x| x.low.as_str());
    let aux = is(BE, w) || is(DO, w) || is(HAVE, w) || is(MODALS, w);
    if !aux {
        // "Who gave Alice a book?": the question word is the subject.
        let clause = Reader { t: &t[i..] }.clause(true)?;
        return Some(Question { clause, gap: Gap::Subject, wh, kind });
    }
    // "What did Bob give Alice?" -> "Bob did give Alice ?".
    let r = Reader { t };
    let mut j = i + 1;
    let neg = r.low(j) == "not";
    if neg {
        j += 1;
    }
    if j >= t.len() {
        // "Who is it?" was handled as subject; "what is?" is not a question.
        return None;
    }
    let Some((_, e)) = r.np(j, !is(BE, w)) else {
        // "Who is happy?": the question word is the subject of "be".
        let clause = Reader { t: &t[i..] }.clause(true)?;
        return Some(Question { clause, gap: Gap::Subject, wh, kind });
    };
    // "Who is the president?", "what is a quokka?": subject = rest, complement asked.
    let mut words: Vec<Tok> = t[j..e].to_vec();
    words.push(t[i].clone());
    if neg {
        words.push(Tok::new("not"));
    }
    words.extend_from_slice(&t[r.also_named(e)..]);
    let clause = Reader { t: &words }.clause(false)?;
    let gap = gap_for(&wh, &clause);
    // "Who is the boss?" asks for a name: also look for the subject of "X is the boss".
    Some(Question { clause: Clause { text: join(&words), ..clause }, gap, wh, kind })
}

// ---------------------------------------------------------------------------------------
// Perspective and generation

/// Says what the user said from Sigma's side: "I like my dog" -> "you like your dog",
/// "you are smart" -> "I am smart".
pub fn flip_perspective(text: &str) -> String {
    let t = tokenize(text);
    let mut out: Vec<String> = Vec::new();
    for (k, x) in t.iter().enumerate() {
        let prev = if k > 0 { t[k - 1].low.as_str() } else { "" };
        let next = t.get(k + 1).map_or("", |n| n.low.as_str());
        let after_verb = k > 0 && (can_be_verb(prev) || is(PREPS, prev)) && !is(&["i", "you", "we", "they"], prev);
        let w = match x.low.as_str() {
            "i" => "you".to_string(),
            "me" => "you".to_string(),
            "my" => "your".to_string(),
            "mine" => "yours".to_string(),
            "myself" => "yourself".to_string(),
            "am" if prev == "i" => "are".to_string(),
            "was" if prev == "i" => "were".to_string(),
            "am" if next == "i" => "are".to_string(),
            "was" if next == "i" => "were".to_string(),
            "you" => {
                if after_verb
                    && !(is(BE, next) || is(MODALS, next) || is(DO, next) || is(HAVE, next) || can_be_verb(next))
                {
                    "me".to_string()
                } else if k == 0 || !after_verb || is(BE, next) || is(MODALS, next) {
                    "I".to_string()
                } else {
                    "me".to_string()
                }
            }
            "are" if prev == "you" => "am".to_string(),
            "were" if prev == "you" => "was".to_string(),
            "are" if next == "you" => "am".to_string(),
            "were" if next == "you" => "was".to_string(),
            "your" => "my".to_string(),
            "yours" => "mine".to_string(),
            "yourself" => "myself".to_string(),
            _ => x.text.clone(),
        };
        out.push(w);
    }
    let toks: Vec<Tok> = out.iter().map(|w| Tok::new(w)).collect();
    let mut s = join(&toks);
    // Keep a capitalized "I"; lower-case a first word that was only capitalized as the start.
    if let Some(first) = t.first() {
        if first.cap && !is(&["i"], &first.low) && first.low != first.text.to_lowercase() {
            // Nothing: names keep their case.
        }
        if first.cap && closed(&first.low) && first.low != "i" {
            let mut c = s.chars();
            if let Some(f) = c.next() {
                s = f.to_lowercase().collect::<String>() + c.as_str();
            }
        }
    }
    s
}

/// The subject of a clause said as a person: is it singular, third person?
fn third_singular(p: &Phrase) -> bool {
    !p.plural && !is(&["@user", "@sigma", "we", "they", "us", "them"], p.head.as_str())
}

/// A polar or wh question said in statement order, from Sigma's side, for "I don't know
/// whether …": "Can Rex bark?" -> "whether Rex can bark"; "Where did Mary go?" -> "where Mary
/// went"; "Does the quokka live in Australia?" -> "whether the quokka lives in Australia".
pub fn embedded_question(question: &str) -> Option<String> {
    let mut t = tokenize(question.trim_end_matches(['?', '.', '!']));
    while t.first().is_some_and(|x| is(&["so", "and", "but", "well", "ok", "okay", "hey", "sigma", "please"], &x.low)) {
        t.remove(0);
    }
    let first = t.first()?.low.clone();
    let (lead, rest_start) = if is(WH, &first) {
        let mut i = 1;
        if t.get(1)
            .is_some_and(|x| is(&["many", "much", "old", "long", "far", "big", "often"], &x.low) && first == "how")
            || (is(&["which", "what", "whose"], first.as_str())
                && t.get(1).is_some_and(|x| !closed(&x.low) && wordnet().lemma(&x.low, Pos::Noun).is_some())
                && t.get(2).is_some_and(|x| is(BE, &x.low) || is(DO, &x.low) || is(MODALS, &x.low) || is(HAVE, &x.low)))
        {
            i = 2;
        }
        (join(&t[..i]).to_lowercase(), i)
    } else if is(BE, &first) || is(DO, &first) || is(HAVE, &first) || is(MODALS, &first) {
        ("whether".to_string(), 0)
    } else {
        return None;
    };
    let rest = &t[rest_start..];
    let aux = rest.first().map_or("", |x| x.low.as_str());
    let is_aux = is(BE, aux) || is(DO, aux) || is(HAVE, aux) || is(MODALS, aux);
    if !is_aux {
        // "who sold the house": already in order.
        let words = flip_perspective(&join(rest));
        return Some(format!("{lead} {words}"));
    }
    let r = Reader { t: rest };
    let mut j = 1;
    let neg = r.low(j) == "not";
    if neg {
        j += 1;
    }
    let (subject, e) = r.np(j, !is(BE, aux))?;
    let e2 = r.also_named(e);
    let subject_text = join(&rest[j..e2]);
    let after: Vec<Tok> = rest[e2..].to_vec();
    let subject = if e2 > e { Phrase { plural: true, ..subject } } else { subject };
    let not = if neg { " not" } else { "" };
    let clause = if is(DO, aux) && !after.is_empty() && can_be_verb(&after[0].low) {
        // Undo do-support: "did Mary go" -> "Mary went".
        let base = verb_base(&after[0].low).unwrap_or(after[0].low.clone());
        let verb = if neg {
            format!("{} not {base}", aux)
        } else if aux == "did" {
            past_tense(&base)
        } else if third_singular(&subject) && aux == "does" {
            third_person(&base)
        } else {
            base
        };
        let tail = join(&after[1..]);
        format!("{subject_text} {verb} {tail}")
    } else {
        format!("{subject_text} {aux}{not} {}", join(&after))
    };
    let clause = flip_perspective(clause.trim());
    Some(format!("{lead} {}", clause.trim()).replace("  ", " "))
}

// ---------------------------------------------------------------------------------------
// Matching

fn word_match(a: &str, b: &str, pos: Pos) -> bool {
    if a == b {
        return true;
    }
    if a.starts_with('@') || b.starts_with('@') {
        return false;
    }
    let wn = wordnet();
    wn.same_meaning(a, b, pos) >= SAME || (pos == Pos::Noun && wn.is_a(b, a))
}

fn verb_match(q: &str, m: &str) -> bool {
    if q == m || word_match(q, m, Pos::Verb) {
        return true;
    }
    // "turn off" and "turn": a phrasal verb also matches its verb, when only one has a particle.
    let (qb, qp) = q.split_once(' ').map_or((q, ""), |(a, b)| (a, b));
    let (mb, mp) = m.split_once(' ').map_or((m, ""), |(a, b)| (a, b));
    (qp.is_empty() != mp.is_empty()) && qb == mb
}

/// Whether the question's phrase names the remembered one: the same head (or a word for it),
/// and every modifier the question adds is there.
fn phrase_match(q: &Phrase, m: &Phrase) -> bool {
    if q.head == "?" {
        return true;
    }
    let head = q.head == m.head
        || (q.name || m.name) && (m.head.split(' ').any(|w| w == q.head) || q.head.split(' ').any(|w| w == m.head))
        || (!q.name && !m.name && word_match(&q.head, &m.head, Pos::Noun))
        || (q.adjective && m.adjective && word_match(&q.head, &m.head, Pos::Adjective));
    // "my sister" names "my sister Anna".
    let apposition = !q.name
        && m.mods.contains(&q.head)
        && m.text.split_whitespace().last().is_some_and(|w| w.starts_with(|c: char| c.is_uppercase()));
    if !head && !apposition {
        return false;
    }
    if apposition {
        return q.mods.iter().filter(|w| !is(DETS, w)).all(|w| m.mods.iter().any(|x| x == w));
    }
    q.mods.iter().filter(|w| !is(DETS, w)).all(|w| m.mods.iter().any(|x| x == w || word_match(w, x, Pos::Noun)))
}

/// Whether two clauses are about the same thing happening: the verb, then every argument the
/// question names somewhere in the remembered clause. `used` gets the remembered phrases
/// the question's arguments matched.
fn clause_match<'m>(q: &Clause, m: &'m Clause, used: &mut Vec<&'m Phrase>) -> bool {
    let copula = q.verb == "be" && m.verb == "be";
    // "What does Anna do?": any doing of hers.
    let any_doing = q.verb == "do" && q.objects.is_empty() && q.preps.is_empty() && m.verb != "be";
    if !copula && !any_doing && !verb_match(&q.verb, &m.verb) {
        return false;
    }
    if q.passive != m.passive {
        // "Who cancelled the meeting?" against "The meeting was cancelled by the boss": the
        // roles swap. Map the question to the remembered voice.
        return passive_match(q, m, used);
    }
    if let (Some(qs), Some(ms)) = (&q.subject, &m.subject) {
        if !phrase_match(qs, ms) {
            return false;
        }
        used.push(ms);
    }
    let m_args: Vec<&Phrase> = m.objects.iter().chain(m.preps.iter().map(|(_, p)| p)).collect();
    for qo in &q.objects {
        match m_args.iter().find(|mp| !used.iter().any(|u| std::ptr::eq(*u, **mp)) && phrase_match(qo, mp)) {
            Some(mp) => used.push(mp),
            None => return false,
        }
    }
    for (qp, qph) in &q.preps {
        if qph.head == "?" {
            continue;
        }
        match m.preps.iter().find(|(mp, mph)| {
            (mp == qp || LOCATION.contains(&qp.as_str()) && LOCATION.contains(&mp.as_str())) && phrase_match(qph, mph)
        }) {
            Some((_, mph)) => used.push(mph),
            None => return false,
        }
    }
    if let Some(qc) = &q.complement {
        match &m.complement {
            Some(mc) if phrase_match(qc, mc) => used.push(mc),
            _ => return false,
        }
    }
    if let (Some(qc), Some(mc)) = (&q.content, &m.content) {
        let mut inner = Vec::new();
        if !clause_match(qc, mc, &mut inner) {
            return false;
        }
    }
    true
}

fn passive_match<'m>(q: &Clause, m: &'m Clause, used: &mut Vec<&'m Phrase>) -> bool {
    // Put both in the active voice: agent and theme.
    fn roles(c: &Clause) -> (Option<&Phrase>, Option<&Phrase>) {
        if c.passive {
            (c.preps.iter().find(|(p, _)| p == "by").map(|(_, ph)| ph), c.subject.as_ref())
        } else {
            (c.subject.as_ref(), c.objects.first())
        }
    }
    let (qa, qt) = roles(q);
    let (ma, mt) = roles(m);
    for (qx, mx) in [(qa, ma), (qt, mt)] {
        if let Some(qx) = qx {
            match mx {
                Some(mx) if phrase_match(qx, mx) => used.push(mx),
                _ => return false,
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------------------
// The conversation

/// Something said earlier: the sentence and its clauses.
#[derive(Clone, Debug, PartialEq)]
pub struct Said {
    pub sentence: String,
    pub clauses: Vec<Clause>,
}

/// What Sigma asked and waits to hear.
#[derive(Clone, Debug, PartialEq)]
pub enum Pending {
    /// "What is a quokka?": the answer completes "A quokka is …".
    Define { phrase: String, person: bool },
    /// "Why are you tired?": the answer is the reason.
    Reason { clause: String },
    /// "Who do you mean by "he": Bob or Tom?": the answer settles the statement.
    Pronoun { sentence: String, ambiguity: Ambiguity },
}

/// One exchange.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub said: String,
    /// The utterance with its pronouns and ellipsis resolved.
    pub resolved: String,
    pub reply: String,
    pub question: bool,
}

/// An entity the conversation is about.
#[derive(Clone, Debug, PartialEq)]
struct Mention {
    /// As said ("Mary", "the meeting").
    text: String,
    head: String,
    person: bool,
    plural: bool,
    /// "he" or "she", and whether that was said or guessed.
    gender: Option<(&'static str, rich::Known)>,
}

/// What a reply was.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Act {
    Social,
    Feeling,
    Statement,
    Answer,
    /// A question Sigma could not answer.
    Unknown,
    /// The utterance answered what Sigma asked.
    Learned,
    /// Sigma asked which of two things the user meant ("Who do you mean by "he": Bob or Tom?").
    Clarify,
    /// Nothing could be made of it.
    #[default]
    NotUnderstood,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Response {
    pub text: String,
    pub act: Act,
    /// The utterance as understood (pronouns resolved, ellipsis filled in).
    pub resolved: String,
    /// Sentences the told reader took (for deduction), for the host to keep.
    pub told: Vec<String>,
    /// Sentences kept in the memory of what was said, for the host to keep.
    pub said: Vec<String>,
    /// Sentences they replace ("My name is Alice" when "My name is Bob" was said), for the
    /// host to forget.
    pub replaced: Vec<String>,
}

/// The state of a conversation: what was said, what it is about, and what Sigma asked.
#[derive(Clone, Debug, Default)]
pub struct Conversation {
    said: Vec<Said>,
    focus: VecDeque<Mention>,
    turns: VecDeque<Turn>,
    pending: Option<Pending>,
    /// The last question the user asked, resolved, and the clause that answered it.
    last_question: Option<String>,
    last_answer: Option<Clause>,
    genders: BTreeMap<String, (&'static str, rich::Known)>,
    /// A pronoun in the utterance just resolved that Sigma could not settle without guessing.
    unsure: Option<Ambiguity>,
}

/// What a greeting or other social utterance is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Social {
    Greeting,
    HowAreYou,
    Thanks,
    Farewell,
    Apology,
    Yes,
    No,
    Praise,
    Insult,
    Laugh,
    WhoAreYou,
    WhatCanYouDo,
}

const SOCIAL: &[(&str, Social)] = &[
    ("hi", Social::Greeting),
    ("hello", Social::Greeting),
    ("hey", Social::Greeting),
    ("howdy", Social::Greeting),
    ("greetings", Social::Greeting),
    ("yo", Social::Greeting),
    ("good morning", Social::Greeting),
    ("good afternoon", Social::Greeting),
    ("good evening", Social::Greeting),
    ("morning", Social::Greeting),
    ("how are you", Social::HowAreYou),
    ("how are you doing", Social::HowAreYou),
    ("how is it going", Social::HowAreYou),
    ("how are things", Social::HowAreYou),
    ("what is up", Social::HowAreYou),
    ("whats up", Social::HowAreYou),
    ("sup", Social::HowAreYou),
    ("how have you been", Social::HowAreYou),
    ("how do you do", Social::HowAreYou),
    ("thanks", Social::Thanks),
    ("thank you", Social::Thanks),
    ("thx", Social::Thanks),
    ("cheers", Social::Thanks),
    ("much appreciated", Social::Thanks),
    ("i appreciate it", Social::Thanks),
    ("bye", Social::Farewell),
    ("goodbye", Social::Farewell),
    ("good bye", Social::Farewell),
    ("see you", Social::Farewell),
    ("see you later", Social::Farewell),
    ("good night", Social::Farewell),
    ("take care", Social::Farewell),
    ("later", Social::Farewell),
    ("sorry", Social::Apology),
    ("my bad", Social::Apology),
    ("i am sorry", Social::Apology),
    ("apologies", Social::Apology),
    ("yes", Social::Yes),
    ("yeah", Social::Yes),
    ("yep", Social::Yes),
    ("yup", Social::Yes),
    ("sure", Social::Yes),
    ("ok", Social::Yes),
    ("okay", Social::Yes),
    ("right", Social::Yes),
    ("exactly", Social::Yes),
    ("correct", Social::Yes),
    ("indeed", Social::Yes),
    ("of course", Social::Yes),
    ("no", Social::No),
    ("nope", Social::No),
    ("nah", Social::No),
    ("not really", Social::No),
    ("wrong", Social::No),
    ("good job", Social::Praise),
    ("well done", Social::Praise),
    ("nice", Social::Praise),
    ("great", Social::Praise),
    ("awesome", Social::Praise),
    ("cool", Social::Praise),
    ("perfect", Social::Praise),
    ("amazing", Social::Praise),
    ("you are smart", Social::Praise),
    ("you are great", Social::Praise),
    ("you are awesome", Social::Praise),
    ("you are amazing", Social::Praise),
    ("you are clever", Social::Praise),
    ("you are helpful", Social::Praise),
    ("good bot", Social::Praise),
    ("you are stupid", Social::Insult),
    ("you are dumb", Social::Insult),
    ("you are useless", Social::Insult),
    ("you are wrong", Social::Insult),
    ("bad bot", Social::Insult),
    ("you suck", Social::Insult),
    ("haha", Social::Laugh),
    ("hahaha", Social::Laugh),
    ("lol", Social::Laugh),
    ("lmao", Social::Laugh),
    ("hehe", Social::Laugh),
    ("who are you", Social::WhoAreYou),
    ("what are you", Social::WhoAreYou),
    ("what is your name", Social::WhoAreYou),
    ("introduce yourself", Social::WhoAreYou),
    ("tell me about yourself", Social::WhoAreYou),
    ("what can you do", Social::WhatCanYouDo),
    ("help", Social::WhatCanYouDo),
    ("what do you do", Social::WhatCanYouDo),
    ("how can you help me", Social::WhatCanYouDo),
    ("what are you able to do", Social::WhatCanYouDo),
    // Said in passing, in other words.
    ("long time no see", Social::Greeting),
    ("nice to meet you", Social::Greeting),
    ("pleased to meet you", Social::Greeting),
    ("good to see you", Social::Greeting),
    ("what is new", Social::HowAreYou),
    ("what new", Social::HowAreYou),
    ("how is life", Social::HowAreYou),
    ("how life", Social::HowAreYou),
    ("how it going", Social::HowAreYou),
    ("what is going on", Social::HowAreYou),
    ("what going on", Social::HowAreYou),
    ("what is happening", Social::HowAreYou),
    ("how are you holding up", Social::HowAreYou),
    ("thanks a million", Social::Thanks),
    ("thanks a bunch", Social::Thanks),
    ("i owe you one", Social::Thanks),
    ("you are a lifesaver", Social::Thanks),
    ("catch you later", Social::Farewell),
    ("talk to you later", Social::Farewell),
    ("ttyl", Social::Farewell),
    ("gotta go", Social::Farewell),
    ("i have to go", Social::Farewell),
    ("i am off", Social::Farewell),
    ("i am heading off", Social::Farewell),
    ("see you around", Social::Farewell),
    ("see you soon", Social::Farewell),
    ("my apologies", Social::Apology),
    ("no worries", Social::Yes),
    ("no problem", Social::Yes),
    ("sounds good", Social::Yes),
    ("fair enough", Social::Yes),
    ("got it", Social::Yes),
    ("will do", Social::Yes),
    ("absolutely", Social::Yes),
    ("definitely", Social::Yes),
    ("for sure", Social::Yes),
    ("you bet", Social::Yes),
    ("makes sense", Social::Yes),
    ("that makes sense", Social::Yes),
    ("all right", Social::Yes),
    ("alright", Social::Yes),
    ("no way", Social::No),
    ("not at all", Social::No),
    ("absolutely not", Social::No),
    ("i do not think so", Social::No),
    ("you rock", Social::Praise),
    ("nice one", Social::Praise),
    ("spot on", Social::Praise),
    ("you nailed it", Social::Praise),
    ("you are the best", Social::Praise),
    ("brilliant", Social::Praise),
];

/// Words that may come with a social phrase without changing it ("thanks a lot, Sigma").
const SOCIAL_EXTRA: &[&str] = &[
    "sigma",
    "a",
    "lot",
    "so",
    "much",
    "very",
    "there",
    "again",
    "for",
    "that",
    "everything",
    "all",
    "the",
    "help",
    "really",
    "too",
    "then",
    "oh",
    "well",
    "dear",
    "buddy",
    "friend",
    "man",
    "pal",
    "mate",
    "you",
    "today",
    "all",
    "it",
    "now",
    "for now",
    "!",
    "folks",
    "everyone",
    "and",
    "just",
];

fn words_of(text: &str) -> Vec<String> {
    crate::language::normalize(text).split_whitespace().map(String::from).collect()
}

/// The social act an utterance is, when it is only that: every word is part of a social
/// phrase or a word that goes with one.
fn social(text: &str) -> Option<Social> {
    let words = words_of(text);
    if words.is_empty() || words.len() > 9 {
        return None;
    }
    let mut covered = vec![false; words.len()];
    let mut acts: Vec<(usize, Social)> = Vec::new();
    // Longest phrases first.
    let mut phrases: Vec<&(&str, Social)> = SOCIAL.iter().collect();
    phrases.sort_by_key(|(p, _)| std::cmp::Reverse(p.split(' ').count()));
    for (p, act) in phrases {
        let pw: Vec<&str> = p.split(' ').collect();
        let mut k = 0;
        while k + pw.len() <= words.len() {
            if (0..pw.len()).all(|j| !covered[k + j] && words[k + j] == pw[j]) {
                for j in 0..pw.len() {
                    covered[k + j] = true;
                }
                acts.push((k, *act));
                k += pw.len();
            } else {
                k += 1;
            }
        }
    }
    if acts.is_empty() {
        return None;
    }
    if !words.iter().zip(&covered).all(|(w, c)| *c || is(SOCIAL_EXTRA, w)) {
        return None;
    }
    // The act that says most: a question about Sigma over a greeting before it.
    acts.sort_by_key(|(k, a)| {
        let rank = match a {
            Social::WhoAreYou | Social::WhatCanYouDo | Social::HowAreYou => 0,
            Social::Thanks | Social::Apology | Social::Farewell => 1,
            Social::Praise | Social::Insult => 2,
            _ => 3,
        };
        (rank, *k)
    });
    Some(acts[0].1)
}

impl Conversation {
    pub fn new() -> Self {
        Self::default()
    }

    /// The sentences remembered, oldest first.
    pub fn said(&self) -> impl Iterator<Item = &str> {
        self.said.iter().map(|s| s.sentence.as_str())
    }

    pub fn turns(&self) -> impl Iterator<Item = &Turn> {
        self.turns.iter()
    }

    pub fn pending(&self) -> Option<&Pending> {
        self.pending.as_ref()
    }

    /// Replaces the memory of what was said (from storage). Returns how many were read.
    pub fn load(&mut self, sentences: &[String]) -> usize {
        self.said.clear();
        for s in sentences {
            self.remember(s);
        }
        self.said.len()
    }

    /// Keeps a statement's clauses. False when nothing in it reads as a clause.
    pub fn remember(&mut self, sentence: &str) -> bool {
        let sentence = sentence.trim().trim_end_matches(['.', '!']).trim().to_string();
        if sentence.is_empty() || sentence.chars().count() > MAX_UTTERANCE {
            return false;
        }
        let clauses = read_rich(&sentence);
        if clauses.is_empty() {
            return false;
        }
        // "My name is Bob" after "My name is Alice": one's name, address, … has one value.
        if let Some(c) = clauses.first().filter(|c| single_valued(c)) {
            let subject = c.subject.clone();
            self.said
                .retain(|s| !(s.clauses.len() == 1 && single_valued(&s.clauses[0]) && s.clauses[0].subject == subject));
        }
        self.said.retain(|s| !s.sentence.eq_ignore_ascii_case(&sentence));
        if self.said.len() >= MAX_SAID {
            self.said.remove(0);
        }
        self.said.push(Said { sentence, clauses });
        true
    }

    /// Forgets a remembered statement. False when it was not remembered.
    pub fn forget(&mut self, sentence: &str) -> bool {
        let s = sentence.trim().trim_end_matches(['.', '!']).trim();
        let before = self.said.len();
        self.said.retain(|x| !x.sentence.eq_ignore_ascii_case(s));
        before != self.said.len()
    }

    /// The previous single-valued fact this sentence would replace ("My name is Alice" for
    /// "My name is Bob").
    pub fn replaces(&self, sentence: &str) -> Option<String> {
        let clauses = read_rich(sentence);
        let c = clauses.first().filter(|c| single_valued(c))?;
        self.said
            .iter()
            .find(|s| {
                s.clauses.len() == 1
                    && single_valued(&s.clauses[0])
                    && s.clauses[0].subject == c.subject
                    && !s.sentence.eq_ignore_ascii_case(sentence.trim().trim_end_matches(['.', '!']))
            })
            .map(|s| s.sentence.clone())
    }

    // --- Discourse ------------------------------------------------------------------

    fn notice(&mut self, p: &Phrase) {
        let Some(m) = self.mention_of(p) else { return };
        self.focus.retain(|x| x.head != m.head);
        self.focus.push_front(m);
        self.focus.truncate(MAX_FOCUS);
    }

    /// People named together ("Bob and Alice"): what "they" stands for next.
    fn notice_group(&mut self, text: &str) {
        let head = text.to_lowercase();
        self.focus.retain(|x| x.head != head);
        self.focus.push_front(Mention { text: text.to_string(), head, person: true, plural: true, gender: None });
        self.focus.truncate(MAX_FOCUS);
    }

    /// What a phrase names, as something a pronoun can stand for. `None` for the user, Sigma,
    /// a pronoun, a quality, or one's name or age.
    fn mention_of(&self, p: &Phrase) -> Option<Mention> {
        if p.pronoun || p.head.starts_with('@') || p.head == "?" || p.adjective || p.head.is_empty() {
            return None;
        }
        let capital = p.text.split_whitespace().last().is_some_and(|w| w.starts_with(|c: char| c.is_uppercase()));
        let person = (p.name || capital)
            && (!wordnet().has(&p.head, Pos::Noun) || rich::gender(&p.head, &[], true).is_some())
            || wordnet().is_a(&p.head, "person")
            || p.mods.iter().any(|m| {
                wordnet().is_a(m, "person")
                    || is(
                        &["sister", "brother", "mother", "father", "friend", "wife", "husband", "son", "daughter"],
                        m.as_str(),
                    )
            });
        if p.mods.iter().any(|m| m.starts_with('@')) && is(SINGLE_VALUED, p.head.as_str()) {
            // "my name", "your age": not something a pronoun stands for.
            return None;
        }
        // "my sister Anna": a name at the end is how to refer to her.
        let words: Vec<&str> = p.text.split_whitespace().collect();
        let named: Vec<&str> =
            words.iter().rev().take_while(|w| w.starts_with(|c: char| c.is_uppercase())).copied().collect();
        let named_tail = !named.is_empty() && named.len() < words.len() && !p.pronoun;
        let text = if p.name {
            p.text.clone()
        } else if named_tail {
            named.into_iter().rev().collect::<Vec<_>>().join(" ")
        } else {
            lower_first(&definite(&p.text))
        };
        let gender = person.then(|| rich::gender(&p.head, &p.mods, p.name || capital)).flatten();
        Some(self.with_known_gender(&Mention { text, head: p.head.clone(), person, plural: p.plural, gender }))
    }

    /// "Kiri is my brother", "Tala is a woman": the user said who the person is, which
    /// settles "he" or "she" for them, over any guess (a first name's, or Sigma's own pick of
    /// whom an earlier pronoun meant, which may have been wrong).
    fn learn_gender(&mut self, c: &Clause) {
        if c.verb != "be" || c.neg || c.modal.is_some() {
            return;
        }
        let (Some(s), Some(k)) = (&c.subject, &c.complement) else { return };
        if s.pronoun || s.head.starts_with('@') || s.plural || k.adjective {
            return;
        }
        if let Some((g, rich::Known::Said)) = rich::gender(&k.head, &[], false) {
            self.genders.insert(s.head.clone(), (g, rich::Known::Said));
        }
    }

    fn notice_clause(&mut self, c: &Clause) {
        // The subject is most in focus: noticed last.
        let mut phrases: Vec<Phrase> = c.phrases().into_iter().cloned().collect();
        phrases.reverse();
        for p in &phrases {
            self.notice(p);
        }
        if let Some(inner) = &c.content {
            let inner = inner.clone();
            self.notice_clause(&inner);
        }
    }

    /// The utterance with third-person pronouns replaced by what they stand for, and "what
    /// about X?" asked again in full. The user's own words are kept otherwise.
    pub fn resolve(&mut self, text: &str) -> String {
        self.unsure = None;
        // Idioms are read for what they mean ("kicked the bucket" is "died").
        let plain = rich::literal(text);
        let trimmed = plain.as_deref().unwrap_or(text).trim();
        if let Some(q) = self.ellipsis(trimmed) {
            return q;
        }
        let t = tokenize(trimmed);
        if t.is_empty() {
            return trimmed.to_string();
        }
        let question = trimmed.ends_with('?');
        let mut out: Vec<Tok> = Vec::new();
        let mut changed = false;
        for (k, x) in t.iter().enumerate() {
            let w = x.low.as_str();
            // "It is raining", "it's late": no referent.
            let expletive = rich::expletive(&t, k);
            if expletive {
                out.push(x.clone());
                continue;
            }
            let possessive_her = w == "her" && Reader { t: &t }.np_continues(k + 1);
            let is_pronoun =
                is(&["he", "him", "she", "her", "it", "they", "them"], w) || is(&["his", "its", "their"], w);
            if !is_pronoun {
                out.push(x.clone());
                continue;
            }
            // In a statement, a pronoun about someone just named in the same sentence stays.
            if !question && t[..k].iter().any(|p| p.cap && k > 0) {
                out.push(x.clone());
                continue;
            }
            let m = match self.referent(w) {
                rich::Reference::One(m) => m,
                rich::Reference::Nobody => {
                    out.push(x.clone());
                    continue;
                }
                rich::Reference::Ask(options) => {
                    // Only a guess would say who: the utterance is kept as said, and asked about.
                    self.unsure = Some(Ambiguity {
                        pronoun: x.low.clone(),
                        at: k,
                        options: options.iter().map(|m| m.text.clone()).collect(),
                        heads: options.iter().map(|m| m.head.clone()).collect(),
                    });
                    return trimmed.to_string();
                }
            };
            changed = true;
            let owner = is(&["his", "its", "their"], w) || possessive_her;
            let words = if owner { format!("{}'s", m.text) } else { m.text.clone() };
            for (j, piece) in tokenize(&words).into_iter().enumerate() {
                let mut piece = piece;
                if j == 0 && k == 0 {
                    piece.text = capitalize(&piece.text);
                }
                out.push(piece);
            }
            // Remember what the user called it: a guess, since Sigma chose whom it meant.
            if let Some(g) = rich::pronoun_gender(w) {
                if !self.genders.get(&m.head).is_some_and(|(_, k)| *k == rich::Known::Said) {
                    self.genders.insert(m.head.clone(), (g, rich::Known::Guessed));
                }
            }
        }
        if !changed {
            return trimmed.to_string();
        }
        let mut s = join(&out);
        if question {
            s.push('?');
        } else if let Some(p) = trimmed.chars().last().filter(|c| matches!(c, '.' | '!')) {
            s.push(p);
        }
        s
    }

    /// "What about Bob?", "and Carol?", "how about the cat?": the last question asked again
    /// about something else.
    fn ellipsis(&self, text: &str) -> Option<String> {
        let last = self.last_question.as_ref()?;
        let words = tokenize(text.trim_end_matches(['?', '.', '!']));
        let lead = ["what about", "how about", "and what about", "and", "what of", "and how about"];
        let lower: Vec<String> = words.iter().map(|w| w.low.clone()).collect();
        let joined = lower.join(" ");
        let lead = lead.iter().filter(|l| joined.starts_with(&format!("{l} "))).max_by_key(|l| l.len())?;
        let n = lead.split(' ').count();
        let new_words = &words[n..];
        if new_words.is_empty() || new_words.len() > 5 {
            return None;
        }
        let (new, e) = (Reader { t: new_words }).np(0, true)?;
        if e != new_words.len() {
            return None;
        }
        // The last question's focus: its subject, else its first object.
        let q = read_question(last)?;
        let focus = match q.gap {
            Gap::Subject => q.clause.objects.first().or(q.clause.complement.as_ref()),
            _ => q.clause.subject.as_ref().filter(|s| !s.head.starts_with('@')).or(q.clause.objects.first()),
        }?;
        let old = &focus.text;
        if old.is_empty() || !last.contains(old.as_str()) {
            return None;
        }
        let replaced = last.replacen(old.as_str(), &new.text, 1);
        // "Is Rex a dog?" -> "is cats a dog?": number agreement for be.
        let replaced = if new.plural && !focus.plural {
            replaced.replacen("Is ", "Are ", 1).replacen(" is ", " are ", 1).replacen("Does ", "Do ", 1)
        } else if !new.plural && focus.plural {
            replaced.replacen("Are ", "Is ", 1).replacen(" are ", " is ", 1).replacen("Do ", "Does ", 1)
        } else {
            replaced
        };
        Some(replaced)
    }

    // --- Answering from what was said -------------------------------------------------

    /// Answers a question from what was said. `None` when nothing said bears on it.
    pub fn answer(&self, question: &str) -> Option<(String, Clause)> {
        let q = read_question(question)?;
        self.answer_question(&q)
    }

    fn answer_question(&self, q: &Question) -> Option<(String, Clause)> {
        // Newest first: what was said last wins.
        let mut no: Option<Clause> = None;
        let mut found: Vec<(String, Clause, Option<String>)> = Vec::new();
        for s in self.said.iter().rev() {
            for m in all_clauses(&s.clauses) {
                let mut used = Vec::new();
                if !clause_match(&q.clause, m, &mut used) {
                    continue;
                }
                if m.neg != q.clause.neg {
                    if q.gap == Gap::Polar && no.is_none() {
                        no = Some(m.clone());
                    }
                    continue;
                }
                if q.clause.verb == "be" && q.clause.complement.is_some() && m.complement.is_none() {
                    continue;
                }
                if let Some(a) = self.fill(q, m, &used) {
                    let filler = match q.gap {
                        Gap::Object => m
                            .objects
                            .iter()
                            .find(|o| !used.iter().any(|u| std::ptr::eq(*u, *o)))
                            .map(|o| o.text.clone()),
                        _ => None,
                    };
                    if !found.iter().any(|(x, _, _)| *x == a) {
                        found.push((a, m.clone(), filler));
                    }
                    if found.len() >= 4 || !matches!(q.gap, Gap::Object | Gap::Subject) {
                        break;
                    }
                }
            }
            if found.len() >= 4 || !found.is_empty() && !matches!(q.gap, Gap::Object | Gap::Subject) {
                break;
            }
        }
        if found.len() > 1 && q.gap == Gap::Object && found.iter().all(|(_, _, f)| f.is_some()) {
            // "You like jazz and coffee.": one sentence for the things the same clause holds of.
            let (_, first, f0) = &found[0];
            let fillers: Vec<String> = found.iter().filter_map(|(_, _, f)| f.clone()).collect();
            let text = plain(&first.text).replacen(f0.as_deref().unwrap_or(""), &join_and(&fillers), 1);
            return Some((sentence(&flip_perspective(&text)), first.clone()));
        }
        if found.len() > 1 && q.gap == Gap::Subject {
            let all: Vec<String> = found.iter().map(|(a, _, _)| a.clone()).collect();
            return Some((all.join(" "), found[0].1.clone()));
        }
        if let Some((a, m, _)) = found.into_iter().next() {
            return Some((a, m));
        }
        // What someone said or thinks ("Bob told Tom that he had won"): not a fact, so said
        // back as theirs.
        for s in self.said.iter().rev() {
            for m in all_clauses(&s.clauses) {
                let Some(inner) = m.content.as_deref().filter(|_| is(ATTITUDE, &m.verb) && !m.neg) else {
                    continue;
                };
                let mut used = Vec::new();
                if inner.neg == q.clause.neg
                    && clause_match(&q.clause, inner, &mut used)
                    && self.fill(q, inner, &used).is_some()
                {
                    return Some((sentence(&flip_perspective(&plain(&m.text))), m.clone()));
                }
            }
        }
        // "Who is the boss?" also asks "X is the boss".
        if q.gap == Gap::Complement {
            if let Some(subject) = &q.clause.subject {
                for s in self.said.iter().rev() {
                    for m in all_clauses(&s.clauses) {
                        if m.verb == "be" && !m.neg && m.complement.as_ref().is_some_and(|c| phrase_match(subject, c)) {
                            return Some((sentence(&flip_perspective(&m.text)), m.clone()));
                        }
                    }
                }
            }
        }
        let m = no?;
        Some((format!("No. {}", sentence(&flip_perspective(&m.text))), m))
    }

    /// The answer one matching clause gives.
    fn fill(&self, q: &Question, m: &Clause, used: &[&Phrase]) -> Option<String> {
        let said = sentence(&flip_perspective(&plain(&m.text)));
        let unused = |p: &Phrase| !used.iter().any(|u| std::ptr::eq(*u, p));
        Some(match &q.gap {
            Gap::Polar => format!("Yes. {said}"),
            Gap::Subject => {
                m.subject.as_ref().filter(|s| unused(s) || q.clause.subject.is_none())?;
                if let Some(k) = &q.kind {
                    let s = m.subject.as_ref()?;
                    if !s.name && s.head != *k && !word_match(k, &s.head, Pos::Noun) && !wordnet().is_a(&s.head, k) {
                        return None;
                    }
                }
                said
            }
            Gap::Object => {
                let any_doing = q.clause.verb == "do" && m.verb != "do";
                let has = any_doing
                    || m.objects.iter().any(&unused)
                    || m.content.is_some()
                    || m.complement.as_ref().is_some_and(&unused);
                if !has {
                    return None;
                }
                said
            }
            Gap::Complement => {
                m.complement.as_ref()?;
                said
            }
            Gap::Prep(p) => {
                m.preps.iter().find(|(mp, ph)| mp == p && unused(ph))?;
                said
            }
            Gap::Where => {
                let place = m.preps.iter().any(|(p, ph)| is(LOCATION, p) && unused(ph) && !Reader::is_time_phrase(ph));
                if !place {
                    return None;
                }
                said
            }
            Gap::When => {
                if m.when.is_empty() {
                    return None;
                }
                said
            }
            Gap::Why => {
                if let Some(b) = &m.because {
                    sentence(&flip_perspective(&b.text))
                } else {
                    let c = m.content.as_ref().filter(|_| m.text.contains(" to "))?;
                    // "went to Paris to see the tower": to see the tower.
                    sentence(&flip_perspective(&c.text))
                }
            }
            Gap::How => {
                if m.manner.is_empty() && !m.preps.iter().any(|(p, _)| p == "by" || p == "with") {
                    return None;
                }
                said
            }
        })
    }

    /// What was said about the things a question or statement names (for "I don't know …,
    /// but …" and "tell me about X"), newest first, at most `limit`.
    pub fn about(&self, phrases: &[Phrase], limit: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for s in self.said.iter().rev() {
            let mentions = s.clauses.iter().any(|c| {
                all_clauses(std::slice::from_ref(c))
                    .iter()
                    .any(|c| c.phrases().iter().any(|p| phrases.iter().any(|q| !q.pronoun && phrase_match(q, p))))
            });
            if mentions {
                let line = sentence(&flip_perspective(&s.sentence));
                if !out.contains(&line) {
                    out.push(line);
                }
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    // --- Recording turns ------------------------------------------------------------

    /// Records an exchange: what it was about comes into focus.
    pub fn record(&mut self, said: &str, resolved: &str, reply: &str, question: bool) {
        if question {
            if let Some(q) = read_question(resolved) {
                self.notice_clause(&q.clause);
            }
            self.last_question = Some(resolved.to_string());
        } else {
            for c in read_rich(resolved) {
                self.notice_clause(&c);
                self.learn_gender(&c);
            }
            if let Some(group) = rich::parts(resolved).into_iter().find_map(|p| p.group) {
                self.notice_group(&group);
            }
        }
        self.turns.push_back(Turn { said: said.into(), resolved: resolved.into(), reply: reply.into(), question });
        while self.turns.len() > MAX_TURNS {
            self.turns.pop_front();
        }
    }

    fn set_pending(&mut self, p: Option<Pending>) {
        self.pending = p;
    }

    /// Takes the user's reply to what Sigma asked, as the statement it completes. None when
    /// Sigma asked nothing, or the reply is something else (a question, a new statement with
    /// its own subject that is not about the asked thing).
    pub fn complete_pending(&mut self, text: &str) -> Option<(String, Pending)> {
        let pending = self.pending.take()?;
        let t = text.trim().trim_end_matches(['.', '!']).trim();
        if let Pending::Pronoun { sentence, ambiguity } = &pending {
            // "Tom", "the second one", "yes": the user said who, so that is known now.
            let (settled, pick) = self.settle(sentence, ambiguity, t)?;
            if let Some(g) = rich::pronoun_gender(&ambiguity.pronoun) {
                self.genders.insert(ambiguity.heads[pick].clone(), (g, rich::Known::Said));
            }
            return Some((settled, pending));
        }
        if t.ends_with('?') || t.is_empty() || social(t).is_some_and(|s| !matches!(s, Social::No)) {
            return None;
        }
        if social(t) == Some(Social::No) {
            return None;
        }
        let words = tokenize(t);
        let lower: Vec<&str> = words.iter().map(|w| w.low.as_str()).collect();
        match &pending {
            Pending::Define { phrase, person } => {
                // "a small marsupial", "it's a marsupial", "it is an animal from Australia",
                // "she is my sister", "my sister".
                let skip = match lower.as_slice() {
                    ["it" | "he" | "she" | "that" | "they", "is" | "are" | "was", ..] => 2,
                    [w, "is" | "was", ..] if w == &phrase.to_lowercase().split(' ').next_back().unwrap_or("") => 2,
                    _ => 0,
                };
                let rest = &words[skip..];
                if rest.is_empty() {
                    return None;
                }
                // A new statement with its own verb is not the answer.
                if skip == 0 && clause_ahead(rest) && rest.len() > 2 {
                    self.pending = Some(pending);
                    return None;
                }
                let r = Reader { t: rest };
                let (np, _) = r.np(0, false)?;
                let be = if np.plural && !person { "are" } else { "is" };
                let body = join(rest);
                let body = if !np.pronoun
                    && !np.name
                    && !np.text.is_empty()
                    && !is(DETS, &rest[0].low)
                    && possessive(&rest[0].low).is_none()
                    && !np.adjective
                {
                    format!("{} {body}", article(&rest[0].low))
                } else {
                    body
                };
                Some((format!("{} {be} {body}.", capitalize(phrase)), pending))
            }
            // Settled above.
            Pending::Pronoun { .. } => None,
            Pending::Reason { clause } => {
                let body = t.strip_prefix("because ").or_else(|| t.strip_prefix("Because ")).unwrap_or(t);
                if !clause_ahead(&tokenize(body)) {
                    return None;
                }
                Some((format!("{} because {}.", capitalize(clause), lower_first(body)), pending))
            }
        }
    }

    // --- Replies ----------------------------------------------------------------------

    fn user_name(&self) -> Option<String> {
        let q = read_question("what is my name?")?;
        let (_, m) = self.answer_question(&q)?;
        m.complement.map(|c| c.text)
    }

    fn turn_count(&self) -> usize {
        self.turns.len()
    }

    fn pick<'s>(&self, options: &[&'s str]) -> &'s str {
        options[self.turn_count() % options.len()]
    }

    /// The reply to a social utterance.
    fn social_reply(&self, act: Social) -> String {
        let name = self.user_name();
        let with_name = |s: &str| match &name {
            Some(n) => s.replacen("!", &format!(", {n}!"), 1),
            None => s.to_string(),
        };
        match act {
            Social::Greeting => {
                let base = with_name(self.pick(&["Hello!", "Hi!", "Hey!"]));
                if self.turn_count() > 0 {
                    base
                } else {
                    format!("{base} Tell me something, ask me a question, or tell me what to do.")
                }
            }
            Social::HowAreYou => {
                let known = self.said.len();
                if known > 0 {
                    format!(
                        "I'm doing well, thanks. I've been keeping track of {known} thing{} you told me. How are you?",
                        if known == 1 { "" } else { "s" }
                    )
                } else {
                    "I'm doing well, thanks. How are you?".to_string()
                }
            }
            Social::Thanks => with_name(self.pick(&["You're welcome!", "Glad to help!", "Any time!"])),
            Social::Farewell => with_name(self.pick(&["Goodbye! I'll remember what you told me.", "See you later!", "Bye! Take care."])),
            Social::Apology => "No problem at all.".to_string(),
            Social::Yes => match self.turns.back() {
                Some(t) if t.reply.ends_with('?') => "Good. Tell me more.".to_string(),
                _ => "OK.".to_string(),
            },
            Social::No => match self.turns.back() {
                Some(t) if t.reply.ends_with('?') => "All right. What would you like to do instead?".to_string(),
                _ => "OK, noted.".to_string(),
            },
            Social::Praise => with_name(self.pick(&["Thank you!", "Thanks, that's kind of you!", "Glad you think so!"])),
            Social::Insult => "Sorry I got that wrong. Tell me what you meant and I'll learn it.".to_string(),
            Social::Laugh => "Glad that made you smile.".to_string(),
            Social::WhoAreYou => "I'm Sigma, a cognitive agent that runs on your own devices. I learn from what you tell me and show me, reason over it, and answer what I know.".to_string(),
            Social::WhatCanYouDo => "I can remember what you tell me and answer questions about it, reason over facts and rules, answer everyday questions from my knowledge, look things up on the web, and use your computer's mouse and keyboard when you let me.".to_string(),
        }
    }

    /// The reply to "I am tired", "I feel great": `None` when it is not a feeling.
    fn feeling_reply(&mut self, c: &Clause) -> Option<String> {
        let subject = c.subject.as_ref()?;
        if subject.head != "@user" || c.neg {
            return None;
        }
        let word = match (c.verb.as_str(), &c.complement, c.objects.first()) {
            ("be", Some(p), _) if p.adjective || is(GOOD_FEELINGS, &p.head) || is(BAD_FEELINGS, &p.head) => {
                p.head.clone()
            }
            ("feel", _, Some(p)) => p.head.clone(),
            ("feel", Some(p), _) => p.head.clone(),
            _ => return None,
        };
        let good = is(GOOD_FEELINGS, &word);
        let bad = is(BAD_FEELINGS, &word);
        if !good && !bad {
            return None;
        }
        if let Some(because) = &c.because {
            let why = flip_perspective(&because.text);
            return Some(if bad {
                format!("I'm sorry you're {word} {why}. I hope it gets better soon.")
            } else {
                format!("That's wonderful: you're {word} {why}!")
            });
        }
        if is(&["good", "fine", "well", "ok", "okay", "alright", "better", "great"], word.as_str()) {
            return Some(self.pick(&["Glad to hear it!", "Good to hear!", "That's good to hear!"]).to_string());
        }
        let clause = format!("I am {word}");
        self.set_pending(Some(Pending::Reason { clause }));
        Some(if bad {
            format!("I'm sorry you're feeling {word}. What happened?")
        } else {
            format!("That's great to hear! What made you {word}?")
        })
    }

    /// The reply to a liking ("I love jazz"): what else the user likes comes too.
    fn liking_reply(&self, c: &Clause) -> Option<String> {
        let subject = c.subject.as_ref()?;
        let (_, valence) = LIKING.iter().find(|(v, _)| *v == c.verb)?;
        if subject.head != "@user" {
            return None;
        }
        let what = c.objects.first().map(|o| o.text.clone()).or_else(|| c.content.as_ref().map(|x| x.text.clone()))?;
        let what = flip_perspective(&what);
        let verb = c.verb.clone();
        let others: Vec<String> = self
            .said
            .iter()
            .rev()
            .flat_map(|s| &s.clauses)
            .filter(|o| {
                o.subject.as_ref().is_some_and(|s| s.head == "@user")
                    && LIKING.iter().any(|(v, val)| *v == o.verb && val == valence)
                    && !o.neg
                    && o.text != c.text
            })
            .filter_map(|o| o.objects.first().map(|p| flip_perspective(&p.text)))
            .filter(|w| *w != what)
            .take(2)
            .collect();
        let neg = if c.neg { "don't " } else { "" };
        Some(if others.is_empty() || c.neg {
            format!("Noted: you {neg}{verb} {what}.")
        } else {
            format!("Noted: you {verb} {what}. You also told me you {verb} {}.", join_and(&others))
        })
    }
}

/// A clause said back without the words that only made sense in its moment ("I also like
/// jazz" -> "I like jazz").
fn plain(text: &str) -> String {
    let t = tokenize(text);
    let kept: Vec<Tok> =
        t.into_iter().filter(|x| !is(&["also", "too", "again", "even", "anyway", "then"], &x.low)).collect();
    let mut s = join(&kept);
    if text.starts_with(|c: char| c.is_uppercase()) {
        s = capitalize(&s);
    }
    s
}

fn lower_first(s: &str) -> String {
    let t = tokenize(s);
    match t.first() {
        Some(f) if f.cap && f.low != "i" && closed(&f.low) => {
            let mut c = s.chars();
            c.next().map(|x| x.to_lowercase().collect::<String>() + c.as_str()).unwrap_or_default()
        }
        _ => s.to_string(),
    }
}

fn join_or(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [a] => a.clone(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

fn join_and(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [a] => a.clone(),
        [a, b] => format!("{a} and {b}"),
        [rest @ .., last] => format!("{}, and {last}", rest.join(", ")),
    }
}

/// "a dog" -> "the dog": how to refer back to something.
fn definite(text: &str) -> String {
    let folded = crate::language::Folded::new(text);
    for d in ["a ", "an ", "some "] {
        if folded.as_str().starts_with(d) {
            return format!("the {}", folded.original_from(d.len()));
        }
    }
    text.to_string()
}

/// The clauses that state facts. What a thought or a want is about ("Mary wants to visit
/// Rome") is not one: only the wanting is.
fn all_clauses(cs: &[Clause]) -> Vec<&Clause> {
    cs.iter().collect()
}

const SINGLE_VALUED: &[&str] =
    &["name", "age", "birthday", "address", "job", "email", "phone", "favorite", "favourite"];

/// "My name is Bob", "Your name is Sigma": an attribute with one value.
fn single_valued(c: &Clause) -> bool {
    c.verb == "be"
        && !c.neg
        && c.subject.as_ref().is_some_and(|s| {
            s.mods.iter().any(|m| m == "@user" || m == "@sigma") && is(SINGLE_VALUED, s.head.as_str())
                || s.mods.iter().any(|m| m == "favorite" || m == "favourite")
        })
}

/// The content words of an utterance WordNet does not know, that the conversation has not
/// named either: what to ask about.
fn unknown_word(text: &str, known_heads: &[String]) -> Option<String> {
    let t = tokenize(text);
    t.iter()
        .enumerate()
        .find(|(k, x)| {
            let w = x.low.as_str();
            w.len() > 2
                && w.chars().all(|c| c.is_ascii_alphabetic())
                && !x.cap
                && *k > 0
                && !closed(w)
                && !known(w)
                && !known_heads.iter().any(|h| h == w)
                && !is(FILLER, w)
        })
        .map(|(_, x)| {
            // "blorks": ask about a blork.
            let w = x.low.as_str();
            if w.ends_with('s') && !w.ends_with("ss") && w.len() > 4 {
                w[..w.len() - 1].to_string()
            } else {
                w.to_string()
            }
        })
}

// ---------------------------------------------------------------------------------------
// The engine's side

impl crate::SigmaEngine {
    /// The conversation so far (see [`crate::conversation`]).
    pub fn conversation(&self) -> &Conversation {
        &self.conversation
    }

    /// Replaces the memory of what was said with these sentences, oldest first (from storage).
    pub fn load_said(&mut self, sentences: &[String]) -> usize {
        self.conversation.load(sentences)
    }

    /// Forgets a remembered statement, as told and as said.
    pub fn forget_said(&mut self, sentence: &str) -> bool {
        self.conversation.forget(sentence)
    }

    /// The utterance with its pronouns and ellipsis resolved against the conversation.
    pub fn resolve_in_conversation(&mut self, text: &str) -> String {
        self.conversation.resolve(text)
    }

    /// Answers a question in the conversation: what was said, then what was told and the
    /// built-in knowledge ([`answer_text`](Self::answer_text)). `None` when nothing answers;
    /// [`unknown_reply`](Self::unknown_reply) then says what Sigma does not know.
    pub fn answer_in_conversation(&self, question: &str) -> Option<String> {
        // What was said, said back from Sigma's side, comes first; then deduction over it.
        if let Some((a, _)) = self.conversation.answer(question) {
            return Some(a);
        }
        let told = self.told().answer(question);
        if let Some(crate::told::Reply::Answer(a)) = &told {
            if !degenerate(question, a) {
                return Some(a.clone());
            }
        }
        self.answer_text(question).filter(|a| !degenerate(question, a) && !a.starts_with("I don't know"))
    }

    /// Ends a question's turn for a host that answered it itself (the app looks things up on
    /// the web): what was not answered gets [`unknown_reply`](Self::unknown_reply) when it
    /// reads as a question, and the turn is recorded. `None` when there is nothing to say.
    pub fn finish_question(&mut self, said: &str, resolved: &str, answer: Option<String>) -> Option<String> {
        // A pronoun only a guess would settle: asked about, not answered.
        if let Some(a) = self.conversation.unsure.take() {
            return Some(self.clarify(said, resolved.to_string(), a, true).text);
        }
        let reply = match answer {
            Some(a) => {
                self.conversation.last_answer = self.conversation.answer(resolved).map(|(_, c)| c);
                a
            }
            None if read_question(resolved).is_some() => {
                self.conversation.last_answer = None;
                self.unknown_reply(resolved)
            }
            None => return None,
        };
        let pending = self.conversation.pending.clone();
        self.conversation.record(said, resolved, &reply, true);
        self.conversation.pending = pending;
        Some(reply)
    }

    /// What to say when a question has no answer: what exactly is not known, what is known
    /// about the same things, and a question about a word Sigma has never seen.
    pub fn unknown_reply(&mut self, question: &str) -> String {
        let q = read_question(question);
        let what = embedded_question(question);
        let mut reply = match &what {
            Some(w) => format!("I don't know {w}."),
            None => "I don't know.".to_string(),
        };
        let phrases: Vec<Phrase> = q
            .as_ref()
            .map(|q| {
                let mut v: Vec<Phrase> = q.clause.phrases().into_iter().cloned().collect();
                if let Some(c) = &q.clause.content {
                    v.extend(c.phrases().into_iter().cloned());
                }
                v
            })
            .unwrap_or_default();
        let named: Vec<Phrase> =
            phrases.into_iter().filter(|p| !p.pronoun && !p.head.starts_with('@') && p.head != "?").collect();
        let related = self.conversation.about(&named, 2);
        let told = self.told().answer(question);
        if !related.is_empty() {
            reply.push_str(&format!(" What I do know: {}", related.join(" ")));
        } else if let Some(crate::told::Reply::Unknown { closest }) = &told {
            if let Some((s, _)) = closest.first() {
                reply.push_str(&format!(" The closest thing you told me is \"{s}\"."));
            }
        }
        // A word Sigma has never met: ask what it is.
        let heads: Vec<String> = self.conversation.focus.iter().map(|m| m.head.clone()).collect();
        if let Some(word) = unknown_word(question, &heads) {
            let phrase = format!("{} {word}", article(&word));
            reply.push_str(&format!(" What is {phrase}?"));
            self.conversation.set_pending(Some(Pending::Define { phrase, person: false }));
        } else if let Some(p) = named.iter().find(|p| p.name && !self.knows_name(&p.head)) {
            reply.push_str(&format!(" Who or what is {}?", p.text));
            self.conversation.set_pending(Some(Pending::Define { phrase: p.text.clone(), person: true }));
        }
        reply
    }

    fn knows_name(&self, head: &str) -> bool {
        wordnet().has(head, Pos::Noun)
            || self.told().display_of(head).is_some()
            || self
                .conversation
                .said
                .iter()
                .any(|s| s.clauses.iter().any(|c| c.phrases().iter().any(|p| p.head == head)))
    }

    /// Reads a statement the told reader could not take, or that says how the user feels or
    /// what they like, and keeps it. `None` when nothing in it reads as a clause.
    pub fn take_statement(&mut self, text: &str) -> Option<String> {
        let clauses = read_rich(text);
        let first = clauses.first()?.clone();
        let replaced = self.conversation.replaces(text);
        if !self.conversation.remember(text) {
            return None;
        }
        // What it replaces is forgotten by the told reader too, so the two agree ("My name is
        // Bob" after "My name is Alice": the name is Bob, not Alice and Bob).
        if let Some(old) = &replaced {
            self.forget_told(old);
        }
        if let Some(r) = self.conversation.feeling_reply(&first) {
            return Some(r);
        }
        if let Some(r) = self.conversation.liking_reply(&first) {
            return Some(r);
        }
        let said = sentence(&flip_perspective(text.trim().trim_end_matches(['.', '!'])));
        if let Some(old) = replaced {
            return Some(format!(
                "OK, I've updated that: {} (before, you said \"{}\").",
                said.trim_end_matches('.'),
                old
            ));
        }
        // An opinion: keep it as the user's.
        if first.content.is_some()
            && first.subject.as_ref().is_some_and(|s| s.head == "@user")
            && is(ATTITUDE, &first.verb)
        {
            return Some(format!("I'll remember that {}", lower_first(&said)));
        }
        // A long sentence: the plain sentences it was understood as.
        let parts = rich::parts(text);
        if parts.len() > 1 {
            let mut lines: Vec<String> = Vec::new();
            for p in &parts {
                let line = p.shown.clone().unwrap_or_else(|| {
                    p.swaps.iter().fold(p.text.clone(), |s, (from, to)| s.replacen(from.as_str(), to, 1))
                });
                let words: Vec<String> = words_of(&line);
                let said_before = lines.iter().any(|l| {
                    let have = words_of(l);
                    words.iter().all(|w| have.contains(w))
                });
                if !said_before {
                    lines.push(line);
                }
            }
            let lines: Vec<String> =
                lines.iter().map(|l| lower_first(&flip_perspective(l.trim().trim_end_matches(['.', '!'])))).collect();
            return Some(format!("Got it: {}.", lines.join("; ")));
        }
        Some(format!("Got it: {}", lower_first(&said)))
    }

    /// The whole exchange for one utterance: social talk, an answer to what Sigma asked, a
    /// question (answered, or what is not known said), or a statement (told for deduction
    /// and kept as said). The conversation is updated.
    pub fn converse(&mut self, text: &str) -> Response {
        let text: String = text.trim().chars().take(MAX_UTTERANCE).collect();
        if text.is_empty() {
            return Response { text: "I didn't catch that.".into(), ..Default::default() };
        }
        let sentences = crate::told::split_sentences(&text);
        if sentences.len() > 1 {
            let mut replies = Vec::new();
            let mut acts = Vec::new();
            let mut resolved = Vec::new();
            let mut all = Response::default();
            for (k, s) in sentences.iter().take(8).enumerate() {
                // What Sigma asks in reply to one sentence is not answered by the next one
                // said in the same breath.
                let asked = if k > 0 { self.conversation.pending.take() } else { None };
                let r = self.converse_one(s);
                if asked.is_some() && self.conversation.pending.is_none() {
                    self.conversation.pending = asked;
                }
                replies.push(r.text);
                acts.push(r.act);
                resolved.push(r.resolved);
                all.told.extend(r.told);
                all.said.extend(r.said);
                all.replaced.extend(r.replaced);
            }
            // Several statements: one acknowledgement.
            let text = if acts.iter().all(|a| *a == Act::Statement) {
                let said: Vec<String> =
                    resolved.iter().map(|r| lower_first(&flip_perspective(r.trim_end_matches(['.', '!'])))).collect();
                format!("Got it: {}.", said.join("; "))
            } else {
                replies.join(" ")
            };
            let act = acts.last().copied().unwrap_or(Act::Statement);
            return Response { text, act, resolved: resolved.join(" "), ..all };
        }
        self.converse_one(&text)
    }

    fn converse_one(&mut self, text: &str) -> Response {
        let text = text.trim();
        // An answer to what Sigma asked.
        let plain_text = rich::literal(text);
        if let Some((statement, pending)) = self.conversation.complete_pending(plain_text.as_deref().unwrap_or(text)) {
            if let Pending::Pronoun { .. } = pending {
                // The statement as the user meant it, taken as if said so.
                let mut r = self.converse_one(&statement);
                if let Some(t) = self.conversation.turns.back_mut() {
                    t.said = text.to_string();
                }
                r.resolved = statement;
                return r;
            }
            let told = self.tell(&statement).is_ok();
            if let Some(old) = self.conversation.replaces(&statement) {
                self.forget_told(&old);
            }
            let kept = self.conversation.remember(&statement);
            let reply = match pending {
                Pending::Define { .. } => format!("Thanks! Now I know: {}", lower_first(&flip_perspective(&statement))),
                _ => format!("I see. {}", sentence(&flip_perspective(&statement))),
            };
            self.conversation.record(text, &statement, &reply, false);
            return Response {
                text: reply,
                act: Act::Learned,
                told: if told { vec![statement.clone()] } else { vec![] },
                said: if kept { vec![statement.clone()] } else { vec![] },
                resolved: statement,
                replaced: vec![],
            };
        }
        if let Some(act) = social(text) {
            let reply = self.conversation.social_reply(act);
            self.conversation.set_pending(None);
            self.conversation.record(text, text, &reply, false);
            return Response { text: reply, act: Act::Social, resolved: text.to_string(), ..Default::default() };
        }
        let resolved = self.conversation.resolve(text);
        // "Mary met Tom. He …": who "he" is would only be a guess.
        if let Some(a) = self.conversation.unsure.take() {
            let question = resolved.trim_end().ends_with('?');
            return self.clarify(text, resolved, a, question);
        }
        let lower = resolved.trim().to_lowercase();
        // "Why?", "how come?": the reason behind the last answer.
        if is(
            &["why", "why?", "how come", "how come?", "why is that", "why is that?", "why so", "why so?"],
            lower.as_str(),
        ) {
            let reply = match self.conversation.last_answer.as_ref() {
                Some(c) => match &c.because {
                    Some(b) => sentence(&flip_perspective(&b.text)),
                    None => format!("Because you told me: \"{}\". I don't know more than that.", c.text),
                },
                None => "Why what? Tell me what you'd like explained.".to_string(),
            };
            self.conversation.record(text, &resolved, &reply, false);
            return Response { text: reply, act: Act::Answer, resolved, ..Default::default() };
        }
        let question = resolved.trim_end().ends_with('?')
            || read_question(&resolved).is_some() && !resolved.trim_end().ends_with(['.', '!']);
        if question {
            self.conversation.set_pending(None);
            if let Some(about) = tell_me_about(&resolved) {
                let reply = self.describe(&about);
                self.conversation.record(text, &resolved, &reply, true);
                return Response { text: reply, act: Act::Answer, resolved, ..Default::default() };
            }
            let answer = self.answer_in_conversation(&resolved);
            let (reply, act) = match answer {
                Some(a) => {
                    self.conversation.last_answer = self.conversation.answer(&resolved).map(|(_, c)| c);
                    (a, Act::Answer)
                }
                None => {
                    self.conversation.last_answer = None;
                    (self.unknown_reply(&resolved), Act::Unknown)
                }
            };
            let pending = self.conversation.pending.clone();
            self.conversation.record(text, &resolved, &reply, true);
            self.conversation.pending = pending;
            return Response { text: reply, act, resolved, ..Default::default() };
        }
        if let Some(about) = tell_me_about(&resolved) {
            let reply = self.describe(&about);
            self.conversation.record(text, &resolved, &reply, true);
            return Response { text: reply, act: Act::Answer, resolved, ..Default::default() };
        }
        // A statement: told (for deduction) and kept as said.
        self.conversation.set_pending(None);
        // "Bob told Tom that he had won": who won is asked, not guessed.
        if let Some(a) = self.conversation.ambiguous_pronoun(&resolved) {
            return self.clarify(text, resolved, a, false);
        }
        let told_before = self.told().entries().len();
        let mut told = self.tell(&resolved);
        let mut told_sentences: Vec<String> = told
            .is_ok()
            .then(|| self.told().entries().last().map(|e| e.sentence.clone()))
            .flatten()
            .into_iter()
            .collect();
        // A long sentence is told as the plain sentences it is made of, unless it is a rule, a
        // command or a request.
        let parts = rich::parts(&resolved);
        let whole_rule = told.is_ok()
            && matches!(self.told().entries().last().map(|e| &e.clause), Some(crate::told::Clause::Rule { .. }));
        let whole_command = told.as_ref().is_err_and(|e| e.contains("something to do") || e.contains("a request"));
        if parts.len() > 1 && !whole_rule && !whole_command {
            if told.is_ok() && self.told().entries().len() > told_before {
                for s in &told_sentences {
                    self.forget_told(s);
                }
            }
            told_sentences.clear();
            let mut request = None;
            for p in &parts {
                let before = self.told().entries().len();
                match self.tell(&p.text) {
                    Ok(_) if self.told().entries().len() > before => {
                        told_sentences.extend(self.told().entries().last().map(|e| e.sentence.clone()));
                    }
                    Err(e) if e.contains("something to do") || e.contains("a request") || imperative(&p.text) => {
                        request = Some(if imperative(&p.text) { "That is something to do.".to_string() } else { e });
                    }
                    _ => {}
                }
            }
            told = match request {
                // "I want to open Notepad and close it": a request, part of it or whole.
                Some(e) => {
                    for s in &told_sentences {
                        self.forget_told(s);
                    }
                    told_sentences.clear();
                    Err(e)
                }
                None if told_sentences.is_empty() => Err("none of its parts could be told".to_string()),
                None => Ok(format!("Got it: {}.", told_sentences.join("; "))),
            };
        }
        let replaced = self.conversation.replaces(&resolved);
        let before = self.conversation.said.last().map(|s| s.sentence.clone());
        // A rule ("Missiles are weapons.", "When …, …") is the told reader's: deduction uses it.
        let rule = told.is_ok()
            && matches!(self.told().entries().last().map(|e| &e.clause), Some(crate::told::Clause::Rule { .. }));
        // A command ("back up my files") or a request ("I want to …") is not something said
        // about the world: the told reader knows these, and the caller handles them.
        let command = told.as_ref().is_err_and(|e| e.contains("something to do") || e.contains("a request"))
            || imperative(&resolved);
        let taken = if rule || command { None } else { self.take_statement(&resolved) };
        let kept = self
            .conversation
            .said
            .last()
            .map(|s| s.sentence.clone())
            .filter(|k| taken.is_some() && Some(k) != before.as_ref());
        let reply = match (taken, told) {
            (Some(r), _) => Some(r),
            (None, Ok(r)) => Some(r),
            (None, Err(_)) => None,
        };
        let pending = self.conversation.pending.clone();
        let (reply, act) = match reply {
            Some(r) => {
                let feeling = pending.is_some();
                (r, if feeling { Act::Feeling } else { Act::Statement })
            }
            None => {
                let heads: Vec<String> = self.conversation.focus.iter().map(|m| m.head.clone()).collect();
                match unknown_word(&resolved, &heads) {
                    Some(w) => {
                        let phrase = format!("{} {w}", article(&w));
                        self.conversation.set_pending(Some(Pending::Define { phrase: phrase.clone(), person: false }));
                        (format!("I don't know the word \"{w}\" yet. What is {phrase}?"), Act::NotUnderstood)
                    }
                    None => (
                        "I couldn't follow that. Could you say it as a simple sentence, like \"Mary went to Paris\"?"
                            .to_string(),
                        Act::NotUnderstood,
                    ),
                }
            }
        };
        let pending = self.conversation.pending.clone();
        self.conversation.record(text, &resolved, &reply, false);
        self.conversation.pending = pending;
        Response {
            text: reply,
            act,
            resolved,
            told: told_sentences,
            said: kept.into_iter().collect(),
            replaced: replaced.into_iter().collect(),
        }
    }

    /// Asks which one a pronoun stands for, and waits for the answer (see
    /// [`Conversation::complete_pending`]).
    fn clarify(&mut self, said: &str, resolved: String, a: Ambiguity, question: bool) -> Response {
        let reply = Conversation::clarifying_question(&a);
        let pending = Pending::Pronoun { sentence: resolved.clone(), ambiguity: a };
        self.conversation.record(said, &resolved, &reply, question);
        self.conversation.set_pending(Some(pending));
        Response { text: reply, act: Act::Clarify, resolved, ..Default::default() }
    }

    /// "Tell me about Mary": what was said and told about it, and what the knowledge says.
    fn describe(&self, about: &str) -> String {
        let Some((p, _)) = (Reader { t: &tokenize(about) }).np(0, true) else {
            return format!("I don't know anything about {about} yet.");
        };
        let mut lines = self.conversation.about(std::slice::from_ref(&p), 6);
        lines.reverse();
        let what = format!("what is {}?", about);
        if let Some(a) = self.answer_text(&what).filter(|a| !a.starts_with("I don't know") && !degenerate(&what, a)) {
            if !lines.contains(&a) {
                lines.insert(0, a);
            }
        }
        if lines.is_empty() {
            return format!(
                "I don't know anything about {} yet. Tell me about {}!",
                flip_perspective(about),
                it_or_them(&p)
            );
        }
        // After the first sentence, the subject is said as a pronoun: "he" or "she" only when
        // the user said which (a guess can be wrong; the name is never).
        let said_gender =
            |g: &str| self.conversation.genders.get(&p.head).is_some_and(|(x, k)| *x == g && *k == rich::Known::Said);
        let pronoun = if p.plural {
            "They"
        } else if said_gender("he") {
            "He"
        } else if said_gender("she") {
            "She"
        } else if self.conversation.genders.contains_key(&p.head) || p.name && !wordnet().has(&p.head, Pos::Noun) {
            ""
        } else {
            "It"
        };
        let first_text = lines.first().cloned().unwrap_or_default();
        let mut out = vec![first_text];
        for l in lines.iter().skip(1) {
            let subject = capitalize(&p.text);
            if !pronoun.is_empty() && l.starts_with(&format!("{subject} ")) {
                out.push(l.replacen(&subject, pronoun, 1));
            } else {
                out.push(l.clone());
            }
        }
        out.join(" ")
    }
}

fn it_or_them(p: &Phrase) -> &'static str {
    if p.plural || p.name {
        "them"
    } else {
        "it"
    }
}

/// Whether a sentence is a command: it starts with a verb in its base form, with no subject
/// before it ("back up my files", "tidy the desk", "please open Notepad").
fn imperative(text: &str) -> bool {
    let t = tokenize(text);
    let Some(first) = t.iter().find(|x| !is(&["please", "now", "just", "then", "and", "so", "ok", "okay"], &x.low))
    else {
        return false;
    };
    let w = first.low.as_str();
    if closed(w) || is_number(w) || (first.cap && wordnet().is_name(w)) {
        return false;
    }
    // "Bob gave …", "Rain falls": a verb right after it makes the first word the subject.
    let k = t.iter().position(|x| std::ptr::eq(x, first)).unwrap_or(0);
    let next = t.get(k + 1).map_or("", |x| x.low.as_str());
    let verb_next =
        is(BE, next) || is(HAVE, next) || is(DO, next) || is(MODALS, next) || is(NEG, next) || marked_verb(next);
    // "Bob and Alice went …": names, not a command to bob.
    if first.cap && next == "and" && t.get(k + 2).is_some_and(|x| x.cap && !closed(&x.low)) {
        return false;
    }
    verb_base(w).is_some_and(|b| b == w) && !is(BE, w) && !verb_next
}

/// "Tell me about X", "what do you know about X": X.
pub(crate) fn tell_me_about(text: &str) -> Option<String> {
    let t = text.trim().trim_end_matches(['?', '.', '!']);
    // Found in the folded words, cut from the words as said (see `Folded`).
    let folded = crate::language::Folded::new(t);
    for lead in [
        "tell me about ",
        "what do you know about ",
        "what can you tell me about ",
        "talk about ",
        "tell me more about ",
    ] {
        if folded.as_str().starts_with(lead) {
            let rest = folded.original_from(lead.len());
            if !rest.trim().is_empty() {
                return Some(rest.trim().to_string());
            }
        }
    }
    None
}

/// An answer that only repeats the question's words ("What is my name?" -> "My name.").
fn degenerate(question: &str, answer: &str) -> bool {
    let q = crate::language::normalize(question);
    let a = crate::language::normalize(answer);
    !a.is_empty() && a.split_whitespace().all(|w| q.split_whitespace().any(|x| x == w))
}
