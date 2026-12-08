//! Looking an answer up on the web when Sigma's own knowledge has none, without a language
//! model: the question becomes a search, and the answer is the text a search service returns.
//!
//! Google's own search API is closed to new users (and ends on 1 January 2027), so Sigma
//! asks two services that need no key or account:
//!
//! * **DuckDuckGo Instant Answers** (`api.duckduckgo.com`), for direct answers ("Answer"),
//!   dictionary definitions and the abstract of the topic a question is about.
//! * **Wikipedia's search** (`en.wikipedia.org/w/api.php`), whose best match's opening
//!   sentences answer most "what is / who is / where is" questions.
//!
//! When neither has an answer, the caller can open a Google search for the question in the
//! user's browser ([`google_url`]), so the user still gets Google's results.
//!
//! This module only builds the requests and reads the responses; fetching them is the
//! caller's (the app has the network). What is found is learned: the question and its answer
//! are kept ([`Learned`]) so the same question is answered again without the network, and
//! the answer's first sentence is offered to the English reader ([`crate::told`]) as a fact
//! ([`sentences_to_learn`]).

use crate::language::normalize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Longest answer kept (characters).
pub const MAX_ANSWER: usize = 600;
/// Most learned answers kept.
pub const MAX_LEARNED: usize = 2000;
/// How the app identifies itself to the search services (Wikipedia asks for one).
pub const USER_AGENT: &str = "SigmaAgent/0.1 (cognitive agent; web lookups)";

/// Words that do not say what a question is about.
const STOP: &[&str] = &[
    "a",
    "an",
    "the",
    "what",
    "who",
    "whom",
    "whose",
    "where",
    "when",
    "which",
    "why",
    "how",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "do",
    "does",
    "did",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "by",
    "with",
    "about",
    "and",
    "or",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "there",
    "can",
    "could",
    "would",
    "should",
    "will",
    "much",
    "many",
    "long",
    "far",
    "old",
    "big",
    "tell",
    "me",
    "please",
    "sigma",
    "hey",
    "you",
    "know",
    "called",
    "mean",
    "means",
    "meaning",
    "define",
    "definition",
    "google",
    "search",
    "look",
    "up",
    "web",
    "internet",
    "online",
    "find",
    "out",
    "next",
    "now",
    "else",
    "time",
    "today",
    "happening",
    "going",
    "new",
    "wrong",
    "up",
    "doing",
    "happened",
    "should",
    "shall",
    "let",
    "us",
];

/// Question words that start a question the web can answer (polar questions such as "is the
/// door open?" are about Sigma's own world, so they are never searched).
const WH: &[&str] = &["what", "who", "whom", "whose", "where", "when", "which", "why", "how", "define"];

/// Words that make a question personal: the web cannot know about "my keys" or "your name".
const PERSONAL: &[&str] = &["i", "me", "my", "mine", "myself", "we", "our", "us", "you", "your", "yours", "yourself"];

/// Something found on the web.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    /// The answer, as one to three sentences.
    pub text: String,
    /// The service or site it came from ("Wikipedia", "DuckDuckGo").
    pub source: String,
    /// Where it can be read in full; may be empty.
    pub url: String,
}

impl Found {
    /// The reply to the user: the answer and where it came from.
    pub fn say(&self) -> String {
        format!("{} (from {})", self.text, self.source)
    }
}

/// An explicit request to look something up: "google the speed of light", "search Google for
/// Marie Curie", "search the web for …", "look up Ada Lovelace", "look Ada Lovelace up".
/// Returns what to search for.
pub fn lookup_request(text: &str) -> Option<String> {
    let t = text.trim().trim_end_matches(['?', '.', '!']).trim();
    // Prefixes are matched in the text itself (ASCII, case aside), never in a lowercased copy:
    // lowercasing can change a string's length ("İ" is 2 bytes, "i̇" 3), and positions found
    // in the copy would then cut the original in the wrong place.
    let t = strip_prefix_ci(t, "sigma,").or_else(|| strip_prefix_ci(t, "sigma ")).unwrap_or(t).trim_start();
    const PREFIXES: &[&str] = &[
        "search google for ",
        "search the web for ",
        "search the internet for ",
        "search online for ",
        "search for ",
        "google search ",
        "google for ",
        "google ",
        "look up ",
        "find out ",
    ];
    for p in PREFIXES {
        if let Some(rest) = strip_prefix_ci(t, p) {
            let rest = rest.trim();
            return (!rest.is_empty()).then(|| rest.to_string());
        }
    }
    if let Some(rest) = strip_prefix_ci(t, "look ").and_then(|r| strip_suffix_ci(r, " up")) {
        return (!rest.trim().is_empty()).then(|| rest.trim().to_string());
    }
    None
}

/// `s` without `prefix` (ASCII, compared without case), if it starts with it.
pub(crate) fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then(|| &s[prefix.len()..])
}

/// `s` without `suffix` (ASCII, compared without case), if it ends with it.
pub(crate) fn strip_suffix_ci<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let at = s.len().checked_sub(suffix.len())?;
    let tail = s.get(at..)?;
    tail.eq_ignore_ascii_case(suffix).then(|| &s[..at])
}

/// Whether a question Sigma could not answer itself is one to look up on the web: it asks
/// what, who, where, when, which, why or how about something, and not about the user or Sigma.
pub fn worth_searching(question: &str) -> bool {
    let words: Vec<String> = normalize(question).split(' ').map(String::from).collect();
    let Some(first) = words.iter().find(|w| *w != "sigma" && *w != "hey" && *w != "please") else {
        return false;
    };
    WH.contains(&first.as_str())
        && !words.iter().any(|w| PERSONAL.contains(&w.as_str()))
        && !topic_words(question).is_empty()
}

/// Whether a reply from Sigma's own knowledge means it does not know at all. "I don't know.
/// The closest thing you told me is …" is about what the user told, so it is kept.
pub fn is_unknown(reply: Option<&str>) -> bool {
    reply.is_none_or(|r| {
        let r = r.trim();
        r.is_empty() || r == "I don't know." || r == "I don't know"
    })
}

/// The words a question is about ("What is the capital of France?" -> capital, france).
pub fn topic_words(question: &str) -> Vec<String> {
    normalize(question).split(' ').filter(|w| !w.is_empty() && !STOP.contains(w)).map(String::from).collect()
}

/// What to search for: the question without its question words ("What is the capital of
/// France?" -> "capital of France"). The original casing is kept, for names.
pub fn search_terms(question: &str) -> String {
    const LEADING: &[&str] = &[
        "what", "who", "whom", "whose", "where", "when", "which", "why", "how", "is", "are", "was", "were", "do",
        "does", "did", "a", "an", "the", "define", "tell", "me", "about", "please", "sigma", "hey", "can", "you",
        "could", "s",
    ];
    let words: Vec<&str> =
        question.split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '\'')).filter(|w| !w.is_empty()).collect();
    let start = words.iter().position(|w| !LEADING.contains(&w.to_lowercase().trim_end_matches("'s"))).unwrap_or(0);
    let terms = words[start..].join(" ");
    if terms.is_empty() {
        question.trim().trim_end_matches('?').to_string()
    } else {
        terms
    }
}

/// Percent-encodes a query parameter.
fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// DuckDuckGo's Instant Answer request for `query`.
pub fn duckduckgo_url(query: &str) -> String {
    format!(
        "https://api.duckduckgo.com/?q={}&format=json&no_html=1&no_redirect=1&skip_disambig=1&t=sigma",
        encode(query)
    )
}

/// Wikipedia's search for `query`, with the opening sentences of the best matches.
pub fn wikipedia_url(query: &str) -> String {
    format!(
        "https://en.wikipedia.org/w/api.php?action=query&format=json&formatversion=2&redirects=1\
         &generator=search&gsrsearch={}&gsrlimit=3&prop=extracts%7Cinfo&inprop=url&exintro=1\
         &explaintext=1&exsentences=3",
        encode(query)
    )
}

/// A Google search for `query`, to open in the user's browser.
pub fn google_url(query: &str) -> String {
    format!("https://www.google.com/search?q={}", encode(query))
}

/// The first `n` sentences of `text`, at most [`MAX_ANSWER`] characters.
pub fn first_sentences(text: &str, n: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut end = text.len();
    let mut count = 0;
    let bytes = text.as_bytes();
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?') && bytes.get(i + 1).is_none_or(|b| *b == b' ') {
            // "St. Louis", "e.g. this", "U.S. state": a short word before the stop is no end.
            let word = text[..i].rsplit(' ').next().unwrap_or("");
            let abbreviation = c == '.'
                && (word.len() <= 2 && word.chars().next().is_some_and(char::is_uppercase)
                    || ["e.g", "i.e", "etc", "Mr", "Mrs", "Dr", "St", "vs", "c", "ca"].contains(&word));
            if abbreviation {
                continue;
            }
            count += 1;
            if count == n {
                end = i + 1;
                break;
            }
        }
    }
    let s = &text[..end];
    if s.chars().count() <= MAX_ANSWER {
        return s.to_string();
    }
    let cut: String = s.chars().take(MAX_ANSWER - 1).collect();
    format!("{}…", cut.rsplit_once(' ').map_or(cut.as_str(), |(a, _)| a))
}

/// Whether `text` is about the question: it shares at least one of its topic words.
fn relevant(text: &str, question: &str) -> bool {
    let topic = topic_words(question);
    if topic.is_empty() {
        return true;
    }
    let words: Vec<String> = normalize(text).split(' ').map(String::from).collect();
    topic
        .iter()
        .any(|t| words.iter().any(|w| w == t || w.strip_suffix('s') == Some(t) || t.strip_suffix('s') == Some(w)))
}

fn string<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).map(str::trim).unwrap_or("")
}

/// Reads DuckDuckGo's Instant Answer response: a direct answer, else the abstract of the
/// topic, else a definition. None when it has none, or none about the question.
pub fn read_duckduckgo(json: &str, question: &str) -> Option<Found> {
    let v: Value = serde_json::from_str(json).ok()?;
    let url = string(&v, "AbstractURL").to_string();
    let answer = string(&v, "Answer");
    if !answer.is_empty() {
        return Some(Found { text: first_sentences(answer, 2), source: "DuckDuckGo".into(), url });
    }
    let abstract_text = string(&v, "AbstractText");
    if !abstract_text.is_empty() && relevant(abstract_text, question) {
        let source = match string(&v, "AbstractSource") {
            "" => "DuckDuckGo".to_string(),
            s => s.to_string(),
        };
        return Some(Found { text: first_sentences(abstract_text, 2), source, url });
    }
    let definition = string(&v, "Definition");
    if !definition.is_empty() {
        let source = match string(&v, "DefinitionSource") {
            "" => "DuckDuckGo".to_string(),
            s => s.to_string(),
        };
        return Some(Found {
            text: first_sentences(definition, 2),
            source,
            url: string(&v, "DefinitionURL").to_string(),
        });
    }
    None
}

/// Reads Wikipedia's search response: the opening sentences of the best match that is about
/// the question and is not a disambiguation page.
pub fn read_wikipedia(json: &str, question: &str) -> Option<Found> {
    let v: Value = serde_json::from_str(json).ok()?;
    let mut pages: Vec<&Value> = v.get("query")?.get("pages")?.as_array()?.iter().collect();
    pages.sort_by_key(|p| p.get("index").and_then(Value::as_u64).unwrap_or(u64::MAX));
    pages.into_iter().find_map(|p| {
        let title = string(p, "title");
        let extract = without_list_preamble(string(p, "extract"));
        let disambiguation = extract.contains("may refer to") || extract.contains("may also refer to");
        if extract.is_empty() || disambiguation || !relevant(&format!("{title} {extract}"), question) {
            return None;
        }
        // The first two sentences: the definition and usually the fact asked about.
        Some(Found { text: first_sentences(extract, 2), source: "Wikipedia".into(), url: string(p, "fullurl").into() })
    })
}

/// A list article opens with "This is a (chronological) list of …", which says nothing; the
/// answer is in the sentences after it.
fn without_list_preamble(extract: &str) -> &str {
    let first = first_sentences(extract, 1);
    let lower = first.to_lowercase();
    if (lower.starts_with("this is a") || lower.starts_with("this article is a")) && lower.contains("list") {
        if let Some(i) = extract.find(first.trim_end_matches('…')).map(|i| i + first.len()) {
            return extract.get(i..).unwrap_or("").trim();
        }
    }
    extract
}

/// The answer's first sentence, made plain enough for the English reader to take as a fact,
/// as candidates from the closest to the text to the plainest: what is in brackets is
/// dropped, and the sentence ends at its first clause ("Paris (… [paʁi]) is the capital and
/// largest city of France, with …" -> "Paris is the capital and largest city of France.");
/// a coordination is split too ("Paris is the capital of France.", "Paris is the largest
/// city of France."). Empty when there is no plain statement in it.
pub fn sentences_to_learn(found: &Found) -> Vec<String> {
    let first = first_sentences(&found.text, 1);
    let mut plain = String::new();
    let mut depth = 0usize;
    for c in first.chars() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            _ if depth == 0 => plain.push(c),
            _ => {}
        }
    }
    let plain = plain.split_whitespace().collect::<Vec<_>>().join(" ").replace(" ,", ",");
    let end = plain.find([',', ';', ':', '—', '–']).unwrap_or(plain.len());
    let clause = plain[..end].trim().trim_end_matches(['.', '!', '?']).trim();
    let words: Vec<&str> = clause.split(' ').collect();
    let Some(verb) = words.iter().position(|w| ["is", "are", "was", "were"].contains(w)) else {
        return Vec::new();
    };
    // "This is …", "It was …": a pronoun says nothing on its own.
    const PRONOUNS: &[&str] = &["this", "that", "it", "these", "those", "they", "he", "she", "there", "here"];
    if verb == 0 || !(3..=25).contains(&words.len()) || PRONOUNS.contains(&words[0].to_lowercase().as_str()) {
        return Vec::new();
    }
    let mut out = vec![format!("{clause}.")];
    // "S is the A and B C of D": "S is the A of D." and "S is the B C of D.".
    let (subject, predicate) = (words[..=verb].join(" "), &words[verb + 1..]);
    if let Some(and) = predicate.iter().position(|w| *w == "and") {
        let (left, right) = (&predicate[..and], &predicate[and + 1..]);
        let det = left.first().filter(|d| ["a", "an", "the"].contains(d)).copied();
        const PREPS: &[&str] = &["of", "in", "from", "on", "at", "for"];
        // The left part takes the right part's place, unless it has its own.
        match right.iter().position(|w| PREPS.contains(w)) {
            Some(tail) if !left.iter().any(|w| PREPS.contains(w)) => {
                out.push(format!("{subject} {} {}.", left.join(" "), right[tail..].join(" ")))
            }
            _ if left.len() > 1 => out.push(format!("{subject} {}.", left.join(" "))),
            _ => {}
        }
        if !right.is_empty() {
            let det = det.filter(|_| !["a", "an", "the"].contains(&right[0]));
            out.push(format!("{subject} {}{}.", det.map_or(String::new(), |d| format!("{d} ")), right.join(" ")));
        }
    }
    out
}

/// Answers learned from the web, by question.
#[derive(Clone, Debug, Default)]
pub struct Learned {
    answers: BTreeMap<String, String>,
}

impl Learned {
    /// The answer learned for this question (asked in any wording that normalizes the same).
    pub fn answer(&self, question: &str) -> Option<&str> {
        self.answers.get(&key(question)).map(String::as_str)
    }

    /// Keeps an answer. False if there is no room or it is empty.
    pub fn learn(&mut self, question: &str, answer: &str) -> bool {
        let (k, answer) = (key(question), answer.trim());
        if k.is_empty() || answer.is_empty() || (self.answers.len() >= MAX_LEARNED && !self.answers.contains_key(&k)) {
            return false;
        }
        self.answers.insert(k, answer.chars().take(MAX_ANSWER + 40).collect());
        true
    }

    pub fn forget(&mut self, question: &str) -> bool {
        self.answers.remove(&key(question)).is_some()
    }

    pub fn len(&self) -> usize {
        self.answers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.answers.is_empty()
    }
}

/// How a question is keyed: normalized, and a request to look it up is the same as asking it
/// ("google the speed of light" and "what is the speed of light?" both key "speed of light").
/// The question word stays in the key when it asks for a kind of answer other than "what"
/// does: "who is Paris?" (a person) keys "who: paris", "where is Paris?" (a place) "where:
/// paris", so an answer learned for one is never given for the other.
pub fn key(question: &str) -> String {
    let q = lookup_request(question).unwrap_or_else(|| question.to_string());
    let terms = normalize(&search_terms(&q));
    match answer_kind(&q) {
        Some(kind) if !terms.is_empty() => format!("{kind}: {terms}"),
        _ => terms,
    }
}

/// How answers were keyed before the question word was kept (see [`key`]): still read, so
/// what was learned then is not lost.
pub fn legacy_key(question: &str) -> String {
    let q = lookup_request(question).unwrap_or_else(|| question.to_string());
    normalize(&search_terms(&q))
}

/// The kind of answer a question asks for, by its question word, when it is not "what" (or
/// "define", or none: those ask what something is, as a bare lookup does).
fn answer_kind(question: &str) -> Option<&'static str> {
    const FILLERS: &[&str] =
        &["sigma", "hey", "please", "and", "so", "ok", "okay", "tell", "me", "can", "could", "you"];
    let normalized = normalize(question);
    let first = normalized.split(' ').find(|w| !FILLERS.contains(w))?;
    Some(match first {
        "who" | "whom" | "whose" => "who",
        "where" => "where",
        "when" => "when",
        "why" => "why",
        "how" => "how",
        "which" => "which",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------
// The engine

impl crate::SigmaEngine {
    /// What Sigma learned on the web.
    pub fn learned(&self) -> &Learned {
        &self.learned
    }

    /// Whether a question Sigma cannot answer is one to look up on the web: it is
    /// [`worth_searching`], and it is not about what the user told (a told sentence has every
    /// word it is about: "Who is a criminal?" after "… that American is a criminal.").
    pub fn should_search_web(&self, question: &str) -> bool {
        if !worth_searching(question) {
            return false;
        }
        let topic = topic_words(question);
        !self.told.entries().iter().any(|e| {
            let words: Vec<String> = normalize(&e.sentence).split(' ').map(String::from).collect();
            topic.iter().all(|t| words.iter().any(|w| w == t || w.strip_suffix('s') == Some(t)))
        })
    }

    /// Keeps an answer found on the web, so the question is answered again offline.
    pub fn learn_answer(&mut self, question: &str, answer: &str) -> bool {
        self.learned.learn(question, answer)
    }

    /// Replaces the learned answers with these `(question, answer)` pairs.
    pub fn load_learned(&mut self, pairs: &[(String, String)]) {
        self.learned = Learned::default();
        for (q, a) in pairs {
            self.learned.learn(q, a);
        }
    }
}
