//! Paraphrased commands: the many ways people ask for one thing, read as the plain command.
//!
//! The desktop commands ([`crate::desktop::from_words`]) expect a command verb first: "open
//! notepad", "close chrome", "type hello". People rarely talk like that. They wrap the
//! command in a request ("I'd like you to open Notepad", "would you mind closing Chrome?",
//! "I was wondering if you could open Notepad"), use another verb for it ("fire up
//! Notepad", "shut down Chrome", "tap on Save"), add courtesy at the end ("… for me,
//! thanks") or give several commands at once ("open Notepad and then type hello").
//!
//! This module rewrites such an utterance into the plain commands it asks for, without any
//! language model:
//!
//! 1. **The request around the command.** Words before the command verb are dropped when
//!    they are only a request frame: politeness, modals, "I want you to", "go ahead and",
//!    "is it possible to". If the frame has a subject ("I", "you"), it must also ask for
//!    something ("could", "want", "please"…), so "I open Notepad every day" is not a
//!    command. A negation ("could you not…") keeps it from being one too.
//! 2. **Another verb for the command.** A fixed table of everyday verbs and phrasal verbs
//!    ("fire up", "bring up", "shut down", "tap on"), then WordNet ([`crate::wordnet`]) for
//!    other verbs that share a common sense with a command verb ("shut" is "close"). The verb
//!    can be in its "-ing" form after "would you mind" or "how about".
//! 3. **Courtesy and naming around the object.** "… for me", "… please", "… thanks", "the
//!    app called Notepad".
//! 4. **Several commands.** The utterance is split at "and", "then", "and then" and commas
//!    when each part is a command by itself ("open notepad and type hello" is two commands,
//!    "type rock and roll" is one).
//!
//! When the command is clear but what it is about is missing ("open", "could you type
//! something"), [`clarify`] gives the question to ask ("What should I open?") and the
//! words to put before the answer, so the reply "Notepad" is read as "open Notepad".

use crate::desktop::Key;
use crate::wordnet::{wordnet, Pos};

/// Most commands read from one utterance.
pub const MAX_COMMANDS: usize = 4;

/// Words that may stand before a command and only ask for it.
const FRAME: &[&str] = &[
    "please",
    "pls",
    "plz",
    "kindly",
    "sigma",
    "hey",
    "hi",
    "hello",
    "ok",
    "okay",
    "alright",
    "right",
    "so",
    "now",
    "then",
    "just",
    "and",
    "also",
    "quickly",
    "maybe",
    "perhaps",
    "possibly",
    "actually",
    "first",
    "next",
    "finally",
    "can",
    "could",
    "would",
    "will",
    "shall",
    "you",
    "u",
    "ya",
    "i",
    "we",
    "me",
    "us",
    "want",
    "wanna",
    "need",
    "needs",
    "like",
    "love",
    "wish",
    "id",
    "be",
    "able",
    "to",
    "is",
    "it",
    "possible",
    "for",
    "if",
    "wonder",
    "wondering",
    "was",
    "were",
    "am",
    "are",
    "do",
    "think",
    "mind",
    "go",
    "ahead",
    "let",
    "lets",
    "help",
    "try",
    "make",
    "sure",
    "remember",
    "gonna",
    "going",
    "time",
    "its",
    "how",
    "about",
    "please",
    "kind",
    "enough",
    "the",
    "favor",
    "favour",
    "a",
    "of",
    "there",
    "anyway",
    "well",
    "oh",
    "um",
    "uh",
    "hmm",
    "dear",
    "buddy",
    "really",
    "appreciate",
    "great",
    "nice",
    "should",
    "must",
    "have",
    "got",
    "ask",
    "asking",
];
/// Frame words that ask for something; a frame with a subject needs one.
const REQUEST: &[&str] = &[
    "please",
    "pls",
    "plz",
    "kindly",
    "can",
    "could",
    "would",
    "will",
    "shall",
    "want",
    "wanna",
    "need",
    "needs",
    "like",
    "love",
    "wish",
    "id",
    "possible",
    "mind",
    "ahead",
    "let",
    "lets",
    "help",
    "try",
    "remember",
    "sure",
    "time",
    "about",
    "able",
    "favor",
    "favour",
    "appreciate",
    "ask",
    "asking",
];
/// Subjects: a frame that has one must ask for something.
const SUBJECTS: &[&str] = &["i", "we", "you", "u", "ya"];
/// Frame words after which a command verb may be in its "-ing" form.
const ING_AFTER: &[&str] = &["mind", "about", "try", "trying", "start", "keep"];

/// Phrasal and plain verbs for each command, longest first within a command. The first word
/// of the canonical form is what [`crate::desktop::from_words`] understands.
const VERBS: &[(&str, &str)] = &[
    ("double click on", "double click"),
    ("double click", "double click"),
    ("double-click on", "double click"),
    ("double-click", "double click"),
    ("doubleclick", "double click"),
    ("double tap on", "double click"),
    ("double tap", "double click"),
    ("right click on", "right click"),
    ("right click", "right click"),
    ("right-click on", "right click"),
    ("right-click", "right click"),
    ("rightclick", "right click"),
    ("left click on", "click"),
    ("left click", "click"),
    ("click on", "click"),
    ("click", "click"),
    ("tap on", "click"),
    ("tap", "click"),
    ("fire up", "open"),
    ("bring up", "open"),
    ("pull up", "open"),
    ("boot up", "open"),
    ("start up", "open"),
    ("open up", "open"),
    ("load up", "open"),
    ("open", "open"),
    ("launch", "open"),
    ("start", "open"),
    ("run", "open"),
    ("load", "open"),
    ("shut down", "close"),
    ("close down", "close"),
    ("close out", "close"),
    ("get rid of", "close"),
    ("close", "close"),
    ("shut", "close"),
    ("quit", "close"),
    ("exit", "close"),
    ("kill", "close"),
    ("terminate", "close"),
    ("dismiss", "close"),
    ("type in", "type"),
    ("type out", "type"),
    ("key in", "type"),
    ("type", "type"),
    ("write", "type"),
    ("enter", "type"),
    ("input", "type"),
    ("press", "press"),
    ("hit", "press"),
    ("push", "press"),
    ("scroll", "scroll"),
];
/// Command verbs other verbs are compared with in WordNet.
const WORDNET_VERBS: &[(&str, &str)] = &[("open", "open"), ("close", "close"), ("launch", "open")];
/// Words Sigma already reads as its own commands ("stop" cancels), never as a window to close.
const NOT_COMMANDS: &[&str] = &["stop", "cancel", "end", "finish", "undo", "abort", "halt", "continue", "pause"];
/// Verbs that only mean "type" when what follows is quoted ("write 'hello'"), since "write
/// an email" or "enter the room" are not typing.
const QUOTED_ONLY: &[&str] = &["write", "enter", "input"];
/// "Start", "run" and "load" also start Sigma's own tasks ("start the backup"); those are
/// not apps to open.
const NOT_APPS: &[&str] = &[
    "backup", "back", "backups", "scan", "sync", "update", "again", "over", "it", "that", "cycle", "routine", "routines",
    "test", "tests", "check", "thinking",
];
/// Things a window close must never be read as ("shut down the computer").
const NOT_WINDOWS: &[&str] = &["computer", "pc", "laptop", "system", "machine", "sigma", "yourself", "everything"];

/// Courtesy at the end of a command, longest first.
const TAILS: &[&str] = &[
    "if you do not mind",
    "if you would not mind",
    "if you would",
    "if you could",
    "if you can",
    "if possible",
    "when you can",
    "when you get a chance",
    "thank you",
    "real quick",
    "right now",
    "right away",
    "for me",
    "for us",
    "thanks",
    "please",
    "pls",
    "now",
    "quickly",
    "asap",
    "again",
    "sigma",
];
/// Naming around the object: "the app called Notepad" is "Notepad".
const CALLED: &[&str] = &["called", "named"];
/// Where one command ends and the next may start.
const SEPARATORS: &[&[&str]] = &[&["and", "then"], &["and", "also"], &["after", "that"], &["and"], &["then"]];

/// One word of the utterance: as said (case kept, outer punctuation dropped) and lowercased.
#[derive(Clone, Debug)]
struct Token {
    said: String,
    key: String,
    /// A comma, semicolon or full stop followed the word.
    pause: bool,
}

fn tokens(text: &str) -> Vec<Token> {
    let text = text.replace(['’', '‘'], "'");
    text.split_whitespace()
        .filter_map(|raw| {
            let pause = raw.ends_with([',', ';', '.', '!', '?']);
            let said = raw.trim_matches(|c: char| !c.is_alphanumeric() && !"'\"+-.".contains(c));
            let said = said.trim_end_matches(['.', ',']);
            let key: String =
                said.to_lowercase().chars().filter(|c| c.is_alphanumeric() || "+-".contains(*c)).collect();
            // "I'd" -> "id", "let's" -> "lets", "don't" -> "dont".
            (!key.is_empty() || said.contains('"') || said.contains('\'')).then(|| Token {
                said: said.to_string(),
                key,
                pause,
            })
        })
        .collect()
}

/// A command verb found at `at`: its canonical form, how many words it takes, and whether
/// it was said in its "-ing" form.
struct Verb {
    canonical: &'static str,
    said: String,
    len: usize,
}

/// The base form of a verb said as "opening", "closes" or "opened", with the kind of ending.
fn verb_base(word: &str) -> (String, &'static str) {
    if VERBS.iter().any(|(p, _)| p.split(' ').next() == Some(word)) {
        return (word.to_string(), "");
    }
    for (suffix, kind) in [("ing", "ing"), ("ed", "ed"), ("es", "s"), ("s", "s")] {
        if word.len() > suffix.len() + 2 && word.ends_with(suffix) {
            if let Some(base) = wordnet().base_forms(word, Pos::Verb).into_iter().next() {
                if base != word {
                    return (base, kind);
                }
            }
            // Not in WordNet: "doubleclicking" -> "doubleclick", "typing" -> "typ" -> "type".
            let stem = &word[..word.len() - suffix.len()];
            let stem = if stem.len() > 2 && stem.as_bytes()[stem.len() - 1] == stem.as_bytes()[stem.len() - 2] {
                &stem[..stem.len() - 1]
            } else {
                stem
            };
            return (stem.to_string(), kind);
        }
    }
    (word.to_string(), "")
}

/// The command verb that starts at `at`, if any. `ing` allows the "-ing" form.
fn verb_at(toks: &[Token], at: usize, ing: bool) -> Option<Verb> {
    let first = toks.get(at)?;
    let (base, ending) = verb_base(&first.key);
    let first_forms: Vec<&str> = match ending {
        "" => vec![first.key.as_str()],
        "ing" if ing => vec![base.as_str()],
        _ => vec![],
    };
    if first_forms.is_empty() {
        return None;
    }
    for &(phrase, canonical) in VERBS {
        let words: Vec<&str> = phrase.split(' ').collect();
        if at + words.len() > toks.len() || !first_forms.contains(&words[0]) {
            continue;
        }
        if words[1..].iter().zip(&toks[at + 1..]).all(|(w, t)| *w == t.key) {
            return Some(Verb { canonical, said: words[0].to_string(), len: words.len() });
        }
    }
    // Another verb with the same common sense: "shut" for "close".
    let wn = wordnet();
    let word = first_forms[0];
    if word.len() >= 3 && wn.has(word, Pos::Verb) && !FRAME.contains(&word) && !NOT_COMMANDS.contains(&word) {
        for &(target, canonical) in WORDNET_VERBS {
            if wn.same_meaning(word, target, Pos::Verb) >= 0.8 {
                return Some(Verb { canonical, said: word.to_string(), len: 1 });
            }
        }
    }
    None
}

/// Where the command starts: the first command verb whose words before it are only a
/// request frame. Returns the verb and its position.
fn find_command(toks: &[Token]) -> Option<(usize, Verb)> {
    for at in 0..toks.len().min(14) {
        let frame = &toks[..at];
        let ing = frame.last().is_some_and(|t| ING_AFTER.contains(&t.key.as_str()));
        if let Some(verb) = verb_at(toks, at, ing) {
            if frame_ok(frame) {
                return Some((at, verb));
            }
        }
        if !FRAME.contains(&toks[at].key.as_str()) && !is_frame_contraction(&toks[at].key) {
            return None;
        }
    }
    None
}

/// "I'd", "you'd", "it's", "let's" and friends, after their apostrophe was dropped.
fn is_frame_contraction(key: &str) -> bool {
    matches!(key, "id" | "youd" | "wed" | "its" | "lets" | "im" | "ill" | "youll" | "itd" | "wouldnt" | "couldnt")
}

fn frame_ok(frame: &[Token]) -> bool {
    let has = |set: &[&str]| frame.iter().any(|t| set.contains(&t.key.as_str()));
    let subject = has(SUBJECTS) || frame.iter().any(|t| matches!(t.key.as_str(), "id" | "youd" | "wed" | "im"));
    let request = has(REQUEST) || frame.iter().any(|t| is_frame_contraction(&t.key) && t.key != "im");
    // "wouldn't you open…" is still a request, but "can you not open…" is not.
    let negated = frame.iter().any(|t| matches!(t.key.as_str(), "not" | "dont" | "never" | "no"));
    !negated && (!subject || request)
}

/// Drops courtesy at the end and naming around the object.
fn trim_object(obj: Vec<Token>) -> Vec<Token> {
    let mut obj = trim_tail(obj);
    // "the app called Notepad", "a program named Paint".
    if let Some(k) = obj.iter().position(|t| CALLED.contains(&t.key.as_str())) {
        if k + 1 < obj.len() && k <= 3 {
            obj.drain(..=k);
        }
    }
    obj
}

/// Drops courtesy at the end: "… for me, thanks".
fn trim_tail(mut obj: Vec<Token>) -> Vec<Token> {
    loop {
        let before = obj.len();
        while obj.last().is_some_and(|t| t.key.is_empty() || matches!(t.key.as_str(), "and" | "then" | "so")) {
            obj.pop();
        }
        for tail in TAILS {
            let words: Vec<&str> = tail.split(' ').collect();
            if obj.len() > words.len() && obj[obj.len() - words.len()..].iter().zip(&words).all(|(t, w)| t.key == *w) {
                obj.truncate(obj.len() - words.len());
                break;
            }
        }
        if obj.len() == before {
            break;
        }
    }
    obj
}

/// Rewrites one clause as a plain command ("open notepad"), or `None` when it is not one.
fn clause_command(toks: &[Token]) -> Option<String> {
    let (at, verb) = find_command(toks)?;
    let obj = trim_object(toks[at + verb.len..].to_vec());
    let keys: Vec<&str> = obj.iter().map(|t| t.key.as_str()).collect();
    let said = |o: &[Token]| o.iter().map(|t| t.said.as_str()).collect::<Vec<_>>().join(" ");
    let quoted = obj.first().is_some_and(|t| t.said.starts_with(['"', '\'']));
    let unquote = |s: String| s.trim_matches(|c| c == '"' || c == '\'').to_string();
    match verb.canonical {
        "open" => {
            if obj.is_empty() {
                return None;
            }
            if verb.said != "open" && verb.said != "launch" && keys.iter().any(|k| NOT_APPS.contains(k)) {
                return None;
            }
            Some(format!("open {}", said(&obj)))
        }
        "close" => {
            if keys.iter().any(|k| NOT_WINDOWS.contains(k)) {
                return None;
            }
            Some(if obj.is_empty() { "close".to_string() } else { format!("close {}", said(&obj)) })
        }
        "type" => {
            if obj.is_empty() || (QUOTED_ONLY.contains(&verb.said.as_str()) && !quoted) {
                return None;
            }
            Some(format!("type {}", unquote(said(&obj))))
        }
        "press" => {
            if obj.is_empty() {
                return None;
            }
            let keys_only: Vec<&str> = keys
                .iter()
                .flat_map(|k| k.split('+'))
                .filter(|k| !k.is_empty() && !["and", "the", "key", "keys", "button"].contains(k))
                .collect();
            if !keys_only.is_empty() && keys_only.iter().all(|k| Key::parse(k).is_some()) {
                Some(format!("press {}", keys_only.join(" ")))
            } else {
                // "press the OK button" is a click on it.
                Some(format!("click {}", said(&obj)))
            }
        }
        "click" if verb.said == "tap" => {
            // "tap enter" is a key press, "tap on Save" a click.
            if !keys.is_empty() && keys.iter().all(|k| Key::parse(k).is_some()) {
                Some(format!("press {}", keys.join(" ")))
            } else {
                Some(format!("click {}", said(&obj)).trim().to_string())
            }
        }
        other => Some(format!("{other} {}", said(&obj)).trim().to_string()),
    }
}

/// Splits the tokens at "and", "then", "and then" and pauses where what follows is itself a
/// command.
fn clauses(toks: &[Token]) -> Vec<Vec<Token>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 1;
    while i < toks.len() && out.len() + 1 < MAX_COMMANDS {
        let sep = SEPARATORS
            .iter()
            .find(|s| i + s.len() <= toks.len() && s.iter().zip(&toks[i..]).all(|(w, t)| *w == t.key))
            .map_or(0, |s| s.len());
        let after = if sep > 0 {
            i + sep
        } else if toks[i - 1].pause {
            i
        } else {
            0
        };
        if after > 0
            && after < toks.len()
            && find_command(&toks[after..]).is_some()
            && find_command(&toks[start..i]).is_some()
        {
            out.push(toks[start..i].to_vec());
            start = after;
            i = after + 1;
            continue;
        }
        i += 1;
    }
    out.push(toks[start..].to_vec());
    out
}

/// The plain commands an utterance asks for, in order ("open notepad", "type hello"), or
/// nothing when any part of it is not a command. A single command that is already plain
/// comes back unchanged.
pub fn commands(text: &str) -> Vec<String> {
    let toks = tokens(text.trim().trim_end_matches(['.', '!', '?']));
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for clause in clauses(&toks) {
        match clause_command(&clause) {
            Some(c) => out.push(c),
            None => return Vec::new(),
        }
    }
    out
}

/// The request frame dropped: "could you please back up my files for me" -> "back up my
/// files". `None` when there is no frame to drop, or the rest would be empty. Used to read
/// a request for one of Sigma's own goals once the words around it are gone.
pub fn strip_request(text: &str) -> Option<String> {
    let toks = tokens(text.trim().trim_end_matches(['.', '!', '?']));
    let mut at = 0;
    while at < toks.len() && (FRAME.contains(&toks[at].key.as_str()) || is_frame_contraction(&toks[at].key)) {
        at += 1;
    }
    // Only a frame that asks for something: "is the NAS mounted" is a question, not a request.
    let asks = toks[..at].iter().any(|t| {
        REQUEST.contains(&t.key.as_str())
            || matches!(
                t.key.as_str(),
                "id" | "youd" | "wed" | "lets" | "itd" | "ill" | "youll" | "wouldnt" | "couldnt"
            )
    });
    if at == 0 || at >= toks.len() || !asks || !frame_ok(&toks[..at]) {
        return None;
    }
    // "I would like you to…" ends with "to", "would you mind…" with "mind": keep what follows.
    let rest = trim_tail(toks[at..].to_vec());
    let first = &rest.first()?.key;
    let (base, ending) = verb_base(first);
    let mut words: Vec<String> = rest.iter().map(|t| t.key.clone()).collect();
    if ending == "ing" && toks[at - 1].key != "is" {
        words[0] = base;
    }
    (!words.is_empty()).then(|| words.join(" "))
}

/// A question to ask when the command is clear but what it is about is not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clarification {
    /// What to ask: "What should I open?".
    pub question: String,
    /// What to put before the answer to read it as the command: "open".
    pub prefix: String,
}

/// The question to ask when the utterance is a command with its object missing: "open",
/// "could you type something for me", "press a key". `None` otherwise.
pub fn clarify(text: &str) -> Option<Clarification> {
    let toks = tokens(text.trim().trim_end_matches(['.', '!', '?']));
    let (at, verb) = find_command(&toks)?;
    let obj = trim_object(toks[at + verb.len..].to_vec());
    let filler = |t: &Token| matches!(t.key.as_str(), "some" | "a" | "an" | "the" | "my");
    let unnamed = |t: &Token| matches!(t.key.as_str(), "something" | "anything" | "thing" | "stuff" | "text");
    let vague = obj.iter().all(|t| filler(t) || unnamed(t)) && (obj.is_empty() || obj.iter().any(unnamed));
    let (question, prefix) = match verb.canonical {
        "open" if vague && !matches!(verb.said.as_str(), "start" | "run" | "load") => ("What should I open?", "open"),
        "type" if vague && !QUOTED_ONLY.contains(&verb.said.as_str()) => ("What should I type?", "type"),
        "press" if vague || obj.iter().all(|t| matches!(t.key.as_str(), "a" | "key" | "keys" | "button")) => {
            ("Which keys should I press?", "press")
        }
        _ => return None,
    };
    Some(Clarification { question: question.to_string(), prefix: prefix.to_string() })
}
