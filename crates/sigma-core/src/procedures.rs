//! Skills Sigma learns by itself: new abilities made of the actions it already has, with no
//! new code.
//!
//! A learned skill ([`Procedure`]) is a name the user can say ("make a note", "search the web
//! for X") and the steps it stands for: desktop actions (`desktop.open(notepad)`,
//! `desktop.type(hello)`, `desktop.key(ctrl+s)`, `desktop.wait(1500)`), goals for the decision
//! cycle (`GoalBackup`), and other learned skills, so skills compose. It is learned in three
//! ways:
//!
//! * **Told** ([`teaching`]): "To make a note, open Notepad, type hello, then press ctrl+s."
//!   Each step is read as a command Sigma already understands, or as a skill it already learned.
//!   Placeholders in the name (X, Y, Z, "something", "someone", "somewhere") become
//!   parameters: "To search the web for X, open Chrome, press ctrl+l, type X, then press
//!   enter." Saying "search the web for red pandas" then types "red pandas". This is the
//!   variablization Sigma's chunks get, chosen by the user's own words.
//! * **Shown** ([`demonstration`]): the user says "watch me" (or "let me show you how to …"),
//!   does it with the mouse and keyboard, and says "done". The host records what the user did
//!   ([`DemoEvent`]); clicks on things that have a name become clicks on that name, so the
//!   skill still works when windows move, typing becomes typed text, and pauses become waits.
//! * **Noticed** ([`notice`]): when the user gives the same commands in the same order three
//!   times, Sigma learns the sequence as a skill on its own and says so; the user can rename it
//!   ("call it tidy up") or forget it.
//!
//! Running a skill ([`expand`]) turns it into the actions and goals it stands for, with the
//! parameters filled in and other skills expanded in place (up to [`MAX_DEPTH`] deep, never
//! into themselves). Every step is checked again when it is expanded, so a skill that arrives
//! from a paired device can only ever produce well-formed desktop actions and goals.
//!
//! Learned skills are kept as `procedure/` registers in the sync state, so they follow the user
//! to their paired devices and nowhere else. They are never offered to the swarm: they name the
//! user's own apps, files and text.

use crate::desktop::{self, DesktopAction, Key, MouseButton};
use crate::language::{normalize, Folded};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Most learned skills kept.
pub const MAX_PROCEDURES: usize = 200;
/// Most steps in one learned skill.
pub const MAX_STEPS: usize = 64;
/// Longest skill name (characters).
pub const MAX_NAME: usize = 80;
/// How deep skills may call other skills.
pub const MAX_DEPTH: usize = 8;
/// Most actions one run of a skill may expand into.
pub const MAX_EXPANDED: usize = 256;
/// Most parameters one skill may take.
pub const MAX_SLOTS: usize = 4;
/// Most words one parameter takes when the skill is asked for.
pub const MAX_SLOT_WORDS: usize = 16;
/// How long an app is given to open before the next step (milliseconds).
pub const OPEN_SETTLE_MS: u32 = 1500;
/// How many times a sequence of commands is repeated before Sigma learns it on its own.
pub const NOTICE_REPEATS: usize = 3;
/// Longest sequence Sigma notices.
pub const NOTICE_MAX_LEN: usize = 8;
/// Commands further apart than this are not one sequence (milliseconds).
pub const SESSION_GAP_MS: u64 = 120_000;
/// Most commands remembered for noticing.
pub const LOG_LEN: usize = 300;

/// Where a parameter goes in a step: `sigmaslot1` is the first.
const SLOT: &str = "sigmaslot";
/// Two clicks this close in time and place are a double-click.
const DOUBLE_CLICK_MS: u64 = 500;
const DOUBLE_CLICK_PX: i32 = 6;
/// A pause this long in a demonstration becomes a wait, at most [`DEMO_MAX_WAIT_MS`].
const DEMO_PAUSE_MS: u64 = 2000;
const DEMO_MAX_WAIT_MS: u64 = 3000;
/// Words that stand for a parameter in a skill's name.
const PLACEHOLDER_WORDS: [&str; 7] = ["something", "someone", "somebody", "somewhere", "anything", "anyone", "anybody"];

/// How a skill was learned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Learned {
    /// The user said the steps ("to X, A then B").
    Told,
    /// The user showed it with the mouse and keyboard.
    Shown,
    /// Sigma noticed the user doing the same commands again and again.
    Noticed,
}

/// One step of a learned skill. Steps may hold parameters (`sigmaslot1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
    /// A desktop action, e.g. `desktop.open(notepad)`.
    Action(String),
    /// A goal for the decision cycle, e.g. `GoalBackup`.
    Goal(String),
    /// Another learned skill, by what the user says to run it ("make a note").
    Skill(String),
}

/// A learned skill.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Procedure {
    /// What the user says to run it, placeholders as said ("search the web for X").
    pub name: String,
    /// The placeholder words in the name, in order; `sigmaslot1` in a step is the first.
    pub slots: Vec<String>,
    pub steps: Vec<Step>,
    pub learned: Learned,
    /// Forgotten after Sigma noticed it: kept so the same sequence is not learned again.
    pub declined: bool,
}

impl Procedure {
    /// The key it is kept under: its normalized name.
    pub fn key(&self) -> String {
        key(&self.name)
    }

    /// Whether it is well formed: a name, at most [`MAX_STEPS`] steps, and every action a
    /// desktop action once its parameters are filled in.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.name.trim().chars().count();
        if n == 0 || n > MAX_NAME {
            return Err("the name is empty or too long".into());
        }
        if self.steps.is_empty() || self.steps.len() > MAX_STEPS {
            return Err(format!("a skill has 1 to {MAX_STEPS} steps"));
        }
        if self.slots.len() > MAX_SLOTS || self.slots != placeholders(&self.name) {
            return Err("the parameters do not match the name".into());
        }
        if slots_said(&self.name) != self.slots.len() {
            return Err(ONCE.into());
        }
        for step in &self.steps {
            match step {
                Step::Action(a) => match DesktopAction::parse(&fill(a, &vec!["x".to_string(); MAX_SLOTS])) {
                    Some(Ok(_)) => {}
                    _ => return Err(format!("\"{a}\" is not a desktop action")),
                },
                Step::Goal(g) => {
                    if g.trim().is_empty() || g.len() > 128 || desktop::is_desktop_action(g) || g.contains(SLOT) {
                        return Err(format!("\"{g}\" is not a goal"));
                    }
                }
                Step::Skill(s) => {
                    if s.trim().is_empty() || s.chars().count() > MAX_NAME * 2 {
                        return Err("a skill step is empty or too long".into());
                    }
                }
            }
        }
        Ok(())
    }

    /// The steps in plain words: `open "Notepad", then type "hello", then press ctrl+s`.
    pub fn describe(&self) -> String {
        let words: Vec<String> = self.steps.iter().map(|s| step_words(s, &self.slots)).collect();
        join_then(&words)
    }
}

/// The key a skill called `name` is kept under.
pub fn key(name: &str) -> String {
    normalize(name)
}

/// "a, then b, then c".
fn join_then(parts: &[String]) -> String {
    parts.join(", then ")
}

/// One step in plain words, with the parameters' placeholder words shown.
pub fn step_words(step: &Step, slots: &[String]) -> String {
    let shown: Vec<String> = (0..MAX_SLOTS).map(|i| slots.get(i).cloned().unwrap_or_else(|| "X".into())).collect();
    match step {
        Step::Action(a) => {
            let a = fill(a, &shown);
            DesktopAction::parse(&a).and_then(Result::ok).map_or(a, |d| d.describe())
        }
        Step::Goal(g) => goal_words(g),
        Step::Skill(s) => fill(s, &shown),
    }
}

fn goal_words(goal: &str) -> String {
    let words: Vec<String> =
        crate::language::name_words(goal).into_iter().filter(|w| w != "goal" && w != "subgoal").collect();
    if words.is_empty() {
        goal.to_string()
    } else {
        words.join(" ")
    }
}

/// The placeholder words of a name, in order, each once: X, Y, Z, "something", `<thing>`.
pub fn placeholders(name: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for token in name.split_whitespace() {
        if let Some(p) = placeholder(token) {
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out
}

/// How many times the name says a placeholder, repeats counted.
fn slots_said(name: &str) -> usize {
    name.split_whitespace().filter(|t| placeholder(t).is_some()).count()
}

/// Why a name that says a placeholder twice is refused.
const ONCE: &str = "a skill's name says each thing to work on once";

fn placeholder(token: &str) -> Option<String> {
    let t = token.trim_matches(|c: char| !c.is_alphanumeric() && c != '<' && c != '>');
    if matches!(t, "X" | "Y" | "Z") {
        return Some(t.to_string());
    }
    if t.len() > 2 && t.starts_with('<') && t.ends_with('>') {
        return Some(t.to_string());
    }
    let lower = t.to_lowercase();
    PLACEHOLDER_WORDS.contains(&lower.as_str()).then_some(lower)
}

/// Puts `args` where the parameters go.
fn fill(text: &str, args: &[String]) -> String {
    let mut out = text.to_string();
    // Highest first, so sigmaslot1 does not eat sigmaslot10's digits.
    for (i, arg) in args.iter().enumerate().rev() {
        out = out.replace(&format!("{SLOT}{}", i + 1), arg);
    }
    out
}

/// Puts parameter markers where the placeholder words are, as whole words. "ctrl+x" is one
/// word, so a key is never taken for the parameter X.
fn mark_slots(text: &str, slots: &[String]) -> String {
    let is_word = |c: char| c.is_alphanumeric() || matches!(c, '<' | '>' | '_' | '+');
    let mut out = String::new();
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        let marked =
            slots.iter().position(|s| if s.len() == 1 { word == s } else { word.to_lowercase() == s.to_lowercase() });
        match marked {
            Some(i) => out.push_str(&format!("{SLOT}{}", i + 1)),
            None => out.push_str(word),
        }
        word.clear();
    };
    for c in text.chars() {
        if is_word(c) {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

// ---- Saying a skill ---------------------------------------------------------------------

/// A word of what was said: normalized, and the original token it came from.
struct Said {
    norm: String,
    token: usize,
}

const LEADS: [&[&str]; 9] = [
    &["please"],
    &["sigma"],
    &["hey"],
    &["ok"],
    &["okay"],
    &["can", "you"],
    &["could", "you"],
    &["would", "you"],
    &["now"],
];
const TAILS: [&[&str]; 3] = [&["please"], &["for", "me"], &["now"]];

fn said_words(text: &str) -> (Vec<String>, Vec<Said>) {
    let tokens: Vec<String> = text.split_whitespace().map(str::to_string).collect();
    let mut words = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        for w in normalize(t).split(' ').filter(|w| !w.is_empty()) {
            words.push(Said { norm: w.to_string(), token: i });
        }
    }
    // Politeness and the agent's name around the request.
    let mut start = 0;
    'lead: loop {
        for lead in LEADS {
            let n = lead.len();
            if words.len() > start + n
                && words[start..start + n].iter().map(|w| w.norm.as_str()).eq(lead.iter().copied())
            {
                start += n;
                continue 'lead;
            }
        }
        break;
    }
    let mut end = words.len();
    'tail: loop {
        for tail in TAILS {
            let n = tail.len();
            if end > start + n && words[end - n..end].iter().map(|w| w.norm.as_str()).eq(tail.iter().copied()) {
                end -= n;
                continue 'tail;
            }
        }
        break;
    }
    let words = words.into_iter().skip(start).take(end - start).collect();
    (tokens, words)
}

enum Pat {
    Word(String),
    Slot,
}

fn pattern(name: &str) -> Vec<Pat> {
    let mut out = Vec::new();
    for token in name.split_whitespace() {
        if placeholder(token).is_some() {
            out.push(Pat::Slot);
        } else {
            out.extend(normalize(token).split(' ').filter(|w| !w.is_empty()).map(|w| Pat::Word(w.to_string())));
        }
    }
    out
}

/// Matches `words` against `pat`; each slot takes 1 to [`MAX_SLOT_WORDS`] words, the fewest
/// that let the rest match. Returns the word ranges the slots took.
///
/// Where the rest of the pattern cannot match from a word is remembered, so each (pattern
/// position, word) is tried once: the time is at most patterns × words × [`MAX_SLOT_WORDS`],
/// where trying every split again would be [`MAX_SLOT_WORDS`] to the power of the slots.
fn match_pattern(pat: &[Pat], words: &[Said]) -> Option<Vec<(usize, usize)>> {
    fn go(
        pat: &[Pat],
        at: usize,
        words: &[Said],
        from: usize,
        out: &mut Vec<(usize, usize)>,
        failed: &mut HashSet<(usize, usize)>,
    ) -> bool {
        let Some(first) = pat.get(at) else { return from == words.len() };
        if failed.contains(&(at, from)) {
            return false;
        }
        let matched = match first {
            Pat::Word(w) => {
                words.get(from).is_some_and(|s| &s.norm == w) && go(pat, at + 1, words, from + 1, out, failed)
            }
            Pat::Slot => ((from + 1)..=words.len().min(from + MAX_SLOT_WORDS)).any(|end| {
                out.push((from, end));
                let ok = go(pat, at + 1, words, end, out, failed);
                if !ok {
                    out.pop();
                }
                ok
            }),
        };
        if !matched {
            failed.insert((at, from));
        }
        matched
    }
    let slots = pat.iter().filter(|p| matches!(p, Pat::Slot)).count();
    let fixed = pat.len() - slots;
    if words.len() < fixed + slots || words.len() > fixed + slots * MAX_SLOT_WORDS {
        return None;
    }
    let mut out = Vec::new();
    go(pat, 0, words, 0, &mut out, &mut HashSet::new()).then_some(out)
}

/// The learned skill `text` asks for, with its parameters as said: "search the web for red
/// pandas" runs "search the web for X" with X = "red pandas". Skills with no parameters
/// are preferred, then the ones that match more words. Forgotten skills never match.
pub fn find_invocation<'a>(text: &str, procedures: &'a [Procedure]) -> Option<(&'a Procedure, Vec<String>)> {
    let (tokens, words) = said_words(text);
    if words.is_empty() {
        return None;
    }
    let mut best: Option<(&Procedure, Vec<String>, (usize, usize))> = None;
    for p in procedures.iter().filter(|p| !p.declined) {
        let pat = pattern(&p.name);
        // One place for each parameter (a name that repeats one never runs).
        if pat.iter().filter(|p| matches!(p, Pat::Slot)).count() != p.slots.len() || p.slots.len() > MAX_SLOTS {
            continue;
        }
        let Some(ranges) = match_pattern(&pat, &words) else { continue };
        let args: Vec<String> = ranges
            .iter()
            .map(|&(a, b)| {
                let (first, last) = (words[a].token, words[b - 1].token);
                let joined = tokens[first..=last].join(" ");
                joined.trim_matches(|c: char| c.is_ascii_punctuation() && c != '+' && c != '#').to_string()
            })
            .collect();
        let fixed = pat.iter().filter(|p| matches!(p, Pat::Word(_))).count();
        let score = ((MAX_SLOTS + 1).saturating_sub(ranges.len()), fixed);
        if best.as_ref().is_none_or(|b| score > b.2) {
            best = Some((p, args, score));
        }
    }
    best.map(|(p, args, _)| (p, args))
}

/// Expands a skill into the actions and goals it stands for, in order, with `args` for its
/// parameters. Skills it uses are expanded in place. After an app is opened, a short wait
/// gives it time to come up, unless the skill already waits there.
pub fn expand(procedures: &[Procedure], p: &Procedure, args: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut stack = Vec::new();
    expand_into(procedures, p, args, &mut stack, &mut out)?;
    Ok(out)
}

fn expand_into(
    procedures: &[Procedure],
    p: &Procedure,
    args: &[String],
    stack: &mut Vec<String>,
    out: &mut Vec<String>,
) -> Result<(), String> {
    if stack.contains(&p.key()) {
        return Err(format!("\"{}\" uses itself", p.name));
    }
    if stack.len() >= MAX_DEPTH {
        return Err("skills use other skills too deeply".into());
    }
    if args.len() != p.slots.len() {
        return Err(format!("\"{}\" needs {} thing(s) to work on", p.name, p.slots.len()));
    }
    stack.push(p.key());
    for (i, step) in p.steps.iter().enumerate() {
        match step {
            Step::Action(a) => {
                let a = fill(a, args);
                let parsed = match DesktopAction::parse(&a) {
                    Some(Ok(d)) => d,
                    _ => return Err(format!("I can't do \"{a}\"")),
                };
                out.push(parsed.to_string());
                let waits_next = matches!(p.steps.get(i + 1), Some(Step::Action(n)) if n.starts_with("desktop.wait("));
                if matches!(parsed, DesktopAction::Open(_)) && !waits_next && i + 1 < p.steps.len() {
                    out.push(DesktopAction::Wait(OPEN_SETTLE_MS).to_string());
                }
            }
            Step::Goal(g) => out.push(g.clone()),
            Step::Skill(s) => {
                let s = fill(s, args);
                let (inner, inner_args) =
                    find_invocation(&s, procedures).ok_or_else(|| format!("I no longer know how to {s}"))?;
                expand_into(procedures, inner, &inner_args, stack, out)?;
            }
        }
        if out.len() > MAX_EXPANDED {
            return Err("that skill has too many steps".into());
        }
    }
    stack.pop();
    Ok(())
}

// ---- Being told -------------------------------------------------------------------------

/// What the user said about learned skills.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SkillCommand {
    /// "To X, A then B": `explicit` when it was said in a way that can only be a lesson
    /// ("here is how to", "when I say"); a bare "to …" may also be a statement.
    Teach { name: String, steps: String, explicit: bool },
    /// "Watch me", "let me show you how to X".
    Watch { name: Option<String> },
    /// "Done", "that's it": the demonstration is over.
    Done,
    /// "Cancel", "never mind": forget the demonstration.
    CancelWatching,
    /// "Call it X".
    Rename(String),
    /// "Forget that skill" (None), "forget how to X".
    Forget(Option<String>),
    /// "What skills do you know?"
    List,
    /// "How do you X?"
    HowDo(String),
}

/// Reads what the user said as something about learned skills, if it is. `Done`,
/// `CancelWatching` and `Rename` only mean something while the host is watching or has just
/// learned a skill; the host decides.
pub fn command(text: &str) -> Option<SkillCommand> {
    let trimmed = text.trim();
    let (_, words) = said_words(trimmed);
    let norm: Vec<&str> = words.iter().map(|w| w.norm.as_str()).collect();
    let joined = norm.join(" ");
    let rest_after = |n: usize| norm[n.min(norm.len())..].join(" ");
    let starts = |p: &str| joined == p || joined.starts_with(&format!("{p} "));

    if let Some(t) = teaching(trimmed) {
        return Some(t);
    }
    const DONE: [&str; 16] = [
        "done",
        "i am done",
        "all done",
        "ok done",
        "okay done",
        "that it",
        "that is it",
        "that is all",
        "that all",
        "finished",
        "i am finished",
        "i have finished",
        "stop watching",
        "done watching",
        "you can stop watching",
        "the end",
    ];
    if DONE.contains(&joined.as_str()) {
        return Some(SkillCommand::Done);
    }
    if ["cancel", "never mind", "nevermind", "forget it", "cancel that", "stop recording", "do not learn that"]
        .contains(&joined.as_str())
    {
        return Some(SkillCommand::CancelWatching);
    }
    for lead in [
        "let me show you how to",
        "let me show you how i",
        "i will show you how to",
        "i will show you how i",
        "i am going to show you how to",
        "watch me so you learn to",
        "watch how i",
        "watch me",
        "learn by watching me",
        "watch this",
        "let me show you",
        "i will show you",
        "show you how to",
    ] {
        if starts(lead) {
            let n = lead.split(' ').count();
            let name = rest_after(n);
            let name = name.strip_prefix("how to ").unwrap_or(&name).to_string();
            return Some(SkillCommand::Watch { name: (!name.is_empty()).then_some(name) });
        }
    }
    for lead in ["call it", "call that", "call this", "name it", "name that", "call the skill", "call that skill"] {
        if starts(lead) && norm.len() > lead.split(' ').count() {
            // As said, case kept: the words after the lead.
            let name = original_after(trimmed, lead.split(' ').count(), &words);
            return Some(SkillCommand::Rename(name));
        }
    }
    if [
        "forget that skill",
        "forget the last skill",
        "forget this skill",
        "unlearn that",
        "forget what you just learned",
    ]
    .contains(&joined.as_str())
    {
        return Some(SkillCommand::Forget(None));
    }
    for lead in ["forget how to", "unlearn how to", "forget the skill", "unlearn"] {
        if starts(lead) && norm.len() > lead.split(' ').count() {
            return Some(SkillCommand::Forget(Some(rest_after(lead.split(' ').count()))));
        }
    }
    if [
        "what skills do you know",
        "what skills do you have",
        "what skills have you learned",
        "what skills have you learnt",
        "what have you learned",
        "what have you learnt",
        "what did you learn",
        "list your skills",
        "list skills",
        "show your skills",
        "show me your skills",
        "your skills",
        "what can you do",
        "what else can you do",
    ]
    .contains(&joined.as_str())
    {
        return Some(SkillCommand::List);
    }
    for lead in ["how do you", "how would you", "show me how you", "how can you", "tell me how you"] {
        if starts(lead) && norm.len() > lead.split(' ').count() {
            return Some(SkillCommand::HowDo(rest_after(lead.split(' ').count())));
        }
    }
    None
}

/// The original words of `text` after the first `n` normalized words.
fn original_after(text: &str, n: usize, words: &[Said]) -> String {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    match words.get(n) {
        Some(w) => tokens[w.token..].join(" ").trim_matches(|c: char| c.is_ascii_punctuation()).trim().to_string(),
        None => String::new(),
    }
}

/// "To make a note, open notepad, then type hello." / "Here's how to X: A, B." / "When I
/// say X, A and B." / "X means A then B." Returns the name and the steps, as said.
pub fn teaching(text: &str) -> Option<SkillCommand> {
    let text = text.trim().trim_end_matches(['.', '!']).trim();
    let mut body = text;
    // "Sigma, …", "Please …".
    // Words are found in the folded text and cut from the text as said (see [`Folded`]).
    loop {
        let folded = Folded::new(body);
        let before = body.len();
        for lead in ["sigma, ", "sigma ", "please ", "ok, ", "okay, "] {
            if folded.as_str().starts_with(lead) {
                body = folded.original_from(lead.len()).trim_start();
                break;
            }
        }
        if body.len() == before {
            break;
        }
    }
    let folded = Folded::new(body);
    let lower = folded.as_str();
    let leads: [(&str, bool); 15] = [
        ("here is how to ", true),
        ("here's how to ", true),
        ("this is how to ", true),
        ("this is how you ", true),
        ("this is how i ", true),
        ("learn how to ", true),
        ("learn to ", true),
        ("how to ", true),
        ("when i say ", true),
        ("whenever i say ", true),
        ("if i say ", true),
        ("when i tell you to ", true),
        ("when i ask you to ", true),
        ("in order to ", false),
        ("to ", false),
    ];
    for (lead, explicit) in leads {
        if !lower.starts_with(lead) {
            continue;
        }
        let rest = folded.original_from(lead.len());
        // The name ends at the first colon, else the first comma.
        let cut = rest.find(':').or_else(|| rest.find(','))?;
        let name = rest[..cut].trim().trim_matches(['"', '\'', '“', '”']).trim();
        let steps = rest[cut + 1..].trim();
        let steps = steps.strip_prefix("you ").or_else(|| steps.strip_prefix("just ")).unwrap_or(steps).trim();
        if name.is_empty() || steps.is_empty() {
            return None;
        }
        return Some(SkillCommand::Teach { name: name.to_string(), steps: steps.to_string(), explicit });
    }
    // "Make a note means open notepad and type hello."
    if !text.ends_with('?') {
        if let Some(i) = lower.find(" means ") {
            let name = folded.original(0, i).trim().trim_matches(['"', '\'', '“', '”']).trim();
            let steps = folded.original_from(i + 7).trim();
            let first = normalize(name);
            let question = ["what", "who", "which", "how", "why", "it", "that", "this"]
                .iter()
                .any(|q| first == *q || first.starts_with(&format!("{q} ")));
            if !name.is_empty() && !steps.is_empty() && !question {
                return Some(SkillCommand::Teach { name: name.to_string(), steps: steps.to_string(), explicit: true });
            }
        }
    }
    None
}

/// Separators between the steps of a lesson, longest first.
const SEPARATORS: [&str; 10] =
    [", and then ", ", then ", " and then ", ", and ", "; ", " then ", " and ", ", ", ". ", ";"];

/// Reads the steps of a lesson. `resolve` reads one step (with parameters already marked) as
/// something Sigma can do. Steps are split at commas, "then" and "and", except inside quotes;
/// when a split leaves a piece Sigma cannot read (`type salt and pepper`), the pieces are
/// read together instead. Returns the steps, or the first piece no reading could use.
pub fn read_steps(steps: &str, slots: &[String], resolve: &dyn Fn(&str) -> Option<Step>) -> Result<Vec<Step>, String> {
    let marked = mark_slots(steps, slots);
    let (pieces, seps) = split_pieces(&marked);
    let n = pieces.len();
    if n == 0 {
        return Err(String::new());
    }
    if n > 40 {
        return Err("that is too many steps for one lesson".into());
    }
    let join = |i: usize, j: usize| {
        let mut s = pieces[i].clone();
        for k in i + 1..j {
            s.push_str(&seps[k - 1]);
            s.push_str(&pieces[k]);
        }
        s
    };
    // best[i]: the most steps pieces i.. can be read as (None: they cannot).
    let mut best: Vec<Option<(usize, usize, Step)>> = vec![None; n + 1];
    let mut ok = vec![false; n + 1];
    ok[n] = true;
    for i in (0..n).rev() {
        let mut pick: Option<(usize, usize, Step)> = None;
        for j in i + 1..=n {
            if !ok[j] {
                continue;
            }
            let Some(step) = read_step(&join(i, j), resolve) else { continue };
            // Only typed text runs on across a separator ("type salt and pepper"); anything
            // else that swallows the next step ("open the fridge, fly to the moon") is not a
            // reading.
            let typed = matches!(&step, Step::Action(a) if a.starts_with("desktop.type("));
            if j > i + 1 && !typed {
                continue;
            }
            let count = 1 + best[j].as_ref().map_or(0, |b| b.1);
            if pick.as_ref().is_none_or(|p| count > p.1) {
                pick = Some((j, count, step));
            }
        }
        ok[i] = pick.is_some();
        best[i] = pick;
    }
    if !ok[0] {
        // The first piece that cannot be read on its own, else the first that no reading covers.
        let bad = (0..n)
            .find(|&k| read_step(&pieces[k], resolve).is_none())
            .or_else(|| (0..n).find(|&k| !ok[k]))
            .unwrap_or(0);
        return Err(unmark(&pieces[bad], slots));
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let (j, _, step) = best[i].clone().expect("readable");
        out.push(step);
        i = j;
    }
    if out.len() > MAX_STEPS {
        return Err(format!("a skill has at most {MAX_STEPS} steps"));
    }
    Ok(out)
}

fn unmark(text: &str, slots: &[String]) -> String {
    fill(text, slots)
}

fn read_step(piece: &str, resolve: &dyn Fn(&str) -> Option<Step>) -> Option<Step> {
    let piece = piece.trim().trim_end_matches(['.', '!']).trim();
    let piece = piece.strip_prefix("then ").or_else(|| piece.strip_prefix("Then ")).unwrap_or(piece).trim();
    let piece = piece.strip_prefix("and ").unwrap_or(piece).trim();
    if piece.is_empty() {
        return None;
    }
    let step = resolve(piece)?;
    // Typed text in quotes is typed without them.
    if let Step::Action(a) = &step {
        if let Some(Ok(DesktopAction::TypeText(t))) = DesktopAction::parse(a) {
            let quoted = [('"', '"'), ('“', '”'), ('\'', '\'')]
                .iter()
                .find_map(|(o, c)| t.strip_prefix(*o).and_then(|r| r.strip_suffix(*c)));
            if let Some(inner) = quoted.filter(|q| !q.is_empty()) {
                return Some(Step::Action(DesktopAction::TypeText(inner.to_string()).to_string()));
            }
        }
    }
    Some(step)
}

/// Splits at the separators, outside quotes. Returns the pieces and the separators between.
/// Separators are found in the folded text, and pieces cut from the text as said (see
/// [`Folded`]).
fn split_pieces(text: &str) -> (Vec<String>, Vec<String>) {
    let mut pieces = Vec::new();
    let mut seps = Vec::new();
    let folded = Folded::new(text);
    let lower = folded.as_str();
    let mut quote: Option<char> = None;
    let mut start = 0;
    let mut i = 0;
    while i < lower.len() {
        let c = lower[i..].chars().next().expect("in bounds");
        match quote {
            Some(q) => {
                if c == q || (q == '“' && c == '”') {
                    quote = None;
                }
                i += c.len_utf8();
                continue;
            }
            None if c == '"' || c == '“' => {
                quote = Some(c);
                i += c.len_utf8();
                continue;
            }
            None => {}
        }
        if let Some(sep) = SEPARATORS.iter().find(|s| lower[i..].starts_with(*s)) {
            pieces.push(folded.original(start, i).to_string());
            seps.push(folded.original(i, i + sep.len()).to_string());
            i += sep.len();
            start = i;
            continue;
        }
        i += c.len_utf8();
    }
    let cur = folded.original_from(start).to_string();
    pieces.push(cur);
    // Empty pieces ("a, , b") join their neighbours' separators.
    let mut out_p: Vec<String> = Vec::new();
    let mut out_s: Vec<String> = Vec::new();
    for (k, p) in pieces.into_iter().enumerate() {
        if p.trim().is_empty() {
            if k > 0 {
                if let Some(s) = seps.get(k) {
                    if let Some(last) = out_s.last_mut() {
                        last.push_str(s);
                    }
                }
            }
            continue;
        }
        if !out_p.is_empty() {
            out_s.push(seps.get(k - 1).cloned().unwrap_or_default());
        }
        out_p.push(p);
    }
    (out_p, out_s)
}

/// Reads one step of a lesson the way Sigma reads a command: a skill it already learned
/// (so skills compose), a desktop command ("open notepad", "type hello", "press ctrl+s",
/// "wait 2 seconds"), or a goal (`goal` reads it with the language layer). Parameters stay
/// marked in the step.
pub fn resolve_step(text: &str, known: &[Procedure], goal: &dyn Fn(&str) -> Option<String>) -> Option<Step> {
    if find_invocation(text, known).is_some() {
        return Some(Step::Skill(text.trim().to_string()));
    }
    if let Some(a) = desktop::from_words(text) {
        return Some(Step::Action(a.to_string()));
    }
    goal(text).filter(|g| !desktop::is_desktop_action(g)).map(Step::Goal)
}

/// Builds a skill from a lesson. `resolve` reads one step (see [`resolve_step`]).
pub fn learn_from_teaching(
    name: &str,
    steps: &str,
    resolve: &dyn Fn(&str) -> Option<Step>,
) -> Result<Procedure, String> {
    let name = name.trim();
    let slots = placeholders(name);
    if slots.len() > MAX_SLOTS {
        return Err(format!("a skill takes at most {MAX_SLOTS} things to work on"));
    }
    if slots_said(name) != slots.len() {
        return Err(ONCE.into());
    }
    let steps = read_steps(steps, &slots, resolve).map_err(|bad| {
        if bad.is_empty() {
            "I didn't hear any steps".to_string()
        } else if bad.starts_with("that is") || bad.starts_with("a skill") {
            bad
        } else {
            format!("I don't know how to \"{}\" yet", bad.trim())
        }
    })?;
    for (i, s) in slots.iter().enumerate() {
        let marker = format!("{SLOT}{}", i + 1);
        let used = steps.iter().any(|st| match st {
            Step::Action(a) | Step::Goal(a) | Step::Skill(a) => a.contains(&marker),
        });
        if !used {
            return Err(format!("the steps never use {s}"));
        }
    }
    let p = Procedure { name: name.to_string(), slots, steps, learned: Learned::Told, declined: false };
    p.validate()?;
    Ok(p)
}

/// Whether `name` would shadow one of Sigma's own commands ("stop", "undo that", "done"),
/// which must always keep working.
pub fn reserved(name: &str) -> bool {
    let n = normalize(name);
    if n.is_empty() || n.split(' ').all(|w| w.chars().all(|c| c.is_ascii_digit())) {
        return true;
    }
    if matches!(
        command(name),
        Some(
            SkillCommand::Done
                | SkillCommand::CancelWatching
                | SkillCommand::Watch { .. }
                | SkillCommand::List
                | SkillCommand::Forget(_)
                | SkillCommand::Rename(_)
        )
    ) {
        return true;
    }
    use crate::language::{interpret, Intent, PhraseBook, Route};
    let i = interpret(name, 1.0, &[], &PhraseBook::default());
    i.route == Route::FastPath && !matches!(i.intent, None | Some(Intent::SetGoal(_)) | Some(Intent::Observe { .. }))
}

// ---- Being shown ------------------------------------------------------------------------

/// One thing the user did while Sigma watched, as the host's recorder saw it. Times are
/// milliseconds since watching began.
#[derive(Clone, Debug, PartialEq)]
pub enum DemoEvent {
    /// A click; `name` is the name of what was clicked, when it has one.
    Click {
        button: MouseButton,
        at: (i32, i32),
        name: Option<String>,
        ms: u64,
    },
    Drag {
        from: (i32, i32),
        to: (i32, i32),
        ms: u64,
    },
    /// Lines; positive scrolls down.
    Scroll {
        lines: i32,
        ms: u64,
    },
    /// A key, or a chord with modifiers first (ctrl+s); not plain typing.
    Key {
        keys: Vec<Key>,
        ms: u64,
    },
    /// A character typed.
    Text {
        c: char,
        ms: u64,
    },
    /// Something typed into a password box: not recorded.
    Secret {
        ms: u64,
    },
}

impl DemoEvent {
    fn ms(&self) -> u64 {
        match self {
            DemoEvent::Click { ms, .. }
            | DemoEvent::Drag { ms, .. }
            | DemoEvent::Scroll { ms, .. }
            | DemoEvent::Key { ms, .. }
            | DemoEvent::Text { ms, .. }
            | DemoEvent::Secret { ms } => *ms,
        }
    }
}

/// What a demonstration taught.
#[derive(Clone, Debug, PartialEq)]
pub struct Demonstration {
    pub steps: Vec<Step>,
    /// Something was typed into a password box and left out.
    pub skipped_secret: bool,
}

/// Turns what the user did into steps: typing becomes typed text (backspaces applied),
/// clicks on named things become clicks on that name, two quick clicks a double-click,
/// scrolls are summed, the Windows key, a name and Enter become opening that name, and pauses
/// of two seconds or more become waits (of at most three).
pub fn demonstration(events: &[DemoEvent]) -> Demonstration {
    // Each action with when it began and ended, and where a click was.
    struct Item {
        action: DesktopAction,
        start: u64,
        end: u64,
        at: Option<(i32, i32)>,
    }
    let mut items: Vec<Item> = Vec::new();
    let mut skipped_secret = false;
    for e in events {
        let ms = e.ms();
        let last_end = items.last().map(|i| i.end);
        let recent = |gap: u64| last_end.is_some_and(|end| ms.saturating_sub(end) < gap);
        match e {
            DemoEvent::Text { c, .. } => {
                if c.is_control() && *c != '\t' {
                    continue;
                }
                if let Some(Item { action: DesktopAction::TypeText(t), end, .. }) = items.last_mut() {
                    if ms.saturating_sub(*end) < DEMO_PAUSE_MS && t.chars().count() < desktop::MAX_TEXT {
                        t.push(*c);
                        *end = ms;
                        continue;
                    }
                }
                items.push(Item { action: DesktopAction::TypeText(c.to_string()), start: ms, end: ms, at: None });
            }
            DemoEvent::Key { keys, .. } if keys.as_slice() == [Key::Backspace] => {
                if let Some(Item { action: DesktopAction::TypeText(t), end, .. }) = items.last_mut() {
                    t.pop();
                    *end = ms;
                    if t.is_empty() {
                        items.pop();
                    }
                    continue;
                }
                items.push(Item { action: DesktopAction::KeyChord(keys.clone()), start: ms, end: ms, at: None });
            }
            DemoEvent::Key { keys, .. } => {
                if keys.is_empty() || keys.len() > desktop::MAX_CHORD {
                    continue;
                }
                items.push(Item { action: DesktopAction::KeyChord(keys.clone()), start: ms, end: ms, at: None });
            }
            DemoEvent::Click { button, at, name, .. } => {
                // A second quick click in the same place: a double-click.
                if let Some(last) = items.last_mut() {
                    let near = last.at.is_some_and(|p| {
                        (p.0 - at.0).abs() <= DOUBLE_CLICK_PX && (p.1 - at.1).abs() <= DOUBLE_CLICK_PX
                    });
                    if near && ms.saturating_sub(last.end) <= DOUBLE_CLICK_MS {
                        match &mut last.action {
                            DesktopAction::Click { button: b, count, .. }
                            | DesktopAction::ClickOn { button: b, count, .. }
                                if *b == MouseButton::Left && *button == MouseButton::Left && *count == 1 =>
                            {
                                *count = 2;
                                last.end = ms;
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                let named = name.as_deref().map(str::trim).filter(|n| {
                    !n.is_empty()
                        && n.chars().count() <= desktop::MAX_APP_NAME
                        && !n.chars().any(|c| c.is_control() || c == '(' || c == ')')
                });
                let action = match named {
                    Some(n) => DesktopAction::ClickOn { button: *button, count: 1, name: n.to_string() },
                    None => DesktopAction::Click { button: *button, count: 1, at: Some(*at) },
                };
                items.push(Item { action, start: ms, end: ms, at: Some(*at) });
            }
            DemoEvent::Drag { from, to, .. } => {
                items.push(Item { action: DesktopAction::Drag { from: *from, to: *to }, start: ms, end: ms, at: None });
            }
            DemoEvent::Scroll { lines, .. } => {
                if recent(DEMO_PAUSE_MS) {
                    if let Some(Item { action: DesktopAction::Scroll { dy }, end, .. }) = items.last_mut() {
                        *dy = (*dy + lines).clamp(-desktop::MAX_SCROLL, desktop::MAX_SCROLL);
                        *end = ms;
                        if *dy == 0 {
                            items.pop();
                        }
                        continue;
                    }
                }
                if *lines != 0 {
                    let dy = (*lines).clamp(-desktop::MAX_SCROLL, desktop::MAX_SCROLL);
                    items.push(Item { action: DesktopAction::Scroll { dy }, start: ms, end: ms, at: None });
                }
            }
            DemoEvent::Secret { .. } => skipped_secret = true,
        }
    }
    // The Windows key, a name, Enter: opening that name.
    let mut merged: Vec<Item> = Vec::new();
    let mut k = 0;
    while k < items.len() {
        if k + 2 < items.len() {
            if let (DesktopAction::KeyChord(a), DesktopAction::TypeText(name), DesktopAction::KeyChord(b)) =
                (&items[k].action, &items[k + 1].action, &items[k + 2].action)
            {
                let name = name.trim();
                if a.as_slice() == [Key::Meta]
                    && b.as_slice() == [Key::Enter]
                    && !name.is_empty()
                    && name.chars().count() <= desktop::MAX_APP_NAME
                    && !name.chars().any(|c| c.is_control() || c == '(' || c == ')')
                {
                    merged.push(Item {
                        action: DesktopAction::Open(name.to_string()),
                        start: items[k].start,
                        end: items[k + 2].end,
                        at: None,
                    });
                    k += 3;
                    continue;
                }
            }
        }
        let i = &items[k];
        merged.push(Item { action: i.action.clone(), start: i.start, end: i.end, at: i.at });
        k += 1;
    }
    let mut steps = Vec::new();
    for (k, item) in merged.iter().enumerate() {
        if k > 0 {
            let gap = item.start.saturating_sub(merged[k - 1].end);
            if gap >= DEMO_PAUSE_MS {
                let ms = (gap.min(DEMO_MAX_WAIT_MS) / 100 * 100) as u32;
                steps.push(Step::Action(DesktopAction::Wait(ms).to_string()));
            }
        }
        steps.push(Step::Action(item.action.to_string()));
    }
    steps.truncate(MAX_STEPS);
    // A trailing wait does nothing.
    while matches!(steps.last(), Some(Step::Action(a)) if a.starts_with("desktop.wait(")) {
        steps.pop();
    }
    Demonstration { steps, skipped_secret }
}

// ---- Noticing ---------------------------------------------------------------------------

/// Whether a step changes nothing on its own (a wait, a pointer move, a scroll): a sequence
/// of only those is not worth a skill.
fn trivial(step: &Step) -> bool {
    match step {
        Step::Action(a) => matches!(
            DesktopAction::parse(a),
            Some(Ok(DesktopAction::Wait(_)
                | DesktopAction::MoveTo { .. }
                | DesktopAction::Scroll { .. }
                | DesktopAction::UndoMove))
        ),
        _ => false,
    }
}

/// Looks at the commands the user gave (oldest first, each with when, in milliseconds) and
/// returns a sequence Sigma should learn on its own: the longest run of 2 to
/// [`NOTICE_MAX_LEN`] commands that just ended with the newest command, was given at least
/// [`NOTICE_REPEATS`] times without overlapping (each time within one sitting), and is not
/// already a skill, or one the user forgot.
pub fn notice(log: &[(Step, u64)], procedures: &[Procedure]) -> Option<Vec<Step>> {
    let n = log.len();
    // How far back the newest sitting reaches.
    let mut sitting = n.saturating_sub(1);
    while sitting > 0 && log[sitting].1.saturating_sub(log[sitting - 1].1) <= SESSION_GAP_MS {
        sitting -= 1;
    }
    for len in (2..=NOTICE_MAX_LEN.min(n - sitting.min(n))).rev() {
        let cand: Vec<Step> = log[n - len..].iter().map(|(s, _)| s.clone()).collect();
        if cand.iter().all(trivial) {
            continue;
        }
        // A sequence of one command repeated ("click, click") is not a skill.
        if cand.iter().all(|s| *s == cand[0]) {
            continue;
        }
        // Already a skill, or part of one (learned, or forgotten after Sigma noticed it).
        if procedures.iter().any(|p| p.steps.len() >= len && p.steps.windows(len).any(|w| w == cand.as_slice())) {
            continue;
        }
        let mut count = 0;
        let mut i = 0;
        while i + len <= n {
            let window = &log[i..i + len];
            let same = window.iter().zip(&cand).all(|((s, _), c)| s == c);
            let one_sitting = window.windows(2).all(|w| w[1].1.saturating_sub(w[0].1) <= SESSION_GAP_MS);
            if same && one_sitting {
                count += 1;
                i += len;
            } else {
                i += 1;
            }
        }
        if count >= NOTICE_REPEATS {
            return Some(cand);
        }
    }
    None
}

/// A name for steps Sigma noticed, from what they do: "open Notepad and type hello".
pub fn auto_name(steps: &[Step]) -> String {
    let words: Vec<String> =
        steps.iter().filter(|s| !trivial(s)).map(|s| step_words(s, &[]).replace('"', "")).collect();
    let mut name = match words.as_slice() {
        [] => "my routine".to_string(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    };
    if name.chars().count() > MAX_NAME {
        name = name.chars().take(MAX_NAME).collect::<String>();
        if let Some(i) = name.rfind(' ') {
            name.truncate(i);
        }
    }
    // Placeholder words in typed text would read as parameters.
    name.split_whitespace().filter(|w| placeholder(w).is_none()).collect::<Vec<_>>().join(" ")
}

/// A skill learned from steps Sigma noticed. Older noticed skills it grows out of, still under
/// their own made-up names, are replaced by it: returns their keys.
pub fn learn_noticed(steps: Vec<Step>, procedures: &[Procedure]) -> (Procedure, Vec<String>) {
    let name = auto_name(&steps);
    let replaced = procedures
        .iter()
        .filter(|p| {
            p.learned == Learned::Noticed
                && !p.declined
                && p.name == auto_name(&p.steps)
                && p.steps.len() < steps.len()
                && steps.windows(p.steps.len()).any(|w| w == p.steps.as_slice())
        })
        .map(Procedure::key)
        .collect();
    (Procedure { name, slots: Vec::new(), steps, learned: Learned::Noticed, declined: false }, replaced)
}
