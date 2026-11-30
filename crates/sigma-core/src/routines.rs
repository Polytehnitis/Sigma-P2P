//! Routines: "when X, do Y", said in plain English, as AD-CASPAR's conditional routines.
//!
//! AD-CASPAR lets the user say "When the door is open, turn on the light in the kitchen."; it
//! keeps the command and runs it once a sensor reports the condition. Here a routine is read
//! with the language layer ([`crate::language`]) against the agent's own predicates:
//!
//! * the condition ("the NAS is mounted", "the door opens and the lights are off") must read
//!   as observations of predicates, each with the value it waits for;
//! * the consequence ("back up my files", "water the plants and back up") must read as goals.
//!
//! A routine only ever pushes goals. What Sigma then does to reach them is chosen by the
//! decision cycle and goes through the same confirmations and undo as anything else, so a
//! routine can never take an action on its own, just as language never names an action.
//!
//! [`SigmaEngine::fire_routines`] is given each step's observations. A routine fires when the
//! last of its conditions becomes true (it changed to the awaited value in this step, and
//! the others hold as last observed), not on every step while they stay true.
//!
//! Routines are kept as sentences in the sync state (`routine/` registers), so they follow
//! the user to their paired devices and nowhere else; each device reads them again against
//! its own predicates.

use crate::language::{interpret, Intent, PhraseBook, Route};
use crate::{PredicateSchema, SigmaEngine};
use std::collections::HashMap;

/// Most routines kept.
pub const MAX_ROUTINES: usize = 200;
/// Longest routine sentence (characters).
pub const MAX_ROUTINE: usize = 300;
/// How sure an inferred reading of a part must be to be used.
const READING: f32 = 0.6;

/// One routine.
#[derive(Clone, Debug, PartialEq)]
pub struct Routine {
    /// As the user said it.
    pub sentence: String,
    /// Predicate and the value it waits for, all of them.
    pub when: Vec<(String, usize)>,
    /// Goals pushed when it fires.
    pub then: Vec<String>,
}

/// Splits "When A, B" / "If A then B" / "B when A".
fn split(text: &str) -> Option<(String, String)> {
    let text = text.trim().trim_end_matches(['.', '!']).trim();
    let lower = text.to_lowercase();
    for lead in ["whenever ", "when ", "if ", "once ", "as soon as "] {
        if let Some(rest) = lower.strip_prefix(lead) {
            let rest_orig = &text[text.len() - rest.len()..];
            let cut = rest.find(", then ").map(|i| (i, 7)).or_else(|| rest.find(", ").map(|i| (i, 2)));
            let cut = cut.or_else(|| rest.find(" then ").map(|i| (i, 6)))?;
            return Some((rest_orig[..cut.0].to_string(), rest_orig[cut.0 + cut.1..].to_string()));
        }
    }
    for mid in [" whenever ", " when ", " if ", " as soon as "] {
        if let Some(i) = lower.find(mid) {
            return Some((text[i + mid.len()..].to_string(), text[..i].trim_end_matches(',').to_string()));
        }
    }
    None
}

/// "a and b", "a, b and c", "a and then b".
fn parts(text: &str) -> Vec<String> {
    let text = text.replace(" and then ", " and ").replace(", and ", " and ").replace(", ", " and ");
    text.split(" and ").map(|p| p.trim().trim_start_matches("then ").to_string()).filter(|p| !p.is_empty()).collect()
}

/// Whether `said` has a verb the goal's name does not ("delete the backups" is not
/// `GoalBackup`), so it asks for something else.
fn other_verb(said: &str, goal: &str) -> bool {
    let wn = crate::wordnet::wordnet();
    let goal_words: Vec<String> = crate::language::name_words(goal).into_iter().filter(|w| w != "goal").collect();
    let words: Vec<String> = crate::language::normalize(said).split(' ').map(String::from).collect();
    let matches = |w: &str| {
        goal_words.iter().any(|g| {
            g == w
                || g.starts_with(w)
                || crate::wordnet::Pos::ALL
                    .into_iter()
                    .any(|p| wn.lemma(w, p).is_some_and(|l| wn.lemma(g, p) == Some(l)))
                || wn.same_meaning_any(w, g) >= 0.8
        })
    };
    words.iter().enumerate().any(|(k, w)| {
        let joined = |a: &str, b: &str| goal_words.iter().any(|g| *g == format!("{a}{b}"));
        let in_pair = words.get(k + 1).is_some_and(|n| joined(w, n)) || k > 0 && joined(&words[k - 1], w);
        let pos = wn.parts_of_speech(w);
        !matches(w) && !in_pair && pos.contains(&crate::wordnet::Pos::Verb) && !pos.contains(&crate::wordnet::Pos::Noun)
    })
}

fn confident(route: Route, confidence: f32) -> bool {
    matches!(route, Route::Taught | Route::FastPath) || (route == Route::Inference && confidence >= READING)
}

/// Reads a routine against the agent's predicates and taught phrases. The error says, in
/// plain words, which part was not understood.
pub fn parse_routine(text: &str, predicates: &[PredicateSchema], phrases: &PhraseBook) -> Result<Routine, String> {
    let sentence = text.trim().trim_end_matches(['.', '!']).trim().to_string();
    if sentence.chars().count() > MAX_ROUTINE {
        return Err("That routine is too long for me.".into());
    }
    let (condition, consequence) = split(&sentence).ok_or("A routine needs \"when …, …\".")?;
    let mut when = Vec::new();
    for c in parts(&condition) {
        // "the lights are off": not on.
        let said = format!(" {} ", c.to_lowercase()).replace(" off ", " not on ");
        let i = interpret(said.trim(), 1.0, predicates, phrases);
        match i.intent {
            Some(Intent::Observe { predicate, value }) if confident(i.route, i.confidence) => {
                when.push((predicate, value))
            }
            // "when I want a backup": a goal's predicate becoming true is observable too.
            Some(Intent::SetGoal(goal))
                if confident(i.route, i.confidence) && !crate::desktop::is_desktop_action(&goal) =>
            {
                when.push((goal, 1))
            }
            _ => return Err(format!("I don't know when \"{c}\" happens.")),
        }
    }
    let mut then = Vec::new();
    for c in parts(&consequence) {
        let i = interpret(&c, 1.0, predicates, phrases);
        match i.intent {
            // A desktop command ("then open notepad") is read from its own words.
            Some(Intent::SetGoal(goal)) if crate::desktop::is_desktop_action(&goal) => then.push(goal),
            Some(Intent::SetGoal(goal)) if confident(i.route, i.confidence) && !other_verb(&c, &goal) => {
                then.push(goal)
            }
            _ => return Err(format!("I don't know how to \"{c}\".")),
        }
    }
    if when.is_empty() || then.is_empty() {
        return Err("A routine needs a condition and something to do.".into());
    }
    Ok(Routine { sentence, when, then })
}

/// The routines and what was last observed of their predicates.
#[derive(Debug, Default)]
pub struct Routines {
    list: Vec<Routine>,
    last: HashMap<String, usize>,
}

impl Routines {
    pub fn list(&self) -> &[Routine] {
        &self.list
    }
}

/// How Sigma says a routine back: "when the NAS is mounted, I will backup".
pub fn describe(r: &Routine) -> String {
    let goals: Vec<String> = r
        .then
        .iter()
        .map(|g| match crate::desktop::DesktopAction::parse(g) {
            Some(Ok(a)) => a.describe(),
            _ => crate::language::name_words(g).into_iter().filter(|w| w != "goal").collect::<Vec<_>>().join(" "),
        })
        .collect();
    format!("OK. {}: I will {}.", capitalize(&r.sentence), goals.join(" and "))
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

impl SigmaEngine {
    /// The routines, in the order they were added.
    pub fn routines(&self) -> &[Routine] {
        self.routines.list()
    }

    /// Adds a routine, replacing one said the same way.
    pub fn add_routine(&mut self, routine: Routine) -> Result<(), String> {
        let key = crate::language::normalize(&routine.sentence);
        self.routines.list.retain(|r| crate::language::normalize(&r.sentence) != key);
        if self.routines.list.len() >= MAX_ROUTINES {
            return Err("I can't keep any more routines.".into());
        }
        self.routines.list.push(routine);
        Ok(())
    }

    /// Removes a routine. False if there was none said that way.
    pub fn remove_routine(&mut self, sentence: &str) -> bool {
        let key = crate::language::normalize(sentence);
        let before = self.routines.list.len();
        self.routines.list.retain(|r| crate::language::normalize(&r.sentence) != key);
        self.routines.list.len() != before
    }

    /// Reads these routine sentences again against the current predicates (oldest first),
    /// replacing the routines. Returns those not understood now, with why.
    pub fn load_routines(&mut self, sentences: &[String], phrases: &PhraseBook) -> Vec<(String, String)> {
        let predicates: Vec<PredicateSchema> =
            self.variables().iter().map(|v| v.schema.clone()).filter(|p| !p.name.starts_with('@')).collect();
        self.routines.list.clear();
        let mut failed = Vec::new();
        for s in sentences.iter().take(MAX_ROUTINES) {
            match parse_routine(s, &predicates, phrases) {
                Ok(r) => _ = self.add_routine(r),
                Err(e) => failed.push((s.clone(), e)),
            }
        }
        failed
    }

    /// Takes one step's observations and pushes the goals of every routine whose last
    /// condition just became true. Returns the routines that fired.
    pub fn fire_routines(&mut self, observed: &[(String, usize)]) -> Vec<Routine> {
        let mut changed = Vec::new();
        for (p, v) in observed {
            if self.routines.last.insert(p.clone(), *v) != Some(*v) {
                changed.push(p.clone());
            }
        }
        let fired: Vec<Routine> = self
            .routines
            .list
            .iter()
            .filter(|r| {
                r.when.iter().all(|(p, v)| self.routines.last.get(p) == Some(v))
                    && r.when.iter().any(|(p, _)| changed.contains(p))
            })
            .cloned()
            .collect();
        for r in &fired {
            for g in &r.then {
                self.push_goal(g);
            }
        }
        fired
    }
}
