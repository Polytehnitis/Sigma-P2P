//! Skills Sigma learns by itself (see `sigma_core::procedures`): told in words ("to make a
//! note, open Notepad, then type hello"), shown with the mouse and keyboard ("watch me" …
//! "done"), or noticed when the user gives the same commands again and again.
//!
//! Learned skills are kept in the store, so they follow the user to their paired devices.
//! Running one is the user's own request, so its actions run at once, like any command the
//! user gives in so many words.

use super::agent::{agent, desktop_control_on, err};
use anyhow::Result;
use sigma_core::language::{self, Intent, Route};
use sigma_core::procedures::{self as procs, Learned, Procedure, SkillCommand, Step};
use sigma_core::{desktop, PredicateSchema};
use sigma_desktop::Recorder;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// How long after learning a skill "call it …" and "forget that skill" still mean it.
const RECENT: Duration = Duration::from_secs(15 * 60);

/// What Sigma says, and does, about learned skills.
pub struct SkillReply {
    pub text: String,
    /// Actions and goals to run now, in order: pass them to `run_cognitive_step` as goals.
    pub run: Vec<String>,
    /// Sigma is watching the user now (show the Done button).
    pub watching: bool,
    /// The learned skills changed (refresh the list).
    pub changed: bool,
}

impl SkillReply {
    fn say(text: impl Into<String>) -> Self {
        SkillReply { text: text.into(), run: Vec::new(), watching: is_watching(), changed: false }
    }

    fn changed(mut self) -> Self {
        self.changed = true;
        self
    }
}

/// One learned skill, for the app's list.
pub struct LearnedSkill {
    /// What to say to run it.
    pub name: String,
    /// Its steps in plain words.
    pub steps: String,
    /// "told", "shown" or "noticed".
    pub how: String,
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Default)]
struct Session {
    /// Watching the user, and the name of what they show, if they said it.
    recorder: Option<(Recorder, Option<String>)>,
    /// Shown, waiting for a name.
    unnamed: Option<Procedure>,
    /// The skill learned last, and when.
    last: Option<(String, Instant)>,
    /// The user's own commands, for noticing repeats: each with milliseconds since start.
    log: Vec<(Step, u64)>,
    /// The next step's commands are a learned skill running, not logged one by one.
    running: bool,
}

fn session() -> MutexGuard<'static, Session> {
    static SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
    SESSION.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Whether Sigma is watching the user to learn a skill.
#[flutter_rust_bridge::frb(sync)]
pub fn is_watching() -> bool {
    session().recorder.is_some()
}

/// Whether this device can watch the user to learn a skill (Windows, macOS, Linux on X11).
#[flutter_rust_bridge::frb(sync)]
pub fn can_watch() -> bool {
    Recorder::supported()
}

/// Reads one step of a lesson as something Sigma can already do (see
/// `sigma_core::procedures::resolve_step`): a learned skill, a desktop command, or a goal.
fn resolver(known: &[Procedure]) -> Result<impl Fn(&str) -> Option<Step> + '_> {
    let a = agent()?;
    let predicates: Vec<PredicateSchema> = a
        .engine
        .lock()
        .unwrap()
        .variables()
        .iter()
        .map(|v| v.schema.clone())
        .filter(|p| !p.name.starts_with('@'))
        .collect();
    let phrases = a.phrases.lock().unwrap().clone();
    Ok(move |text: &str| {
        procs::resolve_step(text, known, &|t: &str| {
            let i = language::interpret(t, 1.0, &predicates, &phrases);
            match (i.route, i.intent) {
                (Route::Taught | Route::FastPath, Some(Intent::SetGoal(g))) => Some(g),
                _ => None,
            }
        })
    })
}

/// "Say "make a note" and I'll do it."
fn how_to_run(p: &Procedure) -> String {
    format!("Say \"{}\" and I'll do it.", p.name)
}

/// Keeps a new skill, replacing one of the same name. Returns the reply.
fn keep(p: Procedure, known: &[Procedure], lead: &str) -> Result<SkillReply> {
    let a = agent()?;
    if procs::reserved(&p.name) {
        return Ok(SkillReply::say(format!(
            "\"{}\" is one of my own commands, so I can't use it as a skill's name. Try another name.",
            p.name
        )));
    }
    let replaced = known.iter().any(|k| k.key() == p.key() && !k.declined);
    a.store.save_procedure(&p).map_err(err)?;
    session().last = Some((p.name.clone(), Instant::now()));
    let again = if replaced { " (That replaces what I knew before.)" } else { "" };
    Ok(SkillReply::say(format!("{lead} To {}, I {}.{again} {}", p.name, p.describe(), how_to_run(&p))).changed())
}

/// Acts on what the user said, if it is about learned skills: a lesson, "watch me", "done",
/// "call it …", "forget that skill", "what skills do you know?", "how do you …?", or the
/// name of a learned skill (which runs it). None when it is none of these, and the app goes
/// on as before.
pub fn skill_utterance(text: String) -> Result<Option<SkillReply>> {
    let a = agent()?;
    let known = a.store.load_procedures().map_err(err)?;
    let cmd = procs::command(&text);

    // Watching: "done" ends the lesson, "cancel" drops it; anything else goes on as usual.
    if is_watching() {
        return match cmd {
            Some(SkillCommand::Done) => finish_watching(true).map(Some),
            Some(SkillCommand::CancelWatching) => finish_watching(false).map(Some),
            _ => Ok(None),
        };
    }

    // Shown but not named yet: the next short phrase (or "call it …") names it.
    let unnamed = session().unnamed.take();
    if let Some(mut p) = unnamed {
        let name = match &cmd {
            Some(SkillCommand::Rename(n)) => Some(n.clone()),
            Some(SkillCommand::CancelWatching) => {
                return Ok(Some(SkillReply::say("OK, I won't keep what you showed me.")));
            }
            None if !text.trim().ends_with('?')
                && desktop::from_words(&text).is_none()
                && procs::find_invocation(&text, &known).is_none()
                && (1..=8).contains(&text.split_whitespace().count()) =>
            {
                Some(text.trim().trim_end_matches(['.', '!']).trim().to_string())
            }
            _ => None,
        };
        match name {
            Some(name) if procs::placeholders(&name).is_empty() => {
                p.name = name;
                return keep(p, &known, "Got it!").map(Some);
            }
            _ => session().unnamed = Some(p),
        }
    }

    match cmd {
        Some(SkillCommand::Teach { name, steps, explicit }) => {
            let resolve = resolver(&known)?;
            match procs::learn_from_teaching(&name, &steps, &resolve) {
                Ok(p) => keep(p, &known, "Got it!").map(Some),
                Err(e) => {
                    // "To my surprise, …" is not a lesson: only say what went wrong when it
                    // clearly was one, or its first step is something Sigma can do.
                    let first = steps.split([',', ';']).next().unwrap_or_default();
                    if explicit || resolve(first.trim()).is_some() {
                        Ok(Some(SkillReply::say(format!(
                            "{}{}. Teach me that first, or say \"watch me\" and show me.",
                            e[..1].to_uppercase(),
                            &e[1..]
                        ))))
                    } else {
                        Ok(None)
                    }
                }
            }
        }
        Some(SkillCommand::Watch { name }) => {
            if let Some(n) = &name {
                if procs::reserved(n) {
                    return Ok(Some(SkillReply::say(format!("\"{n}\" is one of my own commands. Pick another name."))));
                }
            }
            match Recorder::start() {
                Ok(r) => {
                    let what = name.as_ref().map_or(String::new(), |n| format!(" how to {n}"));
                    session().recorder = Some((r, name));
                    Ok(Some(SkillReply {
                        text: format!(
                            "I'm watching. Show me{what}, then say \"done\" or tap Done. \
                             I don't record what you type into password boxes."
                        ),
                        run: Vec::new(),
                        watching: true,
                        changed: false,
                    }))
                }
                Err(e) => Ok(Some(SkillReply::say(e))),
            }
        }
        Some(SkillCommand::Rename(new)) => {
            let last = session().last.clone().filter(|(_, at)| at.elapsed() < RECENT);
            let Some((old, _)) = last else { return Ok(None) };
            let Some(mut p) = known.iter().find(|p| p.key() == procs::key(&old)).cloned() else { return Ok(None) };
            if procs::placeholders(&new) != p.slots {
                return Ok(Some(SkillReply::say(format!(
                    "\"{new}\" doesn't name the same things to work on as \"{old}\". Try another name."
                ))));
            }
            if procs::reserved(&new) {
                return Ok(Some(SkillReply::say(format!("\"{new}\" is one of my own commands. Pick another name."))));
            }
            a.store.delete_procedure(&old).map_err(err)?;
            p.name = new.clone();
            if p.learned == Learned::Noticed {
                // Named by the user now: it is theirs, and noticing longer runs leaves it be.
                p.learned = Learned::Told;
            }
            a.store.save_procedure(&p).map_err(err)?;
            session().last = Some((new.clone(), Instant::now()));
            Ok(Some(SkillReply::say(format!("OK, I'll call it \"{new}\". {}", how_to_run(&p))).changed()))
        }
        Some(SkillCommand::Forget(which)) => {
            let target = match which {
                None => session().last.clone().filter(|(_, at)| at.elapsed() < RECENT).map(|(n, _)| n),
                Some(w) => known
                    .iter()
                    .find(|p| !p.declined && p.key() == procs::key(&w))
                    .or_else(|| procs::find_invocation(&w, &known).map(|(p, _)| p))
                    .map(|p| p.name.clone()),
            };
            let Some(name) = target else {
                return Ok(Some(SkillReply::say("I don't know a skill by that name.")));
            };
            Ok(Some(forget(&name, &known)?))
        }
        Some(SkillCommand::List) => {
            let names: Vec<String> = known.iter().filter(|p| !p.declined).map(|p| format!("\"{}\"", p.name)).collect();
            Ok(Some(SkillReply::say(if names.is_empty() {
                "I haven't learned any skills yet. Teach me one, like \"to make a note, open Notepad, \
                 then type hello\", or say \"watch me\" and show me."
                    .to_string()
            } else {
                format!(
                    "Besides opening, closing, clicking, typing and backing up, I learned {}: {}.",
                    if names.len() == 1 { "one skill".to_string() } else { format!("{} skills", names.len()) },
                    names.join(", ")
                )
            })))
        }
        Some(SkillCommand::HowDo(what)) => Ok(procs::find_invocation(&what, &known)
            .map(|(p, _)| SkillReply::say(format!("To {}, I {}.", p.name, p.describe())))),
        Some(SkillCommand::Done | SkillCommand::CancelWatching) | None => run(&text, &known),
    }
}

/// Runs the learned skill `text` names, if it names one.
fn run(text: &str, known: &[Procedure]) -> Result<Option<SkillReply>> {
    let Some((p, args)) = procs::find_invocation(text, known) else { return Ok(None) };
    let steps = match procs::expand(known, p, &args) {
        Ok(s) => s,
        Err(e) => return Ok(Some(SkillReply::say(format!("I can't {} right now: {e}.", p.name)))),
    };
    let said = if args.is_empty() { p.name.clone() } else { text.trim().trim_end_matches(['.', '!']).to_string() };
    if steps.iter().any(|s| desktop::is_desktop_action(s)) && !desktop_control_on() {
        return Ok(Some(SkillReply::say(format!(
            "To {said}, first turn on \"Let Sigma use my mouse and keyboard\", then ask me again."
        ))));
    }
    let mut s = session();
    s.running = true;
    // The skill as one command: Sigma may notice it in a longer sequence too.
    push_log(&mut s, Step::Skill(said.clone()));
    drop(s);
    Ok(Some(SkillReply { text: format!("OK, I will {said}."), run: steps, watching: false, changed: false }))
}

/// Ends a demonstration: `keep` learns from it, otherwise it is dropped.
pub fn finish_watching(keep_it: bool) -> Result<SkillReply> {
    let Some((recorder, name)) = session().recorder.take() else {
        return Ok(SkillReply::say("I wasn't watching."));
    };
    let events = recorder.finish();
    if !keep_it {
        return Ok(SkillReply::say("OK, I stopped watching and won't keep what I saw."));
    }
    let shown = procs::demonstration(&events);
    if shown.steps.is_empty() {
        return Ok(SkillReply::say("I didn't see you do anything, so I haven't learned a skill."));
    }
    let secret = if shown.skipped_secret { " I left out what you typed into a password box." } else { "" };
    let p = Procedure {
        name: name.clone().unwrap_or_else(|| "what you showed me".into()),
        slots: Vec::new(),
        steps: shown.steps,
        learned: Learned::Shown,
        declined: false,
    };
    let a = agent()?;
    let known = a.store.load_procedures().map_err(err)?;
    match name {
        Some(_) => {
            let mut reply = keep(p, &known, "Got it!")?;
            reply.text.push_str(secret);
            Ok(reply)
        }
        None => {
            let text = format!(
                "Got it: {}.{secret} What should I call it? Say \"call it\" and a name, like \"call it make a note\".",
                p.describe()
            );
            session().unnamed = Some(p);
            Ok(SkillReply::say(text))
        }
    }
}

/// Stops watching without learning anything (the Stop button).
pub(crate) fn stop_watching() {
    let recorder = session().recorder.take();
    if let Some((r, _)) = recorder {
        drop(r.finish());
    }
}

fn forget(name: &str, known: &[Procedure]) -> Result<SkillReply> {
    let a = agent()?;
    let Some(p) = known.iter().find(|p| p.key() == procs::key(name)) else {
        return Ok(SkillReply::say("I don't know a skill by that name."));
    };
    if p.learned == Learned::Noticed {
        // Kept as forgotten, so Sigma does not learn the same sequence again.
        a.store.save_procedure(&Procedure { declined: true, ..p.clone() }).map_err(err)?;
    } else {
        a.store.delete_procedure(&p.name).map_err(err)?;
    }
    {
        let mut s = session();
        if s.last.as_ref().is_some_and(|(n, _)| procs::key(n) == p.key()) {
            s.last = None;
        }
    }
    Ok(SkillReply::say(format!("OK, I forgot how to {}.", p.name)).changed())
}

/// The skills Sigma learned, oldest first.
pub fn learned_skills() -> Result<Vec<LearnedSkill>> {
    let a = agent()?;
    Ok(a.store
        .load_procedures()
        .map_err(err)?
        .into_iter()
        .filter(|p| !p.declined)
        .map(|p| LearnedSkill {
            steps: p.describe(),
            how: match p.learned {
                Learned::Told => "told",
                Learned::Shown => "shown",
                Learned::Noticed => "noticed",
            }
            .into(),
            name: p.name,
        })
        .collect())
}

/// Forgets a learned skill, here and on the user's paired devices.
pub fn forget_skill(name: String) -> Result<bool> {
    let a = agent()?;
    let known = a.store.load_procedures().map_err(err)?;
    Ok(forget(&name, &known)?.changed)
}

fn push_log(s: &mut Session, step: Step) {
    s.log.push((step, now_ms()));
    if s.log.len() > procs::LOG_LEN {
        let extra = s.log.len() - procs::LOG_LEN;
        s.log.drain(..extra);
    }
}

/// Called with the desktop commands the user gave in a step. Sigma remembers them, and when
/// the same ones keep coming in the same order it learns them as a skill on its own: returns
/// what to tell the user. Commands from a learned skill running are not counted one by one.
pub(crate) fn note_user_commands(commands: &[String]) -> Option<String> {
    let mut s = session();
    if std::mem::take(&mut s.running) || commands.is_empty() {
        return None;
    }
    let a = agent().ok()?;
    let mut known = a.store.load_procedures().ok()?;
    let mut notice = None;
    for c in commands {
        push_log(&mut s, Step::Action(c.trim().to_string()));
        let Some(steps) = procs::notice(&s.log, &known) else { continue };
        let (p, replaced) = procs::learn_noticed(steps, &known);
        if p.validate().is_err() || procs::reserved(&p.name) || a.store.save_procedure(&p).is_err() {
            continue;
        }
        for old in &replaced {
            if let Some(o) = known.iter().find(|k| &k.key() == old) {
                let _ = a.store.delete_procedure(&o.name);
            }
        }
        known.retain(|k| !replaced.contains(&k.key()) && k.key() != p.key());
        s.last = Some((p.name.clone(), Instant::now()));
        notice = Some(format!(
            "I noticed you often {}. I learned that as a skill, so next time just say \"{}\". \
             Say \"call it …\" to give it a shorter name, or \"forget that skill\".",
            p.describe(),
            p.name
        ));
        known.push(p);
    }
    notice
}
