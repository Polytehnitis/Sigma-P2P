//! Paraphrased commands: requests, other verbs, courtesy, several commands, and questions
//! back when the command is missing what it is about.

use super::*;
use crate::language::{interpret, Intent, PhraseBook, Route};
use crate::rephrase::{clarify, commands, strip_request};
use PredicateRole::*;

fn preds() -> Vec<PredicateSchema> {
    vec![
        PredicateSchema::binary("GoalBackup", Goal),
        PredicateSchema::binary("SubgoalMountNAS", Subgoal),
        PredicateSchema::binary("ActionMountNAS", Action),
        PredicateSchema::binary("GoalWaterPlants", Goal),
    ]
}

fn read(text: &str) -> Interpretation {
    interpret(text, 1.0, &preds(), &PhraseBook::default())
}

fn goal(g: &str) -> Option<Intent> {
    Some(Intent::SetGoal(g.into()))
}

#[test]
fn requests_around_a_command_are_dropped() {
    for (said, plain) in [
        ("I'd like you to open Notepad", "open Notepad"),
        ("would you mind closing Chrome?", "close Chrome"),
        ("I was wondering if you could open Notepad", "open Notepad"),
        ("I would really appreciate it if you could open Notepad", "open Notepad"),
        ("how about opening notepad", "open notepad"),
        ("go ahead and close this window", "close this window"),
        ("do me a favor and open notepad", "open notepad"),
        ("Sigma, I need you to double click the Documents folder", "double click the Documents folder"),
        ("can you please launch the app called Paint", "open Paint"),
        ("fire up notepad for me, thanks", "open notepad"),
    ] {
        assert_eq!(commands(said), [plain], "{said}");
    }
}

#[test]
fn other_verbs_for_a_command() {
    for (said, plain) in [
        ("shut down Chrome", "close Chrome"),
        ("kill notepad", "close notepad"),
        ("terminate chrome", "close chrome"),
        ("exit", "close"),
        ("start notepad", "open notepad"),
        ("run calculator", "open calculator"),
        ("bring up the Projects folder", "open the Projects folder"),
        ("please open up the calculator", "open the calculator"),
        ("tap on Save", "click Save"),
        ("tap enter", "press enter"),
        ("press the OK button", "click the OK button"),
        ("hit control s", "press control s"),
        ("type \"hello there\"", "type hello there"),
        ("write 'hi'", "type hi"),
    ] {
        assert_eq!(commands(said), [plain], "{said}");
    }
}

#[test]
fn not_every_sentence_with_a_command_verb_is_a_command() {
    for said in [
        "I open notepad every day",
        "I opened notepad",
        "could you not open notepad",
        "write an email to John",
        "start the backup",
        "shut down the computer",
        "stop",
        "end the call",
        "the door is open",
    ] {
        assert!(commands(said).is_empty(), "{said}: {:?}", commands(said));
    }
}

#[test]
fn several_commands_in_one_breath() {
    assert_eq!(commands("open notepad and then type hello"), ["open notepad", "type hello"]);
    assert_eq!(commands("Open Notepad and type hello world"), ["open Notepad", "type hello world"]);
    assert_eq!(commands("can you open notepad and press ctrl s"), ["open notepad", "press ctrl s"]);
    assert_eq!(commands("close notepad, open chrome"), ["close notepad", "open chrome"]);
    // "and" inside what to type is not a new command.
    assert_eq!(commands("type rock and roll"), ["type rock and roll"]);
}

#[test]
fn a_missing_object_is_asked_for() {
    let q = |t: &str| clarify(t).map(|c| (c.question, c.prefix));
    assert_eq!(q("open"), Some(("What should I open?".into(), "open".into())));
    assert_eq!(q("could you type something for me"), Some(("What should I type?".into(), "type".into())));
    assert_eq!(q("press a key"), Some(("Which keys should I press?".into(), "press".into())));
    assert_eq!(q("open notepad"), None);
    assert_eq!(q("close"), None);
    assert_eq!(q("type a"), None);
}

#[test]
fn the_request_frame_of_a_goal_is_dropped() {
    assert_eq!(strip_request("could you please back up my files for me").as_deref(), Some("back up my files"));
    assert_eq!(strip_request("would you mind watering the plants").as_deref(), Some("water the plants"));
    assert_eq!(strip_request("is the NAS mounted"), None);
    assert_eq!(strip_request("back up my files"), None);
}

#[test]
fn interpret_reads_paraphrased_desktop_commands() {
    let i = read("I'd like you to fire up Notepad");
    assert_eq!(i.intent, goal("desktop.open(Notepad)"));
    assert_eq!(i.route, Route::FastPath);
    assert!(i.then.is_empty());
    assert_eq!(read("would you mind closing Chrome?").intent, goal("desktop.close(Chrome)"));
}

#[test]
fn interpret_returns_every_command_in_order() {
    let i = read("open notepad and then type hello");
    assert_eq!(i.intent, goal("desktop.open(notepad)"));
    assert_eq!(i.then, [Intent::SetGoal("desktop.type(hello)".into())]);
    // Without the split, "notepad and type hello" was taken for one app's name.
    let i = read("open notepad and type hello");
    assert_eq!(i.intent, goal("desktop.open(notepad)"));
    assert_eq!(i.then.len(), 1);
}

#[test]
fn interpret_asks_what_a_command_is_about() {
    let i = read("open");
    assert_eq!(i.intent, None);
    assert_eq!(i.clarification.map(|c| c.question), Some("What should I open?".into()));
    // The answer, read with the command before it, is the command.
    assert_eq!(read("open Notepad").intent, goal("desktop.open(Notepad)"));
}

#[test]
fn interpret_reads_goals_asked_for_politely() {
    for said in [
        "could you please go ahead and back up my files for me",
        "I would really appreciate it if you could back up my files",
        "would you mind watering the plants",
    ] {
        let want = if said.contains("plants") { "GoalWaterPlants" } else { "GoalBackup" };
        assert_eq!(read(said).intent, goal(want), "{said}");
    }
    // A goal the predicates name still wins over a desktop reading.
    assert_eq!(read("start the backup").intent, goal("GoalBackup"));
}
