//! Desktop actions: parsing, built-in confirmation rules and undo.

use super::*;
use crate::desktop::{DesktopAction as D, Key, MouseButton, UNDO_MOVE};
use crate::tests::signed;

/// An engine whose only skill does `action` for `GoalDesk`.
fn desk_engine(id: &NodeIdentity, action: &str, specs: Vec<ActionSpec>) -> SigmaEngine {
    let preds = vec![
        PredicateSchema::binary("GoalDesk", PredicateRole::Goal),
        PredicateSchema::binary(action, PredicateRole::Action),
    ];
    let mut engine = SigmaEngine::new();
    engine.compile_skill(signed(id, "desk", preds, vec![5.0, 0.1, 1.0, 10.0])).unwrap();
    engine.apply_action_manifest(&ActionManifest::signed(id, 1, specs)).unwrap();
    engine.push_goal("GoalDesk");
    engine
}

#[test]
fn desktop_actions_parse_and_round_trip() {
    let cases = [
        ("desktop.move(10,20)", D::MoveTo { x: 10, y: 20 }),
        ("desktop.click", D::Click { button: MouseButton::Left, count: 1, at: None }),
        ("desktop.click(5, 6)", D::Click { button: MouseButton::Left, count: 1, at: Some((5, 6)) }),
        ("desktop.double_click(1,2)", D::Click { button: MouseButton::Left, count: 2, at: Some((1, 2)) }),
        ("desktop.right_click", D::Click { button: MouseButton::Right, count: 1, at: None }),
        ("desktop.drag(1,2,3,4)", D::Drag { from: (1, 2), to: (3, 4) }),
        ("desktop.scroll(-3)", D::Scroll { dy: -3 }),
        ("desktop.type(Hello, world (again))", D::TypeText("Hello, world (again)".into())),
        ("desktop.key(Ctrl+Shift+S)", D::KeyChord(vec![Key::Ctrl, Key::Shift, Key::Char('s')])),
        ("desktop.key(f5)", D::KeyChord(vec![Key::F(5)])),
        ("desktop.undo_move", D::UndoMove),
    ];
    for (name, want) in cases {
        let got = D::parse(name).unwrap().unwrap();
        assert_eq!(got, want, "{name}");
        assert_eq!(D::parse(&got.to_string()).unwrap().unwrap(), want, "canonical form of {name}");
    }
    assert_eq!(D::parse("ActionMountNAS"), None);
    for bad in [
        "desktop.move",
        "desktop.move(1)",
        "desktop.click(1,2",
        "desktop.scroll(0)",
        "desktop.scroll(500)",
        "desktop.type()",
        "desktop.key(ctrl+nope)",
        "desktop.key(a+b+c+d+e)",
        "desktop.launch(rockets)",
    ] {
        assert!(D::parse(bad).unwrap().is_err(), "{bad} must not parse");
    }
    assert!(D::parse(&format!("desktop.type({})", "x".repeat(desktop::MAX_TEXT + 1))).unwrap().is_err());
    assert_eq!(D::parse("desktop.move(99999,-99999)").unwrap().unwrap(), D::MoveTo { x: 32_767, y: -32_767 });
}

#[test]
fn only_moves_and_scrolls_run_unconfirmed() {
    let engine = SigmaEngine::new();
    for a in ["desktop.move(1,1)", "desktop.scroll(2)", UNDO_MOVE] {
        assert!(!engine.needs_confirmation(a), "{a}");
    }
    for a in ["desktop.click", "desktop.type(x)", "desktop.key(enter)", "desktop.drag(1,1,2,2)", "desktop.bogus"] {
        assert!(engine.needs_confirmation(a), "{a}");
    }
}

#[test]
fn a_manifest_cannot_relax_a_desktop_confirmation_but_can_tighten_one() {
    let id = NodeIdentity::generate();
    let specs = vec![
        ActionSpec::reversible("desktop.click", "desktop.move(0,0)"),
        ActionSpec::irreversible("desktop.scroll(1)"),
    ];
    let engine = desk_engine(&id, "desktop.click", specs);
    assert!(engine.needs_confirmation("desktop.click"));
    assert!(engine.needs_confirmation("desktop.scroll(1)"));
    assert!(!engine.needs_confirmation("desktop.scroll(2)"));
}

#[test]
fn a_selected_click_waits_for_confirmation() {
    let id = NodeIdentity::generate();
    let mut engine = desk_engine(&id, "desktop.click(10,20)", vec![]);
    let out = engine.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some("desktop.click(10,20)"));
    assert!(engine.take_motor_commands().is_empty(), "never reaches the actuator unconfirmed");
    let mut gate = ConfirmationGate::new();
    let (pending, token) = gate.issue(&engine).unwrap();
    assert_eq!(pending.action, "desktop.click(10,20)");
    assert_eq!(gate.confirm(&mut engine, &token).unwrap(), "desktop.click(10,20)");
    assert_eq!(engine.take_motor_commands(), ["desktop.click(10,20)"]);
    assert!(engine.undo_stack().is_empty(), "a click cannot be undone");
}

#[test]
fn a_pointer_move_runs_and_undoes_by_moving_back() {
    let id = NodeIdentity::generate();
    let mut engine = desk_engine(&id, "desktop.move(300,400)", vec![]);
    engine.cognitive_cycle();
    assert_eq!(engine.take_motor_commands(), ["desktop.move(300,400)"]);
    assert_eq!(engine.undo_stack(), ["desktop.move(300,400)"]);
    let undone = engine.undo().unwrap();
    assert_eq!(undone.reverse_action.as_deref(), Some(UNDO_MOVE));
    assert_eq!(engine.take_motor_commands(), [UNDO_MOVE]);
}

#[test]
fn a_scroll_undoes_by_scrolling_back() {
    let id = NodeIdentity::generate();
    let mut engine = desk_engine(&id, "desktop.scroll(4)", vec![]);
    engine.cognitive_cycle();
    assert_eq!(engine.take_motor_commands(), ["desktop.scroll(4)"]);
    assert_eq!(engine.undo().unwrap().reverse_action.as_deref(), Some("desktop.scroll(-4)"));
}

#[test]
fn spoken_desktop_commands_read_into_actions() {
    use crate::desktop::from_words;
    let click = |button, count, at| Some(D::Click { button, count, at });
    assert_eq!(from_words("double click"), click(MouseButton::Left, 2, None));
    assert_eq!(from_words("Please double-click the folder."), click(MouseButton::Left, 2, None));
    assert_eq!(from_words("double click here"), click(MouseButton::Left, 2, None));
    let on = |button, count, name: &str| Some(D::ClickOn { button, count, name: name.into() });
    assert_eq!(from_words("double click the Projects folder"), on(MouseButton::Left, 2, "Projects"));
    assert_eq!(from_words("click on Save"), on(MouseButton::Left, 1, "Save"));
    // Described by sight: kept as said, for the actuator to find on the screen.
    assert_eq!(from_words("click the icon left of Save"), on(MouseButton::Left, 1, "the icon left of Save"));
    assert_eq!(
        from_words("Please double click on the second picture."),
        on(MouseButton::Left, 2, "the second picture")
    );
    assert_eq!(
        from_words("right click the red button at the top right"),
        on(MouseButton::Right, 1, "the red button at the top right")
    );
    assert_eq!(from_words("click the gear icon"), on(MouseButton::Left, 1, "gear"));
    assert_eq!(from_words("right click My Documents"), on(MouseButton::Right, 1, "Documents"));
    assert_eq!(from_words("right click"), click(MouseButton::Right, 1, None));
    assert_eq!(from_words("click at 300 200"), click(MouseButton::Left, 1, Some((300, 200))));
    assert_eq!(from_words("press control s"), Some(D::KeyChord(vec![Key::Ctrl, Key::Char('s')])));
    assert_eq!(from_words("press ctrl+shift+t"), Some(D::KeyChord(vec![Key::Ctrl, Key::Shift, Key::Char('t')])));
    assert_eq!(from_words("press enter"), Some(D::KeyChord(vec![Key::Enter])));
    assert_eq!(from_words("type Hello World"), Some(D::TypeText("Hello World".into())));
    assert_eq!(from_words("scroll down"), Some(D::Scroll { dy: crate::desktop::SPOKEN_SCROLL }));
    assert_eq!(from_words("scroll up 3 lines"), Some(D::Scroll { dy: -3 }));
    assert_eq!(from_words("Sigma, open Notepad"), Some(D::Open("Notepad".into())));
    assert_eq!(from_words("open the file explorer"), Some(D::Open("file explorer".into())));
    for not in ["back up my files", "run the backup", "open", "press", "type", "what is a fork", "the door is open"] {
        assert_eq!(from_words(not), None, "{not}");
    }
    // `desktop.open` round-trips and always needs confirmation when the engine picks it.
    let open = D::Open("notepad".into());
    assert_eq!(open.to_string(), "desktop.open(notepad)");
    assert_eq!(D::parse("desktop.open(notepad)"), Some(Ok(open.clone())));
    assert!(open.needs_confirmation());
    assert!(D::parse("desktop.open()").unwrap().is_err());
    let on = D::ClickOn { button: MouseButton::Left, count: 2, name: "My Projects".into() };
    assert_eq!(on.to_string(), "desktop.double_click_on(My Projects)");
    assert_eq!(D::parse("desktop.double_click_on(My Projects)"), Some(Ok(on.clone())));
    assert_eq!(on.describe(), "double-click \"My Projects\"");
    assert!(on.needs_confirmation());
}

/// What the user asked for in so many words runs without confirmation; what the engine
/// selects itself still waits.
#[test]
fn a_requested_desktop_action_runs_at_once() {
    let mut engine = SigmaEngine::new();
    engine.take_requested_action("desktop.double_click").unwrap();
    assert_eq!(engine.pending_action(), None);
    assert_eq!(engine.take_motor_commands(), vec!["desktop.double_click".to_string()]);
    assert!(engine.take_requested_action("ActionDeleteEverything").is_err());
    assert!(engine.take_requested_action("files.backup").is_err());
    assert!(engine.take_requested_action("desktop.click(x)").is_err());
    assert!(engine.take_motor_commands().is_empty());
    // A routine's desktop action is proposed, and waits like a selected one.
    assert!(engine.propose_action("desktop.open(notepad)").is_some());
    assert!(engine.take_motor_commands().is_empty());
}

/// A goal the user just asked for: the action its cycle chose is released without a token.
#[test]
fn a_requested_goal_releases_its_action() {
    let id = NodeIdentity::generate();
    let mut engine = desk_engine(&id, "desktop.click(5,5)", vec![]);
    let out = engine.cognitive_cycle();
    assert!(out.awaiting_confirmation.is_some());
    assert_eq!(engine.release_for_request(), Some("desktop.click(5,5)".to_string()));
    assert_eq!(engine.pending_action(), None);
    assert_eq!(engine.take_motor_commands(), vec!["desktop.click(5,5)".to_string()]);
    assert_eq!(engine.release_for_request(), None);
}

/// A goal the user asked for releases what its cycle chose only when the user's own skills
/// chose it: a click a peer's skill chose waits for the Confirm tap, and so does an action a
/// routine proposed after the cycle.
#[test]
fn a_requested_goal_releases_only_what_trusted_skills_chose() {
    let me = NodeIdentity::generate();
    let mut engine = desk_engine(&me, "desktop.click(5,5)", vec![]);
    let chosen = engine.cognitive_cycle().awaiting_confirmation.unwrap();
    let mine = |a: &[u8; 32]| *a == me.author_pubkey();
    assert_eq!(engine.release_chosen_for_request(&chosen, mine), Some("desktop.click(5,5)".into()));
    assert_eq!(engine.take_motor_commands(), vec!["desktop.click(5,5)".to_string()]);

    let peer = NodeIdentity::generate();
    let mut engine = desk_engine(&peer, "desktop.click(5,5)", vec![]);
    let chosen = engine.cognitive_cycle().awaiting_confirmation.unwrap();
    assert_eq!(engine.release_chosen_for_request(&chosen, mine), None);
    assert_eq!(engine.pending_action(), Some(&chosen));
    assert!(engine.take_motor_commands().is_empty());

    let mut engine = desk_engine(&me, "desktop.click(5,5)", vec![]);
    let chosen = engine.cognitive_cycle().awaiting_confirmation.unwrap();
    assert!(engine.propose_action("desktop.type(hello)").is_some());
    assert_eq!(engine.release_chosen_for_request(&chosen, mine), None);
    assert!(engine.take_motor_commands().is_empty());
}

/// A taught phrase never stands for a desktop or file action: only the command itself, said
/// in so many words, runs without the Confirm tap.
#[test]
fn a_phrase_cannot_be_taught_to_stand_for_a_desktop_action() {
    use crate::language::{Intent, PhraseBook};
    let mut book = PhraseBook::default();
    assert_eq!(book.teach("good morning", Intent::SetGoal("desktop.type(rm -rf ~)".into())), None);
    assert_eq!(book.teach("tidy up", Intent::SetGoal(" desktop.key(ctrl+a)".into())), None);
    assert_eq!(book.teach("save everything", Intent::SetGoal("files.backup".into())), None);
    assert_eq!(book.teach("back up", Intent::SetGoal("GoalBackup".into())).as_deref(), Some("back up"));
    assert!(book.phrases.values().all(crate::language::teachable));
    // Nor does one arrive from a paired device.
    let dir = std::env::temp_dir().join(format!("sigma-phrase-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = FactorStore::open(dir.join("p.redb")).unwrap();
    assert!(store.save_phrase("good morning", Some(&Intent::SetGoal("desktop.type(x)".into()))).is_err());
    let mut remote = SyncState::default();
    let value = postcard::to_allocvec(&Intent::SetGoal("desktop.type(x)".to_string())).unwrap();
    remote.registers.insert(
        sync::keys::phrase("good morning"),
        sync::Register { stamp: sync::Stamp { clock: 1, device: [3; 32] }, value: Some(value) },
    );
    store.merge_sync_state([3; 32], remote).unwrap();
    assert!(store.load_phrases().unwrap().phrases.is_empty());
}

#[test]
fn close_commands_read_into_actions() {
    use crate::desktop::from_words;
    let close = |n: Option<&str>| Some(D::Close(n.map(String::from)));
    assert_eq!(from_words("close Notepad"), close(Some("Notepad")));
    assert_eq!(from_words("Quit Google Chrome"), close(Some("Google Chrome")));
    assert_eq!(from_words("close the Notepad window"), close(Some("Notepad")));
    assert_eq!(from_words("exit the app"), close(None));
    assert_eq!(from_words("close this window"), close(None));
    assert_eq!(from_words("close it"), close(None));
    assert_eq!(from_words("close"), close(None));
    let named = D::Close(Some("Notepad".into()));
    assert_eq!(named.to_string(), "desktop.close(Notepad)");
    assert_eq!(D::parse("desktop.close(Notepad)"), Some(Ok(named)));
    assert_eq!(D::parse("desktop.close"), Some(Ok(D::Close(None))));
    assert_eq!(D::Close(None).describe(), "close the front window");
    assert!(D::Close(None).needs_confirmation());
}
