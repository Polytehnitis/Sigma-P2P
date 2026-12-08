//! Skills Sigma learns by itself: told, shown and noticed (see [`crate::procedures`]).

use crate::desktop::{Key, MouseButton};
use crate::procedures::*;
use crate::storage::FactorStore;

/// Reads steps as the app does, with "back up my files" as the one goal Sigma knows.
fn resolver(known: &[Procedure]) -> impl Fn(&str) -> Option<Step> + '_ {
    move |text: &str| {
        resolve_step(text, known, &|t: &str| {
            crate::language::normalize(t).contains("back up").then(|| "GoalBackup".to_string())
        })
    }
}

fn teach(sentence: &str, known: &[Procedure]) -> Result<Procedure, String> {
    match command(sentence) {
        Some(SkillCommand::Teach { name, steps, .. }) => learn_from_teaching(&name, &steps, &resolver(known)),
        other => panic!("not a lesson: {other:?}"),
    }
}

fn actions(steps: &[Step]) -> Vec<String> {
    steps
        .iter()
        .map(|s| match s {
            Step::Action(a) | Step::Goal(a) | Step::Skill(a) => a.clone(),
        })
        .collect()
}

#[test]
fn told_steps_become_a_skill() {
    let p = teach("To make a note, open Notepad, type hello there, then press ctrl+s.", &[]).unwrap();
    assert_eq!(p.name, "make a note");
    assert_eq!(p.learned, Learned::Told);
    assert_eq!(actions(&p.steps), ["desktop.open(Notepad)", "desktop.type(hello there)", "desktop.key(ctrl+s)"]);
    // Running it gives the app time to open before typing.
    let (found, args) = find_invocation("Sigma, make a note please", std::slice::from_ref(&p)).unwrap();
    assert!(args.is_empty());
    assert_eq!(
        expand(std::slice::from_ref(&p), found, &args).unwrap(),
        ["desktop.open(Notepad)", "desktop.wait(1500)", "desktop.type(hello there)", "desktop.key(ctrl+s)"]
    );
    assert!(find_invocation("make a cake", std::slice::from_ref(&p)).is_none());
}

#[test]
fn many_ways_to_teach() {
    for s in [
        "Here's how to make a note: open notepad and type hi",
        "When I say make a note, open notepad then type hi",
        "Learn to make a note: open notepad; type hi",
        "Make a note means open notepad, and then type hi.",
        "how to make a note: open notepad, type hi",
    ] {
        let p = teach(s, &[]).unwrap_or_else(|e| panic!("{s}: {e}"));
        assert_eq!(p.name.to_lowercase(), "make a note", "{s}");
        assert_eq!(actions(&p.steps), ["desktop.open(notepad)", "desktop.type(hi)"], "{s}");
    }
    // Not lessons.
    for s in ["what does it mean", "What X means is unclear", "open notepad", "Cuba is a hostile nation."] {
        assert!(!matches!(command(s), Some(SkillCommand::Teach { .. })), "{s}");
    }
}

#[test]
fn placeholders_become_parameters() {
    let p = teach("To search the web for X, open Chrome, press ctrl+l, type X, then press enter", &[]).unwrap();
    assert_eq!(p.slots, ["X"]);
    assert_eq!(
        actions(&p.steps),
        ["desktop.open(Chrome)", "desktop.key(ctrl+l)", "desktop.type(sigmaslot1)", "desktop.key(enter)"]
    );
    assert_eq!(p.describe(), "open \"Chrome\", then press ctrl+l, then type \"X\", then press enter");
    let known = vec![p];
    let (p, args) = find_invocation("search the web for Red Pandas", &known).unwrap();
    assert_eq!(args, ["Red Pandas"]);
    let run = expand(&known, p, &args).unwrap();
    assert_eq!(run[3], "desktop.type(Red Pandas)");
    // "ctrl+x" is a key, not the parameter X.
    let q = teach("To cut X, click on X, then press ctrl+x", &[]).unwrap();
    assert_eq!(actions(&q.steps), ["desktop.click_on(sigmaslot1)", "desktop.key(ctrl+x)"]);
    // Words work as placeholders too, and the steps must use them.
    let r = teach("To email someone, open outlook, type someone", &[]).unwrap();
    assert_eq!(r.slots, ["someone"]);
    assert!(teach("To greet X, open notepad, type hello", &[]).unwrap_err().contains("never use X"));
}

#[test]
fn skills_compose() {
    let note = teach("To make a note, open notepad, type hi", &[]).unwrap();
    let known = vec![note];
    let both = teach("To start my day, make a note, wait 2 seconds, then back up my files", &known).unwrap();
    assert_eq!(
        both.steps,
        [Step::Skill("make a note".into()), Step::Action("desktop.wait(2000)".into()), Step::Goal("GoalBackup".into())]
    );
    let known = vec![known[0].clone(), both.clone()];
    assert_eq!(
        expand(&known, &both, &[]).unwrap(),
        ["desktop.open(notepad)", "desktop.wait(1500)", "desktop.type(hi)", "desktop.wait(2000)", "GoalBackup"]
    );
    // A skill that (through a synced change) uses itself is refused, not run forever.
    let looped = Procedure {
        name: "loop".into(),
        slots: vec![],
        steps: vec![Step::Skill("loop".into())],
        learned: Learned::Told,
        declined: false,
    };
    assert!(expand(std::slice::from_ref(&looped), &looped, &[]).unwrap_err().contains("uses itself"));
}

#[test]
fn unknown_steps_are_named() {
    let err = teach("Here is how to cook: open the fridge door slowly, fly to the moon", &[]).unwrap_err();
    assert!(err.contains("fly to the moon"), "{err}");
    // "and" inside typed text stays when splitting there would leave nonsense.
    let p = teach("To season, open notepad, type salt and pepper", &[]).unwrap();
    assert_eq!(actions(&p.steps), ["desktop.open(notepad)", "desktop.type(salt and pepper)"]);
    // Quotes keep commas, and are not typed.
    let q = teach("To sign, type \"Best wishes, Sam\" and press enter", &[]).unwrap();
    assert_eq!(actions(&q.steps), ["desktop.type(Best wishes, Sam)", "desktop.key(enter)"]);
}

#[test]
fn own_commands_are_reserved() {
    for name in ["stop", "undo that", "done", "watch me", "never mind", "what skills do you know"] {
        assert!(reserved(name), "{name}");
    }
    for name in ["make a note", "open notepad", "search for X"] {
        assert!(!reserved(name), "{name}");
    }
}

#[test]
fn skill_commands_are_read() {
    assert_eq!(command("watch me"), Some(SkillCommand::Watch { name: None }));
    assert_eq!(
        command("Let me show you how to rename a photo"),
        Some(SkillCommand::Watch { name: Some("rename a photo".into()) })
    );
    assert_eq!(command("watch how I make a note"), Some(SkillCommand::Watch { name: Some("make a note".into()) }));
    assert_eq!(command("That's it."), Some(SkillCommand::Done));
    assert_eq!(command("done"), Some(SkillCommand::Done));
    assert_eq!(command("never mind"), Some(SkillCommand::CancelWatching));
    assert_eq!(command("Call it Tidy Up"), Some(SkillCommand::Rename("Tidy Up".into())));
    assert_eq!(command("forget that skill"), Some(SkillCommand::Forget(None)));
    assert_eq!(command("forget how to make a note"), Some(SkillCommand::Forget(Some("make a note".into()))));
    assert_eq!(command("What skills do you know?"), Some(SkillCommand::List));
    assert_eq!(command("how do you make a note?"), Some(SkillCommand::HowDo("make a note".into())));
    for s in ["open notepad", "what is a fork", "forget that Cuba is a nation", "back up my files"] {
        assert_eq!(command(s), None, "{s}");
    }
}

#[test]
fn a_demonstration_becomes_steps() {
    let text = |s: &str, from: u64| -> Vec<DemoEvent> {
        s.chars().enumerate().map(|(i, c)| DemoEvent::Text { c, ms: from + i as u64 * 80 }).collect()
    };
    let mut events = vec![DemoEvent::Key { keys: vec![Key::Meta], ms: 0 }];
    events.extend(text("notepad", 300));
    events.push(DemoEvent::Key { keys: vec![Key::Enter], ms: 1000 });
    // A long pause while Notepad opens, then typing with a fixed slip.
    events.extend(text("Helo", 5000));
    events.push(DemoEvent::Key { keys: vec![Key::Backspace], ms: 5400 });
    events.extend(text("lo", 5500));
    events.push(DemoEvent::Key { keys: vec![Key::Ctrl, Key::Char('s')], ms: 6000 });
    // A double-click on a named thing, a click on an unnamed spot, scrolling.
    events.push(DemoEvent::Click { button: MouseButton::Left, at: (100, 200), name: Some("Save".into()), ms: 6500 });
    events.push(DemoEvent::Click { button: MouseButton::Left, at: (101, 201), name: Some("Save".into()), ms: 6700 });
    events.push(DemoEvent::Click { button: MouseButton::Right, at: (5, 6), name: None, ms: 7000 });
    events.push(DemoEvent::Scroll { lines: 3, ms: 7100 });
    events.push(DemoEvent::Scroll { lines: 2, ms: 7200 });
    events.push(DemoEvent::Secret { ms: 7300 });
    let d = demonstration(&events);
    assert!(d.skipped_secret);
    assert_eq!(
        actions(&d.steps),
        [
            "desktop.open(notepad)",
            "desktop.wait(3000)",
            "desktop.type(Hello)",
            "desktop.key(ctrl+s)",
            "desktop.double_click_on(Save)",
            "desktop.right_click(5,6)",
            "desktop.scroll(5)",
        ]
    );
    // It is a skill like any other.
    let p = Procedure {
        name: "save hello".into(),
        slots: vec![],
        steps: d.steps,
        learned: Learned::Shown,
        declined: false,
    };
    assert!(p.validate().is_ok());
}

#[test]
fn repeated_commands_are_noticed() {
    let open = Step::Action("desktop.open(notepad)".into());
    let typ = Step::Action("desktop.type(todo)".into());
    let save = Step::Action("desktop.key(ctrl+s)".into());
    let mut log: Vec<(Step, u64)> = Vec::new();
    let mut t = 0;
    let mut learned: Vec<Procedure> = Vec::new();
    let mut noticed = Vec::new();
    for round in 0..3 {
        for s in [&open, &typ, &save] {
            t += 5_000;
            log.push((s.clone(), t));
            if let Some(steps) = notice(&log, &learned) {
                let (p, replaced) = learn_noticed(steps, &learned);
                learned.retain(|q| !replaced.contains(&q.key()));
                noticed.push((round, p.name.clone()));
                learned.push(p);
            }
        }
        // An unrelated command between rounds, after a long break.
        t += 600_000;
        log.push((Step::Action("desktop.scroll(3)".into()), t));
        t += 600_000;
    }
    // The pair is noticed on the third "type", then grows into the whole sequence.
    assert_eq!(learned.len(), 1, "{noticed:?}");
    assert_eq!(learned[0].steps, [open.clone(), typ.clone(), save.clone()]);
    assert_eq!(learned[0].name, "open notepad and type todo and press ctrl+s".replace(" and type", ", type"));
    assert_eq!(learned[0].learned, Learned::Noticed);
    // Once known (or forgotten) it is not learned again.
    for s in [&open, &typ, &save] {
        t += 5_000;
        log.push((s.clone(), t));
        assert!(notice(&log, &learned).is_none());
    }
    learned[0].declined = true;
    assert!(notice(&log, &learned).is_none());
    assert!(find_invocation(&learned[0].name.clone(), &learned).is_none());
}

#[test]
fn learned_skills_are_kept_and_synced() {
    let open = || {
        let path = std::env::temp_dir().join(format!("sigma-procedures-{}.redb", rand::random::<u64>()));
        let store = FactorStore::open(path).unwrap();
        let me = store.load_or_create_identity().unwrap().author_pubkey();
        (store, me)
    };
    let ((a, a_id), (b, b_id)) = (open(), open());
    let p = teach("To make a note, open notepad, type hi", &[]).unwrap();
    a.save_procedure(&p).unwrap();
    assert_eq!(a.load_procedures().unwrap(), std::slice::from_ref(&p));
    b.merge_sync_state(a_id, a.export_sync_state().unwrap()).unwrap();
    assert_eq!(b.load_procedures().unwrap(), std::slice::from_ref(&p));
    assert!(b.delete_procedure("Make a note").unwrap());
    a.merge_sync_state(b_id, b.export_sync_state().unwrap()).unwrap();
    assert!(a.load_procedures().unwrap().is_empty());
    // A malformed skill is never saved.
    let bad = Procedure { steps: vec![Step::Action("desktop.launch(rockets)".into())], ..p };
    assert!(a.save_procedure(&bad).is_err());
}

/// A lesson is cut where it was said, whatever its letters: a curly apostrophe ("Here’s") is
/// one character but three bytes, and lower case is longer or shorter in UTF-8 for some
/// letters ('İ' 2 bytes, "i̇" 3; 'ẞ' 3, 'ß' 2; the Kelvin sign 3, 'k' 1).
#[test]
fn lessons_are_cut_where_they_were_said_whatever_the_letters() {
    let p = teach("Here’s how to make a note: open notepad and type hi", &[]).unwrap();
    assert_eq!(
        (p.name.as_str(), actions(&p.steps)),
        ("make a note", vec!["desktop.open(notepad)".into(), "desktop.type(hi)".into()])
    );
    for name in ["İzmir note", "ẞtraße note", "\u{212A}elvin note", "Jürgen’s note", "l’éé note"] {
        let p = teach(&format!("{name} means open notepad and type hi"), &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(p.name, name);
        assert_eq!(actions(&p.steps), ["desktop.open(notepad)", "desktop.type(hi)"], "{name}");
    }
    let p = teach("O\u{212A}, to make a note: open notepad and type hi", &[]).unwrap();
    assert_eq!(p.name, "make a note");
    // Steps are split at "then" and commas after such letters too.
    for typed in ["hello İlker", "İé", "Grüße an ẞtefan", "İ and ẞ", "\u{212A}"] {
        let p = teach(&format!("To greet, open notepad, then type {typed}, then press enter"), &[])
            .unwrap_or_else(|e| panic!("{typed}: {e}"));
        assert_eq!(
            actions(&p.steps),
            ["desktop.open(notepad)".to_string(), format!("desktop.type({typed})"), "desktop.key(enter)".into()],
            "{typed}"
        );
    }
}

/// A name that says one placeholder many times ("put X on X on X …") has one parameter but
/// many places for it: it is refused, and one that arrives anyway (an older store, a paired
/// device) neither panics nor makes matching what was said take exponential time.
#[test]
fn a_placeholder_said_many_times_is_refused_and_never_slow() {
    let err = teach("To put X on X on X, open notepad, type X", &[]).unwrap_err();
    assert!(err.contains("once"), "{err}");
    let many = |name: &str| Procedure {
        name: name.into(),
        slots: vec!["X".into()],
        steps: vec![Step::Action("desktop.type(sigmaslot1)".into())],
        learned: Learned::Told,
        declined: false,
    };
    assert!(many("put X on X").validate().is_err());
    let known = vec![
        many("X X X X X X X X X X X X X X X X end"),
        many("X X X X X X X X"),
        many("put X on X on X on X on X on X on X"),
    ];
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let said: Vec<String> = (0..60).map(|i| format!("w{i}")).collect();
        let long = find_invocation(&said.join(" "), &known).map(|(p, a)| (p.name.clone(), a.len()));
        let eight = find_invocation(&said[..8].join(" "), &known).map(|(p, a)| (p.name.clone(), a.len()));
        let put =
            find_invocation("put a on b on c on d on e on f on g", &known).map(|(p, a)| (p.name.clone(), a.len()));
        let _ = tx.send((long, eight, put));
    });
    let (long, eight, put) =
        rx.recv_timeout(std::time::Duration::from_secs(10)).expect("matching finished quickly, without a panic");
    assert_eq!((long, eight, put), (None, None, None));
    // A well-formed skill with its four parameters side by side is still found quickly.
    let four = Procedure {
        name: "X Y Z something".into(),
        slots: vec!["X".into(), "Y".into(), "Z".into(), "something".into()],
        steps: vec![Step::Action("desktop.type(sigmaslot1 sigmaslot2 sigmaslot3 sigmaslot4)".into())],
        learned: Learned::Told,
        declined: false,
    };
    four.validate().unwrap();
    let said: Vec<String> = (0..64).map(|i| format!("w{i}")).collect();
    let start = std::time::Instant::now();
    let (_, args) = find_invocation(&said.join(" "), std::slice::from_ref(&four)).unwrap();
    assert_eq!(args.len(), 4);
    assert!(start.elapsed() < std::time::Duration::from_secs(1), "{:?}", start.elapsed());
}
