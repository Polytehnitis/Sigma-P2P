use super::*;
use std::sync::Mutex;

/// What the fake devices saw, shared with the test.
#[derive(Default)]
struct Log {
    cursor: (i32, i32),
    events: Vec<String>,
    frame_gray: u8,
    app: Option<String>,
    /// Stop this switch on the next `text` call (a user pressing Stop mid-typing).
    stop_on_text: Option<StopSwitch>,
    /// What is on the fake screen, by name.
    items: Vec<ScreenItem>,
    /// Open windows, front first.
    windows: Vec<WindowInfo>,
    /// The fake can list its windows (a platform that can't: false).
    no_window_list: bool,
    /// The window Enter (the search's best match) opens, once.
    enter_opens: Option<String>,
    /// The window a left click (a double-click on an icon) opens, once.
    click_opens: Option<String>,
    /// Clicks change the screen.
    clicks_change_screen: bool,
    /// Pressing by name (accessibility) changes the screen.
    invoke_changes_screen: bool,
    /// Close requests ignored before one works.
    close_ignored: usize,
    /// A close request opens this question instead of closing.
    close_asks: Option<String>,
    next_id: u64,
    /// What the screen shows, when a test draws it.
    frame: Option<(u32, u32, Vec<u8>)>,
}

impl Log {
    fn open_window(&mut self, title: &str) {
        self.next_id += 1;
        self.windows.insert(0, WindowInfo { id: 1000 + self.next_id, title: title.into(), app: String::new() });
    }
}

fn win(id: u64, title: &str) -> WindowInfo {
    WindowInfo { id, title: title.into(), app: String::new() }
}

#[derive(Clone, Default)]
struct Fake(Arc<Mutex<Log>>);

impl InputDevice for Fake {
    fn cursor(&mut self) -> Result<(i32, i32), String> {
        Ok(self.0.lock().unwrap().cursor)
    }
    fn move_to(&mut self, x: i32, y: i32) -> Result<(), String> {
        let mut l = self.0.lock().unwrap();
        l.cursor = (x, y);
        l.events.push(format!("move {x},{y}"));
        Ok(())
    }
    fn button(&mut self, b: MouseButton, p: Press) -> Result<(), String> {
        let mut l = self.0.lock().unwrap();
        l.events.push(format!("{b:?} {p:?}"));
        if b == MouseButton::Left && p == Press::Click {
            if let Some(w) = l.click_opens.take() {
                l.open_window(&w);
            }
            if l.clicks_change_screen {
                l.frame_gray = l.frame_gray.wrapping_add(60);
            }
        }
        Ok(())
    }
    fn scroll(&mut self, dy: i32) -> Result<(), String> {
        self.0.lock().unwrap().events.push(format!("scroll {dy}"));
        Ok(())
    }
    fn text(&mut self, text: &str) -> Result<(), String> {
        let mut l = self.0.lock().unwrap();
        l.events.push(format!("text {text}"));
        if let Some(s) = l.stop_on_text.take() {
            s.stop();
        }
        Ok(())
    }
    fn key(&mut self, k: Key, p: Press) -> Result<(), String> {
        if k == Key::F(12) {
            return Err("no such key here".into());
        }
        let mut l = self.0.lock().unwrap();
        l.events.push(format!("{k:?} {p:?}"));
        if k == Key::Enter {
            if let Some(w) = l.enter_opens.take() {
                l.open_window(&w);
            }
        }
        Ok(())
    }
}

impl Screen for Fake {
    fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
        let mut l = self.0.lock().unwrap();
        let k = match name {
            None => (!l.windows.is_empty()).then_some(0),
            Some(n) => l.windows.iter().position(|w| w.title.to_lowercase().contains(&n.to_lowercase())),
        }
        .ok_or("no such window")?;
        let title = l.windows[k].title.clone();
        l.events.push(format!("close {title}"));
        if let Some(q) = l.close_asks.take() {
            l.open_window(&q);
        } else if l.close_ignored > 0 {
            l.close_ignored -= 1;
        } else {
            l.windows.remove(k);
        }
        Ok(title)
    }
    fn windows(&mut self) -> Result<Vec<WindowInfo>, String> {
        let l = self.0.lock().unwrap();
        if l.no_window_list {
            return Err("no window list here".into());
        }
        Ok(l.windows.clone())
    }
    fn invoke(&mut self, name: &str) -> Result<String, String> {
        let mut l = self.0.lock().unwrap();
        l.events.push(format!("invoke {name}"));
        if l.invoke_changes_screen {
            l.frame_gray = l.frame_gray.wrapping_add(60);
            Ok(name.into())
        } else {
            Err("can't be pressed that way".into())
        }
    }
    fn items(&mut self) -> Result<Vec<ScreenItem>, String> {
        Ok(self.0.lock().unwrap().items.clone())
    }
    fn bounds(&mut self) -> Result<Bounds, String> {
        Ok(Bounds { x: 0, y: 0, width: 1920, height: 1080 })
    }
    fn capture(&mut self) -> Result<Frame, String> {
        let (drawn, g) = {
            let l = self.0.lock().unwrap();
            (l.frame.clone(), l.frame_gray)
        };
        if let Some((width, height, mut rgba)) = drawn {
            // A click that changes the screen shows in a strip at the bottom right.
            if g != 0 {
                for y in height - 10..height {
                    for x in width - 40..width {
                        rgba[((y * width + x) * 4) as usize..][..3].fill(g);
                    }
                }
            }
            return Ok(Frame { width, height, rgba });
        }
        let (width, height) = (64, 36);
        let mut rgba = vec![g; (width * height * 4) as usize];
        // The right half stays black, so a gray change moves half the cells.
        for y in 0..height as usize {
            for x in (width as usize / 2)..width as usize {
                rgba[(y * width as usize + x) * 4..][..3].fill(0);
            }
        }
        Ok(Frame { width, height, rgba })
    }
    fn focused_app(&mut self) -> Option<String> {
        self.0.lock().unwrap().app.clone()
    }
}

fn control() -> (DesktopControl, Fake) {
    let fake = Fake::default();
    fake.0.lock().unwrap().cursor = (500, 500);
    let c = DesktopControl::new(Box::new(fake.clone()), Box::new(fake.clone()))
        .with_min_interval(Duration::ZERO)
        .with_check_timing(CheckTiming::instant());
    (c, fake)
}

fn events(f: &Fake) -> Vec<String> {
    std::mem::take(&mut f.0.lock().unwrap().events)
}

#[test]
fn nothing_happens_until_the_user_turns_control_on() {
    let (mut c, f) = control();
    assert!(!c.control_enabled());
    assert_eq!(c.execute("desktop.move(10,10)"), Some(Err("desktop control is off".into())));
    assert!(events(&f).is_empty());
    assert_eq!(c.execute("ActionMountNAS"), None, "not a desktop action: someone else's job");
    assert!(c.observe().is_none(), "perception is off too");
}

#[test]
fn actions_reach_the_devices() {
    let (mut c, f) = control();
    c.set_control(true);
    assert_eq!(c.execute("desktop.click(10,20)").unwrap().unwrap(), "click at (10, 20)");
    assert_eq!(events(&f), ["move 10,20", "Left Click"]);
    c.execute("desktop.double_click").unwrap().unwrap();
    assert_eq!(events(&f), ["Left Click", "Left Click"]);
    c.execute("desktop.drag(100,100,180,140)").unwrap().unwrap();
    let e = events(&f);
    assert_eq!(e.first().map(String::as_str), Some("move 100,100"));
    assert_eq!(e[1], "Left Down");
    assert_eq!(e[e.len() - 2], "move 180,140");
    assert_eq!(e.last().map(String::as_str), Some("Left Up"));
    c.execute("desktop.key(ctrl+shift+s)").unwrap().unwrap();
    assert_eq!(events(&f), ["Ctrl Down", "Shift Down", "Char('s') Click", "Shift Up", "Ctrl Up"]);
    c.execute("desktop.type(hello world)").unwrap().unwrap();
    assert_eq!(events(&f), ["text hell", "text o wo", "text rld"]);
    c.execute("desktop.scroll(-3)").unwrap().unwrap();
    assert_eq!(events(&f), ["scroll -3"]);
}

#[test]
fn held_keys_come_back_up_when_a_press_fails() {
    let (mut c, f) = control();
    c.set_control(true);
    assert!(c.execute("desktop.key(ctrl+alt+f12)").unwrap().is_err());
    assert_eq!(events(&f), ["Ctrl Down", "Alt Down", "Alt Up", "Ctrl Up"]);
}

#[test]
fn a_move_is_undone_by_moving_back() {
    let (mut c, f) = control();
    c.set_control(true);
    c.execute("desktop.move(10,10)").unwrap().unwrap();
    c.execute("desktop.move(20,20)").unwrap().unwrap();
    c.execute(UNDO_MOVE).unwrap().unwrap();
    c.execute(UNDO_MOVE).unwrap().unwrap();
    assert_eq!(events(&f), ["move 10,10", "move 20,20", "move 10,10", "move 500,500"]);
    assert!(c.execute(UNDO_MOVE).unwrap().is_err(), "nothing left to undo");
}

#[test]
fn malformed_and_off_screen_actions_are_refused() {
    let (mut c, f) = control();
    c.set_control(true);
    assert!(c.execute("desktop.click(1,2").unwrap().is_err());
    assert!(c.execute("desktop.click(5000,20)").unwrap().unwrap_err().contains("off the screen"));
    assert!(c.execute("desktop.launch(rockets)").unwrap().is_err());
    assert!(events(&f).is_empty());
}

#[test]
fn the_stop_switch_stops_control_from_anywhere() {
    let (mut c, f) = control();
    c.set_control(true);
    c.set_perception(true);
    let switch = c.stop_switch();
    std::thread::spawn(move || switch.stop()).join().unwrap();
    assert!(!c.control_enabled());
    assert_eq!(c.execute("desktop.click").unwrap(), Err("desktop control is off".into()));
    assert!(events(&f).is_empty());
    c.stop();
    assert!(!c.perception_enabled(), "stop also ends perception");
}

#[test]
fn stop_interrupts_typing() {
    let (mut c, f) = control();
    c.set_control(true);
    f.0.lock().unwrap().stop_on_text = Some(c.stop_switch());
    assert_eq!(c.execute("desktop.type(a long sentence)").unwrap(), Err("stopped while typing".into()));
    assert_eq!(events(&f), ["text a lo"], "nothing typed after Stop");
}

#[test]
fn the_top_left_corner_is_a_failsafe() {
    let (mut c, f) = control();
    c.set_control(true);
    c.set_perception(true);
    f.0.lock().unwrap().cursor = (0, 0);
    assert!(c.execute("desktop.click(100,100)").unwrap().unwrap_err().contains("corner"));
    assert!(!c.control_enabled() && !c.perception_enabled());
    assert!(events(&f).is_empty());
}

#[test]
fn perception_reports_screen_changes_apps_and_the_user_moving_the_mouse() {
    let (mut c, f) = control();
    c.set_perception(true);
    f.0.lock().unwrap().app = Some("Notepad.exe".into());
    let o = c.observe().unwrap().unwrap();
    assert_eq!(o.focused_app.as_deref(), Some("notepad"));
    assert_eq!(
        o.evidence,
        [(SCREEN_CHANGED.into(), 0), (USER_MOVED_MOUSE.into(), 0), ("desktop.app.notepad".to_string(), 1)]
    );

    let o = c.observe().unwrap().unwrap();
    assert_eq!(o.evidence[0], (SCREEN_CHANGED.into(), 0), "nothing changed");

    {
        let mut l = f.0.lock().unwrap();
        l.frame_gray = 200;
        l.app = Some("Firefox".into());
    }
    let o = c.observe().unwrap().unwrap();
    assert!(o.changed > 0.4, "half the screen changed: {}", o.changed);
    assert_eq!(o.evidence[0], (SCREEN_CHANGED.into(), 1));
    assert!(o.evidence.contains(&("desktop.app.notepad".into(), 0)), "the old app is no longer focused");
    assert!(o.evidence.contains(&("desktop.app.firefox".into(), 1)));

    // Sigma places the pointer, then the user moves it.
    c.set_control(true);
    c.execute("desktop.move(50,50)").unwrap().unwrap();
    assert_eq!(c.observe().unwrap().unwrap().evidence[1], (USER_MOVED_MOUSE.into(), 0));
    f.0.lock().unwrap().cursor = (900, 300);
    assert_eq!(c.observe().unwrap().unwrap().evidence[1], (USER_MOVED_MOUSE.into(), 1));
}

#[test]
fn app_predicates_are_tidy() {
    assert_eq!(app_predicate("Google Chrome"), "desktop.app.google_chrome");
    assert_eq!(app_predicate("EXCEL.EXE"), "desktop.app.excel");
}

fn search_keys() -> Vec<&'static str> {
    if cfg!(target_os = "macos") {
        vec!["Meta Down", "Space Click", "Meta Up"]
    } else {
        vec!["Meta Click"]
    }
}

#[test]
fn open_searches_for_the_app_and_checks_its_window_appeared() {
    let (mut c, f) = control();
    c.set_control(true);
    f.0.lock().unwrap().enter_opens = Some("Untitled - Notepad".into());
    let r = c.perform_checked("desktop.open(notepad)").unwrap();
    assert_eq!(r.outcome, Outcome::Worked);
    assert_eq!(r.message, "opened \"notepad\": I can see \"Untitled - Notepad\" open");
    let mut expected = search_keys();
    expected.extend(["text notepad", "Enter Click"]);
    assert_eq!(events(&f), expected);
    assert_eq!(c.learned_open_methods(), [("notepad".to_string(), OpenMethod::Search)]);
    // Stop pressed while the search opens: nothing is typed.
    let stop = c.stop_switch();
    f.0.lock().unwrap().stop_on_text = None;
    stop.stop();
    assert!(c.execute("desktop.open(notepad)").unwrap().is_err());
    assert!(events(&f).is_empty());
}

#[test]
fn an_open_that_shows_no_window_is_a_failure_and_the_search_is_closed() {
    let (mut c, f) = control();
    c.set_control(true);
    let r = c.perform_checked("desktop.open(notepad)").unwrap();
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(r.message.contains("no window for it appeared"), "{}", r.message);
    assert_eq!(events(&f).last().map(String::as_str), Some("Escape Click"), "the search box is not left open");
    assert!(c.learned_open_methods().is_empty());
}

#[test]
fn when_double_clicking_opens_nothing_the_search_is_tried_and_remembered() {
    let (mut c, f) = control();
    c.set_control(true);
    {
        let mut l = f.0.lock().unwrap();
        l.items = vec![item("Notepad.lnk", (40, 40))];
        l.enter_opens = Some("Untitled - Notepad".into());
    }
    let r = c.perform_checked("desktop.open(Notepad)").unwrap();
    assert_eq!(r.outcome, Outcome::Worked, "{}", r.message);
    assert!(r.message.contains("the first way didn't work"), "{}", r.message);
    let mut expected = vec!["move 40,40", "Left Click", "Left Click"];
    expected.extend(search_keys());
    expected.extend(["text Notepad", "Enter Click"]);
    assert_eq!(events(&f), expected);
    // Next time the search comes first, though the icon is still there.
    f.0.lock().unwrap().enter_opens = Some("Untitled - Notepad".into());
    c.perform_checked("desktop.open(notepad)").unwrap();
    assert_eq!(events(&f)[0], search_keys()[0]);
    // And it survives a restart.
    let learned = c.learned_open_methods();
    let (mut c2, f2) = control();
    c2.set_learned_open_methods(learned);
    c2.set_control(true);
    f2.0.lock().unwrap().items = vec![item("Notepad.lnk", (40, 40))];
    f2.0.lock().unwrap().enter_opens = Some("Notepad".into());
    assert_eq!(c2.perform_checked("desktop.open(Notepad)").unwrap().outcome, Outcome::Worked);
    assert_eq!(events(&f2)[0], search_keys()[0]);
}

#[test]
fn an_app_already_open_counts_when_it_comes_to_the_front() {
    let (mut c, f) = control();
    c.set_control(true);
    f.0.lock().unwrap().windows = vec![win(1, "Projects"), win(2, "Spotify")];
    // The search brings the running app to the front instead of opening another window.
    let fake = f.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        fake.0.lock().unwrap().windows.swap(0, 1);
    });
    let mut c = c.with_check_timing(CheckTiming { open: Duration::from_secs(3), ..CheckTiming::instant() });
    let r = c.perform_checked("desktop.open(spotify)").unwrap();
    assert_eq!(r.outcome, Outcome::Worked, "{}", r.message);
    assert!(r.message.contains("already open"), "{}", r.message);
}

#[test]
fn without_a_window_list_an_open_says_it_was_not_checked() {
    let (mut c, f) = control();
    c.set_control(true);
    f.0.lock().unwrap().no_window_list = true;
    let r = c.perform_checked("desktop.open(notepad)").unwrap();
    assert_eq!(r.outcome, Outcome::Unchecked);
    assert_eq!(r.message, "open \"notepad\" (I couldn't check that it opened)");
}

fn item(name: &str, center: (i32, i32)) -> ScreenItem {
    ScreenItem { name: name.into(), kind: "item".into(), center, size: (40, 40) }
}

#[test]
fn things_on_screen_are_found_and_clicked_by_name() {
    let items =
        vec![item("Projects", (100, 200)), item("Project Notes.txt", (100, 260)), item("Notepad.lnk", (40, 40))];
    assert_eq!(find_item(&items, "projects folder").map(|i| i.center), Some((100, 200)));
    assert_eq!(find_item(&items, "project notes").map(|i| i.center), Some((100, 260)));
    assert_eq!(find_item(&items, "notepad").map(|i| i.center), Some((40, 40)));
    assert_eq!(find_item(&items, "music"), None);

    let (mut c, f) = control();
    {
        let mut l = f.0.lock().unwrap();
        l.items = items;
        l.clicks_change_screen = true;
    }
    c.set_control(true);
    assert_eq!(c.screen_items().unwrap().len(), 3);
    assert_eq!(c.execute("desktop.double_click_on(Projects)").unwrap().unwrap(), "double-click \"Projects\"");
    assert_eq!(events(&f), ["move 100,200", "Left Click", "Left Click"]);
    let missing = c.execute("desktop.click_on(Music)").unwrap().unwrap_err();
    assert!(missing.contains("can't see"), "{missing}");
    // Open: what is on screen by that name is double-clicked, not searched for.
    f.0.lock().unwrap().click_opens = Some("Untitled - Notepad".into());
    c.execute("desktop.open(Notepad)").unwrap().unwrap();
    assert_eq!(events(&f), ["move 40,40", "Left Click", "Left Click"]);
}

#[test]
fn a_click_that_changes_nothing_is_pressed_another_way_or_reported() {
    let (mut c, f) = control();
    c.set_control(true);
    f.0.lock().unwrap().items = vec![item("OK", (300, 300))];
    // Nothing changes either way: a failure, said plainly.
    let r = c.perform_checked("desktop.click_on(OK)").unwrap();
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(r.message.contains("nothing on the screen changed"), "{}", r.message);
    assert_eq!(events(&f), ["move 300,300", "Left Click", "invoke OK"]);
    // Pressing it through accessibility works.
    f.0.lock().unwrap().invoke_changes_screen = true;
    let r = c.perform_checked("desktop.click_on(OK)").unwrap();
    assert_eq!(r.outcome, Outcome::Worked);
    assert!(r.message.contains("accessibility"), "{}", r.message);
    // A right-click is never swapped for a press.
    f.0.lock().unwrap().invoke_changes_screen = false;
    let r = c.perform_checked("desktop.right_click_on(OK)").unwrap();
    assert_eq!(r.outcome, Outcome::Failed);
    assert_eq!(events(&f), ["move 300,300", "Left Click", "invoke OK", "move 300,300", "Right Click"]);
}

#[test]
fn quick_access_names_are_cleaned() {
    assert_eq!(clean_name("Start of Quick Access - Desktop (pinned)"), "Desktop");
    assert_eq!(clean_name("End of Quick Access - 5. 3D Model File"), "3D Model File");
    assert_eq!(clean_name("Downloads (pinned)"), "Downloads");
    assert_eq!(clean_name("Projects"), "Projects");
}

#[test]
fn windows_are_closed_by_name_or_the_front_one_and_checked_gone() {
    let (mut c, f) = control();
    f.0.lock().unwrap().windows = vec![win(1, "Untitled - Notepad"), win(2, "Projects")];
    assert!(c.execute("desktop.close(notepad)").unwrap().is_err(), "control is off");
    c.set_control(true);
    let r = c.perform_checked("desktop.close(notepad)").unwrap();
    assert_eq!((r.outcome, r.message.as_str()), (Outcome::Worked, "closed \"Untitled - Notepad\": its window is gone"));
    assert_eq!(events(&f), ["close Untitled - Notepad"]);
    c.execute("desktop.close").unwrap().unwrap();
    assert_eq!(events(&f), ["close Projects"]);
    assert!(c.execute("desktop.close").unwrap().is_err());
}

/// Reads the same words every time, as an OCR of the drawn screen would.
struct FakeOcr(Vec<sigma_vision::TextLine>);

impl TextReader for FakeOcr {
    fn read(&mut self, _: &sigma_vision::Image) -> Result<Vec<sigma_vision::TextLine>, String> {
        Ok(self.0.clone())
    }
}

/// A 400x200 white screen: two dark square icons at the top left, then the word "Save"
/// (drawn as bars, and read by the fake OCR), and a framed field at the bottom.
fn drawn_screen() -> (Vec<u8>, Vec<sigma_vision::TextLine>) {
    let (w, h) = (400usize, 200usize);
    let mut px = vec![250u8; w * h * 4];
    let mut fill = |x0: usize, y0: usize, x1: usize, y1: usize| {
        for y in y0..y1 {
            for x in x0..x1 {
                px[(y * w + x) * 4..][..3].fill(30);
            }
        }
    };
    // Plus signs: a bar each way.
    for cx in [30, 70] {
        fill(cx - 1, 10, cx + 2, 30);
        fill(cx - 10, 19, cx + 10, 22);
    }
    for k in 0..4 {
        fill(110 + 6 * k, 14, 113 + 6 * k, 26);
    }
    // A field: a frame 200x30.
    fill(100, 150, 300, 151);
    fill(100, 179, 300, 180);
    fill(100, 150, 101, 180);
    fill(299, 150, 300, 180);
    let save = sigma_vision::Word { text: "Save".into(), rect: sigma_vision::Rect::new(108, 12, 26, 16) };
    (px, vec![sigma_vision::TextLine { words: vec![save] }])
}

#[test]
fn things_nobody_named_are_found_by_sight() {
    let (px, lines) = drawn_screen();
    let (c, f) = control();
    let mut c = c.with_reader(Box::new(FakeOcr(lines)));
    f.0.lock().unwrap().frame = Some((400, 200, px));
    f.0.lock().unwrap().clicks_change_screen = true;
    c.set_control(true);
    // Text read on screen is clicked where it is.
    assert_eq!(c.execute("desktop.click_on(Save)").unwrap().unwrap(), "click \"Save\"");
    assert_eq!(events(&f), ["move 121,20", "Left Click"]);
    // An unnamed icon, by where it is.
    let near = |f: &Fake, x: i32, y: i32, clicks: usize| {
        let e = events(f);
        let (px, py) = e[0].strip_prefix("move ").unwrap().split_once(',').unwrap();
        let (px, py): (i32, i32) = (px.parse().unwrap(), py.parse().unwrap());
        assert!((px - x).abs() <= 2 && (py - y).abs() <= 2, "{e:?}");
        assert_eq!(e.len(), 1 + clicks, "{e:?}");
    };
    c.execute("desktop.click_on(the icon left of Save)").unwrap().unwrap();
    near(&f, 70, 20, 1);
    c.execute("desktop.double_click_on(the first icon)").unwrap().unwrap();
    near(&f, 30, 20, 2);
    // By what it looks like, and what it is for.
    c.execute("desktop.click_on(the second plus icon)").unwrap().unwrap();
    near(&f, 70, 20, 1);
    c.execute("desktop.click_on(add)").unwrap().unwrap();
    near(&f, 30, 20, 1);
    c.execute("desktop.click_on(the box below Save)").unwrap().unwrap();
    near(&f, 200, 165, 1);
    let missing = c.execute("desktop.click_on(the picture)").unwrap().unwrap_err();
    assert!(missing.contains("can't see"), "{missing}");
    assert!(events(&f).is_empty());
    // Questions need no control (the clicks' mark on the screen wiped first).
    c.set_control(false);
    f.0.lock().unwrap().frame_gray = 0;
    assert_eq!(c.answer(&Question::Read).unwrap(), "On the screen it says:\nSave");
    let where_ = c.answer(&Question::Where("the icon left of Save".into())).unwrap();
    assert_eq!(where_, "The black plus icon is at the top left of the screen, next to \"Save\".");
    let d = c.answer(&Question::Describe).unwrap();
    assert!(d.starts_with("I see 1 word, 2 icons and 1 empty box."), "{d}");
}

#[test]
fn a_window_that_stays_open_is_asked_again_or_left_to_the_user() {
    let (mut c, f) = control();
    c.set_control(true);
    // Ignores the first request: asked once more.
    {
        let mut l = f.0.lock().unwrap();
        l.windows = vec![win(1, "Report.docx - Word")];
        l.close_ignored = 1;
    }
    let r = c.perform_checked("desktop.close(word)").unwrap();
    assert_eq!(r.outcome, Outcome::Worked);
    assert!(r.message.contains("second try"), "{}", r.message);
    assert_eq!(events(&f), ["close Report.docx - Word", "close Report.docx - Word"]);
    // Asks whether to save: that is the user's to answer, and Sigma says so.
    {
        let mut l = f.0.lock().unwrap();
        l.windows = vec![win(1, "Report.docx - Word")];
        l.close_asks = Some("Microsoft Word".into());
    }
    let r = c.perform_checked("desktop.close(word)").unwrap();
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(r.message.contains("still open") && r.message.contains("save"), "{}", r.message);
    assert_eq!(events(&f), ["close Report.docx - Word"], "the question is not dismissed");
    // Never closes: a failure, not a claim.
    {
        let mut l = f.0.lock().unwrap();
        l.windows = vec![win(1, "Stubborn")];
        l.close_ignored = 5;
    }
    let r = c.perform_checked("desktop.close(stubborn)").unwrap();
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(r.message.contains("still open"), "{}", r.message);
}

#[test]
fn moves_are_checked_and_refusals_are_not_tried() {
    let (mut c, _f) = control();
    assert_eq!(c.perform_checked("desktop.move(10,10)").unwrap().outcome, Outcome::NotTried);
    c.set_control(true);
    assert_eq!(c.perform_checked("desktop.move(10,10)").unwrap().outcome, Outcome::Worked);
    assert_eq!(c.perform_checked("desktop.scroll(3)").unwrap().outcome, Outcome::Unchecked);
    assert_eq!(c.perform_checked("desktop.move(99999,10)").unwrap().outcome, Outcome::NotTried);
}

#[test]
fn a_screen_that_cannot_be_captured_is_said_plainly() {
    let m = cannot_see("The handle is invalid. (0x80070006)");
    assert!(m.starts_with("I can't see the screen right now: the display seems to be off, asleep or locked."), "{m}");
    assert!(m.ends_with("(The handle is invalid. (0x80070006))"), "{m}");
    assert_eq!(cannot_see("no monitor found"), "I can't see the screen right now (no monitor found)");
}

#[test]
fn the_screen_as_facts() {
    let windows = [
        win(1, "*memo.txt - Notepad"),
        win(2, "sketch.png - Paint"),
        win(3, "Untitled - WordPad"),
        WindowInfo { id: 4, title: "Calculator".into(), app: "CalculatorApp".into() },
    ];
    let button = |name: &str| ScreenItem { name: name.into(), kind: "button".into(), center: (0, 0), size: (0, 0) };
    let item = ScreenItem { name: "Projects".into(), kind: "item".into(), center: (0, 0), size: (0, 0) };
    let facts = screen_facts(&windows, &[button("Don't Save"), item]);
    let want = [
        "desktop.window(notepad)",
        "desktop.front(notepad)",
        "desktop.edited(notepad)",
        "desktop.window(paint)",
        "desktop.saved(paint)",
        "desktop.window(wordpad)",
        "desktop.window(calculatorapp)",
        "desktop.shows(don_t_save)",
    ];
    assert_eq!(facts, want.iter().map(|s| s.to_string()).collect(), "untitled is not saved; items are not buttons");
    assert_eq!(fact_arg("Restart now!"), "restart_now");
    assert_eq!(fact_arg("notepad.exe"), "notepad");
}

#[test]
fn a_fact_argument_finds_its_button() {
    let items = vec![ScreenItem { name: "Don't Save".into(), kind: "button".into(), center: (5, 6), size: (0, 0) }];
    assert_eq!(find_item(&items, "dont_save").map(|i| i.center), Some((5, 6)));
    assert_eq!(find_item(&items, "don_t_save").map(|i| i.center), Some((5, 6)));
}

/// Perception reports screen facts, and a fact it saw before and no longer sees as not holding.
#[test]
fn perception_sees_windows_come_and_go() {
    let (mut c, f) = control();
    c.set_perception(true);
    f.0.lock().unwrap().windows = vec![win(1, "memo.txt - Notepad")];
    let first = c.observe().unwrap().unwrap().evidence;
    assert!(first.contains(&("desktop.window(notepad)".into(), 1)));
    f.0.lock().unwrap().windows.clear();
    let then = c.observe().unwrap().unwrap().evidence;
    assert!(then.contains(&("desktop.window(notepad)".into(), 0)), "{then:?}");
}

/// Keys meant for an app are not pressed when its window can't be brought to the front: they
/// would go to whatever has the focus.
#[test]
fn keys_for_an_app_wait_for_its_window() {
    let (mut c, f) = control();
    c.set_control(true);
    let report = c.perform_checked("desktop.key_in(notepad,ctrl+s)").unwrap();
    assert_eq!(report.outcome, Outcome::Failed, "{report:?}");
    assert!(!events(&f).iter().any(|e| e.contains("Ctrl") || e.contains("Char")), "{:?}", events(&f));
}
