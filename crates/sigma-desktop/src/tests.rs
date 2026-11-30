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
    windows: Vec<String>,
    /// What the screen shows, when a test draws it.
    frame: Option<(u32, u32, Vec<u8>)>,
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
        self.0.lock().unwrap().events.push(format!("{b:?} {p:?}"));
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
        self.0.lock().unwrap().events.push(format!("{k:?} {p:?}"));
        Ok(())
    }
}

impl Screen for Fake {
    fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
        let mut l = self.0.lock().unwrap();
        let k = match name {
            None => (!l.windows.is_empty()).then_some(0),
            Some(n) => l.windows.iter().position(|w| w.to_lowercase().contains(&n.to_lowercase())),
        }
        .ok_or("no such window")?;
        let w = l.windows.remove(k);
        l.events.push(format!("close {w}"));
        Ok(w)
    }
    fn items(&mut self) -> Result<Vec<ScreenItem>, String> {
        Ok(self.0.lock().unwrap().items.clone())
    }
    fn bounds(&mut self) -> Result<Bounds, String> {
        Ok(Bounds { x: 0, y: 0, width: 1920, height: 1080 })
    }
    fn capture(&mut self) -> Result<Frame, String> {
        if let Some((width, height, rgba)) = self.0.lock().unwrap().frame.clone() {
            return Ok(Frame { width, height, rgba });
        }
        let g = self.0.lock().unwrap().frame_gray;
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
    let c = DesktopControl::new(Box::new(fake.clone()), Box::new(fake.clone())).with_min_interval(Duration::ZERO);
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

#[test]
fn open_searches_for_the_app_and_starts_it() {
    let (mut c, f) = control();
    c.set_control(true);
    assert_eq!(c.execute("desktop.open(notepad)").unwrap().unwrap(), "open \"notepad\"");
    let search: &[&str] =
        if cfg!(target_os = "macos") { &["Meta Down", "Space Click", "Meta Up"] } else { &["Meta Click"] };
    let mut expected: Vec<&str> = search.to_vec();
    expected.extend(["text notepad", "Enter Click"]);
    assert_eq!(events(&f), expected);
    // Stop pressed while the search opens: nothing is typed.
    let stop = c.stop_switch();
    f.0.lock().unwrap().stop_on_text = None;
    stop.stop();
    assert!(c.execute("desktop.open(notepad)").unwrap().is_err());
    assert!(events(&f).is_empty());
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
    f.0.lock().unwrap().items = items;
    c.set_control(true);
    assert_eq!(c.screen_items().unwrap().len(), 3);
    assert_eq!(c.execute("desktop.double_click_on(Projects)").unwrap().unwrap(), "double-click \"Projects\"");
    assert_eq!(events(&f), ["move 100,200", "Left Click", "Left Click"]);
    let missing = c.execute("desktop.click_on(Music)").unwrap().unwrap_err();
    assert!(missing.contains("can't see"), "{missing}");
    // Open: what is on screen by that name is double-clicked, not searched for.
    c.execute("desktop.open(Notepad)").unwrap().unwrap();
    assert_eq!(events(&f), ["move 40,40", "Left Click", "Left Click"]);
}

#[test]
fn quick_access_names_are_cleaned() {
    assert_eq!(clean_name("Start of Quick Access - Desktop (pinned)"), "Desktop");
    assert_eq!(clean_name("End of Quick Access - 5. 3D Model File"), "3D Model File");
    assert_eq!(clean_name("Downloads (pinned)"), "Downloads");
    assert_eq!(clean_name("Projects"), "Projects");
}

#[test]
fn windows_are_closed_by_name_or_the_front_one() {
    let (mut c, f) = control();
    f.0.lock().unwrap().windows = vec!["Untitled - Notepad".into(), "Projects".into()];
    assert!(c.execute("desktop.close(notepad)").unwrap().is_err(), "control is off");
    c.set_control(true);
    assert_eq!(c.execute("desktop.close(notepad)").unwrap().unwrap(), "close \"notepad\"");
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
    // Questions need no control.
    c.set_control(false);
    assert_eq!(c.answer(&Question::Read).unwrap(), "On the screen it says:\nSave");
    let where_ = c.answer(&Question::Where("the icon left of Save".into())).unwrap();
    assert_eq!(where_, "The black plus icon is at the top left of the screen, next to \"Save\".");
    let d = c.answer(&Question::Describe).unwrap();
    assert!(d.starts_with("I see 1 word, 2 icons and 1 empty box."), "{d}");
}
