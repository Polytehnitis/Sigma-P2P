//! A desktop Sigma knows only through the screen.
//!
//! The other worlds hand Sigma the facts that hold. Here nothing does: a simulated desktop of
//! app windows sits behind the same keyboard, mouse and screen interfaces as the user's real one
//! ([`sigma_desktop::InputDevice`] and [`sigma_desktop::Screen`]), and Sigma acts and looks
//! through [`DesktopControl`], the code that drives the real desktop. Opening an app goes through
//! the Start search (the Windows key, the name, Enter); what Sigma knows of the desktop is what
//! [`DesktopControl::observe`] reads off the window list and the buttons on screen
//! ([`sigma_desktop::screen_facts`]).
//!
//! The desktop names nothing on screen for Sigma, as macOS and Linux do not: its buttons are
//! only pixels. Each screenshot is drawn as the desktop stands (windows with their titles and
//! menus, the pop-up with its message and framed buttons, a little noise on every pixel), and
//! Sigma reads it with an OCR ([`crate::ocr::Reader`]) and finds the framed boxes with text in
//! them ([`sigma_vision`]'s layout), the way it would on a screen nobody labelled. A pop-up's
//! "Later" is a button because Sigma read "Later" inside a frame, and it is clicked where Sigma
//! read the word.
//!
//! * **Apps.** Notepad and Paint are shown in the demonstrations; WordPad and Sheets never are.
//!   Each app's window holds one document, `*memo.txt - Notepad` while it has unsaved changes.
//! * **Actions.** `desktop.open(app)`, `desktop.close(app)`, `desktop.type_in(app,hello)`,
//!   `desktop.key_in(app,ctrl+s)` and `desktop.click_on(later)`. Sigma has them all, and is never
//!   told what they do.
//! * **Goals.** Screen facts to bring about: `desktop.saved(notepad)` (open, nothing unsaved),
//!   `desktop.edited(paint)`, `desktop.front(sheets)`, `desktop.window(wordpad)`.
//! * **Surprises.** In the demonstrations and the [`Split::Surprises`] tasks, the desktop does
//!   things on its own: an "Updates are ready" pop-up takes the front and blocks every other
//!   action until someone clicks Later; an app crashes, taking its unsaved changes with it; an
//!   app is slow to start, so its window shows up only after `desktop.open` has given up on it.
//!   Only by looking after each action can Sigma tell what happened.
//!
//! [`Seeing`] says how much Sigma sees, so the report can compare: the screen percepts it had
//! before (which app is focused, whether the screen changed), screen facts at the start of a
//! task only (acting without looking), and screen facts after every action.

use crate::ocr::{draw_text, text_width, Canvas};
use crate::{Outcome, Report, Split, SLACK};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use sigma_core::desktop::{Key, MouseButton};
use sigma_core::{PredicateOptions, PredicateRole, PredicateSchema, SigmaEngine};
use sigma_desktop::{
    Bounds, CheckTiming, DesktopControl, Frame, InputDevice, Press, Screen, WindowInfo, APP_PREFIX, MOMENTARY,
    SCREEN_CHANGED, USER_MOVED_MOUSE,
};
use sigma_vision::Rect;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The apps: their names on screen, as Sigma's actions name them, and their documents.
const APPS: [(&str, &str, &str); 4] = [
    ("Notepad", "notepad", "memo.txt"),
    ("Paint", "paint", "sketch.png"),
    ("WordPad", "wordpad", "letter.rtf"),
    ("Sheets", "sheets", "budget.xlsx"),
];
/// The apps the demonstrations use.
const SEEN: [usize; 2] = [0, 1];
/// The apps no demonstration touches.
const UNSEEN: [usize; 2] = [2, 3];
/// The pop-up: its title, its app, where it is, its message, and its buttons with where they
/// are (x, y, width, height). Only "Later" does anything.
const POPUP_TITLE: &str = "Updates are ready";
const POPUP_APP: &str = "Updater";
/// A rectangle on screen: x, y, width, height.
type Area = (i32, i32, i32, i32);
const POPUP: Area = (150, 110, 340, 140);
const POPUP_MESSAGE: &str = "Restart to finish installing them.";
const POPUP_BUTTONS: [(&str, Area); 2] = [("Later", (230, 200, 90, 30)), ("Restart now", (340, 200, 120, 30))];
/// What the screen measures.
const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
/// Each app's window: where it is (one step down and right per app) and how big.
const WINDOW_SIZE: (i32, i32) = (380, 220);
/// Noise added to every pixel of a screenshot, at most, per channel.
const NOISE: u8 = 8;
/// Looks at the window list a slow app takes to show its window: longer than
/// `desktop.open` waits, so its window appears when Sigma next looks.
const SLOW_LOOKS: u8 = 2;
/// Cycles a surprise task gets beyond the usual budget: a pop-up or a crash costs a step or two.
const SURPRISE_BUDGET: usize = 6;

/// The desktop as it really is.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Desk {
    open: [bool; 4],
    edited: [bool; 4],
    /// Open windows, front first.
    z: Vec<usize>,
    popup: bool,
}

impl Desk {
    fn front(&self) -> Option<usize> {
        if self.popup {
            None
        } else {
            self.z.first().copied()
        }
    }

    fn raise(&mut self, app: usize) {
        self.z.retain(|&a| a != app);
        self.z.insert(0, app);
    }

    fn launch(&mut self, app: usize) {
        self.open[app] = true;
        self.raise(app);
    }

    fn close(&mut self, app: usize) {
        self.open[app] = false;
        self.edited[app] = false;
        self.z.retain(|&a| a != app);
    }

    /// Whether `fact` (a goal: `desktop.saved(notepad)`) holds.
    fn holds(&self, fact: &str) -> bool {
        let Some((what, app)) = fact.strip_suffix(')').and_then(|f| f.split_once('(')) else { return false };
        let Some(a) = APPS.iter().position(|x| x.1 == app) else { return false };
        match what {
            sigma_desktop::WINDOW => self.open[a],
            sigma_desktop::FRONT => self.front() == Some(a),
            sigma_desktop::EDITED => self.open[a] && self.edited[a],
            sigma_desktop::SAVED => self.open[a] && !self.edited[a],
            _ => false,
        }
    }

    /// The teacher's model of what an action does: `None` when it can't be done (a pop-up is in
    /// the way, the app's window isn't open).
    fn after(&self, action: &Act) -> Option<Desk> {
        let mut d = self.clone();
        match *action {
            Act::Later => {
                if !d.popup {
                    return None;
                }
                d.popup = false;
            }
            _ if d.popup => return None,
            Act::Open(a) => d.launch(a),
            Act::Close(a) if d.open[a] => d.close(a),
            Act::Type(a) if d.open[a] => {
                d.raise(a);
                d.edited[a] = true;
            }
            Act::Save(a) if d.open[a] => {
                d.raise(a);
                d.edited[a] = false;
            }
            _ => return None,
        }
        Some(d)
    }
}

/// One of Sigma's actions here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Open(usize),
    Close(usize),
    Type(usize),
    Save(usize),
    Later,
}

impl Act {
    fn all() -> Vec<Act> {
        let mut v: Vec<Act> =
            (0..APPS.len()).flat_map(|a| [Act::Open(a), Act::Type(a), Act::Save(a), Act::Close(a)]).collect();
        v.push(Act::Later);
        v
    }

    /// The desktop action's name, as Sigma has it.
    fn name(self) -> String {
        match self {
            Act::Open(a) => format!("desktop.open({})", APPS[a].1),
            Act::Close(a) => format!("desktop.close({})", APPS[a].1),
            Act::Type(a) => format!("desktop.type_in({},hello)", APPS[a].1),
            Act::Save(a) => format!("desktop.key_in({},ctrl+s)", APPS[a].1),
            Act::Later => "desktop.click_on(later)".into(),
        }
    }
}

/// The teacher's plan: a shortest one, breadth-first, over its own model of the desktop.
fn teacher_plan(start: &Desk, goal: &[String]) -> Option<Vec<Act>> {
    let acts = Act::all();
    let mut parent: HashMap<Desk, Option<(Desk, Act)>> = HashMap::from([(start.clone(), None)]);
    let mut queue = VecDeque::from([start.clone()]);
    while let Some(d) = queue.pop_front() {
        if goal.iter().all(|g| d.holds(g)) {
            let mut steps = Vec::new();
            let mut at = d;
            while let Some(Some((prev, a))) = parent.get(&at).cloned() {
                steps.push(a);
                at = prev;
            }
            steps.reverse();
            return Some(steps);
        }
        for a in &acts {
            if let Some(next) = d.after(a) {
                if !parent.contains_key(&next) {
                    parent.insert(next.clone(), Some((d.clone(), *a)));
                    queue.push_back(next);
                }
            }
        }
    }
    None
}

/// What the desktop does on its own after each action.
#[derive(Clone, Copy, Debug, Default)]
struct Surprises {
    /// Chance the pop-up appears (when it isn't up already).
    popup: f64,
    /// Chance one open app crashes.
    crash: f64,
    /// Chance an app being started is slow to show its window.
    slow: f64,
}

const CALM: Surprises = Surprises { popup: 0.0, crash: 0.0, slow: 0.0 };
const LIVELY: Surprises = Surprises { popup: 0.15, crash: 0.06, slow: 0.3 };

/// The simulated machine behind the keyboard, mouse and screen.
struct Machine {
    desk: Desk,
    cursor: (i32, i32),
    /// What has been typed into the Start search since it opened, when it is open.
    search: Option<String>,
    ctrl: bool,
    /// The Windows or Command key held down (Spotlight is Command+Space on macOS).
    meta: bool,
    /// An app starting slowly, and how many more looks at the window list until it shows.
    starting: Option<(usize, u8)>,
    surprises: Surprises,
    rng: StdRng,
    next_id: u64,
    ids: [u64; 4],
    /// Screenshots taken, so each gets noise of its own.
    shots: u64,
}

impl Machine {
    fn new() -> Self {
        Machine {
            desk: Desk { open: [false; 4], edited: [false; 4], z: Vec::new(), popup: false },
            cursor: (WIDTH as i32 / 2, HEIGHT as i32 / 2),
            search: None,
            ctrl: false,
            meta: false,
            starting: None,
            surprises: CALM,
            rng: StdRng::seed_from_u64(0x5C4E_E115),
            next_id: 1,
            ids: [0; 4],
            shots: 0,
        }
    }

    fn set(&mut self, desk: Desk) {
        for a in 0..APPS.len() {
            if desk.open[a] && !self.desk.open[a] {
                self.new_window(a);
            }
        }
        self.desk = desk;
        self.search = None;
        self.starting = None;
    }

    fn new_window(&mut self, app: usize) {
        self.next_id += 1;
        self.ids[app] = self.next_id;
    }

    fn start(&mut self, app: usize) {
        if self.desk.open[app] {
            self.desk.raise(app);
        } else if self.rng.gen_bool(self.surprises.slow) {
            self.starting = Some((app, SLOW_LOOKS));
        } else {
            self.new_window(app);
            self.desk.launch(app);
        }
    }

    /// After each action: the pop-up may appear (not the moment it was dismissed), an app may
    /// crash.
    fn happen(&mut self, popup_before: bool) {
        let s = self.surprises;
        if !self.desk.popup && !popup_before && self.rng.gen_bool(s.popup) {
            self.desk.popup = true;
        }
        if !self.desk.z.is_empty() && self.rng.gen_bool(s.crash) {
            let app = *self.desk.z.choose(&mut self.rng).expect("an open app");
            self.desk.close(app);
        }
    }

    fn app_named(&self, name: &str) -> Option<usize> {
        let want = name.trim().to_lowercase();
        APPS.iter().position(|(shown, id, _)| want == *id || want == shown.to_lowercase())
    }

    fn title(&self, app: usize) -> String {
        let (shown, _, doc) = APPS[app];
        format!("{}{doc} - {shown}", if self.desk.edited[app] { "*" } else { "" })
    }

    /// A screenshot: the desktop's background, each open window back to front (a frame, the
    /// title in its title bar, a menu line, what was typed), then the pop-up when it is up (its
    /// title, its message, its two framed buttons), all with dark text on light grey and a
    /// little noise, different in every shot.
    fn draw(&mut self) -> Canvas {
        let mut c = Canvas::new(WIDTH, HEIGHT, [52, 96, 140]);
        let ink = [28, 30, 36];
        for &a in self.desk.z.iter().rev() {
            let (x, y) = (24 + 64 * a as i32, 24 + 36 * a as i32);
            let r = Rect::new(x, y, WINDOW_SIZE.0, WINDOW_SIZE.1);
            c.fill(r, [246, 246, 243]);
            // The title bar is a shade darker than the window, too little to be an edge.
            c.fill(Rect::new(x, y, r.w, 22), [228, 230, 234]);
            c.frame(r, 1, [96, 98, 104]);
            draw_text(&mut c, x + 8, y + 7, &self.title(a), 1, ink);
            draw_text(&mut c, x + 8, y + 30, "File   Edit   View   Help", 1, ink);
            if self.desk.edited[a] {
                draw_text(&mut c, x + 8, y + 52, "hello", 1, ink);
            }
        }
        if self.desk.popup {
            let (x, y, w, h) = POPUP;
            c.fill(Rect::new(x, y, w, h), [250, 250, 250]);
            c.frame(Rect::new(x, y, w, h), 2, [70, 72, 78]);
            draw_text(&mut c, x + 16, y + 12, POPUP_TITLE, 2, ink);
            draw_text(&mut c, x + 16, y + 46, POPUP_MESSAGE, 1, ink);
            for (label, (bx, by, bw, bh)) in POPUP_BUTTONS {
                c.fill(Rect::new(bx, by, bw, bh), [236, 237, 240]);
                c.frame(Rect::new(bx, by, bw, bh), 1, [90, 92, 98]);
                let tx = bx + (bw - text_width(label, 1)) / 2;
                draw_text(&mut c, tx, by + (bh - 7) / 2, label, 1, ink);
            }
        }
        self.shots += 1;
        c.noise(0x5C4E_E115 ^ self.shots, NOISE);
        c
    }
}

#[derive(Clone)]
struct Sim(Arc<Mutex<Machine>>);

impl InputDevice for Sim {
    fn cursor(&mut self) -> Result<(i32, i32), String> {
        Ok(self.0.lock().unwrap().cursor)
    }

    fn move_to(&mut self, x: i32, y: i32) -> Result<(), String> {
        self.0.lock().unwrap().cursor = (x, y);
        Ok(())
    }

    fn button(&mut self, button: MouseButton, press: Press) -> Result<(), String> {
        let mut m = self.0.lock().unwrap();
        if button == MouseButton::Left && press == Press::Click && m.desk.popup {
            let (x, y) = m.cursor;
            let (_, (bx, by, bw, bh)) = POPUP_BUTTONS[0];
            if (bx..bx + bw).contains(&x) && (by..by + bh).contains(&y) {
                m.desk.popup = false;
            }
        }
        Ok(())
    }

    fn scroll(&mut self, _dy: i32) -> Result<(), String> {
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<(), String> {
        let mut m = self.0.lock().unwrap();
        if let Some(s) = m.search.as_mut() {
            s.push_str(text);
        } else if let Some(a) = m.desk.front() {
            m.desk.edited[a] = true;
        }
        Ok(())
    }

    fn key(&mut self, key: Key, press: Press) -> Result<(), String> {
        let mut m = self.0.lock().unwrap();
        if key == Key::Ctrl {
            m.ctrl = press == Press::Down;
            return Ok(());
        }
        if key == Key::Meta && press != Press::Click {
            m.meta = press == Press::Down;
            return Ok(());
        }
        if press != Press::Click || m.desk.popup {
            // The pop-up takes every key.
            return Ok(());
        }
        match key {
            // The system's search: the Windows key, or Command+Space on macOS.
            Key::Meta => m.search = Some(String::new()),
            Key::Space if m.meta => m.search = Some(String::new()),
            Key::Escape => m.search = None,
            Key::Enter => {
                if let Some(typed) = m.search.take() {
                    if let Some(app) = m.app_named(&typed) {
                        m.start(app);
                    }
                }
            }
            Key::Char('s') if m.ctrl && m.search.is_none() => {
                if let Some(a) = m.desk.front() {
                    m.desk.edited[a] = false;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl Screen for Sim {
    fn bounds(&mut self) -> Result<Bounds, String> {
        Ok(Bounds { x: 0, y: 0, width: WIDTH, height: HEIGHT })
    }

    /// The desktop drawn as it stands: see [`Machine::draw`].
    fn capture(&mut self) -> Result<Frame, String> {
        let mut m = self.0.lock().unwrap();
        let c = m.draw();
        Ok(Frame { width: c.width, height: c.height, rgba: c.rgba })
    }

    fn focused_app(&mut self) -> Option<String> {
        let m = self.0.lock().unwrap();
        if m.desk.popup {
            return Some(POPUP_APP.into());
        }
        m.desk.front().map(|a| APPS[a].0.to_string())
    }

    // No `items`: the desktop names nothing on screen; its buttons are read off the pixels.

    fn windows(&mut self) -> Result<Vec<WindowInfo>, String> {
        let mut m = self.0.lock().unwrap();
        if let Some((app, looks)) = m.starting {
            if looks <= 1 {
                m.starting = None;
                m.new_window(app);
                m.desk.launch(app);
            } else {
                m.starting = Some((app, looks - 1));
            }
        }
        let mut out = Vec::new();
        if m.desk.popup {
            out.push(WindowInfo { id: 1, title: POPUP_TITLE.into(), app: POPUP_APP.into() });
        }
        out.extend(m.desk.z.iter().map(|&a| WindowInfo { id: m.ids[a], title: m.title(a), app: APPS[a].0.into() }));
        Ok(out)
    }

    fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
        let mut m = self.0.lock().unwrap();
        if m.desk.popup {
            return Err(format!("\"{POPUP_TITLE}\" is in the way"));
        }
        let app = match name {
            Some(n) => m.app_named(n).filter(|&a| m.desk.open[a]),
            None => m.desk.front(),
        }
        .ok_or_else(|| format!("I can't find a window called \"{}\"", name.unwrap_or("")))?;
        let title = m.title(app);
        m.desk.close(app);
        Ok(title)
    }

    fn focus_window(&mut self, name: &str) -> Result<String, String> {
        let mut m = self.0.lock().unwrap();
        if m.desk.popup {
            return Err(format!("\"{POPUP_TITLE}\" is in the way"));
        }
        let app = m
            .app_named(name)
            .filter(|&a| m.desk.open[a])
            .ok_or_else(|| format!("I can't find a window called \"{name}\""))?;
        m.desk.raise(app);
        Ok(m.title(app))
    }
}

/// How much of the screen Sigma sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seeing {
    /// Only what screen perception reported before screen facts: which app is focused, whether
    /// the screen changed, whether the user moved the mouse.
    Percepts,
    /// Screen facts, looked at when a task starts and not again while acting on it.
    AtStart,
    /// Screen facts, looked at after every action.
    EveryAction,
}

impl Seeing {
    pub const ALL: [Seeing; 3] = [Seeing::Percepts, Seeing::AtStart, Seeing::EveryAction];

    pub fn label(self) -> &'static str {
        match self {
            Seeing::Percepts => "focused app only",
            Seeing::AtStart => "looks once, then acts",
            Seeing::EveryAction => "looks after every action",
        }
    }
}

/// One task: the desktop at the start, the screen facts to bring about, and whether the
/// desktop does things on its own meanwhile.
#[derive(Clone, Debug)]
struct ScreenTask {
    split: Split,
    start: Desk,
    goal: Vec<String>,
    surprises: Surprises,
}

/// A random desktop: each of `apps` open or not, edited or not, in a random order.
fn random_desk(rng: &mut StdRng, apps: &[usize]) -> Desk {
    let mut d = Desk { open: [false; 4], edited: [false; 4], z: Vec::new(), popup: false };
    let mut open: Vec<usize> = apps.iter().copied().filter(|_| rng.gen_bool(0.5)).collect();
    open.shuffle(rng);
    for a in open {
        d.launch(a);
        d.edited[a] = rng.gen_bool(0.5);
    }
    d
}

fn goal_fact(rng: &mut StdRng, app: usize) -> String {
    let what = [sigma_desktop::SAVED, sigma_desktop::EDITED, sigma_desktop::FRONT, sigma_desktop::WINDOW];
    format!("{}({})", what[rng.gen_range(0..what.len())], APPS[app].1)
}

/// `n` tasks over `apps`, each with `goals` goal facts (about different apps when it can) that
/// do not all hold at the start and that fit together.
fn tasks(
    rng: &mut StdRng,
    split: Split,
    apps: &[usize],
    goals: usize,
    n: usize,
    surprises: Surprises,
) -> Vec<ScreenTask> {
    let mut out = Vec::new();
    while out.len() < n {
        let start = random_desk(rng, &SEEN.iter().chain(&UNSEEN).copied().collect::<Vec<_>>());
        let mut picked: Vec<usize> = apps.to_vec();
        picked.shuffle(rng);
        let goal: Vec<String> = (0..goals).map(|i| goal_fact(rng, picked[i % picked.len()])).collect();
        let distinct: BTreeSet<&String> = goal.iter().collect();
        let fronts = goal.iter().filter(|g| g.starts_with(sigma_desktop::FRONT)).count();
        // Two apps can't both be in front, nor one edited and saved at once.
        let clash = goal.iter().any(|g| {
            let other = g.replace(sigma_desktop::SAVED, sigma_desktop::EDITED);
            g.starts_with(sigma_desktop::SAVED) && goal.contains(&other)
        });
        if distinct.len() < goals || fronts > 1 || clash || goal.iter().all(|g| start.holds(g)) {
            continue;
        }
        if teacher_plan(&start, &goal).is_some_and(|p| !p.is_empty()) {
            out.push(ScreenTask { split, start, goal, surprises });
        }
    }
    out
}

/// The world: demonstrations over Notepad and Paint, then the tasks.
struct World {
    demos: Vec<ScreenTask>,
    tasks: Vec<ScreenTask>,
}

fn world() -> World {
    let mut rng = StdRng::seed_from_u64(0xDE5C_7095);
    // Most demonstrations are calm; the last ones show the desktop's surprises too, the first
    // of them starting with the pop-up up, so the teacher shows what to do about it.
    let mut demos = tasks(&mut rng, Split::Seen, &SEEN, 1, 5, CALM);
    demos.extend(tasks(&mut rng, Split::Seen, &SEEN, 2, 5, CALM));
    let lively = demos.len();
    demos.extend(tasks(&mut rng, Split::Seen, &SEEN, 2, 6, LIVELY));
    // As at login: nothing open yet, and the pop-up already up.
    demos[lively].start = Desk { open: [false; 4], edited: [false; 4], z: Vec::new(), popup: true };
    let mut t = tasks(&mut rng, Split::Seen, &SEEN, 1, 6, CALM);
    t.extend(tasks(&mut rng, Split::Seen, &SEEN, 2, 6, CALM));
    t.extend(tasks(&mut rng, Split::UnseenObjects, &UNSEEN, 1, 6, CALM));
    t.extend(tasks(&mut rng, Split::UnseenObjects, &UNSEEN, 2, 6, CALM));
    t.extend(tasks(&mut rng, Split::Longer, &[0, 1, 2, 3], 3, 6, CALM));
    t.extend(tasks(&mut rng, Split::Surprises, &[0, 1, 2, 3], 2, 12, LIVELY));
    World { demos, tasks: t }
}

/// Sigma's view of the screen and its hands on it.
struct Eyes {
    control: DesktopControl,
    machine: Arc<Mutex<Machine>>,
    seeing: Seeing,
}

impl Eyes {
    fn new(seeing: Seeing) -> Self {
        let machine = Arc::new(Mutex::new(Machine::new()));
        let sim = Sim(machine.clone());
        let timing = CheckTiming { open: std::time::Duration::ZERO, ..CheckTiming::instant() };
        let mut control = DesktopControl::new(Box::new(sim.clone()), Box::new(sim))
            .with_reader(Box::new(crate::ocr::Reader))
            .with_min_interval(std::time::Duration::ZERO)
            .with_check_timing(timing);
        control.set_control(true);
        control.set_perception(true);
        Eyes { control, machine, seeing }
    }

    /// Looks at the screen and gives Sigma what it sees, as the host app does each cycle.
    fn look(&mut self, e: &mut SigmaEngine) {
        let Some(Ok(seen)) = self.control.observe() else { return };
        for (fact, value) in seen.evidence {
            let legacy = fact == SCREEN_CHANGED || fact == USER_MOVED_MOUSE || fact.starts_with(APP_PREFIX);
            if self.seeing == Seeing::Percepts && !legacy {
                continue;
            }
            if e.register_predicate(&PredicateSchema::binary(&fact, PredicateRole::Context)).is_ok()
                && MOMENTARY.contains(&fact.as_str())
            {
                let options = PredicateOptions { persistent: false, ..Default::default() };
                e.set_predicate_options(&fact, options).expect("a registered fact");
            }
            e.set_evidence(&fact, value).expect("a registered fact");
        }
    }

    fn act(&mut self, action: &str) {
        let popup = self.machine.lock().unwrap().desk.popup;
        self.control.perform_checked(action);
        self.machine.lock().unwrap().happen(popup);
    }

    fn desk(&self) -> Desk {
        self.machine.lock().unwrap().desk.clone()
    }

    fn start(&mut self, task: &ScreenTask) {
        let mut m = self.machine.lock().unwrap();
        m.set(task.start.clone());
        m.surprises = task.surprises;
    }
}

/// A fresh engine with Sigma's actions on this desktop, and nothing of what they do.
fn engine() -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for a in Act::all() {
        e.register_predicate(&PredicateSchema::binary(&a.name(), PredicateRole::Action)).expect("an action");
    }
    e
}

/// Shows Sigma the demonstrations, then gives it the tasks, seeing as `seeing` says.
pub fn run(seeing: Seeing) -> Report {
    let t0 = Instant::now();
    let w = world();
    let mut e = engine();
    let mut eyes = Eyes::new(seeing);

    // Watching the teacher, who looks after every action and plans again when surprised.
    let mut demonstrated = 0;
    for demo in &w.demos {
        eyes.start(demo);
        eyes.look(&mut e);
        let mut tries = 0;
        while !demo.goal.iter().all(|g| eyes.desk().holds(g)) {
            tries += 1;
            assert!(tries <= 12, "the teacher reaches every demonstration's goal");
            let plan = teacher_plan(&eyes.desk(), &demo.goal).expect("the teacher can solve every demonstration");
            for act in plan {
                let before = e.snapshot();
                let expected = eyes.desk().after(&act);
                eyes.act(&act.name());
                eyes.look(&mut e);
                e.learn_action(&act.name(), &before);
                demonstrated += 1;
                if Some(eyes.desk()) != expected {
                    break;
                }
            }
        }
    }
    let schemas_after_demos = e.schemas.len();

    // On its own: each goal is the user's request, so what Sigma chooses for it runs without a
    // confirmation tap, as in the app.
    let mut outcomes = Vec::new();
    for task in &w.tasks {
        eyes.start(task);
        eyes.look(&mut e);
        let optimal = teacher_plan(&task.start, &task.goal).expect("every task can be solved").len();
        let extra = if task.split == Split::Surprises { SURPRISE_BUDGET } else { 0 };
        let budget = 2 * optimal + SLACK + extra;
        e.goal_stack.clear();
        for g in &task.goal {
            let _ = e.register_predicate(&PredicateSchema::binary(g, PredicateRole::Context));
            e.push_goal(g);
        }
        let mut steps = 0;
        let mut solved = false;
        for _ in 0..budget {
            e.cognitive_cycle();
            e.release_for_request();
            for a in e.take_motor_commands() {
                eyes.act(&a);
                steps += 1;
            }
            if seeing != Seeing::AtStart {
                eyes.look(&mut e);
            }
            solved = task.goal.iter().all(|g| eyes.desk().holds(g));
            if solved {
                break;
            }
        }
        e.goal_stack.clear();
        e.cognitive_cycle();
        e.take_motor_commands();
        outcomes.push(Outcome {
            split: task.split,
            goal: task.goal.iter().map(|g| (g.clone(), 1)).collect(),
            solved,
            steps,
            optimal,
        });
    }
    Report {
        domain: match seeing {
            Seeing::Percepts => "screen, focused app only",
            Seeing::AtStart => "screen, looks once",
            Seeing::EveryAction => "screen",
        },
        demonstrated,
        schemas_after_demos,
        schemas_at_end: e.schemas.len(),
        blocks: e.building_blocks().iter().map(|b| b.to_string()).collect(),
        block_steps: e.block_steps(),
        outcomes,
        elapsed: t0.elapsed(),
    }
}

/// Every task's goal, the desktop it starts from, and whether the teacher's plan reaches it.
pub fn check_tasks() -> Result<(), String> {
    let w = world();
    for t in w.demos.iter().chain(&w.tasks) {
        if t.goal.iter().all(|g| t.start.holds(g)) {
            return Err(format!("{:?} already holds at the start", t.goal));
        }
        let plan = teacher_plan(&t.start, &t.goal).ok_or_else(|| format!("{:?} can't be reached", t.goal))?;
        let mut d = t.start.clone();
        for a in &plan {
            d = d.after(a).ok_or("the teacher's plan has a step that can't be done")?;
        }
        if !t.goal.iter().all(|g| d.holds(g)) {
            return Err(format!("the teacher's plan doesn't reach {:?}", t.goal));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The simulated desktop works through the real desktop control: Start search opens an
    /// app, keys go to the app named, the pop-up's Later is found and clicked by name.
    #[test]
    fn sigma_acts_through_the_real_desktop_control() {
        let mut eyes = Eyes::new(Seeing::EveryAction);
        let mut e = engine();
        eyes.start(&ScreenTask {
            split: Split::Seen,
            start: Desk { open: [false; 4], edited: [false; 4], z: vec![], popup: true },
            goal: vec![],
            surprises: CALM,
        });
        eyes.look(&mut e);
        assert_eq!(e.posterior("desktop.shows(later)").map(|p| p[1] > 0.5), Some(true));
        eyes.act("desktop.open(notepad)");
        assert!(!eyes.desk().open[0], "the pop-up takes the keys");
        eyes.act("desktop.click_on(later)");
        assert!(!eyes.desk().popup);
        eyes.act("desktop.open(notepad)");
        eyes.act("desktop.open(paint)");
        eyes.act("desktop.type_in(notepad,hello)");
        let d = eyes.desk();
        assert!(d.edited[0] && !d.edited[1] && d.front() == Some(0), "typed into Notepad, brought to the front");
        eyes.look(&mut e);
        let wm = e.working_memory();
        for fact in
            ["desktop.edited(notepad)", "desktop.front(notepad)", "desktop.saved(paint)", "desktop.window(paint)"]
        {
            assert!(wm.contains(&(fact.to_string(), 1)), "{fact} is seen: {wm:?}");
        }
        assert!(wm.contains(&("desktop.shows(later)".to_string(), 0)), "the pop-up is seen to be gone");
        eyes.act("desktop.key_in(notepad,ctrl+s)");
        assert!(eyes.desk().holds("desktop.saved(notepad)"));
    }

    /// The search opens as on Windows (the Windows key) and as on macOS (Command+Space), so the
    /// world is the same on every platform the tests run on.
    #[test]
    fn the_search_opens_on_every_platform() {
        for keys in [
            vec![(Key::Meta, Press::Click)],
            vec![(Key::Meta, Press::Down), (Key::Space, Press::Click), (Key::Meta, Press::Up)],
        ] {
            let mut sim = Sim(Arc::new(Mutex::new(Machine::new())));
            for (k, p) in keys {
                sim.key(k, p).unwrap();
            }
            sim.text("paint").unwrap();
            sim.key(Key::Enter, Press::Click).unwrap();
            assert!(sim.0.lock().unwrap().desk.open[1]);
        }
    }

    #[test]
    fn every_task_is_one_the_desktop_allows() {
        check_tasks().unwrap();
    }
}
