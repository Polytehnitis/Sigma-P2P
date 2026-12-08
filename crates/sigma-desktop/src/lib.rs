//! Sigma's hands and eyes on the user's desktop: performs [`DesktopAction`]s with the real
//! keyboard and mouse, and turns the screen into evidence for the cognitive cycle.
//!
//! Everything here is off until the user turns it on, and a [`StopSwitch`] turns it off
//! again from anywhere (a Stop button, a spoken "stop", another thread). Before every
//! action the actuator also checks a failsafe: if the user pushes the mouse into the
//! top-left corner of the screen, control stops at once. Which actions need the user's
//! confirmation is decided in the engine ([`sigma_core::desktop`]); this crate only
//! performs what reached the motor buffer.
//!
//! Every action is checked after it is done (see [`check`]): an opened app's window has to
//! appear, a closed one has to go, a click has to change something on screen. When the check
//! fails Sigma retries or tries another way, and when that fails too it says so in plain
//! words rather than claiming success. What worked for a name is remembered and tried first
//! next time.
//!
//! Screen perception is a separate opt-in. It looks at a small grayscale thumbnail of the
//! screen and the focused app, and reports binary predicates (see [`PERCEPTS`]). Frames
//! never leave the device and are not stored.
//!
//! Sigma also *sees* the screen when asked ([`DesktopControl::look_closely`]): the text on it
//! (the device's own OCR), the icons, pictures and boxes nobody named, and the names Windows
//! gives things, put together by [`sigma_vision`]. That is how "click the icon left of Save",
//! "read the screen" and "where is the gear icon?" work. It looks once per request, on the
//! device, and keeps nothing.

use sigma_core::desktop::{DesktopAction, Key, MouseButton, UNDO_MOVE};
use sigma_vision::{Kind, Named, Query, Question, Rect, Scene, TextReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(all(feature = "native", target_os = "linux"))]
mod atspi;
#[cfg(all(feature = "native", target_os = "macos"))]
mod ax;
pub mod check;
#[cfg(all(feature = "native", any(windows, target_os = "macos", target_os = "linux")))]
mod native;
pub mod recorder;

pub use recorder::Recorder;

pub use check::{ActionReport, CheckTiming, OpenMethod, Outcome};

/// Predicate: the screen changed noticeably since the last cycle.
pub const SCREEN_CHANGED: &str = "desktop.screen_changed";
/// Predicate: the user moved the mouse since Sigma last placed it.
pub const USER_MOVED_MOUSE: &str = "desktop.user_moved_mouse";
/// Prefix of the focused-app predicates, e.g. `desktop.app.notepad`.
pub const APP_PREFIX: &str = "desktop.app.";
/// The predicates perception reports (the focused app's comes on top).
pub const PERCEPTS: [&str; 2] = [SCREEN_CHANGED, USER_MOVED_MOUSE];
/// Percepts about a moment rather than a lasting state ("the screen just changed"): hosts
/// register them as lasting one cycle (not persistent), so no plan takes them for a state an
/// action needs or leaves behind.
pub const MOMENTARY: [&str; 2] = [SCREEN_CHANGED, USER_MOVED_MOUSE];
/// `desktop.window(notepad)`: a window of the app is open. Screen facts name the app in
/// parentheses, as actions name their arguments (`desktop.open(notepad)`), so what Sigma
/// learns an action does to one app carries over to others (see `sigma_core::lifted`).
pub const WINDOW: &str = "desktop.window";
/// `desktop.front(notepad)`: the app's window is in front (it has the focus).
pub const FRONT: &str = "desktop.front";
/// `desktop.edited(notepad)`: the app's window shows unsaved changes (`*memo.txt - Notepad`).
pub const EDITED: &str = "desktop.edited";
/// `desktop.saved(notepad)`: the app's window shows a named document with no unsaved changes.
pub const SAVED: &str = "desktop.saved";
/// `desktop.shows(later)`: the front window offers a button by that name (a pop-up's "Later").
pub const SHOWS: &str = "desktop.shows";
/// Screen facts Sigma keeps track of, at most: the ones it saw before and no longer sees are
/// reported as not holding, so it learns what an action ended as well as what it started.
const MAX_SCREEN_FACTS: usize = 256;
/// Buttons of the front window reported, at most.
const MAX_BUTTONS: usize = 16;

/// Thumbnail size the screen is reduced to before it is compared.
const THUMB_W: usize = 32;
const THUMB_H: usize = 18;
/// A thumbnail cell changed when its gray level moved more than this (0 to 255).
const CELL_DELTA: u8 = 12;
/// The screen changed when more than this share of cells did.
const CHANGED_SHARE: f32 = 0.02;
/// Least time between two actions.
pub const MIN_INTERVAL: Duration = Duration::from_millis(100);
/// Pointer positions remembered for `desktop.undo_move`.
const MOVE_HISTORY: usize = 32;
/// Characters typed between two checks of the stop switch.
const TYPE_CHUNK: usize = 4;
/// A look at the screen is reused for this long, unless Sigma acted since.
const SCENE_FRESH: Duration = Duration::from_millis(1500);

/// How a button or key is pressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    Down,
    Up,
    Click,
}

/// A keyboard and mouse. Errors are plain messages for the user.
pub trait InputDevice: Send {
    fn cursor(&mut self) -> Result<(i32, i32), String>;
    fn move_to(&mut self, x: i32, y: i32) -> Result<(), String>;
    fn button(&mut self, button: MouseButton, press: Press) -> Result<(), String>;
    /// Lines; positive scrolls down.
    fn scroll(&mut self, dy: i32) -> Result<(), String>;
    fn text(&mut self, text: &str) -> Result<(), String>;
    fn key(&mut self, key: Key, press: Press) -> Result<(), String>;
}

/// The area the pointer can reach, in screen pixels (all monitors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl Bounds {
    pub fn contains(&self, (x, y): (i32, i32)) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.width as i32 && y < self.y + self.height as i32
    }

    /// The failsafe corner: the top-left pixels of the screen.
    fn in_failsafe_corner(&self, (x, y): (i32, i32)) -> bool {
        x <= self.x + 1 && y <= self.y + 1
    }
}

/// One RGBA frame, row-major.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Something on screen with a name: a desktop icon, a folder in Explorer, a button.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenItem {
    pub name: String,
    /// What it is, in plain words: "item" (a folder, file or desktop icon, or a list entry),
    /// "button", "menu item", "tab", "link", "check box", "option".
    pub kind: String,
    /// Where to click it.
    pub center: (i32, i32),
    /// Its width and height (0 when the platform does not say).
    pub size: (i32, i32),
}

/// A top-level window, as the window list shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowInfo {
    /// The platform's handle, to tell windows apart while they live.
    pub id: u64,
    pub title: String,
    /// The app (or window class) it belongs to, when the platform tells.
    pub app: String,
}

/// A screen to look at.
pub trait Screen: Send {
    fn bounds(&mut self) -> Result<Bounds, String>;
    /// The primary monitor.
    fn capture(&mut self) -> Result<Frame, String>;
    /// Where the primary monitor's top-left pixel is on the desktop.
    fn origin(&mut self) -> (i32, i32) {
        (0, 0)
    }
    /// The focused app's name, if the platform tells.
    fn focused_app(&mut self) -> Option<String>;
    /// The named things on screen: the front window (Sigma's own left out) and the desktop
    /// icons, front window first. An error when the platform names nothing, so Sigma reads
    /// the buttons by sight instead.
    fn items(&mut self) -> Result<Vec<ScreenItem>, String> {
        Err("I can only read what is on the screen on Windows, macOS and Linux (X11)".into())
    }
    /// Closes the window called `name` (title or app), or the front window that is not
    /// Sigma's own. Returns the closed window's title.
    fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
        let _ = name;
        Err("I can only close windows on Windows, macOS and Linux (X11)".into())
    }
    /// The open top-level windows that are not Sigma's own, front first (system pop-ups such
    /// as the Start menu left out). Used to check that a window opened or closed.
    fn windows(&mut self) -> Result<Vec<WindowInfo>, String> {
        Err("I can't list the open windows here".into())
    }
    /// Brings the window called `name` (title or app) to the front, so keys and text go to
    /// it. Returns its title.
    fn focus_window(&mut self, name: &str) -> Result<String, String> {
        let _ = name;
        Err("I can only bring a window to the front on Windows, macOS and Linux (X11)".into())
    }
    /// Presses the thing on screen called `name` through the accessibility interface instead
    /// of the mouse (UI Automation's Invoke on Windows, AXPress on macOS, an AT-SPI action on
    /// Linux): another way when a click did nothing.
    /// Returns its name.
    fn invoke(&mut self, name: &str) -> Result<String, String> {
        let _ = name;
        Err("I can only press things by name on Windows, macOS and Linux (X11)".into())
    }
}

/// What to say when the screen can't be captured. Windows refuses every capture while the
/// display is off, asleep or locked, with only "The handle is invalid"; that is said in plain
/// words, the system's own message kept after it for whoever needs it.
pub fn cannot_see(system: &str) -> String {
    let lower = system.to_lowercase();
    let display_off = ["handle is invalid", "0x80070006", "access is denied", "0x80070005", "bitblt", "getdibits"]
        .iter()
        .any(|m| lower.contains(m));
    if display_off {
        format!(
            "I can't see the screen right now: the display seems to be off, asleep or locked. \
             Wake it and ask me again. ({})",
            system.trim()
        )
    } else {
        format!("I can't see the screen right now ({})", system.trim())
    }
}

/// A name as people say it: Explorer's Quick Access wrappers ("Start of Quick Access -
/// Desktop (pinned)") and markers dropped.
pub fn clean_name(name: &str) -> String {
    let mut n = name.trim();
    for prefix in ["Start of Quick Access - ", "End of Quick Access - "] {
        if let Some(rest) = n.strip_prefix(prefix) {
            n = rest.trim();
        }
    }
    // "5. 3D Model File": a numbered entry.
    if let Some((num, rest)) = n.split_once(". ") {
        if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
            n = rest.trim();
        }
    }
    n.strip_suffix("(pinned)").map_or(n, str::trim).to_string()
}

/// The item called `name` among `items`: the same name (case and a trailing " folder"
/// ignored), else one whose name starts with it, else one that contains it.
pub fn find_item<'a>(items: &'a [ScreenItem], name: &str) -> Option<&'a ScreenItem> {
    let clean = |s: &str| {
        let s = s.trim().to_lowercase();
        for kind in [" folder", " icon", " shortcut", " file"] {
            if let Some(stripped) = s.strip_suffix(kind) {
                return stripped.trim().to_string();
            }
        }
        s
    };
    let want = clean(name);
    if want.is_empty() {
        return None;
    }
    let names: Vec<String> = items.iter().map(|i| clean(&i.name)).collect();
    let pick = |f: &dyn Fn(&str) -> bool| names.iter().position(|n| f(n)).map(|k| &items[k]);
    // "dont_save" (a screen fact's argument) is "Don't Save": only letters and digits compared.
    let letters = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).collect::<String>();
    let want_letters = letters(&want);
    pick(&|n| n == want)
        .or_else(|| pick(&|n| n.strip_suffix(".lnk").or(n.strip_suffix(".exe")) == Some(want.as_str())))
        .or_else(|| if want_letters.is_empty() { None } else { pick(&|n| letters(n) == want_letters) })
        .or_else(|| pick(&|n| n.starts_with(&want)))
        .or_else(|| if want.chars().count() >= 3 { pick(&|n| n.contains(&want)) } else { None })
}

/// Turns desktop control off from anywhere. Clones share one switch.
#[derive(Clone, Debug, Default)]
pub struct StopSwitch(Arc<AtomicBool>);

impl StopSwitch {
    pub fn is_on(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    pub fn stop(&self) {
        self.0.store(false, Ordering::SeqCst);
    }

    fn set(&self, on: bool) {
        self.0.store(on, Ordering::SeqCst);
    }
}

/// What one look at the screen found.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    /// Evidence for the next cycle: predicate and value (0 or 1).
    pub evidence: Vec<(String, usize)>,
    /// Share of the screen that changed since the last look, in [0, 1].
    pub changed: f32,
    pub focused_app: Option<String>,
    pub width: u32,
    pub height: u32,
}

/// Performs desktop actions and perceives the screen. Off until turned on.
pub struct DesktopControl {
    input: Box<dyn InputDevice>,
    screen: Box<dyn Screen>,
    control: StopSwitch,
    perception: bool,
    moves: Vec<(i32, i32)>,
    /// Where Sigma last left the pointer.
    placed: Option<(i32, i32)>,
    thumbnail: Option<Vec<u8>>,
    app: Option<String>,
    last_action: Option<Instant>,
    min_interval: Duration,
    /// Reads text on screen; looked for on first use when `find_reader` is set.
    reader: Option<Box<dyn TextReader>>,
    find_reader: bool,
    /// The last close look: when, what was seen, and the monitor's origin.
    seen: Option<(Instant, Scene, (i32, i32))>,
    /// How long checks wait for an action's effect.
    timing: CheckTiming,
    /// How each name was last opened successfully (lowercase name), tried first next time.
    open_methods: std::collections::BTreeMap<String, OpenMethod>,
    /// Every screen fact seen since perception was turned on (see [`screen_facts`]).
    known_facts: std::collections::BTreeSet<String>,
}

impl DesktopControl {
    pub fn new(input: Box<dyn InputDevice>, screen: Box<dyn Screen>) -> Self {
        Self {
            input,
            screen,
            control: StopSwitch::default(),
            perception: false,
            moves: Vec::new(),
            placed: None,
            thumbnail: None,
            app: None,
            last_action: None,
            min_interval: MIN_INTERVAL,
            reader: None,
            find_reader: false,
            seen: None,
            timing: CheckTiming::default(),
            open_methods: Default::default(),
            known_facts: Default::default(),
        }
    }

    /// Reads screen text with `reader` (the device's OCR, or a test's).
    pub fn with_reader(mut self, reader: Box<dyn TextReader>) -> Self {
        self.reader = Some(reader);
        self
    }

    /// Looks for the device's own OCR the first time text is needed.
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    fn with_native_reader(mut self) -> Self {
        self.find_reader = true;
        self
    }

    /// The real keyboard, mouse and screen of this computer.
    pub fn native() -> Result<Self, String> {
        #[cfg(all(feature = "native", any(windows, target_os = "macos", target_os = "linux")))]
        return native::control().map(Self::with_native_reader);
        #[allow(unreachable_code)]
        Err("desktop control is not available on this platform".into())
    }

    /// Whether this build can control this platform's desktop at all.
    pub fn supported() -> bool {
        cfg!(all(feature = "native", any(windows, target_os = "macos", target_os = "linux")))
    }

    pub fn with_min_interval(mut self, d: Duration) -> Self {
        self.min_interval = d;
        self
    }

    /// How long checks wait for an action's effect (tests use short waits).
    pub fn with_check_timing(mut self, timing: CheckTiming) -> Self {
        self.timing = timing;
        self
    }

    /// The switch that stops control; hand clones to anything that should be able to stop it.
    pub fn stop_switch(&self) -> StopSwitch {
        self.control.clone()
    }

    pub fn control_enabled(&self) -> bool {
        self.control.is_on()
    }

    pub fn perception_enabled(&self) -> bool {
        self.perception
    }

    /// The focused app at the last look (perception on), as its predicate names it.
    pub fn focused_app(&self) -> Option<String> {
        Some(self.app.as_deref()?.strip_prefix(APP_PREFIX)?.to_string())
    }

    /// Lets Sigma use the keyboard and mouse (or stops it). Turning it on forgets where the
    /// pointer was, so nothing from an earlier session can be undone into this one.
    pub fn set_control(&mut self, on: bool) {
        if on && !self.control.is_on() {
            self.moves.clear();
            self.placed = None;
        }
        self.control.set(on);
    }

    pub fn set_perception(&mut self, on: bool) {
        self.perception = on;
        if !on {
            self.thumbnail = None;
            self.app = None;
            self.known_facts.clear();
        }
    }

    /// Stops control and perception at once.
    pub fn stop(&mut self) {
        self.control.stop();
        self.set_perception(false);
    }

    /// The named things on screen (see [`Screen::items`]). Reading names changes nothing, so
    /// it works with control off: the user asked to be told.
    pub fn screen_items(&mut self) -> Result<Vec<ScreenItem>, String> {
        self.screen.items()
    }

    /// Whether this device can read the text on its screen.
    pub fn can_read_text(&mut self) -> bool {
        self.text_reader().is_some()
    }

    fn text_reader(&mut self) -> Option<&mut Box<dyn TextReader>> {
        if self.reader.is_none() && self.find_reader {
            self.find_reader = false;
            self.reader = sigma_vision::native_reader();
        }
        self.reader.as_mut()
    }

    /// Looks at the primary monitor closely: its text, the icons, pictures and boxes on it,
    /// and the names the platform gives things. Positions are in the monitor's pixels; add
    /// the returned origin for the desktop's. A look less than [`SCENE_FRESH`] old is
    /// reused while Sigma has not acted since. Works with control off: looking changes nothing.
    pub fn look_closely(&mut self) -> Result<(&Scene, (i32, i32)), String> {
        let fresh = self.seen.as_ref().is_some_and(|(at, _, _)| at.elapsed() < SCENE_FRESH);
        if !fresh {
            let frame = self.screen.capture()?;
            let origin = self.screen.origin();
            let image =
                sigma_vision::Image::new(frame.width, frame.height, &frame.rgba).ok_or("empty screen capture")?;
            let (lines, read) = match self.text_reader() {
                Some(r) => (r.read(&image).unwrap_or_default(), true),
                None => (Vec::new(), false),
            };
            let named = self
                .screen
                .items()
                .unwrap_or_default()
                .into_iter()
                .map(|i| {
                    let (w, h) = (i.size.0.max(1), i.size.1.max(1));
                    let (x, y) = (i.center.0 - origin.0 - w / 2, i.center.1 - origin.1 - h / 2);
                    Named { name: i.name, role: i.kind, rect: Rect::new(x, y, w, h) }
                })
                .filter(|n| {
                    n.rect.x >= 0 && n.rect.y >= 0 && n.rect.x < frame.width as i32 && n.rect.y < frame.height as i32
                })
                .collect();
            let scene = sigma_vision::see(&image, lines, named).with_text_read(read);
            self.seen = Some((Instant::now(), scene, origin));
        }
        let (_, scene, origin) = self.seen.as_ref().expect("just looked");
        Ok((scene, *origin))
    }

    /// Answers a question about the screen ("read the screen", "where is the gear icon?").
    pub fn answer(&mut self, question: &Question) -> Result<String, String> {
        let (scene, _) = self.look_closely()?;
        Ok(match question {
            Question::Read => scene.read(),
            Question::Describe => scene.describe(),
            Question::Where(what) => scene.locate(what),
        })
    }

    /// Where on the desktop the thing `words` describe is: by the platform's name first,
    /// then by sight (text read on screen, or "the icon left of Save").
    fn locate_target(&mut self, words: &str) -> Result<(i32, i32), String> {
        if let Some(item) = self.screen.items().ok().and_then(|items| find_item(&items, words).cloned()) {
            // A reference such as "the icon left of Save" is not a name, even when an item
            // happens to contain those words.
            if Query::parse(words).is_none() || item.name.eq_ignore_ascii_case(words.trim()) {
                return Ok(item.center);
            }
        }
        let (scene, (ox, oy)) = self.look_closely()?;
        let found = scene.find(words)?;
        Ok((found.point.0 + ox, found.point.1 + oy))
    }

    /// Performs `action`. `None` when it is not a desktop action (another actuator's job);
    /// otherwise what was done, in plain words, or why not.
    /// A failed or unchecked action is `Err` or `Ok` as [`ActionReport::into_result`] says;
    /// [`Self::perform_checked`] tells them apart.
    pub fn execute(&mut self, action: &str) -> Option<Result<String, String>> {
        self.perform_checked(action).map(ActionReport::into_result)
    }

    /// Performs `action` and checks that it worked (see [`check`]). `None` when it is not a
    /// desktop action.
    pub fn perform_checked(&mut self, action: &str) -> Option<ActionReport> {
        let parsed = DesktopAction::parse(action)?;
        Some(match parsed {
            Err(e) => ActionReport::not_tried(format!("cannot perform {action}: {e}")),
            Ok(a) => self.perform(&a),
        })
    }

    fn perform(&mut self, action: &DesktopAction) -> ActionReport {
        match self.ready(action) {
            Ok((here, bounds)) => {
                let report = self.perform_and_check(action, here, bounds);
                self.last_action = Some(Instant::now());
                // What Sigma saw may have changed.
                self.seen = None;
                if let Ok(p) = self.input.cursor() {
                    self.placed = Some(p);
                }
                report
            }
            Err(e) => ActionReport::not_tried(e),
        }
    }

    /// The checks before any action: control on, the failsafe, the screen, the pace.
    fn ready(&mut self, action: &DesktopAction) -> Result<((i32, i32), Bounds), String> {
        if !self.control.is_on() {
            return Err("desktop control is off".into());
        }
        let bounds = self.screen.bounds()?;
        let here = self.input.cursor()?;
        if bounds.in_failsafe_corner(here) {
            self.stop();
            return Err("stopped: the mouse is in the top-left corner".into());
        }
        for p in points(action) {
            if !bounds.contains(p) {
                return Err(format!("({}, {}) is off the screen", p.0, p.1));
            }
        }
        if let Some(t) = self.last_action {
            if let Some(wait) = self.min_interval.checked_sub(t.elapsed()) {
                std::thread::sleep(wait);
            }
        }
        Ok((here, bounds))
    }

    fn run(&mut self, action: &DesktopAction, here: (i32, i32), bounds: Bounds) -> Result<(), String> {
        let input = &mut self.input;
        match action {
            DesktopAction::MoveTo { x, y } => {
                input.move_to(*x, *y)?;
                if self.moves.len() == MOVE_HISTORY {
                    self.moves.remove(0);
                }
                self.moves.push(here);
                Ok(())
            }
            DesktopAction::UndoMove => {
                let (x, y) = self.moves.pop().ok_or_else(|| format!("{UNDO_MOVE}: no move to undo"))?;
                input.move_to(x, y)
            }
            DesktopAction::Click { button, count, at } => {
                if let Some((x, y)) = at {
                    input.move_to(*x, *y)?;
                }
                for _ in 0..*count {
                    input.button(*button, Press::Click)?;
                }
                Ok(())
            }
            DesktopAction::Drag { from, to } => {
                input.move_to(from.0, from.1)?;
                input.button(MouseButton::Left, Press::Down)?;
                // In steps, so apps see a drag rather than a jump; the button always comes up.
                let steps = 8;
                let mut moved = Ok(());
                for i in 1..=steps {
                    let x = from.0 + (to.0 - from.0) * i / steps;
                    let y = from.1 + (to.1 - from.1) * i / steps;
                    moved = moved.and_then(|()| input.move_to(x, y));
                }
                let up = input.button(MouseButton::Left, Press::Up);
                moved.and(up)
            }
            DesktopAction::Scroll { dy } => input.scroll(*dy),
            DesktopAction::TypeText(text) => {
                let chars: Vec<char> = text.chars().collect();
                for chunk in chars.chunks(TYPE_CHUNK) {
                    if !self.control.is_on() {
                        return Err("stopped while typing".into());
                    }
                    input.text(&chunk.iter().collect::<String>())?;
                }
                Ok(())
            }
            DesktopAction::KeyChord(keys) => {
                // Hold all but the last key, tap the last, release in reverse: every key that
                // went down comes back up, even when a press fails.
                let (last, held) = keys.split_last().ok_or("no keys")?;
                let mut down = Vec::new();
                let mut result = Ok(());
                for k in held {
                    result = input.key(*k, Press::Down);
                    if result.is_err() {
                        break;
                    }
                    down.push(*k);
                }
                if result.is_ok() {
                    result = input.key(*last, Press::Click);
                }
                for k in down.into_iter().rev() {
                    let up = input.key(k, Press::Up);
                    result = result.and(up);
                }
                result
            }
            DesktopAction::ClickOn { button, count, name } => {
                let at = self.locate_target(name)?;
                if !bounds.contains(at) {
                    return Err(format!("\"{name}\" is off the screen"));
                }
                let input = &mut self.input;
                input.move_to(at.0, at.1)?;
                for _ in 0..*count {
                    input.button(*button, Press::Click)?;
                }
                Ok(())
            }
            DesktopAction::Close(name) => self.screen.close_window(name.as_deref()).map(|_| ()),
            DesktopAction::TypeIn { app, text } => {
                self.screen.focus_window(app)?;
                self.run(&DesktopAction::TypeText(text.clone()), here, bounds)
            }
            DesktopAction::KeyIn { app, keys } => {
                self.screen.focus_window(app)?;
                self.run(&DesktopAction::KeyChord(keys.clone()), here, bounds)
            }
            DesktopAction::Wait(ms) => {
                // In slices, so Stop still works while Sigma waits.
                let until = Instant::now() + Duration::from_millis(u64::from(*ms));
                while Instant::now() < until {
                    if !self.control.is_on() {
                        return Err("stopped while waiting".into());
                    }
                    std::thread::sleep(until.saturating_duration_since(Instant::now()).min(Duration::from_millis(50)));
                }
                Ok(())
            }
            DesktopAction::Open(name) => match self.item_on_screen(name, bounds) {
                // Something on screen by that name (a desktop icon, a folder in Explorer)
                // is double-clicked; otherwise the system's search finds it.
                Some(item) => self.open_with(OpenMethod::DoubleClick, name, Some(&item)),
                None => self.open_with(OpenMethod::Search, name, None),
            },
        }
    }

    /// The thing on screen called `name`, if it is there and on the screen.
    /// Something described by sight ("the second picture") counts too, found on the screen.
    fn item_on_screen(&mut self, name: &str, bounds: Bounds) -> Option<ScreenItem> {
        if Query::parse(name).is_some() {
            let center = self.locate_target(name).ok().filter(|p| bounds.contains(*p))?;
            return Some(ScreenItem { name: name.to_string(), kind: "item".into(), center, size: (0, 0) });
        }
        let items = self.screen.items().ok()?;
        find_item(&items, name).filter(|i| bounds.contains(i.center)).cloned()
    }

    /// Opens `name` one way: double-clicking `item`, or the system's search.
    fn open_with(&mut self, method: OpenMethod, name: &str, item: Option<&ScreenItem>) -> Result<(), String> {
        let input = &mut self.input;
        if let (OpenMethod::DoubleClick, Some(item)) = (method, item) {
            input.move_to(item.center.0, item.center.1)?;
            input.button(MouseButton::Left, Press::Click)?;
            return input.button(MouseButton::Left, Press::Click);
        }
        // The system's search: Start on Windows, Spotlight (cmd+space) on macOS, the
        // activities overview on Linux. Then the name, then Enter on the best match.
        if cfg!(target_os = "macos") {
            input.key(Key::Meta, Press::Down)?;
            let space = input.key(Key::Space, Press::Click);
            input.key(Key::Meta, Press::Up)?;
            space?;
        } else {
            input.key(Key::Meta, Press::Click)?;
        }
        std::thread::sleep(self.timing.search);
        if !self.control.is_on() {
            return Err("stopped while opening".into());
        }
        self.input.text(name)?;
        std::thread::sleep(self.timing.search);
        if !self.control.is_on() {
            return Err("stopped while opening".into());
        }
        self.input.key(Key::Enter, Press::Click)
    }

    /// Looks at the screen. `None` while perception is off.
    pub fn observe(&mut self) -> Option<Result<Observation, String>> {
        if !self.perception {
            return None;
        }
        Some(self.look())
    }

    fn look(&mut self) -> Result<Observation, String> {
        let frame = self.screen.capture()?;
        let thumb = thumbnail(&frame)?;
        let changed = self.thumbnail.as_deref().map_or(0.0, |old| changed_share(old, &thumb));
        self.thumbnail = Some(thumb);
        let mut evidence = vec![(SCREEN_CHANGED.to_string(), usize::from(changed > CHANGED_SHARE))];
        let user_moved = match (self.placed, self.input.cursor()) {
            (Some((px, py)), Ok((x, y))) => (x - px).abs() > 3 || (y - py).abs() > 3,
            _ => false,
        };
        evidence.push((USER_MOVED_MOUSE.to_string(), usize::from(user_moved)));
        let app = self.screen.focused_app().map(|a| app_predicate(&a)).filter(|p| p.len() > APP_PREFIX.len());
        if self.app != app {
            if let Some(old) = self.app.take() {
                evidence.push((old, 0));
            }
        }
        if let Some(a) = &app {
            evidence.push((a.clone(), 1));
        }
        self.app = app;
        // What is on the screen: which apps have windows, which is in front, unsaved changes,
        // the front window's buttons. A platform that can't list windows gives none of these.
        if let Ok(windows) = self.screen.windows() {
            let items = match self.screen.items() {
                Ok(items) => items,
                // A screen that names nothing: its buttons are what Sigma reads in frames.
                Err(_) => self.buttons_read(&frame),
            };
            let now = screen_facts(&windows, &items);
            for fact in &now {
                if self.known_facts.len() < MAX_SCREEN_FACTS {
                    self.known_facts.insert(fact.clone());
                }
            }
            evidence.extend(self.known_facts.iter().map(|f| (f.clone(), usize::from(now.contains(f)))));
        }
        Ok(Observation { evidence, changed, focused_app: self.focused_app(), width: frame.width, height: frame.height })
    }
}

impl DesktopControl {
    /// The buttons in `frame` as Sigma reads them, for a screen that names nothing: each
    /// framed box with text read inside it (see [`sigma_vision::layout`]). None without a text
    /// reader. The look is kept, so clicking one of them right after reads nothing again.
    fn buttons_read(&mut self, frame: &Frame) -> Vec<ScreenItem> {
        let Some(image) = sigma_vision::Image::new(frame.width, frame.height, &frame.rgba) else {
            return Vec::new();
        };
        let Some(reader) = self.text_reader() else { return Vec::new() };
        let lines = reader.read(&image).unwrap_or_default();
        let scene = sigma_vision::see(&image, lines, Vec::new()).with_text_read(true);
        let origin = self.screen.origin();
        let buttons = scene
            .elements
            .iter()
            .filter(|e| e.kind == Kind::Box)
            .filter_map(|e| {
                let name = e.text.clone()?;
                let (x, y) = e.center();
                Some(ScreenItem {
                    name,
                    kind: "button".into(),
                    center: (x + origin.0, y + origin.1),
                    size: (e.rect.w, e.rect.h),
                })
            })
            .collect();
        self.seen = Some((Instant::now(), scene, origin));
        buttons
    }
}

/// `name` as a screen fact's argument: lowercase letters and digits, anything else one `_`,
/// at most 32 characters ("Don't Save" is `don_t_save`). Empty when nothing is left.
pub fn fact_arg(name: &str) -> String {
    let mut out = String::new();
    for c in name.trim().trim_end_matches(".exe").trim_end_matches(".EXE").chars().flat_map(char::to_lowercase) {
        if c.is_alphanumeric() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
        if out.chars().count() >= 32 {
            break;
        }
    }
    out.trim_end_matches('_').to_string()
}

/// The app a window belongs to, as people name it: the last part of a title such as
/// `memo.txt - Notepad`, else the platform's name for the app.
pub fn window_app(w: &WindowInfo) -> String {
    let named = w.title.rsplit_once(" - ").map(|(_, app)| app.trim()).filter(|a| !a.is_empty());
    fact_arg(named.unwrap_or(&w.app))
}

/// Whether a window's title marks unsaved changes: `*memo.txt - Notepad`, `memo.txt* - Paint`,
/// `● memo.txt - Code`, `memo.txt (modified)`.
fn marks_unsaved(title: &str) -> bool {
    let t = title.trim();
    let document = t.rsplit_once(" - ").map_or(t, |(d, _)| d).trim();
    t.starts_with('*') || t.starts_with('●') || document.ends_with('*') || t.to_lowercase().contains("(modified)")
}

/// Whether a window's title names a document of its own (`memo.txt - Notepad`, not
/// `Untitled - Notepad` or a bare `Calculator`).
fn names_document(title: &str) -> bool {
    let Some((document, _)) = title.rsplit_once(" - ") else { return false };
    let d = document.trim().trim_start_matches(['*', '●']).trim().to_lowercase();
    !d.is_empty() && !d.starts_with("untitled") && !d.starts_with("new ") && d != "new"
}

/// The screen facts that `windows` (front first) and the front window's `items` show:
/// [`WINDOW`], [`FRONT`], [`EDITED`], [`SAVED`] and [`SHOWS`], each about one app or button.
pub fn screen_facts(windows: &[WindowInfo], items: &[ScreenItem]) -> std::collections::BTreeSet<String> {
    let mut facts = std::collections::BTreeSet::new();
    let fact = |p: &str, arg: &str| format!("{p}({arg})");
    let mut edited = std::collections::BTreeSet::new();
    for (k, w) in windows.iter().enumerate() {
        let app = window_app(w);
        if app.is_empty() {
            continue;
        }
        facts.insert(fact(WINDOW, &app));
        if k == 0 {
            facts.insert(fact(FRONT, &app));
        }
        if marks_unsaved(&w.title) {
            edited.insert(app.clone());
            facts.insert(fact(EDITED, &app));
        } else if names_document(&w.title) {
            facts.insert(fact(SAVED, &app));
        }
    }
    // One unsaved window of an app is enough for it not to be saved.
    facts.retain(|f| !edited.iter().any(|a| *f == fact(SAVED, a)));
    let buttons = items.iter().filter(|i| i.kind == "button").map(|i| fact_arg(&i.name)).filter(|b| !b.is_empty());
    for b in buttons.take(MAX_BUTTONS) {
        facts.insert(fact(SHOWS, &b));
    }
    facts
}

fn points(action: &DesktopAction) -> Vec<(i32, i32)> {
    match action {
        DesktopAction::MoveTo { x, y } => vec![(*x, *y)],
        DesktopAction::Click { at: Some(p), .. } => vec![*p],
        DesktopAction::Drag { from, to } => vec![*from, *to],
        _ => vec![],
    }
}

/// `desktop.app.<name>`: the app name in lowercase letters, digits and `_`, at most 48.
pub fn app_predicate(app: &str) -> String {
    let name = app.trim().trim_end_matches(".exe").trim_end_matches(".EXE");
    let mut out = String::from(APP_PREFIX);
    for c in name.chars().flat_map(char::to_lowercase).take(48) {
        out.push(if c.is_ascii_alphanumeric() { c } else { '_' });
    }
    out
}

/// The frame reduced to THUMB_W x THUMB_H gray levels (cell averages).
fn thumbnail(frame: &Frame) -> Result<Vec<u8>, String> {
    thumbnail_sized(frame, THUMB_W, THUMB_H)
}

/// The frame reduced to `tw` x `th` gray levels (cell averages).
fn thumbnail_sized(frame: &Frame, tw: usize, th: usize) -> Result<Vec<u8>, String> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w == 0 || h == 0 || frame.rgba.len() < w * h * 4 {
        return Err("empty screen capture".into());
    }
    let mut sums = vec![(0u64, 0u64); tw * th];
    // About four samples per cell each way are plenty for a thumbnail this small.
    let (step_x, step_y) = ((w / (tw * 4)).max(1), (h / (th * 4)).max(1));
    for y in (0..h).step_by(step_y) {
        let row = y * th / h * tw;
        for x in (0..w).step_by(step_x) {
            let i = (y * w + x) * 4;
            let [r, g, b] = [frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]].map(u64::from);
            let cell = &mut sums[row + x * tw / w];
            cell.0 += (r * 299 + g * 587 + b * 114) / 1000;
            cell.1 += 1;
        }
    }
    Ok(sums.into_iter().map(|(s, n)| s.checked_div(n).unwrap_or(0) as u8).collect())
}

fn changed_share(old: &[u8], new: &[u8]) -> f32 {
    let changed = old.iter().zip(new).filter(|(a, b)| a.abs_diff(**b) > CELL_DELTA).count();
    changed as f32 / new.len().max(1) as f32
}

#[cfg(test)]
mod tests;
