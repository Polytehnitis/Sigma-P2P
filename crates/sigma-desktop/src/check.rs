//! Checking that an action worked, and what to do when it did not.
//!
//! An action that reports no error has not necessarily done anything: the Start menu may not
//! have found the app, a window may be asking whether to save, a click may have landed on
//! nothing. So after each action Sigma looks for its effect:
//!
//! * **Open.** A new window has to appear (or one for that name come to the front). If none
//!   does, the other way is tried: the system's search after a double-click, a double-click
//!   on the thing on screen after the search. The way that worked is remembered for that name
//!   and tried first next time ([`DesktopControl::learned_open_methods`]).
//! * **Close.** The window has to go. If it is still there, Sigma asks it once more, unless a
//!   new window appeared (a "save changes?" question), which it leaves to the user.
//! * **Click on something by name.** Something on screen has to change (the screen, the
//!   windows, or what is on screen). If nothing does, it is pressed through the
//!   accessibility interface instead (Windows).
//! * **Move or click at a point.** The pointer has to be there; the move is retried once.
//!
//! Typing, keys, scrolling and plain clicks are not checked: they have no effect Sigma could
//! tell apart from the user's own. What could not be checked says so ([`Outcome::Unchecked`]),
//! and a failure is reported as a failure, in plain words.

use crate::{changed_share, thumbnail_sized, Bounds, DesktopControl, MouseButton, Press, WindowInfo};
use sigma_core::desktop::{DesktopAction, Key};
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// What came of an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Done, and its effect was seen.
    Worked,
    /// Done, but there was no way to see whether it had an effect.
    Unchecked,
    /// Done (or tried, in every way Sigma knows), and its effect was not seen.
    Failed,
    /// Not attempted: control was off, the failsafe tripped, the action was malformed.
    NotTried,
}

/// An action's outcome and what to tell the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionReport {
    pub outcome: Outcome,
    /// Plain words: what was done and what was seen, or why it did not work.
    pub message: String,
}

impl ActionReport {
    pub(crate) fn not_tried(message: impl Into<String>) -> Self {
        Self { outcome: Outcome::NotTried, message: message.into() }
    }

    fn worked(message: impl Into<String>) -> Self {
        Self { outcome: Outcome::Worked, message: message.into() }
    }

    fn unchecked(message: impl Into<String>) -> Self {
        Self { outcome: Outcome::Unchecked, message: message.into() }
    }

    fn failed(message: impl Into<String>) -> Self {
        Self { outcome: Outcome::Failed, message: message.into() }
    }

    /// `Ok` when it worked or could not be checked, `Err` when it failed or was not tried.
    pub fn into_result(self) -> Result<String, String> {
        match self.outcome {
            Outcome::Worked | Outcome::Unchecked => Ok(self.message),
            Outcome::Failed | Outcome::NotTried => Err(self.message),
        }
    }
}

/// How long checks wait for an action's effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckTiming {
    /// Between two looks.
    pub poll: Duration,
    /// For an app's window to appear (apps can be slow to start).
    pub open: Duration,
    /// For a window to go.
    pub close: Duration,
    /// For a click to change something.
    pub click: Duration,
    /// For the system's search to open, and then to find the name (`desktop.open`).
    pub search: Duration,
}

impl Default for CheckTiming {
    fn default() -> Self {
        Self {
            poll: Duration::from_millis(200),
            open: Duration::from_secs(8),
            close: Duration::from_secs(3),
            click: Duration::from_millis(1500),
            search: Duration::from_millis(400),
        }
    }
}

impl CheckTiming {
    /// No waiting at all (tests).
    pub fn instant() -> Self {
        Self {
            poll: Duration::ZERO,
            open: Duration::ZERO,
            close: Duration::ZERO,
            click: Duration::ZERO,
            search: Duration::ZERO,
        }
    }
}

/// A way to open something.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OpenMethod {
    /// Double-click the thing on screen by that name.
    DoubleClick,
    /// The system's search (Start, Spotlight, the activities overview).
    Search,
}

impl OpenMethod {
    pub fn name(self) -> &'static str {
        match self {
            OpenMethod::DoubleClick => "double_click",
            OpenMethod::Search => "search",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "double_click" => Some(OpenMethod::DoubleClick),
            "search" => Some(OpenMethod::Search),
            _ => None,
        }
    }

    fn words(self) -> &'static str {
        match self {
            OpenMethod::DoubleClick => "by double-clicking it on the screen",
            OpenMethod::Search => "through the system's search",
        }
    }
}

/// Names remembered with the way that opened them, at most.
const MAX_LEARNED: usize = 256;
/// A pointer this close to its target is there (pixels; scaled displays round).
const POINTER_SLACK: i32 = 2;
/// The finer thumbnail a click's effect is looked for in.
const CHECK_W: usize = 96;
const CHECK_H: usize = 54;

/// The windows' ids.
fn ids(windows: &[WindowInfo]) -> HashSet<u64> {
    windows.iter().map(|w| w.id).collect()
}

/// Whether `w` looks like it belongs to `name` ("notepad" and "Untitled - Notepad").
fn names_match(w: &WindowInfo, name: &str) -> bool {
    let want = name.trim().to_lowercase();
    let want = want.strip_suffix(".exe").unwrap_or(&want);
    if want.is_empty() {
        return false;
    }
    let (title, app) = (w.title.to_lowercase(), w.app.to_lowercase());
    title.contains(want) || app.contains(want) || (!app.is_empty() && want.contains(app.trim_end_matches(".exe")))
}

/// What opening `name` led to, comparing the windows `before` and `now`: a new window
/// (one for that name first), or a window for that name that came to the front.
fn opened<'a>(before: &[WindowInfo], now: &'a [WindowInfo], name: &str) -> Option<(&'a WindowInfo, bool)> {
    let old = ids(before);
    let new: Vec<&WindowInfo> = now.iter().filter(|w| !old.contains(&w.id)).collect();
    if let Some(w) = new.iter().find(|w| names_match(w, name)).or(new.first()) {
        return Some((w, true));
    }
    let front = now.first()?;
    let was_front = before.first().is_some_and(|b| b.id == front.id);
    (names_match(front, name) && !was_front).then_some((front, false))
}

impl DesktopControl {
    /// How each name was last opened successfully, for keeping across restarts.
    pub fn learned_open_methods(&self) -> Vec<(String, OpenMethod)> {
        self.open_methods.iter().map(|(n, m)| (n.clone(), *m)).collect()
    }

    /// Restores what [`Self::learned_open_methods`] returned.
    pub fn set_learned_open_methods(&mut self, learned: impl IntoIterator<Item = (String, OpenMethod)>) {
        self.open_methods = learned.into_iter().map(|(n, m)| (n.trim().to_lowercase(), m)).take(MAX_LEARNED).collect();
    }

    fn learn_open_method(&mut self, name: &str, method: OpenMethod) {
        let key = name.trim().to_lowercase();
        if self.open_methods.len() >= MAX_LEARNED && !self.open_methods.contains_key(&key) {
            return;
        }
        self.open_methods.insert(key, method);
    }

    /// Waits up to `timeout` (looking every `poll`) for `found` to give something.
    fn wait_for<T>(&mut self, timeout: Duration, mut found: impl FnMut(&mut Self) -> Option<T>) -> Option<T> {
        let start = Instant::now();
        loop {
            if let Some(t) = found(self) {
                return Some(t);
            }
            if start.elapsed() >= timeout || !self.control.is_on() {
                return None;
            }
            std::thread::sleep(self.timing.poll);
        }
    }

    pub(crate) fn perform_and_check(
        &mut self,
        action: &DesktopAction,
        here: (i32, i32),
        bounds: Bounds,
    ) -> ActionReport {
        let done = action.describe();
        let report = match action {
            DesktopAction::Open(name) => self.open_checked(name, bounds),
            DesktopAction::Close(name) => self.close_checked(name.as_deref()),
            DesktopAction::ClickOn { button, count, name } => self.click_on_checked(*button, *count, name, bounds),
            DesktopAction::TypeIn { app, .. } | DesktopAction::KeyIn { app, .. } => {
                self.in_window_checked(action, app, here, bounds)
            }
            _ => match self.run(action, here, bounds) {
                Err(e) => ActionReport::failed(e),
                Ok(()) => self.check_pointer(action, &done),
            },
        };
        if !self.control.is_on() && report.outcome != Outcome::Worked && !report.message.starts_with("stopped") {
            return ActionReport::failed(format!("stopped: {}", report.message));
        }
        report
    }

    /// A move or a click at a point: the pointer has to be there. A move that fell short is
    /// made again once; a pointer still elsewhere is reported, not hidden.
    /// Types or presses keys in `app`'s window: brought to the front first, and checked to be
    /// in front before anything is typed, so nothing goes to another window.
    fn in_window_checked(
        &mut self,
        action: &DesktopAction,
        app: &str,
        here: (i32, i32),
        bounds: Bounds,
    ) -> ActionReport {
        let done = action.describe();
        if let Err(e) = self.screen.focus_window(app) {
            return ActionReport::failed(format!("I couldn't {done}: {e}"));
        }
        if let Ok(windows) = self.screen.windows() {
            if !windows.first().is_some_and(|w| names_match(w, app)) {
                let front = windows.first().map_or("nothing".to_string(), |w| format!("\"{}\"", w.title));
                return ActionReport::failed(format!("I couldn't {done}: {front} stayed in front, so I typed nothing"));
            }
        }
        let inner = match action {
            DesktopAction::TypeIn { text, .. } => DesktopAction::TypeText(text.clone()),
            DesktopAction::KeyIn { keys, .. } => DesktopAction::KeyChord(keys.clone()),
            other => other.clone(),
        };
        match self.run(&inner, here, bounds) {
            Ok(()) => ActionReport::unchecked(done),
            Err(e) => ActionReport::failed(e),
        }
    }

    fn check_pointer(&mut self, action: &DesktopAction, done: &str) -> ActionReport {
        let target = match action {
            DesktopAction::MoveTo { x, y } | DesktopAction::Click { at: Some((x, y)), .. } => (*x, *y),
            DesktopAction::Drag { to, .. } => *to,
            _ => return ActionReport::unchecked(done),
        };
        let near = |p: (i32, i32)| (p.0 - target.0).abs() <= POINTER_SLACK && (p.1 - target.1).abs() <= POINTER_SLACK;
        let Ok(at) = self.input.cursor() else { return ActionReport::unchecked(done) };
        if near(at) {
            return ActionReport::worked(done);
        }
        if matches!(action, DesktopAction::MoveTo { .. }) && self.input.move_to(target.0, target.1).is_ok() {
            if let Ok(again) = self.input.cursor() {
                if near(again) {
                    return ActionReport::worked(format!("{done} (it took a second try)"));
                }
            }
        }
        let at = self.input.cursor().unwrap_or(at);
        ActionReport::failed(format!("I tried to {done}, but the pointer ended up at ({}, {}) instead", at.0, at.1))
    }

    fn open_checked(&mut self, name: &str, bounds: Bounds) -> ActionReport {
        let done = format!("open \"{name}\"");
        let before = self.screen.windows().ok();
        let item = self.item_on_screen(name, bounds);
        let mut methods = vec![];
        if item.is_some() {
            methods.push(OpenMethod::DoubleClick);
        }
        methods.push(OpenMethod::Search);
        if let Some(learned) = self.open_methods.get(&name.trim().to_lowercase()).copied() {
            methods.sort_by_key(|m| *m != learned);
        }
        let Some(before) = before else {
            // No window list here: open the usual way and say it was not checked.
            let first = methods[0];
            return match self.open_with(first, name, item.as_ref()) {
                Ok(()) => ActionReport::unchecked(format!("{done} (I couldn't check that it opened)")),
                Err(e) => ActionReport::failed(e),
            };
        };
        let mut tried = Vec::new();
        for (k, method) in methods.iter().copied().enumerate() {
            if k > 0 && !self.control.is_on() {
                break;
            }
            if let Err(e) = self.open_with(method, name, item.as_ref()) {
                tried.push(format!("{} ({e})", method.words()));
                continue;
            }
            let timeout = self.timing.open;
            let seen = self.wait_for(timeout, |c| {
                let now = c.screen.windows().ok()?;
                opened(&before, &now, name).map(|(w, new)| (w.title.clone(), new))
            });
            match seen {
                Some((title, new)) => {
                    self.learn_open_method(name, method);
                    let what = if title.trim().is_empty() { "its window".to_string() } else { format!("\"{title}\"") };
                    let mut m = if new {
                        format!("opened \"{name}\": I can see {what} open")
                    } else {
                        format!("\"{name}\" was already open, and {what} is in front now")
                    };
                    if k > 0 {
                        m += &format!(" (the first way didn't work, so I opened it {})", method.words());
                    }
                    return ActionReport::worked(m);
                }
                None => {
                    tried.push(method.words().to_string());
                    // A search box left open would catch what the user types next.
                    if method == OpenMethod::Search && self.control.is_on() {
                        let _ = self.input.key(Key::Escape, Press::Click);
                    }
                }
            }
        }
        ActionReport::failed(format!("I tried to {done} {}, but no window for it appeared", tried.join(" and then ")))
    }

    fn close_checked(&mut self, name: Option<&str>) -> ActionReport {
        let before = self.screen.windows().ok();
        let title = match self.screen.close_window(name) {
            Ok(t) => t,
            Err(e) => return ActionReport::failed(e),
        };
        let label = if title.trim().is_empty() { name.unwrap_or("the window").to_string() } else { title.clone() };
        let Some(before) = before else {
            return ActionReport::unchecked(format!("asked \"{label}\" to close (I couldn't check that it did)"));
        };
        let targets: HashSet<u64> = before.iter().filter(|w| w.title == title).map(|w| w.id).collect();
        if targets.is_empty() {
            return ActionReport::unchecked(format!("asked \"{label}\" to close (I couldn't check that it did)"));
        }
        let old = ids(&before);
        for attempt in 0..2 {
            let timeout = self.timing.close;
            let gone = self.wait_for(timeout, |c| {
                let now = c.screen.windows().ok()?;
                (!now.iter().any(|w| targets.contains(&w.id))).then_some(())
            });
            if gone.is_some() {
                let again = if attempt > 0 { " (it took a second try)" } else { "" };
                return ActionReport::worked(format!("closed \"{label}\": its window is gone{again}"));
            }
            let now = self.screen.windows().unwrap_or_default();
            if let Some(question) = now.iter().find(|w| !old.contains(&w.id)) {
                return ActionReport::failed(format!(
                    "\"{label}\" is still open: it is asking something (\"{}\"), probably whether to save \
                     your changes, so I left that for you to answer",
                    question.title
                ));
            }
            if attempt == 0 && self.control.is_on() && self.screen.close_window(Some(&title)).is_err() {
                break;
            }
        }
        ActionReport::failed(format!(
            "I asked \"{label}\" to close, but it is still open. It may be asking whether to save your changes, \
             so I left it for you"
        ))
    }

    /// A small picture of the screen, to see whether a click changed it.
    fn glance(&mut self) -> Option<Vec<u8>> {
        thumbnail_sized(&self.screen.capture().ok()?, CHECK_W, CHECK_H).ok()
    }

    fn click_on_checked(&mut self, button: MouseButton, count: u8, name: &str, bounds: Bounds) -> ActionReport {
        let what = DesktopAction::ClickOn { button, count, name: name.to_string() }.describe();
        // By name, else by sight (text read on screen, "the icon left of Save").
        let at = match self.locate_target(name) {
            Ok(p) => p,
            Err(e) => return ActionReport::failed(e),
        };
        if !bounds.contains(at) {
            return ActionReport::failed(format!("\"{name}\" is off the screen"));
        }
        let items = self.screen.items().unwrap_or_default();
        if let Err(e) = self.input.move_to(at.0, at.1) {
            return ActionReport::failed(e);
        }
        // Looked at after the pointer is over it, so a hover highlight is not taken for the
        // click's effect.
        std::thread::sleep(self.timing.poll);
        let picture = self.glance();
        let windows = self.screen.windows().ok();
        let names: Vec<String> = items.iter().map(|i| i.name.clone()).collect();
        if picture.is_none() && windows.is_none() {
            return match self.click_times(button, count) {
                Ok(()) => ActionReport::unchecked(format!("{what} (I couldn't check what it did)")),
                Err(e) => ActionReport::failed(e),
            };
        }
        if let Err(e) = self.click_times(button, count) {
            return ActionReport::failed(e);
        }
        if self.changed_since(picture.as_deref(), windows.as_deref(), &names) {
            return ActionReport::worked(what);
        }
        // Nothing changed: press it another way, where the platform has one.
        if button == MouseButton::Left
            && self.control.is_on()
            && self.screen.invoke(name).is_ok()
            && self.changed_since(picture.as_deref(), windows.as_deref(), &names)
        {
            return ActionReport::worked(format!(
                "{what} (the click did nothing, so I pressed it through Windows' accessibility interface)"
            ));
        }
        ActionReport::failed(format!("I tried to {what}, but nothing on the screen changed, so it didn't seem to work"))
    }

    fn click_times(&mut self, button: MouseButton, count: u8) -> Result<(), String> {
        for _ in 0..count {
            self.input.button(button, Press::Click)?;
        }
        Ok(())
    }

    /// Whether the screen, the windows or the named things on screen differ from before,
    /// within the click wait.
    fn changed_since(&mut self, picture: Option<&[u8]>, windows: Option<&[WindowInfo]>, names: &[String]) -> bool {
        let timeout = self.timing.click;
        let seen = self.wait_for(timeout, |c| {
            if let (Some(old), Some(new)) = (picture, c.glance()) {
                if changed_share(old, &new) > 0.0 {
                    return Some(());
                }
            }
            if let (Some(old), Ok(new)) = (windows, c.screen.windows()) {
                if ids(old) != ids(&new) || old.first().map(|w| w.id) != new.first().map(|w| w.id) {
                    return Some(());
                }
            }
            None
        });
        seen.is_some() || self.screen.items().is_ok_and(|now| now.iter().map(|i| &i.name).ne(names.iter()))
    }
}
