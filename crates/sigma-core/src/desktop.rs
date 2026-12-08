//! Desktop actions: keyboard and mouse commands the engine can select like any other action.
//!
//! A desktop action is an action name in the `desktop.` namespace, with its arguments in
//! parentheses, for example `desktop.click(640,360)` or `desktop.key(ctrl+s)`. The engine
//! treats it as a plain action name; this module only gives it meaning:
//!
//! * [`DesktopAction::parse`] reads a name into a command an actuator can perform.
//! * Safety is built in and cannot be relaxed by an [`ActionManifest`](crate::ActionManifest):
//!   only moving the pointer and scrolling run without the user's confirmation, and both
//!   can be undone. Every click, drag, key press and typed text waits for confirmation,
//!   each time. A name in the namespace that does not parse also waits (and an actuator
//!   refuses it), so a malformed action can never slip through unconfirmed.
//!
//! Undoing a move enters [`UNDO_MOVE`] into the motor buffer: the actuator, which knows
//! where the pointer was, puts it back.

use std::fmt;

/// The namespace every desktop action name starts with.
pub const PREFIX: &str = "desktop.";
/// The reverse of a pointer move: the actuator returns the pointer to where it was before.
pub const UNDO_MOVE: &str = "desktop.undo_move";
/// Longest text one `desktop.type(...)` may carry (characters).
pub const MAX_TEXT: usize = 256;
/// Most keys one `desktop.key(...)` chord may hold.
pub const MAX_CHORD: usize = 4;
/// Longest app name one `desktop.open(...)` may carry (characters).
pub const MAX_APP_NAME: usize = 64;
/// Lines one spoken "scroll down" scrolls when it says no number.
pub const SPOKEN_SCROLL: i32 = 5;
/// Largest scroll, in lines, of one action.
pub const MAX_SCROLL: i32 = 50;
/// Coordinates are clamped to this range before they reach the actuator.
pub const MAX_COORD: i32 = 32_767;
/// Longest pause one `desktop.wait(ms)` may hold (milliseconds).
pub const MAX_WAIT_MS: u32 = 30_000;

/// A pointer button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// A key the actuator can press. Letters, digits and punctuation are [`Key::Char`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Ctrl,
    Shift,
    Alt,
    /// The Windows key, Command on macOS, Super on Linux.
    Meta,
    Enter,
    Tab,
    Escape,
    Backspace,
    Delete,
    Space,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    PageUp,
    PageDown,
    /// F1 to F12.
    F(u8),
    Char(char),
}

const NAMED_KEYS: &[(&str, Key)] = &[
    ("ctrl", Key::Ctrl),
    ("control", Key::Ctrl),
    ("shift", Key::Shift),
    ("alt", Key::Alt),
    ("option", Key::Alt),
    ("meta", Key::Meta),
    ("win", Key::Meta),
    ("cmd", Key::Meta),
    ("super", Key::Meta),
    ("enter", Key::Enter),
    ("return", Key::Enter),
    ("tab", Key::Tab),
    ("esc", Key::Escape),
    ("escape", Key::Escape),
    ("backspace", Key::Backspace),
    ("delete", Key::Delete),
    ("del", Key::Delete),
    ("space", Key::Space),
    ("up", Key::Up),
    ("down", Key::Down),
    ("left", Key::Left),
    ("right", Key::Right),
    ("home", Key::Home),
    ("end", Key::End),
    ("pageup", Key::PageUp),
    ("pagedown", Key::PageDown),
    ("plus", Key::Char('+')),
    ("comma", Key::Char(',')),
];

impl Key {
    pub fn parse(s: &str) -> Option<Key> {
        let lower = s.trim().to_ascii_lowercase();
        if let Some((_, k)) = NAMED_KEYS.iter().find(|(n, _)| *n == lower) {
            return Some(*k);
        }
        if let Some(n) = lower.strip_prefix('f').and_then(|n| n.parse::<u8>().ok()) {
            return (1..=12).contains(&n).then_some(Key::F(n));
        }
        let mut chars = lower.chars();
        match (chars.next(), chars.next()) {
            (Some(c), None) if !c.is_control() && !c.is_whitespace() => Some(Key::Char(c)),
            _ => None,
        }
    }

    pub fn is_modifier(self) -> bool {
        matches!(self, Key::Ctrl | Key::Shift | Key::Alt | Key::Meta)
    }

    fn name(self) -> String {
        match self {
            Key::F(n) => format!("f{n}"),
            Key::Char('+') => "plus".into(),
            Key::Char(',') => "comma".into(),
            Key::Char(c) => c.to_string(),
            k => NAMED_KEYS.iter().find(|(_, v)| *v == k).map(|(n, _)| n.to_string()).expect("every key is named"),
        }
    }
}

/// One keyboard or mouse command. Coordinates are absolute screen pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DesktopAction {
    MoveTo {
        x: i32,
        y: i32,
    },
    /// Returns the pointer to where it was before the last move (the reverse of a move).
    UndoMove,
    /// Clicks `count` times (1 or 2) at `at`, or where the pointer is.
    Click {
        button: MouseButton,
        count: u8,
        at: Option<(i32, i32)>,
    },
    Drag {
        from: (i32, i32),
        to: (i32, i32),
    },
    /// Lines; positive scrolls down.
    Scroll {
        dy: i32,
    },
    TypeText(String),
    /// Presses the keys together (modifiers first) and releases them in reverse order.
    KeyChord(Vec<Key>),
    /// Brings the window of `app` to the front, then types `text` into it: the text goes
    /// where it is meant to, even if something else had the focus. Named after the app, so
    /// what it does is learned about that app (and carries over to others, see
    /// [`crate::lifted`]), not about whatever happened to be in front.
    TypeIn {
        app: String,
        text: String,
    },
    /// Brings the window of `app` to the front, then presses the keys (`ctrl+s` in Notepad).
    KeyIn {
        app: String,
        keys: Vec<Key>,
    },
    /// Clicks `count` times on the thing on screen called `name` (a desktop icon, a folder
    /// in Explorer, a button), found by its name (see `sigma_desktop`'s screen reading).
    ClickOn {
        button: MouseButton,
        count: u8,
        name: String,
    },
    /// Closes a window: the one called `name` (its title or app, "Notepad"), or with no
    /// name the front window (Sigma's own never).
    Close(Option<String>),
    /// Opens an app (or file, or setting) by name: what is on screen by that name is
    /// double-clicked, otherwise the system's search is used: the Start
    /// menu on Windows, Spotlight on macOS, the activities search on Linux.
    Open(String),
    /// Waits this many milliseconds before the next action (an app opening, a page
    /// loading). Learned skills put it between their steps.
    Wait(u32),
}

impl DesktopAction {
    /// `None`: not a desktop action. `Some(Err)`: in the namespace but malformed.
    pub fn parse(action: &str) -> Option<Result<DesktopAction, &'static str>> {
        let rest = action.strip_prefix(PREFIX)?;
        Some(Self::parse_rest(rest))
    }

    fn parse_rest(rest: &str) -> Result<DesktopAction, &'static str> {
        if rest == "undo_move" {
            return Ok(DesktopAction::UndoMove);
        }
        let (verb, args) = match rest.find('(') {
            Some(i) => {
                let args = rest[i + 1..].strip_suffix(')').ok_or("missing closing parenthesis")?;
                (&rest[..i], Some(args))
            }
            None => (rest, None),
        };
        let point = |args: Option<&str>| -> Result<Option<(i32, i32)>, &'static str> {
            match args.map(str::trim) {
                None | Some("") => Ok(None),
                Some(a) => match numbers(a)?.as_slice() {
                    [x, y] => Ok(Some((*x, *y))),
                    _ => Err("expected x,y"),
                },
            }
        };
        let click = |button, count| Ok(DesktopAction::Click { button, count, at: point(args)? });
        let name = |args: Option<&str>| -> Result<String, &'static str> {
            let name = args.ok_or("needs a name")?.trim();
            let n = name.chars().count();
            if n == 0 || n > MAX_APP_NAME {
                return Err("name empty or too long");
            }
            if name.chars().any(|c| c.is_control() || c == '(' || c == ')') {
                return Err("name has control characters or parentheses");
            }
            Ok(name.to_string())
        };
        let click_on = |button, count| Ok(DesktopAction::ClickOn { button, count, name: name(args)? });
        let text = |args: Option<&str>| -> Result<DesktopAction, &'static str> {
            let text = args.ok_or("type needs text")?;
            let n = text.chars().count();
            if n == 0 || n > MAX_TEXT {
                return Err("text empty or too long");
            }
            if text.chars().any(|c| c.is_control() && c != '\n' && c != '\t') {
                return Err("text has control characters");
            }
            Ok(DesktopAction::TypeText(text.to_string()))
        };
        let chord = |chord: &str| -> Result<Vec<Key>, &'static str> {
            let keys = chord.split('+').map(|k| Key::parse(k).ok_or("unknown key")).collect::<Result<Vec<_>, _>>()?;
            if keys.is_empty() || keys.len() > MAX_CHORD {
                return Err("too many keys");
            }
            Ok(keys)
        };
        match verb {
            "move" => {
                let (x, y) = point(args)?.ok_or("move needs x,y")?;
                Ok(DesktopAction::MoveTo { x, y })
            }
            "click" => click(MouseButton::Left, 1),
            "double_click" => click(MouseButton::Left, 2),
            "right_click" => click(MouseButton::Right, 1),
            "middle_click" => click(MouseButton::Middle, 1),
            "click_on" => click_on(MouseButton::Left, 1),
            "double_click_on" => click_on(MouseButton::Left, 2),
            "right_click_on" => click_on(MouseButton::Right, 1),
            "drag" => match numbers(args.ok_or("drag needs x1,y1,x2,y2")?)?.as_slice() {
                [x1, y1, x2, y2] => Ok(DesktopAction::Drag { from: (*x1, *y1), to: (*x2, *y2) }),
                _ => Err("expected x1,y1,x2,y2"),
            },
            "scroll" => match numbers(args.ok_or("scroll needs a line count")?)?.as_slice() {
                [dy] if *dy != 0 && dy.abs() <= MAX_SCROLL => Ok(DesktopAction::Scroll { dy: *dy }),
                [_] => Err("scroll lines out of range"),
                _ => Err("expected one line count"),
            },
            "type" => text(args),
            "open" => Ok(DesktopAction::Open(name(args)?)),
            "wait" => match numbers(args.ok_or("wait needs milliseconds")?)?.as_slice() {
                [ms] if *ms > 0 && *ms as u32 <= MAX_WAIT_MS => Ok(DesktopAction::Wait(*ms as u32)),
                [_] => Err("wait out of range"),
                _ => Err("expected one number of milliseconds"),
            },
            "close" if args.is_none() => Ok(DesktopAction::Close(None)),
            "close" => Ok(DesktopAction::Close(Some(name(args)?))),
            "key" => Ok(DesktopAction::KeyChord(chord(args.ok_or("key needs a key")?)?)),
            "type_in" | "key_in" => {
                let (app, rest) = args.and_then(|a| a.split_once(',')).ok_or("needs an app, then what to do in it")?;
                let app = name(Some(app))?;
                if verb == "key_in" {
                    return Ok(DesktopAction::KeyIn { app, keys: chord(rest)? });
                }
                match text(Some(rest))? {
                    DesktopAction::TypeText(text) => Ok(DesktopAction::TypeIn { app, text }),
                    _ => unreachable!("text gives typed text"),
                }
            }
            _ => Err("unknown desktop action"),
        }
    }

    /// Whether the user must confirm this command every time. Only pointer moves and
    /// scrolling run on their own: they change nothing that cannot be put back.
    pub fn needs_confirmation(&self) -> bool {
        !matches!(
            self,
            DesktopAction::MoveTo { .. }
                | DesktopAction::UndoMove
                | DesktopAction::Scroll { .. }
                | DesktopAction::Wait(_)
        )
    }

    /// The action that undoes this one, if any.
    pub fn reverse(&self) -> Option<String> {
        match self {
            DesktopAction::MoveTo { .. } => Some(UNDO_MOVE.into()),
            DesktopAction::Scroll { dy } => Some(DesktopAction::Scroll { dy: -dy }.to_string()),
            _ => None,
        }
    }

    /// Plain words, for the user's confirmation prompt.
    pub fn describe(&self) -> String {
        let at = |p: &Option<(i32, i32)>| p.map_or(String::new(), |(x, y)| format!(" at ({x}, {y})"));
        match self {
            DesktopAction::MoveTo { x, y } => format!("move the mouse to ({x}, {y})"),
            DesktopAction::UndoMove => "move the mouse back".into(),
            DesktopAction::Click { button, count, at: p } => {
                let what = match (button, count) {
                    (MouseButton::Left, 2) => "double-click",
                    (MouseButton::Left, _) => "click",
                    (MouseButton::Right, _) => "right-click",
                    (MouseButton::Middle, _) => "middle-click",
                };
                format!("{what}{}", at(p))
            }
            DesktopAction::Drag { from, to } => {
                format!("drag from ({}, {}) to ({}, {})", from.0, from.1, to.0, to.1)
            }
            DesktopAction::Scroll { dy } if *dy > 0 => format!("scroll down {dy} line(s)"),
            DesktopAction::Scroll { dy } => format!("scroll up {} line(s)", -dy),
            DesktopAction::TypeText(t) => format!("type \"{t}\""),
            DesktopAction::KeyChord(keys) => format!("press {}", chord_name(keys)),
            DesktopAction::TypeIn { app, text } => format!("type \"{text}\" in {app}"),
            DesktopAction::KeyIn { app, keys } => format!("press {} in {app}", chord_name(keys)),
            DesktopAction::ClickOn { button, count, name } => {
                let what = match (button, count) {
                    (MouseButton::Left, 2) => "double-click",
                    (MouseButton::Left, _) => "click",
                    (MouseButton::Right, _) => "right-click",
                    (MouseButton::Middle, _) => "middle-click",
                };
                format!("{what} \"{name}\"")
            }
            DesktopAction::Open(name) => format!("open \"{name}\""),
            DesktopAction::Close(None) => "close the front window".into(),
            DesktopAction::Close(Some(name)) => format!("close \"{name}\""),
            DesktopAction::Wait(ms) if ms % 1000 == 0 => {
                let s = ms / 1000;
                format!("wait {s} second{}", if s == 1 { "" } else { "s" })
            }
            DesktopAction::Wait(ms) => format!("wait {:.1} seconds", *ms as f32 / 1000.0),
        }
    }
}

/// The canonical action name; parsing it gives the same command back.
impl fmt::Display for DesktopAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pt = |p: &Option<(i32, i32)>| p.map_or(String::new(), |(x, y)| format!("({x},{y})"));
        match self {
            DesktopAction::MoveTo { x, y } => write!(f, "{PREFIX}move({x},{y})"),
            DesktopAction::UndoMove => f.write_str(UNDO_MOVE),
            DesktopAction::Click { button, count, at } => {
                let verb = match (button, count) {
                    (MouseButton::Left, 2) => "double_click",
                    (MouseButton::Left, _) => "click",
                    (MouseButton::Right, _) => "right_click",
                    (MouseButton::Middle, _) => "middle_click",
                };
                write!(f, "{PREFIX}{verb}{}", pt(at))
            }
            DesktopAction::Drag { from, to } => write!(f, "{PREFIX}drag({},{},{},{})", from.0, from.1, to.0, to.1),
            DesktopAction::Scroll { dy } => write!(f, "{PREFIX}scroll({dy})"),
            DesktopAction::TypeText(t) => write!(f, "{PREFIX}type({t})"),
            DesktopAction::KeyChord(keys) => write!(f, "{PREFIX}key({})", chord_name(keys)),
            DesktopAction::TypeIn { app, text } => write!(f, "{PREFIX}type_in({app},{text})"),
            DesktopAction::KeyIn { app, keys } => write!(f, "{PREFIX}key_in({app},{})", chord_name(keys)),
            DesktopAction::ClickOn { button, count, name } => {
                let verb = match (button, count) {
                    (MouseButton::Left, 2) => "double_click_on",
                    (MouseButton::Right, _) => "right_click_on",
                    _ => "click_on",
                };
                write!(f, "{PREFIX}{verb}({name})")
            }
            DesktopAction::Open(name) => write!(f, "{PREFIX}open({name})"),
            DesktopAction::Close(None) => write!(f, "{PREFIX}close"),
            DesktopAction::Close(Some(name)) => write!(f, "{PREFIX}close({name})"),
            DesktopAction::Wait(ms) => write!(f, "{PREFIX}wait({ms})"),
        }
    }
}

/// `ctrl+s`: the keys' names joined by `+`.
fn chord_name(keys: &[Key]) -> String {
    keys.iter().map(|k| k.name()).collect::<Vec<_>>().join("+")
}

fn numbers(args: &str) -> Result<Vec<i32>, &'static str> {
    args.split(',')
        .map(|n| n.trim().parse::<i32>().map(|v| v.clamp(-MAX_COORD, MAX_COORD)).map_err(|_| "expected whole numbers"))
        .collect()
}

/// Whether `action` is in the desktop namespace.
pub fn is_desktop_action(action: &str) -> bool {
    action.starts_with(PREFIX)
}

/// Built-in confirmation rule for a desktop action: `None` when `action` is not one.
pub(crate) fn needs_confirmation(action: &str) -> Option<bool> {
    DesktopAction::parse(action).map(|a| a.map_or(true, |a| a.needs_confirmation()))
}

/// Built-in reverse of a desktop action.
pub(crate) fn reverse_of(action: &str) -> Option<String> {
    DesktopAction::parse(action)?.ok()?.reverse()
}

/// Words that describe something by sight rather than name it: where it is, which one,
/// its colour, or a kind that has no name ("the second picture").
const VISUAL_WORDS: [&str; 34] = [
    "left", "right", "above", "below", "under", "beneath", "next", "beside", "near", "first", "second", "third",
    "fourth", "fifth", "last", "top", "bottom", "middle", "corner", "red", "green", "blue", "yellow", "orange",
    "purple", "pink", "black", "white", "gray", "grey", "picture", "image", "photo", "number",
];

/// A spoken or typed desktop command, read into the action it asks for: "double click",
/// "right click", "click at 300 200", "press control s", "type hello world", "scroll down",
/// "open notepad". `None` when the words are not one. `text` is as said, so typed text keeps
/// its case.
///
/// A click with a target is a click on that thing: by name ("double click the Projects
/// folder") or by sight ("click the icon left of Save", "click the second picture"), which the
/// actuator resolves on the screen. Every command but scrolling still waits for
/// the user's confirmation (see [`DesktopAction::needs_confirmation`]), which shows what
/// will be done.
pub fn from_words(text: &str) -> Option<DesktopAction> {
    let text = text.trim().trim_end_matches(['.', '!', '?']).trim();
    // Politeness and the agent's name around the command.
    let mut rest = text;
    loop {
        // Found in the folded words, cut from the words as said (see `Folded`).
        let folded = crate::language::Folded::new(rest);
        let before = rest.len();
        for lead in ["please ", "sigma ", "sigma, ", "can you ", "could you ", "would you ", "now ", "then "] {
            if folded.as_str().starts_with(lead) {
                rest = folded.original_from(lead.len()).trim_start();
                break;
            }
        }
        if rest.len() == before {
            break;
        }
    }
    let mut rest = rest.to_string();
    for tail in [" please", " for me", " now"] {
        if let Some(head) = crate::web::strip_suffix_ci(&rest, tail).map(str::len) {
            rest.truncate(head);
        }
    }
    let words: Vec<String> = rest
        .split(|c: char| c.is_whitespace())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric() && c != '+').to_string())
        .collect();
    let w: Vec<&str> = words.iter().map(String::as_str).collect();
    let point = |args: &[&str]| -> Option<(i32, i32)> {
        let nums: Vec<i32> = args.iter().filter_map(|a| a.parse().ok()).collect();
        match nums.as_slice() {
            [x, y] => Some(((*x).clamp(0, MAX_COORD), (*y).clamp(0, MAX_COORD))),
            _ => None,
        }
    };
    // "double click the Projects folder": the words after the click name what to click.
    // "here", "it", "this" or nothing: where the pointer is.
    let click = |button, count, args: &[&str]| {
        if let Some(at) = point(args) {
            return Some(DesktopAction::Click { button, count, at: Some(at) });
        }
        // "the icon left of Save", "the second picture", "the red button at the top right":
        // a description by sight, kept as said for the actuator to resolve.
        if args.iter().any(|w| VISUAL_WORDS.contains(w)) {
            let said: Vec<&str> = rest.split_whitespace().skip(rest.split_whitespace().count() - args.len()).collect();
            let mut said = said.join(" ");
            for lead in ["on ", "at "] {
                if let Some(after) = crate::web::strip_prefix_ci(&said, lead) {
                    said = after.to_string();
                }
            }
            let said = said.replace(['(', ')'], "");
            let n = said.chars().count();
            return (n > 0 && n <= MAX_APP_NAME).then_some(DesktopAction::ClickOn { button, count, name: said });
        }
        let filler = ["on", "the", "my", "a", "an", "at", "of", "here", "it", "this", "that", "there", "please"];
        let kinds = ["folder", "icon", "button", "file", "item", "link", "tab", "shortcut", "app"];
        let mut target: Vec<&str> = args.iter().copied().filter(|w| !filler.contains(w)).collect();
        while target.last().is_some_and(|w| kinds.contains(w)) && target.len() > 1 {
            target.pop();
        }
        if target.len() == 1 && kinds.contains(&target[0]) {
            target.clear();
        }
        if target.is_empty() {
            return Some(DesktopAction::Click { button, count, at: None });
        }
        // The name as said, case kept: the same words in the original text.
        let said: Vec<&str> = rest
            .split_whitespace()
            .filter(|w| {
                let l = w.to_lowercase();
                let l = l.trim_matches(|c: char| !c.is_alphanumeric());
                target.contains(&l)
            })
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .collect();
        let name = if said.len() == target.len() { said.join(" ") } else { target.join(" ") };
        (name.chars().count() <= MAX_APP_NAME).then_some(DesktopAction::ClickOn { button, count, name })
    };
    match w.as_slice() {
        ["double", "click", args @ ..] | ["doubleclick", args @ ..] | ["double-click", args @ ..] => {
            click(MouseButton::Left, 2, args)
        }
        ["right", "click", args @ ..] | ["rightclick", args @ ..] | ["right-click", args @ ..] => {
            click(MouseButton::Right, 1, args)
        }
        ["middle", "click", args @ ..] => click(MouseButton::Middle, 1, args),
        ["left", "click", args @ ..] | ["click", args @ ..] => click(MouseButton::Left, 1, args),
        ["scroll", dir, args @ ..] if *dir == "up" || *dir == "down" => {
            let n = args.iter().find_map(|a| a.parse::<i32>().ok()).unwrap_or(SPOKEN_SCROLL).clamp(1, MAX_SCROLL);
            Some(DesktopAction::Scroll { dy: if *dir == "up" { -n } else { n } })
        }
        ["press", keys @ ..] | ["hit", keys @ ..] if !keys.is_empty() => {
            let keys: Vec<&str> = keys
                .iter()
                .flat_map(|k| k.split('+'))
                .filter(|k| !k.is_empty() && !["and", "the", "key", "keys", "button"].contains(k))
                .collect();
            let keys: Option<Vec<Key>> = keys.iter().map(|k| Key::parse(k)).collect();
            keys.filter(|k| !k.is_empty() && k.len() <= MAX_CHORD).map(DesktopAction::KeyChord)
        }
        ["type", ..] => {
            // The text as said, after the first word.
            let typed = rest.trim_start()[4..].trim();
            let n = typed.chars().count();
            (n > 0 && n <= MAX_TEXT && !typed.chars().any(char::is_control))
                .then(|| DesktopAction::TypeText(typed.to_string()))
        }
        // "wait 2 seconds", "wait a moment", "wait half a second".
        ["wait" | "pause", args @ ..] if !args.is_empty() => {
            let n = args.iter().find_map(|a| a.parse::<f32>().ok());
            let unit_ms = if args.iter().any(|a| a.starts_with("milli") || *a == "ms") {
                1.0
            } else if args.iter().any(|a| a.starts_with("min")) {
                60_000.0
            } else {
                1000.0
            };
            let ms = match (n, args) {
                (Some(n), _) => n * unit_ms,
                (None, ["half", "a", "second"]) => 500.0,
                (None, ["a", "moment" | "second" | "sec" | "bit"]) => 1000.0,
                (None, ["one", "second" | "sec"]) => 1000.0,
                (None, ["a", "few", "seconds" | "secs"]) => 3000.0,
                _ => return None,
            };
            let ms = ms.round();
            (ms >= 1.0 && ms <= MAX_WAIT_MS as f32).then_some(DesktopAction::Wait(ms as u32))
        }
        // "close Notepad", "quit Chrome", "close this window", "close it".
        ["close" | "quit" | "exit", what @ ..] => {
            let generic =
                ["this", "the", "that", "it", "window", "app", "application", "program", "current", "front", "my"];
            let said: Vec<&str> = rest
                .split_whitespace()
                .skip(1)
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '.'))
                .filter(|w| !w.is_empty() && !generic.contains(&w.to_lowercase().as_str()))
                .collect();
            if what.iter().all(|w| generic.contains(w)) || said.is_empty() {
                return Some(DesktopAction::Close(None));
            }
            let name = said.join(" ");
            (name.chars().count() <= MAX_APP_NAME).then_some(DesktopAction::Close(Some(name)))
        }
        ["open" | "launch", name @ ..] if !name.is_empty() => {
            let skip = ["the", "my", "a", "app", "program"];
            let wanted: Vec<&str> = name.iter().copied().filter(|w| !skip.contains(w)).collect();
            // The name as said, case kept ("Open the Projects folder" opens "Projects folder").
            let said: Vec<&str> = rest
                .split_whitespace()
                .skip(1)
                .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '.'))
                .filter(|w| !skip.contains(&w.to_lowercase().as_str()) && !w.is_empty())
                .collect();
            let name = if said.len() == wanted.len() { said.join(" ") } else { wanted.join(" ") };
            let n = name.chars().count();
            (n > 0 && n <= MAX_APP_NAME).then_some(DesktopAction::Open(name))
        }
        _ => None,
    }
}
