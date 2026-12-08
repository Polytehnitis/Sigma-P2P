//! Watching the user on Linux (X11). The RECORD extension shows the real mouse and keyboard
//! (as `xmacro` and screen recorders see them); AT-SPI names what was clicked and tells
//! whether typing goes into a password box.
//!
//! Input that a program made up through XTEST (Sigma's own actions included) is left out:
//! the request that makes it is recorded too, just before the input it makes.

use super::MAX_EVENTS;
use crate::atspi::{Atspi, Node};
use sigma_core::desktop::{Key, MouseButton};
use sigma_core::procedures::DemoEvent;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;
use x11rb::connection::{Connection, RequestConnection};
use x11rb::protocol::record::{self, ConnectionExt as _};
use x11rb::protocol::xkb::ConnectionExt as _;
use x11rb::protocol::xproto::{self, AtomEnum, ConnectionExt as _, Window};
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

/// A press that moved less than this many pixels is a click, not a drag.
const CLICK_SLOP: i32 = 6;
/// RECORD's reply categories.
const FROM_SERVER: u8 = 0;
const FROM_CLIENT: u8 = 1;
const END_OF_DATA: u8 = 5;
/// XTEST's request that makes up input.
const FAKE_INPUT: u8 = 2;
/// Made-up input remembered while its event is awaited, at most.
const MAX_FAKES: usize = 256;
/// XKB's name for the core keyboard.
const CORE_KEYBOARD: u16 = 0x100;

/// Only one recorder watches at a time.
static RUNNING: AtomicBool = AtomicBool::new(false);

#[derive(Debug, PartialEq)]
pub(crate) enum Raw {
    Down(MouseButton, i32, i32),
    Up(MouseButton, i32, i32, Instant),
    /// Wheel notches (positive scrolls down) at a point.
    Wheel(i32, i32, i32, Instant),
    KeyDown(u8, Instant),
    KeyUp(u8, Instant),
}

pub(crate) struct Recorder {
    ctrl: Arc<RustConnection>,
    context: u32,
    reader: Option<JoinHandle<()>>,
    worker: Option<JoinHandle<Vec<DemoEvent>>>,
}

fn x_err(e: impl std::fmt::Display) -> String {
    format!("I can't watch the keyboard and mouse: {e}")
}

impl Recorder {
    /// Starts watching. `with_made_up` keeps XTEST's input too (for tests, which have no
    /// real keyboard).
    pub(crate) fn start(with_made_up: bool) -> Result<Self, String> {
        if RUNNING.swap(true, Ordering::SeqCst) {
            return Err("I am already watching".into());
        }
        Self::start_running(with_made_up).inspect_err(|_| RUNNING.store(false, Ordering::SeqCst))
    }

    fn start_running(with_made_up: bool) -> Result<Self, String> {
        // RECORD needs two connections: one to control the recording, one it streams on.
        let (ctrl, _) = x11rb::connect(None)
            .map_err(|e| format!("cannot reach the X11 display (Wayland is not supported): {e}"))?;
        let (data, _) = x11rb::connect(None).map_err(x_err)?;
        if ctrl.extension_information(record::X11_EXTENSION_NAME).map_err(x_err)?.is_none() {
            return Err("this display does not let me watch the keyboard and mouse (no RECORD extension)".into());
        }
        ctrl.record_query_version(1, 13).map_err(x_err)?.reply().map_err(x_err)?;
        let xtest = ctrl.extension_information("XTEST").ok().flatten().map(|e| e.major_opcode);
        let empty = record::Range8 { first: 0, last: 0 };
        let no_ext = record::ExtRange { major: empty, minor: record::Range16 { first: 0, last: 0 } };
        let made_up = match xtest {
            Some(op) if !with_made_up => record::ExtRange {
                major: record::Range8 { first: op, last: op },
                minor: record::Range16 { first: FAKE_INPUT.into(), last: FAKE_INPUT.into() },
            },
            _ => no_ext,
        };
        let range = record::Range {
            core_requests: empty,
            core_replies: empty,
            ext_requests: made_up,
            ext_replies: no_ext,
            delivered_events: empty,
            device_events: record::Range8 { first: xproto::KEY_PRESS_EVENT, last: xproto::BUTTON_RELEASE_EVENT },
            errors: empty,
            client_started: false,
            client_died: false,
        };
        let context = ctrl.generate_id().map_err(x_err)?;
        ctrl.record_create_context(context, 0, &[record::CS::ALL_CLIENTS.into()], &[range])
            .map_err(x_err)?
            .check()
            .map_err(x_err)?;
        let keymap = Keymap::read(&ctrl).ok_or("I can't read the keyboard layout")?;
        let _ = ctrl.xkb_use_extension(1, 0).map(|c| c.reply());
        let ctrl = Arc::new(ctrl);
        let (tx, rx) = channel();
        let filter = xtest.filter(|_| !with_made_up);
        let reader = std::thread::spawn(move || read_record(data, context, filter, tx));
        let worker = {
            let ctrl = ctrl.clone();
            std::thread::spawn(move || to_events(&ctrl, keymap, rx))
        };
        Ok(Recorder { ctrl, context, reader: Some(reader), worker: Some(worker) })
    }

    pub(crate) fn finish(mut self) -> Vec<DemoEvent> {
        self.stop();
        self.worker.take().and_then(|w| w.join().ok()).unwrap_or_default()
    }

    fn stop(&mut self) {
        // Ending the recording ends the stream the reader is on; its channel then closes,
        // which ends the worker.
        let _ = self.ctrl.record_disable_context(self.context).map(|c| c.check());
        let _ = self.ctrl.sync();
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
        let _ = self.ctrl.record_free_context(self.context).map(|c| c.check());
        RUNNING.store(false, Ordering::SeqCst);
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if self.reader.is_some() {
            self.stop();
        }
    }
}

/// Reads the recording until it ends, sending the user's input on.
fn read_record(data: RustConnection, context: u32, xtest: Option<u8>, tx: Sender<Raw>) {
    let Ok(replies) = data.record_enable_context(context) else { return };
    let mut fakes = VecDeque::new();
    for reply in replies {
        let Ok(reply) = reply else { break };
        match reply.category {
            END_OF_DATA => break,
            FROM_CLIENT if !reply.client_swapped => {
                if let Some(op) = xtest {
                    note_made_up(&reply.data, op, &mut fakes);
                }
            }
            FROM_SERVER => {
                for raw in device_events(&reply.data, &mut fakes) {
                    if tx.send(raw).is_err() {
                        return;
                    }
                }
            }
            _ => {}
        }
    }
}

/// Remembers the input that XTEST requests in `data` will make: (event type, key or button).
pub(crate) fn note_made_up(mut data: &[u8], xtest: u8, fakes: &mut VecDeque<(u8, u8)>) {
    while data.len() >= 4 {
        let units = usize::from(u16::from_ne_bytes([data[2], data[3]]));
        // A big request gives its length after the header.
        let len = if units == 0 && data.len() >= 8 {
            u32::from_ne_bytes([data[4], data[5], data[6], data[7]]) as usize * 4
        } else {
            units * 4
        };
        if len < 4 || len > data.len() {
            return;
        }
        if data[0] == xtest && data[1] == FAKE_INPUT && len >= 8 {
            let kind = data[4];
            if (xproto::KEY_PRESS_EVENT..=xproto::BUTTON_RELEASE_EVENT).contains(&kind) {
                if fakes.len() == MAX_FAKES {
                    fakes.pop_front();
                }
                fakes.push_back((kind, data[5]));
            }
        }
        data = &data[len..];
    }
}

/// The user's input among the device events in `data`, made-up input (as `fakes` tells)
/// left out.
pub(crate) fn device_events(data: &[u8], fakes: &mut VecDeque<(u8, u8)>) -> Vec<Raw> {
    let now = Instant::now();
    let mut out = Vec::new();
    for event in data.as_chunks::<32>().0 {
        let (kind, detail) = (event[0] & 0x7f, event[1]);
        if let Some(k) = fakes.iter().position(|f| *f == (kind, detail)) {
            fakes.remove(k);
            continue;
        }
        // Key and button events: root x and y at bytes 20 and 22.
        let x = i32::from(i16::from_ne_bytes([event[20], event[21]]));
        let y = i32::from(i16::from_ne_bytes([event[22], event[23]]));
        let button = match detail {
            1 => Some(MouseButton::Left),
            2 => Some(MouseButton::Middle),
            3 => Some(MouseButton::Right),
            _ => None,
        };
        out.push(match (kind, button) {
            (xproto::KEY_PRESS_EVENT, _) => Raw::KeyDown(detail, now),
            (xproto::KEY_RELEASE_EVENT, _) => Raw::KeyUp(detail, now),
            (xproto::BUTTON_PRESS_EVENT, Some(b)) => Raw::Down(b, x, y),
            (xproto::BUTTON_RELEASE_EVENT, Some(b)) => Raw::Up(b, x, y, now),
            // Wheel up and down are buttons 4 and 5, pressed once a notch.
            (xproto::BUTTON_PRESS_EVENT, None) if detail == 4 => Raw::Wheel(-1, x, y, now),
            (xproto::BUTTON_PRESS_EVENT, None) if detail == 5 => Raw::Wheel(1, x, y, now),
            _ => continue,
        });
    }
    out
}

/// The keyboard layout: the symbols on each key.
pub(crate) struct Keymap {
    pub(crate) min: u8,
    pub(crate) per_key: usize,
    pub(crate) syms: Vec<u32>,
}

impl Keymap {
    fn read(conn: &RustConnection) -> Option<Self> {
        let setup = conn.setup();
        let (min, max) = (setup.min_keycode, setup.max_keycode);
        let map = conn.get_keyboard_mapping(min, max - min + 1).ok()?.reply().ok()?;
        Some(Self { min, per_key: usize::from(map.keysyms_per_keycode), syms: map.keysyms })
    }

    /// The symbol `code` makes in `group` (0 or 1) at `level` (0 plain, 1 shifted, 2 AltGr,
    /// 3 AltGr shifted), as the core keyboard mapping lists them; 0 when none.
    fn sym(&self, code: u8, group: usize, level: usize) -> u32 {
        let Some(row) = code.checked_sub(self.min).map(|k| usize::from(k) * self.per_key) else { return 0 };
        let at = |g: usize, l: usize| {
            let i = if l < 2 { g * 2 + l } else { 4 + g * 2 + (l - 2) };
            if i < self.per_key {
                self.syms.get(row + i).copied().unwrap_or(0)
            } else {
                0
            }
        };
        [(group, level), (0, level)].into_iter().map(|(g, l)| at(g, l)).find(|&s| s != 0).unwrap_or(0)
    }
}

mod sym {
    pub const SHIFT_L: u32 = 0xffe1;
    pub const SHIFT_R: u32 = 0xffe2;
    pub const CONTROL_L: u32 = 0xffe3;
    pub const CONTROL_R: u32 = 0xffe4;
    pub const META_L: u32 = 0xffe7;
    pub const META_R: u32 = 0xffe8;
    pub const ALT_L: u32 = 0xffe9;
    pub const ALT_R: u32 = 0xffea;
    pub const SUPER_L: u32 = 0xffeb;
    pub const SUPER_R: u32 = 0xffec;
    pub const LEVEL3_SHIFT: u32 = 0xfe03;
    pub const MODE_SWITCH: u32 = 0xff7e;
    pub const DEAD_GRAVE: u32 = 0xfe50;
    pub const DEAD_ACUTE: u32 = 0xfe51;
    pub const DEAD_CIRCUMFLEX: u32 = 0xfe52;
    pub const DEAD_TILDE: u32 = 0xfe53;
    pub const DEAD_DIAERESIS: u32 = 0xfe57;
}

/// What an accent key (a dead key) does to the letters after it: the letters, then the same
/// letters with the accent.
const ACCENTS: [(u32, &str, &str); 5] = [
    (sym::DEAD_ACUTE, "aeiouyAEIOUYcnszCNSZαεηιουωΑΕΗΙΟΥΩ", "áéíóúýÁÉÍÓÚÝćńśźĆŃŚŹάέήίόύώΆΈΉΊΌΎΏ"),
    (sym::DEAD_GRAVE, "aeiouAEIOU", "àèìòùÀÈÌÒÙ"),
    (sym::DEAD_CIRCUMFLEX, "aeiouAEIOU", "âêîôûÂÊÎÔÛ"),
    (sym::DEAD_DIAERESIS, "aeiouyAEIOUιυΙΥ", "äëïöüÿÄËÏÖÜϊϋΪΫ"),
    (sym::DEAD_TILDE, "anoANO", "ãñõÃÑÕ"),
];

fn accented(dead: u32, c: char) -> char {
    ACCENTS
        .iter()
        .find(|(d, _, _)| *d == dead)
        .and_then(|(_, plain, marked)| plain.chars().position(|p| p == c).and_then(|k| marked.chars().nth(k)))
        .unwrap_or(c)
}

fn named_key(keysym: u32) -> Option<Key> {
    Some(match keysym {
        0xff0d | 0xff8d => Key::Enter,
        0xff09 | 0xfe20 => Key::Tab,
        0xff1b => Key::Escape,
        0xff08 => Key::Backspace,
        0xffff => Key::Delete,
        0xff51 => Key::Left,
        0xff52 => Key::Up,
        0xff53 => Key::Right,
        0xff54 => Key::Down,
        0xff50 => Key::Home,
        0xff57 => Key::End,
        0xff55 => Key::PageUp,
        0xff56 => Key::PageDown,
        0xffbe..=0xffc9 => Key::F((keysym - 0xffbe + 1) as u8),
        _ => return None,
    })
}

/// What a key press was.
#[derive(Debug, PartialEq)]
pub(crate) enum Typed {
    /// A modifier (Shift, Ctrl, Alt, Super, AltGr) or an accent key, waiting for the next.
    Held,
    /// Keys pressed together (ctrl+s).
    Chord(Vec<Key>),
    /// A named key (Enter, Tab, an arrow), with Shift when it was held.
    Named(Vec<Key>),
    /// A character typed.
    Char(char),
    Nothing,
}

/// Follows the modifiers and accent keys, and turns key presses into what they typed.
pub(crate) struct Typist {
    keymap: Keymap,
    ctrl: bool,
    shift: bool,
    alt: bool,
    win: bool,
    altgr: bool,
    /// The Super key pressed with nothing after it yet: on its own it opens the launcher.
    win_alone: bool,
    dead: Option<u32>,
}

impl Typist {
    pub(crate) fn new(keymap: Keymap) -> Self {
        Self { keymap, ctrl: false, shift: false, alt: false, win: false, altgr: false, win_alone: false, dead: None }
    }

    fn modifier(&mut self, keysym: u32, down: bool) -> bool {
        match keysym {
            sym::SHIFT_L | sym::SHIFT_R => self.shift = down,
            sym::CONTROL_L | sym::CONTROL_R => self.ctrl = down,
            sym::ALT_L | sym::ALT_R | sym::META_L | sym::META_R => self.alt = down,
            sym::SUPER_L | sym::SUPER_R => self.win = down,
            sym::LEVEL3_SHIFT | sym::MODE_SWITCH => self.altgr = down,
            _ => return xkeysym::Keysym::new(keysym).is_modifier_key(),
        }
        true
    }

    /// A key went down. `group` is the layout in use (0 the first) and `caps` whether Caps
    /// Lock is on.
    pub(crate) fn down(&mut self, code: u8, group: usize, caps: bool) -> Typed {
        let plain = self.keymap.sym(code, 0, 0);
        if self.modifier(plain, true) {
            if matches!(plain, sym::SUPER_L | sym::SUPER_R) {
                self.win_alone = true;
            }
            return Typed::Held;
        }
        self.win_alone = false;
        if (self.ctrl || self.alt || self.win) && !self.altgr {
            self.dead = None;
            let key = match plain {
                0x20 => Some(Key::Space),
                _ => named_key(plain).or_else(|| {
                    let c = xkeysym::Keysym::new(plain).key_char().filter(|c| !c.is_control())?;
                    Some(Key::Char(c.to_ascii_lowercase()))
                }),
            };
            let Some(key) = key else { return Typed::Nothing };
            let mut keys: Vec<Key> =
                [(self.ctrl, Key::Ctrl), (self.alt, Key::Alt), (self.shift, Key::Shift), (self.win, Key::Meta)]
                    .into_iter()
                    .filter_map(|(held, k)| held.then_some(k))
                    .collect();
            keys.push(key);
            keys.truncate(sigma_core::desktop::MAX_CHORD);
            return Typed::Chord(keys);
        }
        if let Some(key) = named_key(plain) {
            self.dead = None;
            return Typed::Named(if self.shift && key != Key::Backspace { vec![Key::Shift, key] } else { vec![key] });
        }
        let level = usize::from(self.shift) + if self.altgr { 2 } else { 0 };
        let mut keysym = self.keymap.sym(code, group, level);
        if keysym == 0 && level % 2 == 1 {
            keysym = self.keymap.sym(code, group, level - 1);
        }
        if (sym::DEAD_GRAVE..=0xfe8f).contains(&keysym) {
            self.dead = Some(keysym);
            return Typed::Held;
        }
        let Some(mut c) = xkeysym::Keysym::new(keysym).key_char().filter(|c| !c.is_control()) else {
            return Typed::Nothing;
        };
        if self.shift && c.is_lowercase() {
            c = c.to_uppercase().next().unwrap_or(c);
        }
        // Caps Lock turns letters the other way from Shift.
        if caps && c.is_alphabetic() {
            c = if self.shift { c.to_lowercase().next() } else { c.to_uppercase().next() }.unwrap_or(c);
        }
        if let Some(dead) = self.dead.take() {
            c = accented(dead, c);
        }
        Typed::Char(c)
    }

    /// A key went up; true when it was the Super key pressed on its own.
    pub(crate) fn up(&mut self, code: u8) -> bool {
        let plain = self.keymap.sym(code, 0, 0);
        self.modifier(plain, false);
        let alone = matches!(plain, sym::SUPER_L | sym::SUPER_R) && self.win_alone;
        if alone {
            self.win_alone = false;
        }
        alone
    }

    /// A click or anything else between key presses ends a Super-alone press.
    fn interrupted(&mut self) {
        self.win_alone = false;
    }
}

/// Windows and processes, read on the control connection.
struct Desk<'a> {
    conn: &'a RustConnection,
    root: Window,
    atspi: Option<Atspi>,
    /// The thing that had the keyboard at the last typed character.
    focus: Option<Node>,
}

impl Desk<'_> {
    fn words(&self, window: Window, name: &str, kind: AtomEnum) -> Vec<u32> {
        let Some(atom) = self.conn.intern_atom(false, name.as_bytes()).ok().and_then(|c| c.reply().ok()) else {
            return Vec::new();
        };
        let Some(reply) =
            self.conn.get_property(false, window, atom.atom, kind, 0, 1024).ok().and_then(|c| c.reply().ok())
        else {
            return Vec::new();
        };
        reply.value.as_chunks::<4>().0.iter().map(|c| u32::from_ne_bytes(*c)).collect()
    }

    fn pid(&self, window: Window) -> Option<u32> {
        self.words(window, "_NET_WM_PID", AtomEnum::CARDINAL).first().copied()
    }

    /// The app window (the one the window manager manages) at `(x, y)`.
    fn window_at(&self, x: i32, y: i32) -> Option<Window> {
        let (x, y) = (i16::try_from(x).ok()?, i16::try_from(y).ok()?);
        let top = self.conn.translate_coordinates(self.root, self.root, x, y).ok()?.reply().ok()?.child;
        if top == 0 {
            return None;
        }
        // The window manager's frame holds the app's window: the one with WM_STATE.
        let wm_state = self.conn.intern_atom(false, b"WM_STATE").ok()?.reply().ok()?.atom;
        let mut queue = VecDeque::from([(top, 0)]);
        while let Some((w, depth)) = queue.pop_front() {
            let state = self.conn.get_property(false, w, wm_state, AtomEnum::ANY, 0, 1).ok()?.reply().ok()?;
            if state.type_ != 0 {
                return Some(w);
            }
            if depth < 3 {
                let tree = self.conn.query_tree(w).ok()?.reply().ok()?;
                queue.extend(tree.children.into_iter().map(|c| (c, depth + 1)));
            }
        }
        Some(top)
    }

    fn active(&self) -> Option<Window> {
        self.words(self.root, "_NET_ACTIVE_WINDOW", AtomEnum::WINDOW).first().copied().filter(|&w| w != 0)
    }

    fn atspi(&mut self) -> Option<&Atspi> {
        if self.atspi.is_none() {
            self.atspi = Atspi::connect().ok();
        }
        self.atspi.as_ref()
    }

    /// The name of the clickable thing at `(x, y)` in the window of process `pid`.
    fn name_at(&mut self, pid: u32, at: (i32, i32)) -> Option<String> {
        let atspi = self.atspi()?;
        let window = atspi.window_at(pid, at)?;
        atspi.name_at(&window, at)
    }

    /// Whether what is typed now goes into a password box: asked of the thing that has the
    /// keyboard at every character, and taken to be one when that can't be told.
    fn typing_secret(&mut self) -> bool {
        let front = self.active().and_then(|w| Some((self.pid(w)?, String::new())));
        let mut focus = self.focus.take();
        let Some(atspi) = self.atspi() else { return true };
        if !focus.as_ref().is_some_and(|n| atspi.has_focus(n)) {
            focus = atspi.front_window(front.as_ref().map(|(p, t)| (*p, t.as_str()))).and_then(|w| atspi.focused(&w));
        }
        let secret = focus.as_ref().and_then(|n| atspi.is_password(n)).unwrap_or(true);
        self.focus = focus;
        secret
    }
}

/// The layout in use and whether Caps Lock is on, as XKB says now.
fn keyboard_state(conn: &RustConnection) -> (usize, bool) {
    conn.xkb_get_state(CORE_KEYBOARD)
        .ok()
        .and_then(|c| c.reply().ok())
        .map(|s| (usize::from(u8::from(s.group)).min(1), s.locked_mods.contains(xproto::ModMask::LOCK)))
        .unwrap_or((0, false))
}

/// Turns the recorded input into the demonstration's events.
fn to_events(conn: &RustConnection, keymap: Keymap, rx: Receiver<Raw>) -> Vec<DemoEvent> {
    let me = std::process::id();
    let mut desk = Desk { conn, root: conn.setup().roots[0].root, atspi: None, focus: None };
    let mut typist = Typist::new(keymap);
    let start = Instant::now();
    let ms = |t: Instant| t.saturating_duration_since(start).as_millis() as u64;
    let mut out: Vec<DemoEvent> = Vec::new();
    // A press: button, where, whether on Sigma's own window, the name there.
    let mut pressed: Option<(MouseButton, i32, i32, bool, Option<String>)> = None;
    for raw in rx {
        if out.len() >= MAX_EVENTS {
            continue;
        }
        match raw {
            Raw::Down(button, x, y) => {
                typist.interrupted();
                let pid = desk.window_at(x, y).and_then(|w| desk.pid(w));
                let own = pid == Some(me);
                let name = if own { None } else { pid.and_then(|p| desk.name_at(p, (x, y))) };
                pressed = Some((button, x, y, own, name));
            }
            Raw::Up(button, x, y, t) => {
                let Some((b, x0, y0, own, name)) = pressed.take() else { continue };
                if b != button || own {
                    continue;
                }
                if (x - x0).abs() <= CLICK_SLOP && (y - y0).abs() <= CLICK_SLOP {
                    out.push(DemoEvent::Click { button, at: (x0, y0), name, ms: ms(t) });
                } else if button == MouseButton::Left {
                    out.push(DemoEvent::Drag { from: (x0, y0), to: (x, y), ms: ms(t) });
                }
            }
            Raw::Wheel(lines, x, y, t) => {
                if desk.window_at(x, y).and_then(|w| desk.pid(w)) != Some(me) {
                    out.push(DemoEvent::Scroll { lines, ms: ms(t) });
                }
            }
            Raw::KeyUp(code, t) => {
                if typist.up(code) && desk.active().and_then(|w| desk.pid(w)) != Some(me) {
                    out.push(DemoEvent::Key { keys: vec![Key::Meta], ms: ms(t) });
                }
            }
            Raw::KeyDown(code, t) => {
                let (group, caps) = keyboard_state(conn);
                let typed = typist.down(code, group, caps);
                if matches!(typed, Typed::Held | Typed::Nothing) {
                    continue;
                }
                // Typing into Sigma's own window (the chat box) is not part of the lesson.
                if desk.active().and_then(|w| desk.pid(w)) == Some(me) {
                    continue;
                }
                match typed {
                    Typed::Chord(keys) => out.push(DemoEvent::Key { keys, ms: ms(t) }),
                    Typed::Named(keys) => {
                        // Backspace in a password box edits the secret: nothing to replay.
                        if keys == [Key::Backspace] && matches!(out.last(), Some(DemoEvent::Secret { .. })) {
                            continue;
                        }
                        out.push(DemoEvent::Key { keys, ms: ms(t) });
                    }
                    Typed::Char(c) => {
                        if desk.typing_secret() {
                            if !matches!(out.last(), Some(DemoEvent::Secret { .. })) {
                                out.push(DemoEvent::Secret { ms: ms(t) });
                            }
                        } else {
                            out.push(DemoEvent::Text { c, ms: ms(t) });
                        }
                    }
                    Typed::Held | Typed::Nothing => {}
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A US keyboard with Greek as the second layout: a, s, h, the accent key, Shift, Ctrl,
    /// AltGr, Super, Enter and F5.
    fn keymap() -> Keymap {
        const A: u8 = 38;
        const S: u8 = 39;
        const H: u8 = 43;
        const ACCENT: u8 = 47;
        const SHIFT: u8 = 50;
        const CTRL: u8 = 37;
        const ALTGR: u8 = 108;
        const SUPER: u8 = 133;
        const ENTER: u8 = 36;
        const F5: u8 = 71;
        let per_key = 6;
        let mut syms = vec![0u32; 256 * per_key];
        let mut set =
            |code: u8, row: [u32; 6]| syms[usize::from(code - 8) * per_key..][..per_key].copy_from_slice(&row);
        // Group 1 plain, shifted; group 2 plain, shifted; group 1 AltGr, AltGr shifted.
        set(A, [0x61, 0x41, 0x7e1, 0x7c1, 0xe1, 0xc1]);
        set(S, [0x73, 0x53, 0x7f3, 0x7d2, 0xdf, 0]);
        set(H, [0x68, 0x48, 0x7e7, 0x7c7, 0, 0]);
        set(ACCENT, [0x3b, 0x3a, sym::DEAD_ACUTE, sym::DEAD_DIAERESIS, 0, 0]);
        set(SHIFT, [sym::SHIFT_L, 0, 0, 0, 0, 0]);
        set(CTRL, [sym::CONTROL_L, 0, 0, 0, 0, 0]);
        set(ALTGR, [sym::LEVEL3_SHIFT, 0, 0, 0, 0, 0]);
        set(SUPER, [sym::SUPER_L, 0, 0, 0, 0, 0]);
        set(ENTER, [0xff0d, 0, 0, 0, 0, 0]);
        set(F5, [0xffc2, 0, 0, 0, 0, 0]);
        Keymap { min: 8, per_key, syms }
    }

    #[test]
    fn keys_type_what_the_layout_says() {
        let mut t = Typist::new(keymap());
        assert_eq!(t.down(38, 0, false), Typed::Char('a'));
        assert_eq!(t.down(50, 0, false), Typed::Held);
        assert_eq!(t.down(38, 0, false), Typed::Char('A'));
        t.up(50);
        // Caps Lock, then Caps Lock with Shift.
        assert_eq!(t.down(38, 0, true), Typed::Char('A'));
        t.down(50, 0, true);
        assert_eq!(t.down(38, 0, true), Typed::Char('a'));
        t.up(50);
        // AltGr reaches the third level.
        t.down(108, 0, false);
        assert_eq!(t.down(38, 0, false), Typed::Char('á'));
        t.up(108);
        // The Greek layout, its final sigma and its accent key.
        assert_eq!(t.down(38, 1, false), Typed::Char('α'));
        assert_eq!(t.down(39, 1, false), Typed::Char('ς'));
        assert_eq!(t.down(47, 1, false), Typed::Held);
        assert_eq!(t.down(38, 1, false), Typed::Char('ά'));
        t.down(50, 1, false);
        assert_eq!(t.down(47, 1, false), Typed::Held);
        t.up(50);
        assert_eq!(t.down(43, 1, false), Typed::Char('η'), "no diaeresis on eta");
    }

    #[test]
    fn chords_name_the_key_not_the_layouts_letter() {
        let mut t = Typist::new(keymap());
        t.down(37, 1, false);
        assert_eq!(t.down(39, 1, false), Typed::Chord(vec![Key::Ctrl, Key::Char('s')]));
        t.down(50, 1, false);
        assert_eq!(t.down(39, 1, false), Typed::Chord(vec![Key::Ctrl, Key::Shift, Key::Char('s')]));
        t.up(50);
        t.up(37);
        assert_eq!(t.down(36, 0, false), Typed::Named(vec![Key::Enter]));
        assert_eq!(t.down(71, 0, false), Typed::Named(vec![Key::F(5)]));
        // Super on its own opens the launcher; Super with a key is a chord.
        assert_eq!(t.down(133, 0, false), Typed::Held);
        assert!(t.up(133));
        t.down(133, 0, false);
        assert_eq!(t.down(38, 0, false), Typed::Chord(vec![Key::Meta, Key::Char('a')]));
        assert!(!t.up(133));
    }

    /// A 32-byte device event as RECORD sends it.
    fn event(kind: u8, detail: u8, x: i16, y: i16) -> [u8; 32] {
        let mut e = [0u8; 32];
        e[0] = kind;
        e[1] = detail;
        e[20..22].copy_from_slice(&x.to_ne_bytes());
        e[22..24].copy_from_slice(&y.to_ne_bytes());
        e
    }

    #[test]
    fn input_a_program_made_up_is_left_out() {
        const XTEST: u8 = 132;
        // Two FakeInput requests (a key press, a button press), 36 bytes each.
        let mut requests = Vec::new();
        for (kind, detail) in [(xproto::KEY_PRESS_EVENT, 38u8), (xproto::BUTTON_PRESS_EVENT, 1)] {
            let mut r = vec![XTEST, FAKE_INPUT];
            r.extend_from_slice(&9u16.to_ne_bytes());
            r.extend_from_slice(&[kind, detail]);
            r.resize(36, 0);
            requests.extend(r);
        }
        let mut fakes = VecDeque::new();
        note_made_up(&requests, XTEST, &mut fakes);
        assert_eq!(fakes, [(xproto::KEY_PRESS_EVENT, 38), (xproto::BUTTON_PRESS_EVENT, 1)]);
        let data = [
            event(xproto::KEY_PRESS_EVENT, 38, 0, 0),
            event(xproto::KEY_PRESS_EVENT, 38, 0, 0),
            event(xproto::BUTTON_PRESS_EVENT, 1, 10, 20),
            event(xproto::BUTTON_PRESS_EVENT, 5, 10, 20),
            event(xproto::BUTTON_RELEASE_EVENT, 1, 30, -4),
        ]
        .concat();
        let raw = device_events(&data, &mut fakes);
        assert!(fakes.is_empty());
        assert_eq!(raw.len(), 3, "{raw:?}");
        assert!(matches!(raw[0], Raw::KeyDown(38, _)));
        assert!(matches!(raw[1], Raw::Wheel(1, 10, 20, _)));
        assert!(matches!(raw[2], Raw::Up(MouseButton::Left, 30, -4, _)));
    }
}
