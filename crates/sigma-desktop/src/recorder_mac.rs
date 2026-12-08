//! Watching the user on macOS: a listen-only event tap sees the real mouse and keyboard (it
//! can't change or hold back any of it), and the Accessibility API names what was clicked
//! and tells whether typing goes into a password box.
//!
//! macOS asks the user to allow both (Privacy & Security: Input Monitoring and
//! Accessibility). It also hides typing into password boxes from every tap on its own
//! (secure input), so a password never reaches Sigma at all; the password check here is for
//! the boxes that do not ask for that.
//!
//! Input that a program made up (Sigma's own actions included) is left out: only events from
//! the hardware are kept.

use super::MAX_EVENTS;
use crate::ax;
use objc2_core_foundation::{kCFRunLoopCommonModes, CFMachPort, CFRetained, CFRunLoop};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventFlags, CGEventSourceStateID, CGEventTapLocation, CGEventTapOptions,
    CGEventTapPlacement, CGEventTapProxy, CGEventType, CGPreflightListenEventAccess, CGRequestListenEventAccess,
};
use sigma_core::desktop::{Key, MouseButton};
use sigma_core::procedures::DemoEvent;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::Instant;

/// A press that moved less than this many pixels is a click, not a drag.
const CLICK_SLOP: i32 = 6;

enum Raw {
    Down(MouseButton, i32, i32),
    Up(MouseButton, i32, i32, Instant),
    /// Wheel lines (positive scrolls down) at a point.
    Wheel(i32, i32, i32, Instant),
    /// A key: its virtual key code, the modifiers held, the character it typed.
    Key(u16, CGEventFlags, Option<char>, Instant),
}

/// Where the tap sends what it sees. The tap never blocks on it.
static SINK: Mutex<Option<Sender<Raw>>> = Mutex::new(None);
/// The tap, to turn it back on when macOS turns it off for being slow.
static PORT: AtomicPtr<CFMachPort> = AtomicPtr::new(std::ptr::null_mut());
/// Whether made-up input is kept (tests).
static KEEP_MADE_UP: AtomicBool = AtomicBool::new(false);

fn send(raw: Raw) {
    if let Ok(sink) = SINK.try_lock() {
        if let Some(tx) = sink.as_ref() {
            let _ = tx.send(raw);
        }
    }
}

fn bit(t: CGEventType) -> u64 {
    1 << t.0
}

unsafe extern "C-unwind" fn tap(
    _proxy: CGEventTapProxy,
    kind: CGEventType,
    event: NonNull<CGEvent>,
    _info: *mut c_void,
) -> *mut CGEvent {
    if kind == CGEventType::TapDisabledByTimeout || kind == CGEventType::TapDisabledByUserInput {
        let port = PORT.load(Ordering::SeqCst);
        if !port.is_null() {
            // SAFETY: the port lives until the tap's thread clears PORT and ends.
            CGEvent::tap_enable(unsafe { &*port }, true);
        }
        return event.as_ptr();
    }
    // SAFETY: macOS passes a live event for the length of the call.
    let e = Some(unsafe { event.as_ref() });
    let field = |f: CGEventField| CGEvent::integer_value_field(e, f);
    let hardware = field(CGEventField::EventSourceStateID) == i64::from(CGEventSourceStateID::HIDSystemState.0)
        && field(CGEventField::EventSourceUnixProcessID) != i64::from(std::process::id());
    if !hardware && !KEEP_MADE_UP.load(Ordering::Relaxed) {
        return event.as_ptr();
    }
    let p = CGEvent::location(e);
    let (x, y, now) = (p.x.round() as i32, p.y.round() as i32, Instant::now());
    let raw = match kind {
        CGEventType::LeftMouseDown => Raw::Down(MouseButton::Left, x, y),
        CGEventType::LeftMouseUp => Raw::Up(MouseButton::Left, x, y, now),
        CGEventType::RightMouseDown => Raw::Down(MouseButton::Right, x, y),
        CGEventType::RightMouseUp => Raw::Up(MouseButton::Right, x, y, now),
        CGEventType::OtherMouseDown => Raw::Down(MouseButton::Middle, x, y),
        CGEventType::OtherMouseUp => Raw::Up(MouseButton::Middle, x, y, now),
        CGEventType::ScrollWheel => {
            // Up is positive here; Sigma's positive lines scroll down.
            let lines = -field(CGEventField::ScrollWheelEventDeltaAxis1);
            if lines == 0 {
                return event.as_ptr();
            }
            Raw::Wheel(lines.clamp(-50, 50) as i32, x, y, now)
        }
        CGEventType::KeyDown => {
            let code = field(CGEventField::KeyboardEventKeycode) as u16;
            let mut buf = [0u16; 4];
            let mut len = 0;
            // SAFETY: the buffer and the length outlive the call, whose size is passed.
            unsafe { CGEvent::keyboard_get_unicode_string(e, buf.len() as _, &mut len, buf.as_mut_ptr()) };
            let typed = char::decode_utf16(buf[..(len as usize).min(buf.len())].iter().copied())
                .next()
                .and_then(Result::ok)
                .filter(|c| !c.is_control());
            Raw::Key(code, CGEvent::flags(e), typed, now)
        }
        _ => return event.as_ptr(),
    };
    send(raw);
    event.as_ptr()
}

/// The tap thread's run loop, to stop it from another thread (CFRunLoopStop may be called
/// from any thread).
struct Loop(CFRetained<CFRunLoop>);
// SAFETY: CFRunLoop is thread-safe; only `stop` is called on it from elsewhere.
unsafe impl Send for Loop {}

pub(super) struct Recorder {
    run_loop: Loop,
    tap: Option<JoinHandle<()>>,
    worker: Option<JoinHandle<Vec<DemoEvent>>>,
}

impl Recorder {
    pub(super) fn start() -> Result<Self, String> {
        Self::start_keeping(false)
    }

    /// Starts watching; `with_made_up` keeps programs' input too (for tests).
    pub(super) fn start_keeping(with_made_up: bool) -> Result<Self, String> {
        // Without the Accessibility API no click has a name and no password box can be told.
        ax::allowed()?;
        if !CGPreflightListenEventAccess() {
            // Asks the user once; the answer counts from the next start.
            CGRequestListenEventAccess();
            return Err("macOS has not allowed me to watch the keyboard and mouse yet: turn Sigma on in \
                        System Settings, Privacy & Security, Input Monitoring"
                .into());
        }
        let (tx, rx) = channel();
        {
            let mut sink = SINK.lock().map_err(|_| "the recorder is broken")?;
            if sink.is_some() {
                return Err("I am already watching".into());
            }
            *sink = Some(tx);
        }
        KEEP_MADE_UP.store(with_made_up, Ordering::SeqCst);
        let (ready_tx, ready_rx) = channel();
        let tap_thread = std::thread::spawn(move || {
            let mask = [
                CGEventType::LeftMouseDown,
                CGEventType::LeftMouseUp,
                CGEventType::RightMouseDown,
                CGEventType::RightMouseUp,
                CGEventType::OtherMouseDown,
                CGEventType::OtherMouseUp,
                CGEventType::ScrollWheel,
                CGEventType::KeyDown,
            ]
            .into_iter()
            .fold(0, |m, t| m | bit(t));
            // SAFETY: the callback is a plain function that reads its event and returns it.
            let port = unsafe {
                CGEvent::tap_create(
                    CGEventTapLocation::SessionEventTap,
                    CGEventTapPlacement::HeadInsertEventTap,
                    CGEventTapOptions::ListenOnly,
                    mask,
                    Some(tap),
                    std::ptr::null_mut(),
                )
            };
            let (Some(port), Some(run_loop)) = (port, CFRunLoop::current()) else {
                let _ = ready_tx.send(None);
                return;
            };
            PORT.store(CFRetained::as_ptr(&port).as_ptr(), Ordering::SeqCst);
            let source = CFMachPort::new_run_loop_source(None, Some(&port), 0);
            // SAFETY: reading a constant the system defines.
            run_loop.add_source(source.as_deref(), unsafe { kCFRunLoopCommonModes });
            CGEvent::tap_enable(&port, true);
            let _ = ready_tx.send(Some(Loop(run_loop)));
            CFRunLoop::run();
            CGEvent::tap_enable(&port, false);
            PORT.store(std::ptr::null_mut(), Ordering::SeqCst);
            port.invalidate();
        });
        let Some(run_loop) = ready_rx.recv().ok().flatten() else {
            let _ = tap_thread.join();
            if let Ok(mut sink) = SINK.lock() {
                *sink = None;
            }
            return Err("macOS did not let me watch the keyboard and mouse".into());
        };
        let worker = std::thread::spawn(move || to_events(rx));
        Ok(Recorder { run_loop, tap: Some(tap_thread), worker: Some(worker) })
    }

    pub(super) fn finish(mut self) -> Vec<DemoEvent> {
        self.stop();
        self.worker.take().and_then(|w| w.join().ok()).unwrap_or_default()
    }

    fn stop(&mut self) {
        self.run_loop.0.stop();
        if let Some(t) = self.tap.take() {
            let _ = t.join();
        }
        // Dropping the sender ends the worker's loop.
        if let Ok(mut sink) = SINK.lock() {
            *sink = None;
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if self.tap.is_some() {
            self.stop();
        }
    }
}

/// Keys with a name, by their virtual key code (`kVK_…`).
pub(crate) fn named_key(code: u16) -> Option<Key> {
    Some(match code {
        0x24 | 0x4c => Key::Enter,
        0x30 => Key::Tab,
        0x35 => Key::Escape,
        0x33 => Key::Backspace,
        0x75 => Key::Delete,
        0x7b => Key::Left,
        0x7c => Key::Right,
        0x7d => Key::Down,
        0x7e => Key::Up,
        0x73 => Key::Home,
        0x77 => Key::End,
        0x74 => Key::PageUp,
        0x79 => Key::PageDown,
        0x7a => Key::F(1),
        0x78 => Key::F(2),
        0x63 => Key::F(3),
        0x76 => Key::F(4),
        0x60 => Key::F(5),
        0x61 => Key::F(6),
        0x62 => Key::F(7),
        0x64 => Key::F(8),
        0x65 => Key::F(9),
        0x6d => Key::F(10),
        0x67 => Key::F(11),
        0x6f => Key::F(12),
        _ => return None,
    })
}

/// The letter or digit printed on a key of a US keyboard, by its virtual key code: chords
/// name the key (cmd+s), whatever the layout types with it.
pub(crate) fn key_letter(code: u16) -> Option<char> {
    const KEYS: &[u8; 0x33] = b"asdfhgzxcv\0bqweryt123465=97-80]ou[ip\0lj'k;\\,/nm.\0\0`";
    let c = *KEYS.get(usize::from(code))?;
    (c != 0).then_some(c as char)
}

/// The keys of a chord, modifiers first, for the key `code` (or what it typed).
pub(crate) fn chord(flags: CGEventFlags, code: u16, typed: Option<char>) -> Option<Vec<Key>> {
    let key = match code {
        0x31 => Key::Space,
        _ => named_key(code).or_else(|| key_letter(code).or(typed).map(|c| Key::Char(c.to_ascii_lowercase())))?,
    };
    let mut keys: Vec<Key> = [
        (CGEventFlags::MaskControl, Key::Ctrl),
        (CGEventFlags::MaskAlternate, Key::Alt),
        (CGEventFlags::MaskShift, Key::Shift),
        (CGEventFlags::MaskCommand, Key::Meta),
    ]
    .into_iter()
    .filter_map(|(m, k)| flags.contains(m).then_some(k))
    .collect();
    keys.push(key);
    keys.truncate(sigma_core::desktop::MAX_CHORD);
    Some(keys)
}

/// Turns what the tap saw into the demonstration's events.
fn to_events(rx: Receiver<Raw>) -> Vec<DemoEvent> {
    let me = std::process::id() as i32;
    let start = Instant::now();
    let ms = |t: Instant| t.saturating_duration_since(start).as_millis() as u64;
    let mut out: Vec<DemoEvent> = Vec::new();
    // A press: button, where, whether on Sigma's own window, the name there.
    let mut pressed: Option<(MouseButton, i32, i32, bool, Option<String>)> = None;
    let front_is_mine = || ax::frontmost_app().and_then(|a| ax::pid(&a)) == Some(me);
    for raw in rx {
        if out.len() >= MAX_EVENTS {
            continue;
        }
        match raw {
            Raw::Down(button, x, y) => {
                let own = ax::pid_at(x, y) == Some(me);
                let name = if own { None } else { ax::name_at(x, y) };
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
                if ax::pid_at(x, y) != Some(me) {
                    out.push(DemoEvent::Scroll { lines, ms: ms(t) });
                }
            }
            Raw::Key(code, flags, typed, t) => {
                // Typing into Sigma's own window (the chat box) is not part of the lesson.
                if front_is_mine() {
                    continue;
                }
                if flags.intersects(CGEventFlags::MaskCommand | CGEventFlags::MaskControl) {
                    if let Some(keys) = chord(flags, code, typed) {
                        out.push(DemoEvent::Key { keys, ms: ms(t) });
                    }
                    continue;
                }
                if let Some(key) = named_key(code) {
                    // Backspace in a password box edits the secret: nothing to replay.
                    if key == Key::Backspace && matches!(out.last(), Some(DemoEvent::Secret { .. })) {
                        continue;
                    }
                    let shift = flags.contains(CGEventFlags::MaskShift) && key != Key::Backspace;
                    out.push(DemoEvent::Key { keys: if shift { vec![Key::Shift, key] } else { vec![key] }, ms: ms(t) });
                    continue;
                }
                let Some(c) = typed else { continue };
                // Asked at every character; a box that can't be told is taken for a password.
                if ax::typing_into_password().unwrap_or(true) {
                    if !matches!(out.last(), Some(DemoEvent::Secret { .. })) {
                        out.push(DemoEvent::Secret { ms: ms(t) });
                    }
                } else {
                    out.push(DemoEvent::Text { c, ms: ms(t) });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_name_the_key_whatever_the_layout_types() {
        // cmd+s on a Greek layout types "σ": the chord is still cmd+s.
        assert_eq!(chord(CGEventFlags::MaskCommand, 0x01, Some('σ')), Some(vec![Key::Meta, Key::Char('s')]));
        let flags = CGEventFlags::MaskControl | CGEventFlags::MaskShift;
        assert_eq!(chord(flags, 0x24, None), Some(vec![Key::Ctrl, Key::Shift, Key::Enter]));
        assert_eq!(chord(CGEventFlags::MaskCommand, 0x31, None), Some(vec![Key::Meta, Key::Space]));
        assert_eq!(key_letter(0x00), Some('a'));
        assert_eq!(key_letter(0x2e), Some('m'));
        assert_eq!(key_letter(0x12), Some('1'));
        assert_eq!(key_letter(0x24), None);
        assert_eq!(named_key(0x7a), Some(Key::F(1)));
    }
}
