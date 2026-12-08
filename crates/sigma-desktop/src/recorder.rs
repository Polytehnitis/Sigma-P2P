//! Watching the user, so Sigma can learn a skill from a demonstration (see
//! [`sigma_core::procedures::demonstration`]).
//!
//! While the user has asked Sigma to watch ("watch me", "let me show you how to …"), a
//! [`Recorder`] sees the mouse clicks, drags, wheel turns, key chords and typed characters of
//! this session and turns them into [`DemoEvent`]s. Nothing else is looked at, and it stops
//! when the user says "done" or "cancel" (or presses Stop):
//!
//! * clicks on something with a name (a button, a list item, a desktop icon) carry that name,
//!   read through the accessibility interface (UI Automation, AT-SPI, the macOS
//!   Accessibility API), so the learned skill clicks it by name later;
//! * Sigma's own window is left out (the Done button, the microphone, the chat box);
//! * what is typed into a password box is never recorded, only that something was. Whether
//!   typing goes into one is asked at every character, and when it can't be told the
//!   character is taken for a password;
//! * input that a program made up (Sigma's own actions included) is left out;
//! * the events stay in memory and are dropped once turned into steps.
//!
//! How it watches:
//!
//! * Windows: low-level keyboard and mouse hooks on a thread of their own.
//! * Linux (X11): the RECORD extension, with AT-SPI for names and password boxes.
//! * macOS: a listen-only event tap, with the Accessibility API for names and password
//!   boxes. It needs the Accessibility permission; macOS itself also hides typing into
//!   password boxes from every tap (secure input).

use sigma_core::procedures::DemoEvent;

/// Most events one demonstration keeps.
pub const MAX_EVENTS: usize = 5000;

#[cfg(all(feature = "native", target_os = "linux"))]
#[path = "recorder_x11.rs"]
pub(crate) mod x11;

#[cfg(all(feature = "native", target_os = "macos"))]
#[path = "recorder_mac.rs"]
mod mac;

/// Watches the user's mouse and keyboard until [`Recorder::finish`].
pub struct Recorder {
    #[cfg(all(feature = "native", windows))]
    inner: imp::Recorder,
    #[cfg(all(feature = "native", target_os = "linux"))]
    inner: x11::Recorder,
    #[cfg(all(feature = "native", target_os = "macos"))]
    inner: mac::Recorder,
}

impl Recorder {
    /// Whether this build can watch the user on this platform.
    pub fn supported() -> bool {
        cfg!(all(feature = "native", any(windows, target_os = "linux", target_os = "macos")))
    }

    /// Starts watching. Only one recorder runs at a time.
    pub fn start() -> Result<Self, String> {
        #[cfg(all(feature = "native", windows))]
        return imp::Recorder::start().map(|inner| Recorder { inner });
        #[cfg(all(feature = "native", target_os = "linux"))]
        return x11::Recorder::start(false).map(|inner| Recorder { inner });
        #[cfg(all(feature = "native", target_os = "macos"))]
        return mac::Recorder::start().map(|inner| Recorder { inner });
        #[allow(unreachable_code)]
        Err("I can't watch what you do on this device. You can still tell me the steps: \
             \"to make a note, open Notepad, then type hello\"."
            .into())
    }

    /// Stops watching and returns what the user did, oldest first.
    pub fn finish(self) -> Vec<DemoEvent> {
        #[cfg(all(feature = "native", any(windows, target_os = "linux", target_os = "macos")))]
        return self.inner.finish();
        #[allow(unreachable_code)]
        Vec::new()
    }
}

#[cfg(all(feature = "native", windows))]
mod imp {
    use super::MAX_EVENTS;
    use sigma_core::desktop::{Key, MouseButton};
    use sigma_core::procedures::DemoEvent;
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Mutex;
    use std::thread::JoinHandle;
    use std::time::Instant;
    use uiautomation::types::{ControlType, Point};
    use uiautomation::{UIAutomation, UIElement};
    use windows_sys::Win32::Foundation::{LPARAM, LRESULT, POINT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, GetKeyboardLayout, ToUnicodeEx};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, GetAncestor, GetForegroundWindow, GetMessageW, GetWindowThreadProcessId, PeekMessageW,
        PostThreadMessageW, SetWindowsHookExW, UnhookWindowsHookEx, WindowFromPoint, GA_ROOT, KBDLLHOOKSTRUCT,
        LLKHF_INJECTED, LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, PM_NOREMOVE, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_KEYDOWN,
        WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MBUTTONUP, WM_MOUSEWHEEL, WM_QUIT, WM_RBUTTONDOWN,
        WM_RBUTTONUP, WM_SYSKEYDOWN, WM_SYSKEYUP,
    };

    /// A press that moved less than this many pixels is a click, not a drag.
    const CLICK_SLOP: i32 = 6;
    /// One notch of the wheel.
    const WHEEL_DELTA: i32 = 120;

    enum Raw {
        Down(MouseButton, i32, i32),
        Up(MouseButton, i32, i32, Instant),
        Wheel(i32, i32, i32, Instant),
        KeyDown(u32, u32, Instant),
        KeyUp(u32, Instant),
    }

    /// Where the hooks send what they see. The hooks never block on it.
    static SINK: Mutex<Option<Sender<Raw>>> = Mutex::new(None);

    fn send(raw: Raw) {
        if let Ok(sink) = SINK.try_lock() {
            if let Some(tx) = sink.as_ref() {
                let _ = tx.send(raw);
            }
        }
    }

    unsafe extern "system" fn keyboard_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            // SAFETY: for WH_KEYBOARD_LL, lparam points to a KBDLLHOOKSTRUCT.
            let k = unsafe { &*(lparam as *const KBDLLHOOKSTRUCT) };
            if k.flags & LLKHF_INJECTED == 0 {
                let now = Instant::now();
                match wparam as u32 {
                    WM_KEYDOWN | WM_SYSKEYDOWN => send(Raw::KeyDown(k.vkCode, k.scanCode, now)),
                    WM_KEYUP | WM_SYSKEYUP => send(Raw::KeyUp(k.vkCode, now)),
                    _ => {}
                }
            }
        }
        unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) }
    }

    unsafe extern "system" fn mouse_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            // SAFETY: for WH_MOUSE_LL, lparam points to an MSLLHOOKSTRUCT.
            let m = unsafe { &*(lparam as *const MSLLHOOKSTRUCT) };
            if m.flags & LLMHF_INJECTED == 0 {
                let (x, y, now) = (m.pt.x, m.pt.y, Instant::now());
                match wparam as u32 {
                    WM_LBUTTONDOWN => send(Raw::Down(MouseButton::Left, x, y)),
                    WM_LBUTTONUP => send(Raw::Up(MouseButton::Left, x, y, now)),
                    WM_RBUTTONDOWN => send(Raw::Down(MouseButton::Right, x, y)),
                    WM_RBUTTONUP => send(Raw::Up(MouseButton::Right, x, y, now)),
                    WM_MBUTTONDOWN => send(Raw::Down(MouseButton::Middle, x, y)),
                    WM_MBUTTONUP => send(Raw::Up(MouseButton::Middle, x, y, now)),
                    WM_MOUSEWHEEL => send(Raw::Wheel((m.mouseData >> 16) as u16 as i16 as i32, x, y, now)),
                    _ => {}
                }
            }
        }
        unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) }
    }

    pub(super) struct Recorder {
        hook_thread: u32,
        hooks: Option<JoinHandle<()>>,
        worker: Option<JoinHandle<Vec<DemoEvent>>>,
    }

    impl Recorder {
        pub(super) fn start() -> Result<Self, String> {
            let (tx, rx) = channel();
            {
                let mut sink = SINK.lock().map_err(|_| "the recorder is broken")?;
                if sink.is_some() {
                    return Err("I am already watching".into());
                }
                *sink = Some(tx);
            }
            let (ready_tx, ready_rx) = channel();
            let hooks = std::thread::spawn(move || unsafe {
                let mut msg: MSG = std::mem::zeroed();
                // Make this thread's message queue before anyone posts to it.
                PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_NOREMOVE);
                let module = GetModuleHandleW(std::ptr::null());
                let keyboard = SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_hook), module, 0);
                let mouse = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook), module, 0);
                let ok = !keyboard.is_null() && !mouse.is_null();
                let _ = ready_tx.send((GetCurrentThreadId(), ok));
                if ok {
                    // Low-level hooks are called through this thread's message loop.
                    while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {}
                }
                if !keyboard.is_null() {
                    UnhookWindowsHookEx(keyboard);
                }
                if !mouse.is_null() {
                    UnhookWindowsHookEx(mouse);
                }
            });
            let (hook_thread, ok) = ready_rx.recv().map_err(|_| "the recorder did not start")?;
            if !ok {
                let _ = hooks.join();
                if let Ok(mut sink) = SINK.lock() {
                    *sink = None;
                }
                return Err("Windows did not let me watch the keyboard and mouse".into());
            }
            let worker = std::thread::spawn(move || read_events(rx));
            Ok(Recorder { hook_thread, hooks: Some(hooks), worker: Some(worker) })
        }

        pub(super) fn finish(mut self) -> Vec<DemoEvent> {
            self.stop();
            self.worker.take().and_then(|w| w.join().ok()).unwrap_or_default()
        }

        fn stop(&mut self) {
            unsafe {
                PostThreadMessageW(self.hook_thread, WM_QUIT, 0, 0);
            }
            if let Some(h) = self.hooks.take() {
                let _ = h.join();
            }
            // Dropping the sender ends the worker's loop.
            if let Ok(mut sink) = SINK.lock() {
                *sink = None;
            }
        }
    }

    impl Drop for Recorder {
        fn drop(&mut self) {
            if self.hooks.is_some() {
                self.stop();
            }
        }
    }

    /// The process that owns the top-level window under `(x, y)`, or the foreground window.
    fn owner(at: Option<(i32, i32)>) -> u32 {
        unsafe {
            let window = match at {
                Some((x, y)) => GetAncestor(WindowFromPoint(POINT { x, y }), GA_ROOT),
                None => GetForegroundWindow(),
            };
            let mut pid = 0u32;
            if !window.is_null() {
                GetWindowThreadProcessId(window, &mut pid);
            }
            pid
        }
    }

    fn named_kind(t: ControlType) -> bool {
        matches!(
            t,
            ControlType::ListItem
                | ControlType::DataItem
                | ControlType::TreeItem
                | ControlType::Button
                | ControlType::SplitButton
                | ControlType::MenuItem
                | ControlType::TabItem
                | ControlType::Hyperlink
                | ControlType::CheckBox
                | ControlType::RadioButton
        )
    }

    /// The name of the clickable thing under `(x, y)` (or its nearest clickable parent), as
    /// Sigma's screen reading would name it, so a click on it can be replayed by name.
    fn name_at(ua: &UIAutomation, x: i32, y: i32) -> Option<String> {
        let walker = ua.get_control_view_walker().ok()?;
        let mut e: UIElement = ua.element_from_point(Point::new(x, y)).ok()?;
        for _ in 0..4 {
            if e.get_control_type().ok().is_some_and(named_kind) {
                let name = crate::clean_name(&e.get_name().unwrap_or_default());
                return (!name.is_empty()).then_some(name);
            }
            e = walker.get_parent(&e).ok()?;
        }
        None
    }

    fn named_key(vk: u32) -> Option<Key> {
        Some(match vk {
            0x0D => Key::Enter,
            0x09 => Key::Tab,
            0x1B => Key::Escape,
            0x08 => Key::Backspace,
            0x2E => Key::Delete,
            0x25 => Key::Left,
            0x26 => Key::Up,
            0x27 => Key::Right,
            0x28 => Key::Down,
            0x24 => Key::Home,
            0x23 => Key::End,
            0x21 => Key::PageUp,
            0x22 => Key::PageDown,
            0x70..=0x7B => Key::F((vk - 0x70 + 1) as u8),
            _ => return None,
        })
    }

    /// The key for a chord (ctrl+s): letters and digits by their key, others as typed.
    fn chord_key(vk: u32, scan: u32) -> Option<Key> {
        match vk {
            0x20 => Some(Key::Space),
            0x30..=0x39 | 0x41..=0x5A => Some(Key::Char((vk as u8 as char).to_ascii_lowercase())),
            _ => named_key(vk).or_else(|| typed_char(vk, scan, false, false, false).map(Key::Char)),
        }
    }

    /// The character a key types in the foreground app's keyboard layout (Greek letters on a
    /// Greek layout), with Shift, Caps Lock and AltGr as held.
    fn typed_char(vk: u32, scan: u32, shift: bool, caps: bool, altgr: bool) -> Option<char> {
        let mut state = [0u8; 256];
        if shift {
            state[0x10] = 0x80;
        }
        if caps {
            state[0x14] = 0x01;
        }
        if altgr {
            state[0x11] = 0x80;
            state[0x12] = 0x80;
        }
        let mut buf = [0u16; 8];
        unsafe {
            let thread = GetWindowThreadProcessId(GetForegroundWindow(), std::ptr::null_mut());
            let layout = GetKeyboardLayout(thread);
            // Flag 4: do not change the keyboard state (no dead-key side effects).
            let n = ToUnicodeEx(vk, scan, state.as_ptr(), buf.as_mut_ptr(), buf.len() as i32, 4, layout);
            if n != 1 {
                return None;
            }
        }
        char::from_u32(buf[0] as u32).filter(|c| !c.is_control())
    }

    fn read_events(rx: Receiver<Raw>) -> Vec<DemoEvent> {
        let ua = UIAutomation::new().or_else(|_| UIAutomation::new_direct()).ok();
        let me = std::process::id();
        let start = Instant::now();
        let ms = |t: Instant| t.saturating_duration_since(start).as_millis() as u64;
        let mut out: Vec<DemoEvent> = Vec::new();
        // A press: button, where, whether on Sigma's own window, the name there.
        let mut pressed: Option<(MouseButton, i32, i32, bool, Option<String>)> = None;
        let (mut ctrl, mut shift, mut alt, mut win, mut win_alone) = (false, false, false, false, false);
        // Whether the last character typed went into a password box.
        let mut secret = false;
        for raw in rx {
            if out.len() >= MAX_EVENTS {
                continue;
            }
            match raw {
                Raw::Down(button, x, y) => {
                    let own = owner(Some((x, y))) == me;
                    let name = if own { None } else { ua.as_ref().and_then(|ua| name_at(ua, x, y)) };
                    pressed = Some((button, x, y, own, name));
                    secret = false;
                    win_alone = false;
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
                Raw::Wheel(delta, x, y, t) => {
                    if owner(Some((x, y))) == me {
                        continue;
                    }
                    // Up is a positive delta; Sigma's positive lines scroll down.
                    let lines = -delta / WHEEL_DELTA;
                    if lines != 0 {
                        out.push(DemoEvent::Scroll { lines, ms: ms(t) });
                    }
                }
                Raw::KeyUp(vk, t) => match vk {
                    0x10 | 0xA0 | 0xA1 => shift = false,
                    0x11 | 0xA2 | 0xA3 => ctrl = false,
                    0x12 | 0xA4 | 0xA5 => alt = false,
                    0x5B | 0x5C => {
                        win = false;
                        if win_alone && owner(None) != me {
                            out.push(DemoEvent::Key { keys: vec![Key::Meta], ms: ms(t) });
                        }
                        win_alone = false;
                    }
                    _ => {}
                },
                Raw::KeyDown(vk, scan, t) => {
                    match vk {
                        0x10 | 0xA0 | 0xA1 => shift = true,
                        0x11 | 0xA2 | 0xA3 => ctrl = true,
                        0x12 | 0xA4 | 0xA5 => alt = true,
                        0x5B | 0x5C => {
                            win = true;
                            win_alone = true;
                        }
                        _ => {}
                    }
                    if matches!(vk, 0x10..=0x12 | 0xA0..=0xA5 | 0x5B | 0x5C | 0x14) {
                        continue;
                    }
                    win_alone = false;
                    // Typing into Sigma's own window (the chat box) is not part of the lesson.
                    if owner(None) == me {
                        continue;
                    }
                    let caps = unsafe { GetKeyState(0x14) } & 1 == 1;
                    // AltGr (ctrl+alt) typing a character is typing, not a chord.
                    let altgr_char = (ctrl && alt && !win).then(|| typed_char(vk, scan, shift, caps, true)).flatten();
                    if (ctrl || alt || win) && altgr_char.is_none() {
                        let Some(key) = chord_key(vk, scan) else { continue };
                        let mut keys = Vec::new();
                        for (held, k) in [(ctrl, Key::Ctrl), (alt, Key::Alt), (shift, Key::Shift), (win, Key::Meta)] {
                            if held {
                                keys.push(k);
                            }
                        }
                        keys.push(key);
                        keys.truncate(sigma_core::desktop::MAX_CHORD);
                        out.push(DemoEvent::Key { keys, ms: ms(t) });
                        secret = false;
                        continue;
                    }
                    if let Some(key) = named_key(vk) {
                        // Backspace while typing edits the text; Enter, Tab and the rest end it.
                        let keys = if shift && key != Key::Backspace { vec![Key::Shift, key] } else { vec![key] };
                        if secret && key == Key::Backspace {
                            continue;
                        }
                        out.push(DemoEvent::Key { keys, ms: ms(t) });
                        if key != Key::Backspace {
                            secret = false;
                        }
                        continue;
                    }
                    let Some(c) = altgr_char.or_else(|| typed_char(vk, scan, shift, caps, false)) else { continue };
                    // Asked at every keystroke: focus can move into a password box with no
                    // click or key of the user's (the app moves it, a page's script does), and
                    // a character typed there must never be kept. When the question cannot be
                    // answered, the character is not kept either.
                    secret = ua
                        .as_ref()
                        .is_none_or(|ua| ua.get_focused_element().and_then(|e| e.is_password()).unwrap_or(true));
                    if secret {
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
}
