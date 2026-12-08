//! The real keyboard, mouse (enigo) and screen (xcap on Windows and macOS, X11 on Linux).

use crate::{Bounds, DesktopControl, Frame, InputDevice, Press, Screen};
use sigma_core::desktop::{Key, MouseButton};

pub(crate) fn control() -> Result<DesktopControl, String> {
    let input = Box::new(EnigoInput::new()?);
    #[cfg(any(windows, target_os = "macos"))]
    let screen: Box<dyn Screen> = Box::new(xcap_screen::XcapScreen);
    #[cfg(target_os = "linux")]
    let screen: Box<dyn Screen> = Box::new(x11_screen::X11Screen::connect()?);
    Ok(DesktopControl::new(input, screen))
}

struct EnigoInput(enigo::Enigo);

impl EnigoInput {
    fn new() -> Result<Self, String> {
        enigo::Enigo::new(&enigo::Settings::default())
            .map(Self)
            .map_err(|e| format!("cannot reach the keyboard and mouse: {e}"))
    }
}

fn direction(p: Press) -> enigo::Direction {
    match p {
        Press::Down => enigo::Direction::Press,
        Press::Up => enigo::Direction::Release,
        Press::Click => enigo::Direction::Click,
    }
}

fn key(k: Key) -> enigo::Key {
    use enigo::Key as E;
    match k {
        Key::Ctrl => E::Control,
        Key::Shift => E::Shift,
        Key::Alt => E::Alt,
        Key::Meta => E::Meta,
        Key::Enter => E::Return,
        Key::Tab => E::Tab,
        Key::Escape => E::Escape,
        Key::Backspace => E::Backspace,
        Key::Delete => E::Delete,
        Key::Space => E::Space,
        Key::Up => E::UpArrow,
        Key::Down => E::DownArrow,
        Key::Left => E::LeftArrow,
        Key::Right => E::RightArrow,
        Key::Home => E::Home,
        Key::End => E::End,
        Key::PageUp => E::PageUp,
        Key::PageDown => E::PageDown,
        Key::F(n) => [E::F1, E::F2, E::F3, E::F4, E::F5, E::F6, E::F7, E::F8, E::F9, E::F10, E::F11, E::F12]
            [usize::from(n.clamp(1, 12) - 1)],
        Key::Char(c) => E::Unicode(c),
    }
}

impl InputDevice for EnigoInput {
    fn cursor(&mut self) -> Result<(i32, i32), String> {
        use enigo::Mouse;
        self.0.location().map_err(|e| e.to_string())
    }

    fn move_to(&mut self, x: i32, y: i32) -> Result<(), String> {
        use enigo::Mouse;
        self.0.move_mouse(x, y, enigo::Coordinate::Abs).map_err(|e| e.to_string())
    }

    fn button(&mut self, button: MouseButton, press: Press) -> Result<(), String> {
        use enigo::Mouse;
        let b = match button {
            MouseButton::Left => enigo::Button::Left,
            MouseButton::Right => enigo::Button::Right,
            MouseButton::Middle => enigo::Button::Middle,
        };
        self.0.button(b, direction(press)).map_err(|e| e.to_string())
    }

    fn scroll(&mut self, dy: i32) -> Result<(), String> {
        use enigo::Mouse;
        self.0.scroll(dy, enigo::Axis::Vertical).map_err(|e| e.to_string())
    }

    fn text(&mut self, text: &str) -> Result<(), String> {
        use enigo::Keyboard;
        self.0.text(text).map_err(|e| e.to_string())
    }

    fn key(&mut self, k: Key, press: Press) -> Result<(), String> {
        use enigo::Keyboard;
        self.0.key(key(k), direction(press)).map_err(|e| e.to_string())
    }
}

/// The items of what the accessibility API names. None named is an error, so Sigma reads
/// the screen's buttons by sight instead: some apps tell the accessibility API nothing.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn named_items<E>(found: Vec<(crate::ScreenItem, E)>) -> Result<Vec<crate::ScreenItem>, String> {
    if found.is_empty() {
        return Err("nothing on the screen is named to the accessibility API".into());
    }
    Ok(found.into_iter().map(|(item, _)| item).collect())
}

#[cfg(any(windows, target_os = "macos"))]
mod xcap_screen {
    use super::*;

    pub(super) struct XcapScreen;

    fn primary() -> Result<xcap::Monitor, String> {
        let monitors = xcap::Monitor::all().map_err(|e| e.to_string())?;
        let first = monitors.first().cloned().ok_or("no monitor found")?;
        Ok(monitors.into_iter().find(|m| m.is_primary().unwrap_or(false)).unwrap_or(first))
    }

    impl Screen for XcapScreen {
        fn bounds(&mut self) -> Result<Bounds, String> {
            let monitors = xcap::Monitor::all().map_err(|e| e.to_string())?;
            let rects: Vec<(i32, i32, i32, i32)> = monitors
                .iter()
                .filter_map(|m| {
                    let (x, y) = (m.x().ok()?, m.y().ok()?);
                    Some((x, y, x + m.width().ok()? as i32, y + m.height().ok()? as i32))
                })
                .collect();
            let x0 = rects.iter().map(|r| r.0).min().ok_or("no monitor found")?;
            let y0 = rects.iter().map(|r| r.1).min().unwrap_or(0);
            let x1 = rects.iter().map(|r| r.2).max().unwrap_or(0);
            let y1 = rects.iter().map(|r| r.3).max().unwrap_or(0);
            Ok(Bounds { x: x0, y: y0, width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 })
        }

        fn capture(&mut self) -> Result<Frame, String> {
            let image = primary()?.capture_image().map_err(|e| crate::cannot_see(&e.to_string()))?;
            let (width, height) = image.dimensions();
            Ok(Frame { width, height, rgba: image.into_raw() })
        }

        fn origin(&mut self) -> (i32, i32) {
            primary().ok().and_then(|m| Some((m.x().ok()?, m.y().ok()?))).unwrap_or((0, 0))
        }

        fn focused_app(&mut self) -> Option<String> {
            let windows = xcap::Window::all().ok()?;
            windows.into_iter().find(|w| w.is_focused().unwrap_or(false))?.app_name().ok()
        }

        #[cfg(windows)]
        fn items(&mut self) -> Result<Vec<crate::ScreenItem>, String> {
            super::uia::items()
        }

        #[cfg(windows)]
        fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
            super::uia::close_window(name)
        }

        #[cfg(windows)]
        fn windows(&mut self) -> Result<Vec<crate::WindowInfo>, String> {
            super::uia::windows()
        }

        #[cfg(windows)]
        fn focus_window(&mut self, name: &str) -> Result<String, String> {
            super::uia::focus_window(name)
        }

        #[cfg(windows)]
        fn invoke(&mut self, name: &str) -> Result<String, String> {
            super::uia::invoke(name)
        }

        #[cfg(target_os = "macos")]
        fn items(&mut self) -> Result<Vec<crate::ScreenItem>, String> {
            named_items(super::mac::named_elements()?)
        }

        #[cfg(target_os = "macos")]
        fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
            super::mac::close_window(name)
        }

        #[cfg(target_os = "macos")]
        fn focus_window(&mut self, name: &str) -> Result<String, String> {
            super::mac::focus_window(name)
        }

        #[cfg(target_os = "macos")]
        fn invoke(&mut self, name: &str) -> Result<String, String> {
            super::mac::invoke(name)
        }

        #[cfg(target_os = "macos")]
        fn windows(&mut self) -> Result<Vec<crate::WindowInfo>, String> {
            // System furniture that comes and goes on its own is not a window the user opened.
            const SYSTEM: [&str; 7] = [
                "Dock",
                "Window Server",
                "Control Center",
                "Spotlight",
                "SystemUIServer",
                "Notification Center",
                "TextInputMenuAgent",
            ];
            let me = std::process::id();
            let mut out = Vec::new();
            for w in xcap::Window::all().map_err(|e| e.to_string())? {
                let app = w.app_name().unwrap_or_default();
                if w.pid().ok() == Some(me) || SYSTEM.contains(&app.as_str()) {
                    continue;
                }
                let Ok(id) = w.id() else { continue };
                let info = crate::WindowInfo { id: id.into(), title: w.title().unwrap_or_default(), app };
                if w.is_focused().unwrap_or(false) {
                    out.insert(0, info);
                } else {
                    out.push(info);
                }
            }
            Ok(out)
        }
    }
}

/// macOS: what is on screen and the windows, through the Accessibility API (see [`crate::ax`]).
#[cfg(target_os = "macos")]
mod mac {
    use crate::{ax, ScreenItem};

    /// The named things in the front window, with their elements.
    pub(super) fn named_elements() -> Result<Vec<(ScreenItem, ax::Element)>, String> {
        Ok(ax::front_window()?.map(|w| ax::named_elements(&w)).unwrap_or_default())
    }

    /// The window called `name`, front first: its title says it ("memo.txt" in TextEdit for
    /// "memo"), or its app is called so ("textedit"). Its process, element and title; Sigma's
    /// own never.
    fn find(name: &str) -> Result<(i32, ax::Element, String), String> {
        ax::allowed()?;
        let want = name.trim().to_lowercase();
        let want = want.strip_suffix(".app").unwrap_or(&want).to_string();
        let me = std::process::id();
        let windows = xcap::Window::all().map_err(|e| e.to_string())?;
        for w in windows {
            let (Ok(pid), Ok(title)) = (w.pid(), w.title()) else { continue };
            let app = w.app_name().unwrap_or_default().to_lowercase();
            if pid == me || want.is_empty() || !(title.to_lowercase().contains(&want) || app == want) {
                continue;
            }
            let pid = pid as i32;
            let mut found = ax::windows_of(pid);
            if let Some(k) = found.iter().position(|e| ax::title(e) == title) {
                let window = found.swap_remove(k);
                return Ok((pid, window, title));
            }
            if let Some(window) = found.into_iter().next() {
                let title = ax::title(&window);
                return Ok((pid, window, title));
            }
        }
        Err(format!("I can't find a window called \"{name}\""))
    }

    /// Closes the window with its own close button: the one called `name`, or the front one.
    pub(super) fn close_window(name: Option<&str>) -> Result<String, String> {
        let (window, title) = match name {
            Some(n) => {
                let (_, window, title) = find(n)?;
                (window, title)
            }
            None => {
                let window = ax::front_window()?.ok_or("there is no window to close")?;
                let title = ax::title(&window);
                (window, title)
            }
        };
        ax::close(&window).map_err(|e| format!("\"{title}\" can't be closed: {e}"))?;
        Ok(title)
    }

    /// Brings the window called `name` to the front (restored if minimized).
    pub(super) fn focus_window(name: &str) -> Result<String, String> {
        let (pid, window, title) = find(name)?;
        ax::raise(pid, &window).map_err(|e| format!("\"{title}\" can't be brought to the front: {e}"))?;
        Ok(title)
    }

    /// Presses the thing called `name` in the front window, as VoiceOver would.
    pub(super) fn invoke(name: &str) -> Result<String, String> {
        let found = named_elements()?;
        let items: Vec<ScreenItem> = found.iter().map(|(i, _)| i.clone()).collect();
        let item = crate::find_item(&items, name).ok_or_else(|| format!("I can't see \"{name}\" on the screen"))?;
        let k = items.iter().position(|i| i == item).expect("found among them");
        ax::press(&found[k].1).map_err(|e| format!("\"{}\": {e}", item.name))?;
        Ok(item.name.clone())
    }
}

/// Windows UI Automation: the names of what is on screen, as screen readers see them.
#[cfg(windows)]
mod uia {
    use crate::ScreenItem;
    use uiautomation::types::{ControlType, TreeScope};
    use uiautomation::{UIAutomation, UIElement};
    use windows::Win32::Foundation::HWND;

    /// Elements looked at in one window, at most (a huge list stays quick).
    const MAX_ELEMENTS: usize = 3000;
    /// Named items returned, at most.
    const MAX_ITEMS: usize = 400;

    fn err(e: uiautomation::Error) -> String {
        format!("I can't read the screen: {e}")
    }

    /// The desktop and its icons ("Program Manager", or the WorkerW that holds them).
    fn is_desktop(w: &UIElement) -> bool {
        w.get_classname().is_ok_and(|c| c == "Progman" || c == "WorkerW")
    }

    fn kind(t: ControlType) -> Option<&'static str> {
        Some(match t {
            ControlType::ListItem | ControlType::DataItem | ControlType::TreeItem => "item",
            ControlType::Button | ControlType::SplitButton => "button",
            ControlType::MenuItem => "menu item",
            ControlType::TabItem => "tab",
            ControlType::Hyperlink => "link",
            ControlType::CheckBox => "check box",
            ControlType::RadioButton => "option",
            _ => return None,
        })
    }

    /// Closes a top-level window the way its close button does (UI Automation's
    /// WindowPattern): the one whose title says `name` ("Untitled - Notepad" for "notepad";
    /// "explorer" also means any File Explorer window), or with no name the front one.
    /// Sigma's own window, the desktop and the taskbar are never closed.
    pub(super) fn close_window(name: Option<&str>) -> Result<String, String> {
        use uiautomation::patterns::UIWindowPattern;
        let ua = UIAutomation::new().or_else(|_| UIAutomation::new_direct()).map_err(err)?;
        let root = ua.get_root_element().map_err(err)?;
        let all = ua.create_true_condition().map_err(err)?;
        let windows = root.find_all(TreeScope::Children, &all).map_err(err)?;
        let me = std::process::id();
        let closable = |w: &&UIElement| {
            w.get_process_id().ok() != Some(me)
                && !is_desktop(w)
                && w.get_classname().map_or(true, |c| c != "Shell_TrayWnd" && c != "Shell_SecondaryTrayWnd")
        };
        let window = match name {
            None => windows.iter().filter(closable).find(|w| !w.is_offscreen().unwrap_or(true)),
            Some(name) => {
                let want = name.trim().to_lowercase();
                let explorer = want.contains("explorer");
                windows.iter().filter(closable).find(|w| {
                    let title = w.get_name().unwrap_or_default().to_lowercase();
                    title.contains(&want) || (explorer && w.get_classname().is_ok_and(|c| c == "CabinetWClass"))
                })
            }
        };
        let window = window.ok_or_else(|| match name {
            Some(n) => format!("I can't find a window called \"{n}\""),
            None => "there is no window to close".to_string(),
        })?;
        let title = window.get_name().unwrap_or_default();
        let pattern =
            window.get_pattern::<UIWindowPattern>().map_err(|_| format!("\"{title}\" can't be closed this way"))?;
        pattern.close().map_err(err)?;
        Ok(title)
    }

    /// Brings the top-level window whose title says `name` ("memo.txt - Notepad" for
    /// "notepad") to the front: restored if minimized, then focused. Sigma's own never.
    pub(super) fn focus_window(name: &str) -> Result<String, String> {
        use uiautomation::patterns::UIWindowPattern;
        use uiautomation::types::WindowVisualState;
        let ua = UIAutomation::new().or_else(|_| UIAutomation::new_direct()).map_err(err)?;
        let root = ua.get_root_element().map_err(err)?;
        let all = ua.create_true_condition().map_err(err)?;
        let windows = root.find_all(TreeScope::Children, &all).map_err(err)?;
        let me = std::process::id();
        let want = name.trim().to_lowercase();
        let want = want.strip_suffix(".exe").unwrap_or(&want).to_string();
        let window = windows
            .iter()
            .filter(|w| w.get_process_id().ok() != Some(me) && !is_desktop(w))
            .find(|w| {
                let title = w.get_name().unwrap_or_default().to_lowercase();
                let class = w.get_classname().unwrap_or_default().to_lowercase();
                !want.is_empty() && (title.contains(&want) || class == want)
            })
            .ok_or_else(|| format!("I can't find a window called \"{name}\""))?;
        let title = window.get_name().unwrap_or_default();
        if let Ok(pattern) = window.get_pattern::<UIWindowPattern>() {
            if pattern.get_window_visual_state().is_ok_and(|s| s == WindowVisualState::Minimized) {
                let _ = pattern.set_window_visual_state(WindowVisualState::Normal);
            }
        }
        if window.set_focus().is_err() {
            use windows::Win32::UI::WindowsAndMessaging::SetForegroundWindow;
            let hwnd = handle(window).ok_or_else(|| format!("\"{title}\" can't be brought to the front"))?;
            // SAFETY: a plain Win32 call on a window handle UI Automation just gave.
            if !unsafe { SetForegroundWindow(hwnd) }.as_bool() {
                return Err(format!("\"{title}\" can't be brought to the front"));
            }
        }
        Ok(title)
    }

    /// The top-level window really showing at (x, y) on the desktop.
    fn top_window_at(x: i32, y: i32) -> HWND {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::UI::WindowsAndMessaging::{GetAncestor, WindowFromPoint, GA_ROOT};
        // SAFETY: plain Win32 queries with no pointers held.
        unsafe { GetAncestor(WindowFromPoint(POINT { x, y }), GA_ROOT) }
    }

    fn class_of(hwnd: HWND) -> String {
        use windows::Win32::UI::WindowsAndMessaging::GetClassNameW;
        let mut buf = [0u16; 64];
        // SAFETY: the buffer outlives the call and its length is passed.
        let n = unsafe { GetClassNameW(hwnd, &mut buf) };
        String::from_utf16_lossy(&buf[..n.max(0) as usize])
    }

    fn handle(w: &UIElement) -> Option<HWND> {
        w.get_native_window_handle().ok().map(HWND::from)
    }

    /// Whether a point of window `w` is really showing, not covered by another window. The
    /// desktop's icons show where the desktop itself (Progman or a WorkerW) is on top.
    fn shows(w: &UIElement, hwnd: Option<HWND>, (x, y): (i32, i32)) -> bool {
        let top = top_window_at(x, y);
        if is_desktop(w) {
            let c = class_of(top);
            return c == "Progman" || c == "WorkerW";
        }
        hwnd.is_some_and(|h| h == top)
    }

    /// The top-level windows, front first: Sigma's own, the desktop, the taskbar and the
    /// shell's pop-ups (Start, search: CoreWindow) left out. Minimized ones come last.
    pub(super) fn windows() -> Result<Vec<crate::WindowInfo>, String> {
        let ua = UIAutomation::new().or_else(|_| UIAutomation::new_direct()).map_err(err)?;
        let root = ua.get_root_element().map_err(err)?;
        let all = ua.create_true_condition().map_err(err)?;
        let windows = root.find_all(TreeScope::Children, &all).map_err(err)?;
        let me = std::process::id();
        let (mut shown, mut hidden) = (Vec::new(), Vec::new());
        for w in &windows {
            let class = w.get_classname().unwrap_or_default();
            if w.get_process_id().ok() == Some(me)
                || is_desktop(w)
                || matches!(class.as_str(), "Shell_TrayWnd" | "Shell_SecondaryTrayWnd" | "Windows.UI.Core.CoreWindow")
            {
                continue;
            }
            let Ok(handle) = w.get_native_window_handle() else { continue };
            let id = isize::from(handle) as u64;
            if id == 0 {
                continue;
            }
            let info = crate::WindowInfo { id, title: w.get_name().unwrap_or_default(), app: class };
            if w.is_offscreen().unwrap_or(true) {
                hidden.push(info);
            } else {
                shown.push(info);
            }
        }
        shown.extend(hidden);
        Ok(shown)
    }

    /// Presses the thing called `name` in the front window (or on the desktop) with UI
    /// Automation's Invoke pattern, as a screen reader would.
    pub(super) fn invoke(name: &str) -> Result<String, String> {
        use uiautomation::patterns::UIInvokePattern;
        let found = named_elements()?;
        let items: Vec<ScreenItem> = found.iter().map(|(i, _)| i.clone()).collect();
        let item = crate::find_item(&items, name).ok_or_else(|| format!("I can't see \"{name}\" on the screen"))?;
        let k = items.iter().position(|i| i == item).expect("found among them");
        let pattern = found[k]
            .1
            .get_pattern::<UIInvokePattern>()
            .map_err(|_| format!("\"{}\" can't be pressed that way", item.name))?;
        pattern.invoke().map_err(err)?;
        Ok(item.name.clone())
    }

    pub(super) fn items() -> Result<Vec<ScreenItem>, String> {
        Ok(named_elements()?.into_iter().map(|(i, _)| i).collect())
    }

    /// The named things in the front window and on the desktop, with their elements.
    fn named_elements() -> Result<Vec<(ScreenItem, UIElement)>, String> {
        use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
        // COM may already be set up on this thread in another mode (Flutter's): then use it.
        let ua = UIAutomation::new().or_else(|_| UIAutomation::new_direct()).map_err(err)?;
        let root = ua.get_root_element().map_err(err)?;
        let all = ua.create_true_condition().map_err(err)?;
        let windows = root.find_all(TreeScope::Children, &all).map_err(err)?;
        let me = std::process::id();
        let candidate = |w: &&UIElement| {
            w.get_process_id().ok() != Some(me)
                && !w.is_offscreen().unwrap_or(true)
                && !is_desktop(w)
                && w.get_classname().map_or(true, |c| c != "Shell_TrayWnd" && c != "Shell_SecondaryTrayWnd")
        };
        // The window the user is working in: the foreground one unless it is Sigma's own;
        // else the first, front to back, that really shows at its own centre (a suspended
        // app's window can be listed without being seen).
        // SAFETY: a plain Win32 query.
        let foreground = unsafe { GetForegroundWindow() };
        let front = windows.iter().filter(candidate).find(|w| handle(w) == Some(foreground)).or_else(|| {
            windows.iter().filter(candidate).find(|w| {
                w.get_bounding_rectangle().is_ok_and(|r| {
                    shows(w, handle(w), (r.get_left() + r.get_width() / 2, r.get_top() + r.get_height() / 2))
                })
            })
        });
        let mut out = Vec::new();
        for w in front.into_iter().chain(windows.iter().filter(|w| is_desktop(w))) {
            let hwnd = handle(w);
            let Ok(elements) = w.find_all(TreeScope::Descendants, &all) else { continue };
            for e in elements.iter().take(MAX_ELEMENTS) {
                let Some(kind) = e.get_control_type().ok().and_then(kind) else { continue };
                if e.is_offscreen().unwrap_or(true) {
                    continue;
                }
                let name = crate::clean_name(&e.get_name().unwrap_or_default());
                if name.is_empty() {
                    continue;
                }
                let Ok(r) = e.get_bounding_rectangle() else { continue };
                // No real place on screen (a box at the very corner): it cannot be clicked.
                if r.get_width() <= 0 || r.get_height() <= 0 || (r.get_left() <= 0 && r.get_top() <= 0) {
                    continue;
                }
                let center = (r.get_left() + r.get_width() / 2, r.get_top() + r.get_height() / 2);
                // Covered by another window: not something the user can see or click.
                if !shows(w, hwnd, center) {
                    continue;
                }
                let size = (r.get_width(), r.get_height());
                out.push((ScreenItem { name, kind: kind.to_string(), center, size }, e.clone()));
                if out.len() == MAX_ITEMS {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(target_os = "linux")]
mod x11_screen {
    use super::*;
    use crate::atspi::{Atspi, Node};
    use x11rb::connection::Connection;
    use x11rb::protocol::xproto::{
        AtomEnum, ClientMessageEvent, ConfigureWindowAux, ConnectionExt, EventMask, ImageFormat, InputFocus, StackMode,
        Window,
    };
    use x11rb::rust_connection::RustConnection;
    use x11rb::CURRENT_TIME;

    /// "The request comes from a pager or a user's tool", as EWMH asks such tools to say.
    const SOURCE_PAGER: u32 = 2;

    pub(super) struct X11Screen {
        conn: RustConnection,
        root: Window,
        /// The accessibility bus, once reached.
        atspi: Option<Atspi>,
    }

    impl X11Screen {
        pub(super) fn connect() -> Result<Self, String> {
            let (conn, n) = x11rb::connect(None)
                .map_err(|e| format!("cannot reach the X11 display (Wayland is not supported): {e}"))?;
            let root = conn.setup().roots[n].root;
            Ok(Self { conn, root, atspi: None })
        }

        fn atom(&self, name: &str) -> Option<u32> {
            Some(self.conn.intern_atom(false, name.as_bytes()).ok()?.reply().ok()?.atom)
        }

        fn property(&self, window: Window, atom: u32, kind: u32) -> Option<Vec<u8>> {
            Some(self.conn.get_property(false, window, atom, kind, 0, 1024).ok()?.reply().ok()?.value)
        }

        fn words(&self, window: Window, name: &str, kind: AtomEnum) -> Vec<u32> {
            let Some(bytes) = self.atom(name).and_then(|a| self.property(window, a, kind.into())) else {
                return Vec::new();
            };
            bytes.as_chunks::<4>().0.iter().map(|c| u32::from_ne_bytes(*c)).collect()
        }

        /// The accessibility bus, reached on first use (and again after it went away).
        fn atspi(&mut self) -> Result<&Atspi, String> {
            if self.atspi.as_ref().is_some_and(|a| a.apps().is_err()) {
                self.atspi = None;
            }
            if self.atspi.is_none() {
                self.atspi = Some(Atspi::connect()?);
            }
            Ok(self.atspi.as_ref().expect("just set"))
        }

        /// The window manager's client windows, bottom to top.
        fn clients(&self) -> Result<Vec<Window>, String> {
            let stacking = self.words(self.root, "_NET_CLIENT_LIST_STACKING", AtomEnum::WINDOW);
            if !stacking.is_empty() {
                return Ok(stacking);
            }
            let list = self.words(self.root, "_NET_CLIENT_LIST", AtomEnum::WINDOW);
            // An empty list is no window open, from a window manager that lists them.
            if list.is_empty() && !self.supports("_NET_CLIENT_LIST") {
                return Err("the window manager does not list its windows".into());
            }
            Ok(list)
        }

        fn title(&self, window: Window) -> String {
            self.atom("_NET_WM_NAME")
                .zip(self.atom("UTF8_STRING"))
                .and_then(|(n, u)| self.property(window, n, u))
                .filter(|t| !t.is_empty())
                .or_else(|| self.property(window, AtomEnum::WM_NAME.into(), AtomEnum::STRING.into()))
                .map(|t| String::from_utf8_lossy(&t).into_owned())
                .unwrap_or_default()
        }

        fn pid(&self, window: Window) -> Option<u32> {
            self.words(window, "_NET_WM_PID", AtomEnum::CARDINAL).first().copied()
        }

        /// Whether the window manager does what an EWMH `request` asks.
        fn supports(&self, request: &str) -> bool {
            self.atom(request).is_some_and(|a| self.words(self.root, "_NET_SUPPORTED", AtomEnum::ATOM).contains(&a))
        }

        /// The window called `name`, front first: its title says it ("memo.txt - Mousepad"
        /// for "mousepad"), or its app is called so. Sigma's own windows never.
        fn find_window(&self, name: &str) -> Option<Window> {
            let want = name.trim().to_lowercase();
            if want.is_empty() {
                return None;
            }
            let me = std::process::id();
            self.clients().ok()?.into_iter().rev().find(|&w| {
                self.pid(w) != Some(me)
                    && (self.title(w).to_lowercase().contains(&want)
                        || self.app_of(w).is_some_and(|a| a.to_lowercase() == want))
            })
        }

        /// Sends a window manager message about `window` to the root window, as EWMH says.
        fn tell_wm(&self, window: Window, message: &str, data: [u32; 5]) -> Result<(), String> {
            let kind = self.atom(message).ok_or("the display does not answer")?;
            let event = ClientMessageEvent::new(32, window, kind, data);
            self.conn
                .send_event(false, self.root, EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY, event)
                .map_err(|e| e.to_string())?;
            self.conn.flush().map_err(|e| e.to_string())
        }

        /// Asks `window` to close itself, as its close button would (ICCCM's WM_DELETE_WINDOW),
        /// for when no window manager closes windows.
        fn ask_to_close(&self, window: Window) -> Result<(), String> {
            let protocols = self.atom("WM_PROTOCOLS").ok_or("the display does not answer")?;
            let delete = self.atom("WM_DELETE_WINDOW").ok_or("the display does not answer")?;
            if !self.words(window, "WM_PROTOCOLS", AtomEnum::ATOM).contains(&delete) {
                return Err("it can't be closed this way".into());
            }
            let event = ClientMessageEvent::new(32, window, protocols, [delete, CURRENT_TIME, 0, 0, 0]);
            self.conn.send_event(false, window, EventMask::NO_EVENT, event).map_err(|e| e.to_string())?;
            self.conn.flush().map_err(|e| e.to_string())
        }

        /// The front window's process and title, when a window manager says which it is.
        fn front(&self) -> Option<(u32, String)> {
            let window = self.active_window().filter(|&w| w != 0)?;
            Some((self.pid(window)?, self.title(window)))
        }

        /// The named things in the front window and on the desktop, with their objects.
        fn named_elements(&mut self) -> Result<Vec<(crate::ScreenItem, Node)>, String> {
            let front = self.front();
            let desktop_pids = self.desktop_pids();
            let atspi = self.atspi()?;
            let mut windows: Vec<Node> =
                atspi.front_window(front.as_ref().map(|(p, t)| (*p, t.as_str()))).into_iter().collect();
            windows.extend(atspi.desktops(&desktop_pids));
            Ok(atspi.named_elements(&windows))
        }

        /// The processes that draw the desktop (its window is of EWMH's desktop type).
        fn desktop_pids(&self) -> Vec<u32> {
            let Some(desktop) = self.atom("_NET_WM_WINDOW_TYPE_DESKTOP") else { return Vec::new() };
            let mut pids: Vec<u32> = self
                .clients()
                .unwrap_or_default()
                .into_iter()
                .filter(|&w| self.words(w, "_NET_WM_WINDOW_TYPE", AtomEnum::ATOM).contains(&desktop))
                .filter_map(|w| self.pid(w))
                .collect();
            pids.dedup();
            pids
        }
    }

    impl Screen for X11Screen {
        fn bounds(&mut self) -> Result<Bounds, String> {
            let g = self.conn.get_geometry(self.root).map_err(|e| e.to_string())?.reply().map_err(|e| e.to_string())?;
            Ok(Bounds { x: 0, y: 0, width: g.width.into(), height: g.height.into() })
        }

        fn capture(&mut self) -> Result<Frame, String> {
            let b = self.bounds()?;
            let (w, h) = (b.width as u16, b.height as u16);
            let image = self
                .conn
                .get_image(ImageFormat::Z_PIXMAP, self.root, 0, 0, w, h, !0)
                .map_err(|e| e.to_string())?
                .reply()
                .map_err(|e| e.to_string())?;
            if image.depth < 24 || image.data.len() < usize::from(w) * usize::from(h) * 4 {
                return Err(format!("unsupported X11 screen depth {}", image.depth));
            }
            // 24/32-bit TrueColor is BGRX in memory.
            let mut rgba = image.data;
            for px in rgba.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
                px[3] = 255;
            }
            Ok(Frame { width: b.width, height: b.height, rgba })
        }

        fn focused_app(&mut self) -> Option<String> {
            let window = self.active_window()?;
            self.app_of(window)
        }

        fn windows(&mut self) -> Result<Vec<crate::WindowInfo>, String> {
            let list = self.clients()?;
            let me = std::process::id();
            let active = self.active_window();
            let mut out = Vec::new();
            // Bottom to top in the list: reversed, so the front window comes first.
            for &window in list.iter().rev() {
                if self.pid(window) == Some(me) {
                    continue;
                }
                let info = crate::WindowInfo {
                    id: window.into(),
                    title: self.title(window),
                    app: self.app_of(window).unwrap_or_default(),
                };
                if Some(window) == active {
                    out.insert(0, info);
                } else {
                    out.push(info);
                }
            }
            Ok(out)
        }

        fn items(&mut self) -> Result<Vec<crate::ScreenItem>, String> {
            named_items(self.named_elements()?)
        }

        /// Closes the window as its close button would: the window manager is asked
        /// (`_NET_CLOSE_WINDOW`), else the window itself (`WM_DELETE_WINDOW`). Never killed.
        fn close_window(&mut self, name: Option<&str>) -> Result<String, String> {
            let me = std::process::id();
            let window = match name {
                Some(n) => self.find_window(n).ok_or_else(|| format!("I can't find a window called \"{n}\""))?,
                None => self
                    .active_window()
                    .filter(|&w| w != 0 && self.pid(w) != Some(me))
                    .ok_or("there is no window to close")?,
            };
            let title = self.title(window);
            if self.supports("_NET_CLOSE_WINDOW") {
                self.tell_wm(window, "_NET_CLOSE_WINDOW", [CURRENT_TIME, SOURCE_PAGER, 0, 0, 0])?;
            } else {
                self.ask_to_close(window).map_err(|e| format!("\"{title}\": {e}"))?;
            }
            Ok(title)
        }

        /// Brings the window to the front: the window manager is asked (`_NET_ACTIVE_WINDOW`,
        /// which also restores a minimized one), else it is raised and given the keyboard.
        fn focus_window(&mut self, name: &str) -> Result<String, String> {
            let window = self.find_window(name).ok_or_else(|| format!("I can't find a window called \"{name}\""))?;
            let title = self.title(window);
            if self.supports("_NET_ACTIVE_WINDOW") {
                self.tell_wm(window, "_NET_ACTIVE_WINDOW", [SOURCE_PAGER, CURRENT_TIME, 0, 0, 0])?;
            } else {
                let fail = |e: String| format!("\"{title}\" can't be brought to the front: {e}");
                self.conn.map_window(window).map_err(|e| fail(e.to_string()))?;
                self.conn
                    .configure_window(window, &ConfigureWindowAux::new().stack_mode(StackMode::ABOVE))
                    .map_err(|e| fail(e.to_string()))?;
                self.conn.set_input_focus(InputFocus::PARENT, window, CURRENT_TIME).map_err(|e| fail(e.to_string()))?;
                self.conn.flush().map_err(|e| fail(e.to_string()))?;
            }
            Ok(title)
        }

        /// Presses the thing called `name` with its accessibility action, as a screen reader
        /// would.
        fn invoke(&mut self, name: &str) -> Result<String, String> {
            let found = self.named_elements()?;
            let items: Vec<crate::ScreenItem> = found.iter().map(|(i, _)| i.clone()).collect();
            let item = crate::find_item(&items, name).ok_or_else(|| format!("I can't see \"{name}\" on the screen"))?;
            let k = items.iter().position(|i| i == item).expect("found among them");
            self.atspi()?.press(&found[k].1).map_err(|e| format!("\"{}\": {e}", item.name))?;
            Ok(item.name.clone())
        }
    }

    impl X11Screen {
        fn active_window(&self) -> Option<Window> {
            self.words(self.root, "_NET_ACTIVE_WINDOW", AtomEnum::WINDOW).first().copied()
        }

        fn app_of(&self, window: Window) -> Option<String> {
            // WM_CLASS is "instance\0class\0"; the class names the app.
            let class = self.property(window, AtomEnum::WM_CLASS.into(), AtomEnum::STRING.into())?;
            let mut parts = class.split(|b| *b == 0).filter(|p| !p.is_empty());
            let instance = parts.next()?;
            let name = parts.next().unwrap_or(instance);
            Some(String::from_utf8_lossy(name).into_owned())
        }
    }
}

/// The real X11 display and accessibility bus, with a GTK window to work on. Needs a window
/// manager, the accessibility bus and python3-gi: CI runs these under Xvfb, openbox and
/// dbus-run-session (`cargo test -p sigma-desktop -- --ignored`).
#[cfg(all(test, target_os = "linux"))]
pub(crate) mod linux_tests {
    use super::x11_screen::X11Screen;
    use crate::Screen;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command};
    use std::time::{Duration, Instant};

    /// A GTK test window; closed (killed if it must be) when dropped.
    pub(crate) struct Fixture {
        child: Child,
        pub(crate) out: PathBuf,
        pub(crate) title: String,
    }

    impl Fixture {
        pub(crate) fn open(dir: &Path, title: &str) -> Self {
            let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gtk_window.py");
            let out = dir.join(format!("{}.out", title.replace(' ', "_")));
            // The system's Python, which has GTK's bindings (SIGMA_PYTHON names another).
            let python = std::env::var("SIGMA_PYTHON").unwrap_or_else(|_| "python3".into());
            let child = Command::new(python).arg(script).arg(&out).arg(title).spawn().expect("python3 runs");
            Self { child, out, title: title.to_string() }
        }

        pub(crate) fn pressed(&self) -> usize {
            std::fs::read_to_string(&self.out).map(|s| s.lines().count()).unwrap_or(0)
        }

        pub(crate) fn exited(&mut self) -> bool {
            self.child.try_wait().ok().flatten().is_some()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    pub(crate) fn wait_for<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            if let Some(t) = f() {
                return t;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub(crate) fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sigma-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn front_title(screen: &mut X11Screen) -> Option<String> {
        Some(screen.windows().ok()?.first()?.title.clone())
    }

    #[test]
    #[ignore = "needs X11 with a window manager, the accessibility bus and python3-gi"]
    fn a_real_window_is_read_pressed_focused_and_closed() {
        let dir = temp_dir("x11");
        let mut screen = X11Screen::connect().expect("an X11 display");
        let mut first = Fixture::open(&dir, "Sigma Fixture");
        wait_for("the first window", || (front_title(&mut screen)? == first.title).then_some(()));
        let second = Fixture::open(&dir, "Other Fixture");
        wait_for("the second window", || (front_title(&mut screen)? == second.title).then_some(()));

        // Brought to the front by name, then its buttons are read by name.
        assert_eq!(screen.focus_window("sigma fixture").unwrap(), "Sigma Fixture");
        wait_for("the first window in front", || (front_title(&mut screen)? == "Sigma Fixture").then_some(()));
        let app = screen.focused_app().unwrap_or_default();
        assert!(app.to_lowercase().contains("gtk_window"), "{app:?} {:?}", screen.windows());
        let items = wait_for("the window's names", || {
            let items = screen.items().ok()?;
            items.iter().any(|i| i.name == "Press me").then_some(items)
        });
        let press = items.iter().find(|i| i.name == "Press me").unwrap();
        assert_eq!(press.kind, "button", "{items:?}");
        assert!(press.size.0 > 0 && press.size.1 > 0 && press.center.0 > 60 && press.center.1 > 60, "{press:?}");
        let remember = items.iter().find(|i| i.name == "Remember").expect("the check box");
        assert_eq!(remember.kind, "check box");
        assert!(!items.iter().any(|i| i.name == "Other Fixture"), "only the front window: {items:?}");

        // Pressed by name, without the mouse.
        assert_eq!(screen.invoke("press me").unwrap(), "Press me");
        wait_for("the press", || (first.pressed() == 1).then_some(()));
        assert!(screen.invoke("nothing like this").is_err());

        // Closed as its close button would.
        assert_eq!(screen.close_window(Some("sigma fixture")).unwrap(), "Sigma Fixture");
        wait_for("the window to close", || first.exited().then_some(()));
        assert!(screen.windows().unwrap().iter().all(|w| w.title != "Sigma Fixture"));
        assert!(screen.focus_window("sigma fixture").is_err());
        assert_eq!(screen.close_window(None).unwrap(), "Other Fixture");

        // With no window left nothing is named, which is an error: Sigma then reads the
        // screen's buttons by sight.
        wait_for("every window to close", || screen.windows().ok()?.is_empty().then_some(()));
        assert!(screen.items().is_err());
    }

    /// Real input on a real window: XTEST stands in for the user (the test's display has no
    /// keyboard), so the recorder is told to keep made-up input here.
    #[test]
    #[ignore = "needs X11 with a window manager, the accessibility bus and python3-gi"]
    fn a_demonstration_is_recorded_with_names_and_without_passwords() {
        use crate::recorder::x11::Recorder;
        use enigo::{Button, Coordinate, Direction, Enigo, Keyboard, Mouse, Settings};
        use sigma_core::desktop::{Key, MouseButton};
        use sigma_core::procedures::DemoEvent;
        let dir = temp_dir("record");
        let mut screen = X11Screen::connect().expect("an X11 display");
        let fixture = Fixture::open(&dir, "Record Fixture");
        wait_for("the window", || (front_title(&mut screen)? == fixture.title).then_some(()));
        let remember = wait_for("the check box", || {
            screen.items().ok()?.into_iter().find(|i| i.name == "Remember").map(|i| i.center)
        });
        let pause = || std::thread::sleep(Duration::from_millis(400));
        let mut enigo = Enigo::new(&Settings::default()).unwrap();

        // Made-up input is left out.
        let recorder = Recorder::start(false).unwrap();
        assert!(Recorder::start(false).is_err(), "one at a time");
        enigo.move_mouse(remember.0, remember.1, Coordinate::Abs).unwrap();
        enigo.button(Button::Left, Direction::Click).unwrap();
        pause();
        assert_eq!(recorder.finish(), []);

        let recorder = Recorder::start(true).unwrap();
        pause();
        enigo.button(Button::Left, Direction::Click).unwrap();
        pause();
        enigo.key(enigo::Key::Tab, Direction::Click).unwrap();
        pause();
        enigo.text("hi").unwrap();
        pause();
        enigo.key(enigo::Key::Tab, Direction::Click).unwrap();
        pause();
        enigo.text("pw").unwrap();
        pause();
        let events = recorder.finish();
        let kinds: Vec<String> = events
            .iter()
            .map(|e| match e {
                DemoEvent::Click { button: MouseButton::Left, name, .. } => {
                    format!("click {}", name.as_deref().unwrap_or("?"))
                }
                DemoEvent::Key { keys, .. } if keys == &[Key::Tab] => "tab".into(),
                DemoEvent::Text { c, .. } => c.to_string(),
                DemoEvent::Secret { .. } => "secret".into(),
                other => format!("{other:?}"),
            })
            .collect();
        assert_eq!(kinds, ["click Remember", "tab", "h", "i", "tab", "secret"]);
    }
}
