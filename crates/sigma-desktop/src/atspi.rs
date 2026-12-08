//! Linux accessibility (AT-SPI, over D-Bus): the names of what is on screen as screen readers
//! such as Orca see them, to read them, find them and press them by name.
//!
//! Every question goes to the accessibility bus with a short timeout, so an app that hangs
//! cannot hang Sigma: its names are simply missing. Apps that only show their names while a
//! screen reader runs (Chromium, Electron) show none here, and Sigma's OCR reads them instead.

use crate::ScreenItem;
use std::collections::VecDeque;
use std::time::Duration;
use zbus::blocking::Connection;
use zbus::zvariant::{OwnedObjectPath, OwnedValue};

const ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
const COMPONENT: &str = "org.a11y.atspi.Component";
const ACTION: &str = "org.a11y.atspi.Action";
const PROPERTIES: &str = "org.freedesktop.DBus.Properties";
/// The registry, whose children are the apps on the desktop.
const REGISTRY: &str = "org.a11y.atspi.Registry";
const ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";
/// The path AT-SPI uses for "no object".
const NULL_PATH: &str = "/org/a11y/atspi/null";
/// Coordinates relative to the screen (not the window).
const SCREEN_COORDS: u32 = 0;

/// Elements looked at in one window, at most (a huge list stays quick).
const MAX_ELEMENTS: usize = 3000;
/// Named items returned, at most.
const MAX_ITEMS: usize = 400;
/// How long one question to an app may take.
const TIMEOUT: Duration = Duration::from_secs(2);
/// Levels walked down from a window to the deepest thing at a point.
const MAX_DEPTH: usize = 64;

/// AT-SPI roles (`AtspiRole`) this module looks at.
pub(crate) mod role {
    pub const CHECK_BOX: u32 = 7;
    pub const CHECK_MENU_ITEM: u32 = 8;
    pub const DESKTOP_ICON: u32 = 13;
    pub const DESKTOP_FRAME: u32 = 14;
    pub const ICON: u32 = 26;
    pub const LIST_ITEM: u32 = 32;
    pub const MENU_ITEM: u32 = 35;
    pub const PAGE_TAB: u32 = 37;
    pub const PASSWORD_TEXT: u32 = 40;
    pub const BUTTON: u32 = 43;
    pub const RADIO_BUTTON: u32 = 44;
    pub const RADIO_MENU_ITEM: u32 = 45;
    pub const TABLE_CELL: u32 = 56;
    pub const TOGGLE_BUTTON: u32 = 62;
    pub const LINK: u32 = 88;
    pub const TREE_ITEM: u32 = 91;
    pub const PUSH_BUTTON_MENU: u32 = 129;
}

/// AT-SPI states (`AtspiStateType`): bits in a pair of 32-bit words.
pub(crate) mod state {
    pub const ACTIVE: u32 = 1;
    pub const FOCUSED: u32 = 12;
    pub const SHOWING: u32 = 25;
    pub const VISIBLE: u32 = 30;
}

/// What an AT-SPI role is, in the plain words of [`ScreenItem::kind`].
pub(crate) fn kind(role: u32) -> Option<&'static str> {
    use role::*;
    Some(match role {
        LIST_ITEM | TREE_ITEM | TABLE_CELL | ICON | DESKTOP_ICON => "item",
        BUTTON | TOGGLE_BUTTON | PUSH_BUTTON_MENU => "button",
        MENU_ITEM | CHECK_MENU_ITEM | RADIO_MENU_ITEM => "menu item",
        PAGE_TAB => "tab",
        LINK => "link",
        CHECK_BOX => "check box",
        RADIO_BUTTON => "option",
        _ => return None,
    })
}

/// The set of states of an object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct States(u64);

impl States {
    fn from_words(words: &[u32]) -> Self {
        let low = u64::from(words.first().copied().unwrap_or(0));
        let high = u64::from(words.get(1).copied().unwrap_or(0));
        Self(low | high << 32)
    }

    pub(crate) fn has(self, s: u32) -> bool {
        s < 64 && self.0 & (1 << s) != 0
    }

    /// On screen: showing and visible.
    pub(crate) fn shown(self) -> bool {
        self.has(state::SHOWING) && self.has(state::VISIBLE)
    }
}

/// An accessible object: the app's bus name and the object's path in it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Node {
    pub bus: String,
    pub path: OwnedObjectPath,
}

impl Node {
    fn from_pair((bus, path): (String, OwnedObjectPath)) -> Option<Self> {
        (!bus.is_empty() && path.as_str() != NULL_PATH).then_some(Self { bus, path })
    }
}

/// A connection to the accessibility bus.
pub(crate) struct Atspi {
    conn: Connection,
}

fn err(e: zbus::Error) -> String {
    format!("I can't read the screen: {e}")
}

impl Atspi {
    /// Connects to the accessibility bus (its address is asked of the session bus).
    pub(crate) fn connect() -> Result<Self, String> {
        let address = match std::env::var("AT_SPI_BUS_ADDRESS") {
            Ok(a) if !a.is_empty() => a,
            _ => {
                let session = Connection::session()
                    .map_err(|e| format!("I can't reach the desktop's accessibility service (no session bus): {e}"))?;
                let reply = session
                    .call_method(Some("org.a11y.Bus"), "/org/a11y/bus", Some("org.a11y.Bus"), "GetAddress", &())
                    .map_err(|e| format!("the desktop's accessibility service is not running: {e}"))?;
                reply.body().deserialize::<String>().map_err(err)?
            }
        };
        let conn = zbus::blocking::connection::Builder::address(address.as_str())
            .map_err(err)?
            .method_timeout(TIMEOUT)
            .build()
            .map_err(|e| format!("I can't reach the desktop's accessibility service: {e}"))?;
        Ok(Self { conn })
    }

    fn call<B, R>(&self, node: &Node, iface: &str, method: &str, body: &B) -> zbus::Result<R>
    where
        B: zbus::export::serde::Serialize + zbus::zvariant::DynamicType,
        R: for<'d> zbus::zvariant::DynamicDeserialize<'d>,
    {
        let reply = self.conn.call_method(Some(node.bus.as_str()), node.path.as_str(), Some(iface), method, body)?;
        reply.body().deserialize::<R>()
    }

    fn property<T: TryFrom<OwnedValue>>(&self, node: &Node, iface: &str, name: &str) -> Option<T> {
        let value: OwnedValue = self.call(node, PROPERTIES, "Get", &(iface, name)).ok()?;
        T::try_from(value).ok()
    }

    /// The apps on the desktop.
    pub(crate) fn apps(&self) -> Result<Vec<Node>, String> {
        let root = Node { bus: REGISTRY.into(), path: OwnedObjectPath::try_from(ROOT_PATH).expect("a valid path") };
        self.children(&root).map_err(err)
    }

    pub(crate) fn children(&self, node: &Node) -> zbus::Result<Vec<Node>> {
        let list: Vec<(String, OwnedObjectPath)> = self.call(node, ACCESSIBLE, "GetChildren", &())?;
        Ok(list.into_iter().filter_map(Node::from_pair).collect())
    }

    pub(crate) fn role(&self, node: &Node) -> Option<u32> {
        self.call(node, ACCESSIBLE, "GetRole", &()).ok()
    }

    pub(crate) fn states(&self, node: &Node) -> Option<States> {
        let words: Vec<u32> = self.call(node, ACCESSIBLE, "GetState", &()).ok()?;
        Some(States::from_words(&words))
    }

    pub(crate) fn name(&self, node: &Node) -> String {
        self.property(node, ACCESSIBLE, "Name").unwrap_or_default()
    }

    /// Where it is on the screen: x, y, width, height.
    pub(crate) fn extents(&self, node: &Node) -> Option<(i32, i32, i32, i32)> {
        self.call(node, COMPONENT, "GetExtents", &(SCREEN_COORDS,)).ok()
    }

    /// The process an app's bus connection belongs to.
    pub(crate) fn pid(&self, bus: &str) -> Option<u32> {
        let reply = self
            .conn
            .call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "GetConnectionUnixProcessID",
                &(bus,),
            )
            .ok()?;
        reply.body().deserialize::<u32>().ok()
    }

    /// The top-level windows of the app with process `pid` (its frames and dialogs).
    fn windows_of(&self, pid: u32) -> Vec<Node> {
        let Ok(apps) = self.apps() else { return Vec::new() };
        apps.into_iter()
            .filter(|app| self.pid(&app.bus) == Some(pid))
            .flat_map(|app| self.children(&app).unwrap_or_default())
            .collect()
    }

    /// The window the user is working in. `front` is the X11 active window's process and
    /// title, when known: its app is asked first (other apps may be slow to answer). Sigma's
    /// own windows are never it.
    pub(crate) fn front_window(&self, front: Option<(u32, &str)>) -> Option<Node> {
        let me = std::process::id();
        if let Some((pid, title)) = front.filter(|(pid, _)| *pid != me) {
            let windows = self.windows_of(pid);
            let states: Vec<Option<States>> = windows.iter().map(|w| self.states(w)).collect();
            let active = windows.iter().zip(&states).find(|(_, s)| s.is_some_and(|s| s.has(state::ACTIVE)));
            let titled = || windows.iter().find(|w| !title.is_empty() && self.name(w) == title);
            let shown = || windows.iter().zip(&states).find(|(_, s)| s.is_some_and(States::shown)).map(|(w, _)| w);
            if let Some(w) = active.map(|(w, _)| w).or_else(titled).or_else(shown) {
                return Some(w.clone());
            }
        }
        // No window manager tells which window is active: the one AT-SPI calls active.
        for app in self.apps().ok()? {
            if self.pid(&app.bus) == Some(me) {
                continue;
            }
            for w in self.children(&app).unwrap_or_default() {
                if self.states(&w).is_some_and(|s| s.has(state::ACTIVE)) {
                    return Some(w);
                }
            }
        }
        None
    }

    /// The desktops that show icons (a file manager's desktop window) of the processes
    /// `pids`, which draw the desktop. Only they are asked: other apps may be slow to answer.
    pub(crate) fn desktops(&self, pids: &[u32]) -> Vec<Node> {
        let me = std::process::id();
        pids.iter()
            .filter(|&&p| p != me)
            .flat_map(|&p| self.windows_of(p))
            .filter(|w| self.role(w) == Some(role::DESKTOP_FRAME))
            .collect()
    }

    /// The named things in `windows`, front first, with their objects: what a user can see
    /// and click, by name.
    pub(crate) fn named_elements(&self, windows: &[Node]) -> Vec<(ScreenItem, Node)> {
        let mut out = Vec::new();
        for window in windows {
            let mut queue = VecDeque::from([window.clone()]);
            let mut seen = 0;
            while let Some(node) = queue.pop_front() {
                seen += 1;
                if seen > MAX_ELEMENTS {
                    break;
                }
                let Some(states) = self.states(&node) else { continue };
                // What is not on screen (a closed menu, another tab's page) is not looked into.
                if &node != window && !states.shown() {
                    continue;
                }
                if let Some(kind) = self.role(&node).and_then(kind) {
                    let name = crate::clean_name(&self.name(&node));
                    if let Some((x, y, w, h)) = self.extents(&node).filter(|_| !name.is_empty()) {
                        if w > 0 && h > 0 && x + w > 0 && y + h > 0 {
                            let item = ScreenItem {
                                name,
                                kind: kind.to_string(),
                                center: (x + w / 2, y + h / 2),
                                size: (w, h),
                            };
                            out.push((item, node.clone()));
                            if out.len() == MAX_ITEMS {
                                return out;
                            }
                        }
                    }
                }
                queue.extend(self.children(&node).unwrap_or_default());
            }
        }
        out
    }

    /// Presses `node` with its first "click", "press", "activate" or "toggle" action (the
    /// first action it has, when none is called so).
    pub(crate) fn press(&self, node: &Node) -> Result<(), String> {
        let n: i32 = self.property(node, ACTION, "NActions").unwrap_or(0);
        if n <= 0 {
            return Err("it can't be pressed that way".into());
        }
        let names: Vec<String> =
            (0..n.min(16)).map(|i| self.call(node, ACTION, "GetName", &(i,)).unwrap_or_default()).collect();
        let pick = names
            .iter()
            .position(|a| {
                matches!(a.to_lowercase().as_str(), "click" | "press" | "activate" | "toggle" | "jump" | "open")
            })
            .unwrap_or(0);
        let done: bool = self.call(node, ACTION, "DoAction", &(pick as i32,)).map_err(err)?;
        if done {
            Ok(())
        } else {
            Err("it did not respond".into())
        }
    }

    /// The thing at `(x, y)` on the screen inside `window`, and the things it is inside,
    /// deepest first.
    pub(crate) fn at_point(&self, window: &Node, (x, y): (i32, i32)) -> Vec<Node> {
        let mut chain = vec![window.clone()];
        for _ in 0..MAX_DEPTH {
            let last = chain.last().expect("never empty");
            let Ok(pair) = self.call::<_, (String, OwnedObjectPath)>(
                last,
                COMPONENT,
                "GetAccessibleAtPoint",
                &(x, y, SCREEN_COORDS),
            ) else {
                break;
            };
            match Node::from_pair(pair) {
                Some(child) if !chain.contains(&child) => chain.push(child),
                _ => break,
            }
        }
        chain.reverse();
        chain
    }

    /// The window of the app with process `pid` that covers `(x, y)`: the active one first.
    pub(crate) fn window_at(&self, pid: u32, (x, y): (i32, i32)) -> Option<Node> {
        let inside =
            |w: &Node| self.extents(w).is_some_and(|(wx, wy, ww, wh)| x >= wx && y >= wy && x < wx + ww && y < wy + wh);
        let windows: Vec<Node> =
            self.windows_of(pid).into_iter().filter(|w| self.states(w).is_some_and(States::shown)).collect();
        let active = windows.iter().find(|w| self.states(w).is_some_and(|s| s.has(state::ACTIVE)) && inside(w));
        active.or_else(|| windows.iter().find(|w| inside(w))).cloned()
    }

    /// The name of the clickable thing at `(x, y)` in `window` (or of its nearest clickable
    /// parent), as [`Atspi::named_elements`] would name it.
    pub(crate) fn name_at(&self, window: &Node, at: (i32, i32)) -> Option<String> {
        for node in self.at_point(window, at).iter().take(4) {
            if self.role(node).and_then(kind).is_some() {
                let name = crate::clean_name(&self.name(node));
                return (!name.is_empty()).then_some(name);
            }
        }
        None
    }

    /// The thing that has the keyboard in `window`, if anything there has it.
    pub(crate) fn focused(&self, window: &Node) -> Option<Node> {
        let mut queue = VecDeque::from([window.clone()]);
        let mut seen = 0;
        while let Some(node) = queue.pop_front() {
            seen += 1;
            if seen > MAX_ELEMENTS {
                return None;
            }
            let Some(states) = self.states(&node) else { continue };
            if &node != window && !states.shown() {
                continue;
            }
            if states.has(state::FOCUSED) {
                return Some(node);
            }
            queue.extend(self.children(&node).unwrap_or_default());
        }
        None
    }

    /// Whether `node` still has the keyboard.
    pub(crate) fn has_focus(&self, node: &Node) -> bool {
        self.states(node).is_some_and(|s| s.has(state::FOCUSED))
    }

    /// Whether `node` is a password box; `None` when its app does not say.
    pub(crate) fn is_password(&self, node: &Node) -> Option<bool> {
        Some(self.role(node)? == role::PASSWORD_TEXT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_are_read_from_both_words() {
        let s = States::from_words(&[1 << state::ACTIVE | 1 << state::SHOWING | 1 << state::VISIBLE, 1]);
        assert!(s.has(state::ACTIVE) && s.shown() && s.has(32));
        assert!(!s.has(state::FOCUSED));
        assert!(!States::from_words(&[1 << state::SHOWING]).shown());
        assert_eq!(States::from_words(&[]), States::default());
    }

    #[test]
    fn roles_are_named_as_on_windows() {
        assert_eq!(kind(role::BUTTON), Some("button"));
        assert_eq!(kind(role::LIST_ITEM), Some("item"));
        assert_eq!(kind(role::PAGE_TAB), Some("tab"));
        assert_eq!(kind(role::CHECK_BOX), Some("check box"));
        assert_eq!(kind(role::RADIO_BUTTON), Some("option"));
        assert_eq!(kind(role::PASSWORD_TEXT), None);
    }
}
