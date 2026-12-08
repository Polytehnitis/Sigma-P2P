//! macOS accessibility (the Accessibility API, as VoiceOver uses it): the names of what is on
//! screen, to read them and press them by name, and the windows, to bring them to the front
//! and close them the way their own buttons do.
//!
//! macOS asks the user once to allow this (System Settings, Privacy & Security,
//! Accessibility). Until then every call says so in plain words. Each question to an app
//! has a short timeout, so an app that hangs cannot hang Sigma.

use crate::ScreenItem;
use objc2_application_services::{AXError, AXIsProcessTrusted, AXUIElement, AXValue, AXValueType};
use objc2_core_foundation::{CFArray, CFBoolean, CFRetained, CFString, CFType, CGPoint, CGSize};
use std::collections::VecDeque;
use std::ptr::NonNull;

/// Elements looked at in one window, at most (a huge list stays quick).
const MAX_ELEMENTS: usize = 3000;
/// Named items returned, at most.
const MAX_ITEMS: usize = 400;
/// Seconds one question to an app may take.
const TIMEOUT: f32 = 1.0;
/// Parents walked up from the thing under the pointer to the one with a name.
const MAX_PARENTS: usize = 4;

pub(crate) const NOT_ALLOWED: &str = "macOS has not allowed me to read and press what is on the screen yet: \
     turn Sigma on in System Settings, Privacy & Security, Accessibility";

pub(crate) type Element = CFRetained<AXUIElement>;

/// Whether macOS lets this process use the Accessibility API.
pub(crate) fn allowed() -> Result<(), String> {
    // SAFETY: a plain query with no arguments.
    if unsafe { AXIsProcessTrusted() } {
        Ok(())
    } else {
        Err(NOT_ALLOWED.into())
    }
}

fn attr(e: &AXUIElement, name: &str) -> Option<CFRetained<CFType>> {
    let name = CFString::from_str(name);
    let mut value: *const CFType = std::ptr::null();
    // SAFETY: `value` is a valid out-pointer; on success it holds a +1 reference we own.
    let err = unsafe { e.copy_attribute_value(&name, NonNull::from(&mut value)) };
    if err != AXError::Success {
        return None;
    }
    // SAFETY: a non-null result of a Copy function is ours to release.
    NonNull::new(value as *mut CFType).map(|v| unsafe { CFRetained::from_raw(v) })
}

fn string(e: &AXUIElement, name: &str) -> Option<String> {
    attr(e, name)?.downcast::<CFString>().ok().map(|s| s.to_string())
}

fn flag(e: &AXUIElement, name: &str) -> Option<bool> {
    attr(e, name)?.downcast::<CFBoolean>().ok().map(|b| b.as_bool())
}

fn element(e: &AXUIElement, name: &str) -> Option<Element> {
    attr(e, name)?.downcast::<AXUIElement>().ok()
}

fn elements(e: &AXUIElement, name: &str) -> Vec<Element> {
    let Some(array) = attr(e, name).and_then(|a| a.downcast::<CFArray>().ok()) else { return Vec::new() };
    // SAFETY: every CFArray holds CF objects; each is checked to be an element below.
    let array = unsafe { CFRetained::cast_unchecked::<CFArray<CFType>>(array) };
    array.iter().filter_map(|v| v.downcast::<AXUIElement>().ok()).collect()
}

fn ax_value<T: Default>(e: &AXUIElement, name: &str, kind: AXValueType) -> Option<T> {
    let value = attr(e, name)?.downcast::<AXValue>().ok()?;
    let mut out = T::default();
    // SAFETY: `kind` names the type of `T` (CGPoint or CGSize), and `out` is one.
    unsafe { value.value(kind, NonNull::from(&mut out).cast()) }.then_some(out)
}

fn set_flag(e: &AXUIElement, name: &str, on: bool) -> bool {
    let name = CFString::from_str(name);
    let value: &CFType = CFBoolean::new(on);
    // SAFETY: plain values of the types the attribute takes.
    unsafe { e.set_attribute_value(&name, value) == AXError::Success }
}

fn perform(e: &AXUIElement, action: &str) -> Result<(), String> {
    let action = CFString::from_str(action);
    // SAFETY: a plain call on a live element.
    match unsafe { e.perform_action(&action) } {
        AXError::Success => Ok(()),
        AXError::APIDisabled => Err(NOT_ALLOWED.into()),
        AXError::ActionUnsupported => Err("it can't be pressed that way".into()),
        e => Err(format!("it did not respond ({})", e.0)),
    }
}

pub(crate) fn pid(e: &AXUIElement) -> Option<i32> {
    let mut pid = 0;
    // SAFETY: `pid` is a valid out-pointer.
    (unsafe { e.pid(NonNull::from(&mut pid)) } == AXError::Success).then_some(pid)
}

/// The app with process `pid`, as an element.
pub(crate) fn app(pid: i32) -> Element {
    // SAFETY: creating an element for a process id is always allowed; it may not answer.
    let app = unsafe { AXUIElement::new_application(pid) };
    // SAFETY: a plain setter on the element just made.
    unsafe { app.set_messaging_timeout(TIMEOUT) };
    app
}

fn system_wide() -> Element {
    // SAFETY: a plain constructor.
    let system = unsafe { AXUIElement::new_system_wide() };
    // SAFETY: a plain setter on the element just made.
    unsafe { system.set_messaging_timeout(TIMEOUT) };
    system
}

/// The app the user is working in (the one with the menu bar).
pub(crate) fn frontmost_app() -> Option<Element> {
    element(&system_wide(), "AXFocusedApplication")
}

pub(crate) fn title(window: &AXUIElement) -> String {
    string(window, "AXTitle").unwrap_or_default()
}

/// The windows of the app with process `pid`.
pub(crate) fn windows_of(pid: i32) -> Vec<Element> {
    elements(&app(pid), "AXWindows")
}

/// What an element is, in the plain words of [`ScreenItem::kind`].
pub(crate) fn kind(role: &str, subrole: &str) -> Option<&'static str> {
    Some(match (role, subrole) {
        ("AXRadioButton", "AXTabButton") => "tab",
        ("AXButton" | "AXPopUpButton" | "AXMenuButton", _) => "button",
        ("AXMenuItem" | "AXMenuBarItem", _) => "menu item",
        ("AXRow" | "AXCell", _) | (_, "AXOutlineRow") => "item",
        ("AXLink", _) => "link",
        ("AXCheckBox", _) => "check box",
        ("AXRadioButton", _) => "option",
        _ => return None,
    })
}

fn kind_of(e: &AXUIElement) -> Option<&'static str> {
    let role = string(e, "AXRole")?;
    kind(&role, &string(e, "AXSubrole").unwrap_or_default())
}

/// The name people see on an element: its title, else its description, else (a list row) the
/// text inside it.
fn name_of(e: &AXUIElement) -> String {
    for a in ["AXTitle", "AXDescription"] {
        if let Some(n) = string(e, a).filter(|n| !n.trim().is_empty()) {
            return crate::clean_name(&n);
        }
    }
    let mut queue: VecDeque<(Element, usize)> = elements(e, "AXChildren").into_iter().map(|c| (c, 1)).collect();
    while let Some((c, depth)) = queue.pop_front() {
        if string(&c, "AXRole").as_deref() == Some("AXStaticText") {
            if let Some(v) = string(&c, "AXValue").filter(|v| !v.trim().is_empty()) {
                return crate::clean_name(&v);
            }
        }
        if depth < 2 {
            queue.extend(elements(&c, "AXChildren").into_iter().map(|g| (g, depth + 1)));
        }
    }
    String::new()
}

/// Where an element is on the screen: x, y, width, height.
fn frame(e: &AXUIElement) -> Option<(f64, f64, f64, f64)> {
    let p: CGPoint = ax_value(e, "AXPosition", AXValueType::CGPoint)?;
    let s: CGSize = ax_value(e, "AXSize", AXValueType::CGSize)?;
    Some((p.x, p.y, s.width, s.height))
}

/// The window the user is working in: the front app's focused window. Sigma's own never.
pub(crate) fn front_window() -> Result<Option<Element>, String> {
    allowed()?;
    let Some(app) = frontmost_app() else { return Ok(None) };
    if pid(&app) == Some(std::process::id() as i32) {
        return Ok(None);
    }
    Ok(element(&app, "AXFocusedWindow").or_else(|| element(&app, "AXMainWindow")))
}

/// The named things in `window`, with their elements: what a user can see and click, by name.
pub(crate) fn named_elements(window: &AXUIElement) -> Vec<(ScreenItem, Element)> {
    let mut out = Vec::new();
    let Some((wx, wy, ww, wh)) = frame(window) else { return out };
    let mut queue: VecDeque<Element> = elements(window, "AXChildren").into();
    let mut seen = 0;
    while let Some(e) = queue.pop_front() {
        seen += 1;
        if seen > MAX_ELEMENTS {
            break;
        }
        if let Some(kind) = kind_of(&e) {
            let name = name_of(&e);
            if let Some((x, y, w, h)) = frame(&e).filter(|_| !name.is_empty()) {
                let (cx, cy) = (x + w / 2.0, y + h / 2.0);
                // Scrolled out of the window: not something the user can see or click.
                let inside = cx >= wx && cy >= wy && cx < wx + ww && cy < wy + wh;
                if w > 0.0 && h > 0.0 && inside {
                    let item = ScreenItem {
                        name,
                        kind: kind.to_string(),
                        center: (cx.round() as i32, cy.round() as i32),
                        size: (w.round() as i32, h.round() as i32),
                    };
                    out.push((item, e.clone()));
                    if out.len() == MAX_ITEMS {
                        return out;
                    }
                }
            }
        }
        queue.extend(elements(&e, "AXChildren"));
    }
    out
}

/// Presses an element as VoiceOver would.
pub(crate) fn press(e: &AXUIElement) -> Result<(), String> {
    perform(e, "AXPress")
}

/// Closes `window` with its own close button.
pub(crate) fn close(window: &AXUIElement) -> Result<(), String> {
    let button = element(window, "AXCloseButton").ok_or("it has no close button")?;
    perform(&button, "AXPress")
}

/// Brings `window` of the app with process `pid` to the front: restored if minimized,
/// raised, and its app made the active one.
pub(crate) fn raise(pid: i32, window: &AXUIElement) -> Result<(), String> {
    if flag(window, "AXMinimized") == Some(true) {
        set_flag(window, "AXMinimized", false);
    }
    perform(window, "AXRaise")?;
    if !set_flag(&app(pid), "AXFrontmost", true) {
        return Err("its app did not come to the front".into());
    }
    Ok(())
}

/// The thing at `(x, y)` on the screen, and its process.
fn at(x: i32, y: i32) -> Option<(Element, i32)> {
    let mut found: *const AXUIElement = std::ptr::null();
    // SAFETY: `found` is a valid out-pointer; on success it holds a +1 reference we own.
    let err = unsafe { system_wide().copy_element_at_position(x as f32, y as f32, NonNull::from(&mut found)) };
    if err != AXError::Success {
        return None;
    }
    // SAFETY: a non-null result of a Copy function is ours to release.
    let e = NonNull::new(found as *mut AXUIElement).map(|e| unsafe { CFRetained::from_raw(e) })?;
    let pid = pid(&e)?;
    Some((e, pid))
}

/// The process whose window is at `(x, y)`.
pub(crate) fn pid_at(x: i32, y: i32) -> Option<i32> {
    at(x, y).map(|(_, pid)| pid)
}

/// The name of the clickable thing at `(x, y)` (or of its nearest clickable parent), as
/// [`named_elements`] would name it.
pub(crate) fn name_at(x: i32, y: i32) -> Option<String> {
    let (mut e, _) = at(x, y)?;
    for _ in 0..MAX_PARENTS {
        if kind_of(&e).is_some() {
            let name = name_of(&e);
            return (!name.is_empty()).then_some(name);
        }
        e = element(&e, "AXParent")?;
    }
    None
}

/// Whether the thing that has the keyboard is a password box; `None` when it can't be told.
pub(crate) fn typing_into_password() -> Option<bool> {
    let focused = element(&system_wide(), "AXFocusedUIElement")?;
    let role = string(&focused, "AXRole")?;
    let subrole = string(&focused, "AXSubrole").unwrap_or_default();
    Some(role == "AXSecureTextField" || subrole == "AXSecureTextField")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_are_named_as_on_windows() {
        assert_eq!(kind("AXButton", ""), Some("button"));
        assert_eq!(kind("AXRadioButton", "AXTabButton"), Some("tab"));
        assert_eq!(kind("AXRadioButton", ""), Some("option"));
        assert_eq!(kind("AXRow", "AXOutlineRow"), Some("item"));
        assert_eq!(kind("AXCheckBox", "AXToggle"), Some("check box"));
        assert_eq!(kind("AXTextField", ""), None);
    }
}
