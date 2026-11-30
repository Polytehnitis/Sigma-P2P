//! Reading folder names from disk: "what folders are on my desktop?", "list my Documents
//! folder", "can you read the folder names?", "what is in C:\Projects?".
//!
//! [`folder_request`] reads the words into a [`FolderRequest`]; the host resolves its
//! [`Place`] to a directory (it knows where the user's Desktop really is, which on Windows
//! may be inside OneDrive) and [`describe`] lists what is there. Nothing is ever changed:
//! this only reads names.

use std::path::{Path, PathBuf};

/// Most names said back for one folder.
pub const MAX_NAMES: usize = 40;

/// A well-known folder of the user's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Known {
    Desktop,
    Documents,
    Downloads,
    Pictures,
    Music,
    Videos,
    Home,
}

impl Known {
    /// How Sigma says it: "your desktop".
    pub fn words(self) -> &'static str {
        match self {
            Known::Desktop => "your desktop",
            Known::Documents => "your Documents folder",
            Known::Downloads => "your Downloads folder",
            Known::Pictures => "your Pictures folder",
            Known::Music => "your Music folder",
            Known::Videos => "your Videos folder",
            Known::Home => "your home folder",
        }
    }
}

/// Where to look.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    Known(Known),
    /// A path the user said ("C:\Projects", "~/code").
    Path(PathBuf),
    /// A folder by its name ("my Projects folder"), looked for in the home folder, the
    /// desktop and Documents.
    Named(String),
    /// No place was said ("can you read the folder names?"): what is on screen, where the
    /// host can read it, else the desktop.
    OnScreen,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderRequest {
    pub place: Place,
    /// Only folders were asked for ("the folder names"), not files.
    pub only_folders: bool,
}

const KNOWN_WORDS: &[(&str, Known)] = &[
    ("desktop", Known::Desktop),
    ("documents", Known::Documents),
    ("document", Known::Documents),
    ("downloads", Known::Downloads),
    ("download", Known::Downloads),
    ("pictures", Known::Pictures),
    ("photos", Known::Pictures),
    ("music", Known::Music),
    ("videos", Known::Videos),
    ("home", Known::Home),
];

/// Reads a request to list a folder, or `None` when the words are not one.
pub fn folder_request(text: &str) -> Option<FolderRequest> {
    let raw = text.trim().trim_end_matches(['?', '.', '!']).trim();
    let lower = raw.to_lowercase().replace(['’', '‘'], "'");
    let words: Vec<&str> =
        lower.split(|c: char| !(c.is_alphanumeric() || c == '\'')).filter(|w| !w.is_empty()).collect();
    let has = |w: &str| words.contains(&w);
    let about_folders = has("folder") || has("folders") || has("directory") || has("directories");
    let about_files = has("files") || has("file");
    let asks = lower.contains("what is in")
        || lower.contains("what's in")
        || lower.contains("what is on")
        || lower.contains("what's on")
        || lower.contains("contents of")
        || words.first().is_some_and(|w| ["list", "show", "read"].contains(w))
        || lower.contains("read the")
        || lower.contains("names")
        || lower.starts_with("what folders")
        || lower.starts_with("what files")
        || lower.starts_with("which folders")
        || lower.starts_with("which files");
    // A path said outright.
    let path = raw
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| c == '"' || c == '\'' || c == '?' || c == ','))
        .find(|t| {
            let b = t.as_bytes();
            (b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/'))
                || t.starts_with("~/")
                || t.starts_with('/') && t.len() > 1
        });
    if let Some(p) = path {
        if asks || about_folders || about_files {
            return Some(FolderRequest {
                place: Place::Path(PathBuf::from(p)),
                only_folders: !about_files && about_folders,
            });
        }
        return None;
    }
    let known = words.iter().find_map(|w| KNOWN_WORDS.iter().find(|(n, _)| n == w).map(|(_, k)| *k));
    if !asks || !(about_folders || about_files || known.is_some()) {
        return None;
    }
    // "the folders", "the folder names": folders only; "my Documents folder" names a place.
    let only_folders = (has("folders") || has("directories") || lower.contains("folder names"))
        && !about_files
        && !lower.contains("what is in")
        && !lower.contains("what's in");
    // "my Projects folder", "the folder called Projects", "the Projects folder".
    let named = words.windows(2).find_map(|p| {
        let skip = ["the", "my", "a", "your", "this", "that", "of", "in", "on", "these", "those", "all"];
        (["folder", "directory"].contains(&p[1]) && !skip.contains(&p[0])).then(|| p[0])
    });
    let called = words.windows(2).find_map(|p| (["called", "named"].contains(&p[0])).then(|| p[1])).or(named);
    if let Some(k) = known {
        return Some(FolderRequest { place: Place::Known(k), only_folders });
    }
    if let Some(name) = called.filter(|n| !["names", "name", "folder", "folders", "file", "files"].contains(n)) {
        // Keep the case the user typed.
        let original =
            raw.split_whitespace().find(|w| w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric()) == name);
        let name = original.map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string()).unwrap_or(name.into());
        return Some(FolderRequest { place: Place::Named(name), only_folders });
    }
    // "Can you read the folder names?": the ones the user is looking at.
    Some(FolderRequest { place: Place::OnScreen, only_folders })
}

/// Whether the words ask what is on the screen: "what is on the screen?", "read the
/// screen", "what can you see?", "what do you see on my screen?".
pub fn screen_request(text: &str) -> bool {
    let lower = text.trim().trim_end_matches(['?', '.', '!']).trim().to_lowercase().replace("what's", "what is");
    let screen = lower.contains("screen") || lower.contains("window");
    let asks = lower.contains("what is on")
        || lower.contains("what is in")
        || lower.starts_with("read")
        || lower.contains("read the")
        || lower.contains("read what")
        || lower.contains("list")
        || lower.contains("names");
    (screen && asks)
        || ["what do you see", "what can you see", "what you see", "can you see anything", "what is in front of you"]
            .iter()
            .any(|p| lower.contains(p))
}

/// Says the named things on screen, `(name, kind)` in screen order: "item" ones (folders,
/// files, desktop icons) first, then buttons, tabs and the rest. `only_items` keeps the
/// items alone ("the folder names").
pub fn describe_screen(items: &[(String, String)], only_items: bool) -> String {
    let mut seen = std::collections::BTreeSet::new();
    let mut names = Vec::new();
    let mut controls = Vec::new();
    for (name, kind) in items {
        if !seen.insert((name.to_lowercase(), kind == "item")) {
            continue;
        }
        if kind == "item" {
            names.push(name.clone());
        } else if !only_items {
            controls.push(format!("{name} ({kind})"));
        }
    }
    let list = |v: &[String]| {
        let more = v.len().saturating_sub(MAX_NAMES);
        let mut s = v.iter().take(MAX_NAMES).cloned().collect::<Vec<_>>().join(", ");
        if more > 0 {
            s.push_str(&format!(" and {more} more"));
        }
        s
    };
    match (names.is_empty(), controls.is_empty()) {
        (true, true) => "I don't see anything with a name on the screen.".into(),
        (false, true) => format!("On the screen I see: {}.", list(&names)),
        (true, false) => format!("On the screen I see these controls: {}.", list(&controls)),
        (false, false) => format!("On the screen I see: {}. And these controls: {}.", list(&names), list(&controls)),
    }
}

/// Finds a folder by name directly inside one of `roots` (case ignored).
pub fn find_named(name: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    for root in roots {
        let Ok(entries) = std::fs::read_dir(root) else { continue };
        for e in entries.flatten() {
            if e.file_name().to_string_lossy().eq_ignore_ascii_case(name) && e.path().is_dir() {
                return Some(e.path());
            }
        }
    }
    None
}

/// Says what is in `dir`: its folders, then (unless `only_folders`) its files, by name.
/// Hidden entries (".git", "desktop.ini") are left out. `place` is how to name the folder.
pub fn describe(dir: &Path, place: &str, only_folders: bool) -> Result<String, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("I can't open {place}: {e}"))?;
    let mut folders = Vec::new();
    let mut files = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let lower = name.to_lowercase();
        if name.starts_with('.') || name.starts_with('$') || lower == "desktop.ini" || lower == "thumbs.db" {
            continue;
        }
        if e.path().is_dir() {
            folders.push(name);
        } else {
            // A shortcut is said by its name: "Notepad", not "Notepad.lnk".
            let shown = name.strip_suffix(".lnk").or_else(|| name.strip_suffix(".url")).unwrap_or(&name);
            files.push(shown.to_string());
        }
    }
    let by_name = |a: &String, b: &String| a.to_lowercase().cmp(&b.to_lowercase());
    folders.sort_by(by_name);
    files.sort_by(by_name);
    let list = |names: &[String]| {
        let shown: Vec<&str> = names.iter().take(MAX_NAMES).map(String::as_str).collect();
        let more = names.len().saturating_sub(MAX_NAMES);
        let mut s = shown.join(", ");
        if more > 0 {
            s.push_str(&format!(" and {more} more"));
        }
        s
    };
    let at = if place.ends_with("desktop") { "On" } else { "In" };
    let count = |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
    let mut out = if folders.is_empty() {
        format!("There are no folders {} {place}.", at.to_lowercase())
    } else {
        format!(
            "{at} {place} there {} {}: {}.",
            if folders.len() == 1 { "is" } else { "are" },
            count(folders.len(), "folder", "folders"),
            list(&folders)
        )
    };
    if !only_folders {
        if files.is_empty() {
            out.push_str(" There are no files.");
        } else {
            out.push_str(&format!(" And {}: {}.", count(files.len(), "file", "files"), list(&files)));
        }
    } else if !files.is_empty() {
        out.push_str(&format!(
            " There {} also {}.",
            if files.len() == 1 { "is" } else { "are" },
            count(files.len(), "file", "files")
        ));
    }
    Ok(out)
}
