//! Programming documentation as knowledge, without a language model.
//!
//! A documentation pack is built from folders of documentation on the user's own disk: the
//! plain-text build of the Python docs (`.txt`, Sphinx's text writer), Markdown books and sites
//! (`.md`, such as *The Rust Programming Language* and dart.dev's sources) and cppreference's
//! offline HTML (`.html`). Each is cut into **topics** without any model:
//!
//! * **Headings** (Markdown `#`, reStructuredText underlines, an HTML page's title) are topics,
//!   with the first paragraph of prose under them.
//! * **API entries** of the Python docs (`str.split(sep=None, maxsplit=-1)` followed by its
//!   indented description) are topics named by their qualified name, methods by their class.
//! * A cppreference page's title (`std::deque<T,Allocator>::push_back`) is a topic named with and
//!   without its template arguments and namespace.
//!
//! The topics go to a [redb](https://docs.rs/redb) file ([`FILE_NAME`]) with an index of the
//! names each topic is known by and of the words of its title and text. Nothing is shipped in
//! the repository: the documentation stays under its own license on the user's device, and the
//! pack is neither synced nor offered to peers.
//!
//! [`SigmaEngine::answer_docs`] answers "what is str.split?", "what does std::vector::push_back
//! do?", "tell me about ownership in rust", "how do I read a file in python?". A question is
//! answered from a topic it names exactly, or, when it names a language the pack knows, from
//! the topic whose title shares the most (rarest) words with it.

use crate::SigmaEngine;
use redb::{Database, MultimapTableDefinition, TableDefinition};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The pack's file name, in the app's storage folder.
pub const FILE_NAME: &str = "docs.redb";
/// Longest text kept for a topic, in bytes (cut at a sentence).
const TEXT: usize = 600;
/// Most postings read for one word.
const MAX_POSTINGS: usize = 50_000;
/// redb page cache while the pack is read.
pub const CACHE_BYTES: usize = 16 << 20;

/// One thing the documentation explains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topic {
    /// As the documentation writes it ("str.split(sep=None, maxsplit=-1)", "Variables").
    pub title: String,
    /// Lowercase names a question may use for it ("str.split", "split").
    pub keys: Vec<String>,
    /// Its first paragraph.
    pub text: String,
    /// What the documentation says about it being deprecated or removed, when it does
    /// ("Deprecated since version 3.12", "(deprecated in C++17)").
    pub deprecated: Option<String>,
}

/// One folder of documentation to read, and what to call it.
#[derive(Clone, Debug)]
pub struct Source {
    pub root: PathBuf,
    /// How answers name it ("Python 3.15 documentation").
    pub label: String,
    /// The language it documents, lowercase ("python", "c++", "rust", "dart").
    pub lang: String,
}

// ---------------------------------------------------------------------------------------
// Reading documentation

/// Inline Markdown and HTML made plain: links keep their text, code and emphasis marks and
/// tags go, entities are decoded, whitespace is collapsed.
pub fn plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    // Inside `code`, `Vec<T>` is not a tag.
    let mut code = false;
    while let Some(c) = chars.next() {
        match c {
            '`' => code = !code,
            '<' if !code => {
                // A tag ends at '>'; a lone '<' (a comparison, `Vec<T>`) is kept.
                let rest: String = chars.clone().take(200).collect();
                let tag = rest.find('>').filter(|_| {
                    rest.starts_with(|c: char| c.is_ascii_alphabetic() || c == '/' || c == '!' || c == '?')
                });
                match tag {
                    Some(n) => {
                        // `n` counts bytes; the tag (and its '>') is skipped by characters.
                        for _ in 0..=rest[..n].chars().count() {
                            chars.next();
                        }
                        out.push(' ');
                    }
                    None => out.push('<'),
                }
            }
            '[' => {
                // [text](url) and [text][ref] keep only the text.
                let rest: String = chars.clone().take(300).collect();
                if let Some(close) = rest.find(']') {
                    let after = &rest[close + 1..];
                    let end = match after.chars().next() {
                        Some('(') => after.find(')').map(|e| close + 1 + e),
                        Some('[') => after.find(']').map(|e| close + 1 + e),
                        _ => None,
                    };
                    if let Some(end) = end {
                        out.extend(rest[..close].chars().filter(|c| !matches!(c, '`' | '*')));
                        // `end` counts bytes; the link (up to its ')' or ']') is skipped by
                        // characters, so text after it is never eaten.
                        for _ in 0..=rest[..end].chars().count() {
                            chars.next();
                        }
                        continue;
                    }
                }
                out.push('[');
            }
            '*' => {}
            // _emphasis_, but not snake_case.
            '_' if !(code
                || out.chars().last().is_some_and(char::is_alphanumeric)
                    && chars.peek().is_some_and(|n| n.is_alphanumeric())) => {}
            _ => out.push(c),
        }
    }
    let out = decode_entities(&out);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.find(';').filter(|e| *e < 10);
        let decoded = end.and_then(|e| {
            let name = &rest[1..e];
            let c = match name {
                "lt" => '<',
                "gt" => '>',
                "amp" => '&',
                "quot" => '"',
                "apos" => '\'',
                "nbsp" => ' ',
                _ => {
                    let n = name.strip_prefix('#')?;
                    let n = match n.strip_prefix(['x', 'X']) {
                        Some(h) => u32::from_str_radix(h, 16).ok()?,
                        None => n.parse().ok()?,
                    };
                    char::from_u32(n)?
                }
            };
            Some((c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// At most [`TEXT`] bytes, cut after a sentence when there is one.
fn cut(text: &str) -> String {
    if text.len() <= TEXT {
        return text.to_string();
    }
    let mut end = TEXT;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let head = &text[..end];
    match head.rfind(". ") {
        Some(i) if i > TEXT / 3 => head[..=i].to_string(),
        _ => format!("{}…", head.trim_end()),
    }
}

/// At most 200 bytes, at a character boundary.
fn cut_short(text: &str) -> String {
    let mut end = text.len().min(200);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// A heading's lowercase names: as written, and without "What is", "Using", "The" in front.
fn heading_keys(title: &str) -> Vec<String> {
    let t = title.trim().trim_end_matches(['?', ':', '.']).to_lowercase();
    let mut keys = vec![t.clone()];
    // "Closures: Anonymous Functions …" is about closures.
    if let Some((head, _)) = t.split_once(": ") {
        keys.push(head.to_string());
    }
    for front in ["what is ", "what are ", "understanding ", "using ", "introduction to ", "the ", "a "] {
        if let Some(rest) = t.strip_prefix(front) {
            keys.push(rest.to_string());
        }
    }
    keys
}

/// Headings that say nothing on their own.
const GENERIC: &[&str] = &[
    "introduction",
    "overview",
    "summary",
    "examples",
    "example",
    "usage",
    "notes",
    "note",
    "see also",
    "next steps",
    "resources",
    "more information",
    "learn more",
    "contents",
    "description",
    "parameters",
    "return value",
    "exceptions",
    "complexity",
    "defect reports",
    "references",
    "background",
    "details",
];

/// A Markdown page (with optional `---` front matter): the page, and each section under a
/// heading with its first paragraph of prose.
pub fn read_markdown(src: &str) -> Vec<Topic> {
    let mut lines: Vec<&str> = src.lines().collect();
    let (mut page_title, mut description) = (None::<String>, None::<String>);
    if lines.first().map(|l| l.trim()) == Some("---") {
        if let Some(end) = lines[1..].iter().position(|l| l.trim() == "---") {
            let front = &lines[1..=end];
            for (i, l) in front.iter().enumerate() {
                let value = |v: &str| -> String {
                    let v = v.trim();
                    if v.starts_with('>') || v.starts_with('|') || v.is_empty() {
                        // A folded block: the indented lines after it.
                        front[i + 1..]
                            .iter()
                            .take_while(|x| x.starts_with(' '))
                            .map(|x| x.trim())
                            .collect::<Vec<_>>()
                            .join(" ")
                    } else {
                        v.trim_matches(['"', '\'']).to_string()
                    }
                };
                if let Some(v) = l.strip_prefix("title:") {
                    page_title = Some(value(v));
                } else if let Some(v) = l.strip_prefix("description:") {
                    description = Some(value(v));
                }
            }
            lines.drain(..=end + 1);
        }
    }
    // Sections: (heading, paragraphs of prose).
    let mut sections: Vec<(Option<String>, Vec<String>)> = vec![(None, Vec::new())];
    let mut fence: Option<&str> = None;
    let mut para: Vec<&str> = Vec::new();
    let flush = |para: &mut Vec<&str>, sections: &mut Vec<(Option<String>, Vec<String>)>| {
        if !para.is_empty() {
            let p = plain(&para.join(" "));
            if let Some(s) = sections.last_mut() {
                s.1.push(p);
            }
            para.clear();
        }
    };
    for line in lines {
        let t = line.trim();
        if let Some(f) = fence {
            if t.starts_with(f) {
                fence = None;
            }
            continue;
        }
        if t.starts_with("```") || t.starts_with("~~~") {
            flush(&mut para, &mut sections);
            fence = Some(&t[..3]);
            continue;
        }
        let hashes = t.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            flush(&mut para, &mut sections);
            // `## Heading {:#anchor}` and `<a id>` tags are dropped.
            let h = t[hashes..].split(" {").next().unwrap_or("");
            sections.push((Some(plain(h)), Vec::new()));
            continue;
        }
        let markup = ["<", "{%", "{{", "|", "![", ":::", "[^", "- ", "* ", "+ ", ">"];
        if t.is_empty()
            || markup.iter().any(|m| t.starts_with(m))
            || t.starts_with(|c: char| c.is_ascii_digit()) && t.contains(". ") && t.len() < 300 && para.is_empty()
        {
            flush(&mut para, &mut sections);
            continue;
        }
        para.push(t);
    }
    flush(&mut para, &mut sections);
    // A paragraph that introduces code ("Here's an example:") or is very short says little.
    let good = |ps: &[String]| ps.iter().find(|p| p.len() >= 40 && is_prose(p)).cloned();
    let mut out = Vec::new();
    let mut first = true;
    for (heading, paras) in &sections {
        let text = good(paras);
        match heading {
            // The page itself: its front-matter title, or its first heading.
            _ if first && (page_title.is_some() || heading.is_some()) => {
                let title = page_title.clone().or_else(|| heading.clone()).unwrap_or_default();
                let text = text.or_else(|| description.clone().filter(|d| !d.is_empty()));
                if let (false, Some(text)) = (title.is_empty(), text) {
                    out.push(Topic { keys: heading_keys(&title), title, text: cut(&text), deprecated: None });
                }
                first = false;
            }
            Some(h) if !GENERIC.contains(&h.to_lowercase().as_str()) && !h.is_empty() => {
                if let Some(text) = text {
                    out.push(Topic { keys: heading_keys(h), title: h.clone(), text: cut(&text), deprecated: None });
                }
            }
            _ => {}
        }
    }
    out
}

/// Whether a paragraph is prose that says something, not mostly symbols (a table's rules) or
/// an introduction to code ("Here's an example:").
fn is_prose(p: &str) -> bool {
    !p.ends_with(':') && p.chars().filter(|c| c.is_alphabetic() || *c == ' ').count() * 4 > p.chars().count() * 3
}

/// The qualified name an API entry line declares, without its prefix and arguments:
/// `class collections.deque([iterable])` -> "collections.deque".
fn api_name(line: &str) -> Option<String> {
    let mut l = line.trim();
    for prefix in ["class ", "exception ", "async ", "await ", "abstractmethod ", "classmethod ", "staticmethod ", "@"]
    {
        if let Some(r) = l.strip_prefix(prefix) {
            l = r;
        }
    }
    let name: String = l.chars().take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '.').collect();
    let rest = &l[name.len()..];
    let ok = !name.is_empty()
        && name.starts_with(|c: char| c.is_alphabetic() || c == '_')
        && !name.ends_with('.')
        && (rest.starts_with('(') && l.ends_with(')')
            || rest.is_empty() && name.contains('.')
            || rest.starts_with(" = ")
            || rest.starts_with(": "));
    ok.then_some(name)
}

/// A page of the Python docs' plain-text build: headings (underlined with `*`, `=`, `-`, …)
/// with their first paragraph, and API entries with their description.
pub fn read_sphinx_text(src: &str) -> Vec<Topic> {
    let lines: Vec<&str> = src.lines().collect();
    let indent = |l: &str| l.len() - l.trim_start().len();
    // The paragraph starting at line `i` (skipping blank lines), at indent `min` or more.
    let paragraph = |mut i: usize, min: usize| -> String {
        while i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }
        let mut p: Vec<&str> = Vec::new();
        while i < lines.len() && !lines[i].trim().is_empty() && indent(lines[i]) >= min {
            p.push(lines[i].trim());
            i += 1;
        }
        plain(&p.join(" ")).replace('"', "")
    };
    let underline = |l: &str| {
        let t = l.trim_end();
        t.len() >= 3
            && t.chars().all(|c| c == t.chars().next().unwrap())
            && "*=-~^\"#+".contains(t.chars().next().unwrap())
    };
    let mut out = Vec::new();
    // Enclosing API entries: (indent, qualified name).
    let mut stack: Vec<(usize, String)> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let t = line.trim();
        if t.is_empty() || underline(line) {
            i += 1;
            continue;
        }
        if i + 1 < lines.len() && underline(lines[i + 1]) && lines[i + 1].trim().len() >= t.len() && indent(line) == 0 {
            stack.clear();
            let mut j = i + 2;
            // The first paragraph that is prose, not a list of links or code.
            let mut text = String::new();
            for _ in 0..4 {
                while j < lines.len() && lines[j].trim().is_empty() {
                    j += 1;
                }
                if j >= lines.len() || j + 1 < lines.len() && underline(lines[j + 1]) {
                    break;
                }
                let p = paragraph(j, 0);
                while j < lines.len() && !lines[j].trim().is_empty() {
                    j += 1;
                }
                let prose = is_prose(&p) && !p.starts_with("Source code:") && api_name(&p).is_none();
                if p.len() >= 40 && prose && indent(lines[j.saturating_sub(1)]) == 0 {
                    text = p;
                    break;
                }
            }
            // "7.2. Reading and Writing Files" -> Reading and Writing Files.
            let t = t.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.').trim_start();
            if !text.is_empty() && !t.is_empty() && !GENERIC.contains(&t.to_lowercase().as_str()) {
                out.push(Topic { keys: heading_keys(t), title: t.to_string(), text: cut(&text), deprecated: None });
            }
            i += 2;
            continue;
        }
        let k = indent(line);
        let next_blank = lines.get(i + 1).is_some_and(|l| l.trim().is_empty());
        let body = lines.get(i + 2).filter(|l| !l.trim().is_empty() && indent(l) > k);
        if let (true, Some(_), Some(name)) = (next_blank, body, api_name(line)) {
            stack.retain(|(at, _)| *at < k);
            let qualified = match stack.last() {
                Some((_, outer)) if !name.contains('.') => format!("{outer}.{name}"),
                _ => name,
            };
            let text = paragraph(i + 2, k + 1);
            if text.len() >= 20 {
                let parts: Vec<&str> = qualified.split('.').collect();
                let mut keys = vec![qualified.to_lowercase()];
                if parts.len() > 2 {
                    keys.push(parts[parts.len() - 2..].join(".").to_lowercase());
                }
                if parts.len() > 1 {
                    keys.push(parts[parts.len() - 1].to_lowercase());
                }
                // "Deprecated since version 3.12: …" anywhere in the entry's body.
                let mut j = i + 2;
                let mut deprecated = None;
                while j < lines.len() && (lines[j].trim().is_empty() || indent(lines[j]) > k) {
                    let l = lines[j].trim();
                    if deprecated.is_none() && l.starts_with("Deprecated since version") {
                        deprecated = Some(cut_short(&paragraph(j, indent(lines[j]))));
                    }
                    j += 1;
                }
                out.push(Topic { keys, title: t.to_string(), text: cut(&text), deprecated });
            }
            stack.push((k, qualified));
        }
        i += 1;
    }
    out
}

/// A cppreference page: its title, named with and without template arguments and namespace,
/// and its first paragraph.
pub fn read_cppreference(html: &str) -> Option<Topic> {
    let title = html.split_once("<title>")?.1.split_once("</title>")?.0;
    let title = decode_entities(title.trim_end_matches(" - cppreference.com").trim());
    // Technical Specifications that never became standard.
    if title.contains("experimental::") {
        return None;
    }
    let content = html.split_once("mw-content-text")?.1;
    let text = content
        .split("<p>")
        .skip(1)
        .filter_map(|p| p.split_once("</p>").map(|x| plain(x.0)))
        // Declarations are paragraphs too; prose ends a sentence.
        .find(|p| p.len() >= 25 && (p.ends_with('.') || p.ends_with(':')))?;
    let mut keys = Vec::new();
    for name in title.split(", ") {
        let name = name.trim().to_lowercase();
        // Template arguments go: std::deque<T,Allocator>::push_back -> std::deque::push_back.
        let mut bare = String::new();
        let mut depth = 0;
        for c in name.chars() {
            match c {
                '<' => depth += 1,
                '>' if depth > 0 => depth -= 1,
                _ if depth == 0 => bare.push(c),
                _ => {}
            }
        }
        let bare = bare.trim().to_string();
        let unqualified = bare.strip_prefix("std::").unwrap_or(&bare).to_string();
        let last = unqualified.rsplit("::").next().unwrap_or("").to_string();
        for k in [name.clone(), bare.clone(), unqualified, last] {
            if !k.is_empty() && !keys.contains(&k) {
                keys.push(k);
            }
        }
    }
    if title.contains(' ') && !title.contains("::") {
        keys.extend(heading_keys(&title));
    }
    // "(deprecated in C++17)", "(removed in C++20)" beside its declarations.
    let all = plain(content);
    let mut marks: Vec<&str> = Vec::new();
    for open in ["(deprecated in ", "(removed in "] {
        for (at, _) in all.match_indices(open) {
            if let Some(end) = all[at..].find(')') {
                let mark = &all[at..=at + end];
                if mark.len() < 40 && !marks.contains(&mark) {
                    marks.push(mark);
                }
            }
        }
    }
    let deprecated =
        (!marks.is_empty()).then(|| format!("cppreference marks it, or some of its forms, {}", marks.join(" ")));
    Some(Topic { title, keys, text: cut(&text), deprecated })
}

// ---------------------------------------------------------------------------------------
// Code examples

/// Longest example kept, in bytes.
const MAX_EXAMPLE: usize = 6000;

/// A code example as a documentation page shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RawExample {
    /// The heading (or API entry, or page) it is under.
    pub title: String,
    /// The page's own title, when it differs.
    pub page: String,
    /// The language its fence names ("rust", "c++"), when it names one.
    pub lang: Option<String>,
    pub code: String,
    /// What the documentation shows it printing, when it does (doctest output, "Output:").
    pub output: String,
}

/// A fence's info string as a language: "rust,ignore" -> rust. `None` for a language Sigma does
/// not know (`toml`, `console`, `text`); `Some("")` for no info at all.
fn fence_lang(info: &str) -> Option<&'static str> {
    let first = info.trim().trim_start_matches('{').trim_start_matches('.');
    let first = first.split([',', ' ', '{', '}']).next().unwrap_or("").to_ascii_lowercase();
    Some(match first.as_str() {
        "" => "",
        "rust" | "rs" => "rust",
        "python" | "py" | "python3" | "pycon" => "python",
        "c" => "c",
        "cpp" | "c++" | "cxx" | "cc" => "c++",
        "dart" => "dart",
        _ => return None,
    })
}

/// Fence attributes that mark an example as not meant to build.
fn fence_broken(info: &str) -> bool {
    ["ignore", "does_not_compile", "compile_fail", "noplayground,ignore"]
        .iter()
        .any(|a| info.split([',', ' ']).any(|x| x.trim() == *a))
}

/// mdBook's `{{#include path}}`, `{{#rustdoc_include path:anchor}}` and `path:3:9`, read relative
/// to the page's folder. `rustdoc_include` keeps the whole file (it only hides the rest), so the
/// example is the complete program.
fn mdbook_include(line: &str, dir: &Path) -> Option<String> {
    let t = line.trim();
    let inner = t.strip_prefix("{{#")?.strip_suffix("}}")?;
    let (cmd, arg) = inner.split_once(' ')?;
    let mut parts = arg.trim().splitn(3, ':');
    let path = dir.join(parts.next()?);
    let text = std::fs::read_to_string(&path).ok()?;
    let anchor = parts.next();
    let lines: Vec<&str> = text.lines().collect();
    let is_anchor = |l: &str| l.contains("ANCHOR:") || l.contains("ANCHOR_END:");
    let picked: Vec<&str> = match (cmd, anchor) {
        ("include", Some(a)) if a.chars().all(|c| c.is_ascii_digit()) && !a.is_empty() => {
            let start = a.parse::<usize>().ok()?.max(1) - 1;
            let end = parts.next().and_then(|e| e.parse::<usize>().ok()).unwrap_or(lines.len());
            lines.get(start..end.min(lines.len()))?.to_vec()
        }
        ("include", Some(a)) => {
            let begin = lines.iter().position(|l| l.contains(&format!("ANCHOR: {a}")))?;
            let end = lines.iter().position(|l| l.contains(&format!("ANCHOR_END: {a}"))).unwrap_or(lines.len());
            lines.get(begin + 1..end)?.to_vec()
        }
        ("include" | "rustdoc_include", _) => lines,
        _ => return None,
    };
    Some(picked.into_iter().filter(|l| !is_anchor(l)).collect::<Vec<_>>().join("\n"))
}

/// The fenced code blocks of a Markdown page, each under its heading. `dir` is the page's
/// folder, for mdBook includes.
pub fn markdown_examples(src: &str, dir: Option<&Path>) -> Vec<RawExample> {
    let mut out = Vec::new();
    let mut page = String::new();
    let mut heading = String::new();
    let mut lines = src.lines().peekable();
    if src.trim_start().starts_with("---") {
        lines.next();
        for l in lines.by_ref() {
            if l.trim() == "---" {
                break;
            }
            if let Some(v) = l.strip_prefix("title:") {
                page = v.trim().trim_matches(['"', '\'']).to_string();
            }
        }
    }
    while let Some(line) = lines.next() {
        let t = line.trim_start();
        let hashes = t.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            heading = plain(t[hashes..].split(" {").next().unwrap_or(""));
            if page.is_empty() {
                page = heading.clone();
            }
            continue;
        }
        let fence = if t.starts_with("```") {
            "```"
        } else if t.starts_with("~~~") {
            "~~~"
        } else {
            continue;
        };
        let info = t.trim_start_matches(fence.chars().next().unwrap_or('`'));
        let mut body: Vec<String> = Vec::new();
        for l in lines.by_ref() {
            if l.trim_start().starts_with(fence) {
                break;
            }
            body.push(l.to_string());
        }
        let Some(lang) = fence_lang(info) else { continue };
        if fence_broken(info) {
            continue;
        }
        // Common indentation (a fence inside a list) goes.
        let indent =
            body.iter().filter(|l| !l.trim().is_empty()).map(|l| l.len() - l.trim_start().len()).min().unwrap_or(0);
        let mut code = Vec::new();
        for l in &body {
            let l = l.get(indent..).unwrap_or("");
            if let (Some(dir), true) = (dir, l.trim_start().starts_with("{{#")) {
                if let Some(inc) = mdbook_include(l, dir) {
                    code.push(inc);
                    continue;
                }
            }
            // mdBook's hidden lines ("# fn main() {") are part of the program.
            let l = if lang == "rust" && (l == "#" || l.starts_with("# ")) { l.get(2..).unwrap_or("") } else { l };
            // dart.dev's highlights.
            code.push(l.replace("[!", "").replace("!]", ""));
        }
        let code = code.join("\n").trim_matches('\n').to_string();
        if code.trim().len() < 10 || code.len() > MAX_EXAMPLE || code.contains("{{#") {
            continue;
        }
        let title = if heading.is_empty() { page.clone() } else { heading.clone() };
        let lang = (!lang.is_empty()).then(|| lang.to_string());
        out.push(RawExample { title, page: page.clone(), lang, code, output: String::new() });
    }
    out
}

/// The examples of a page of the Python docs' plain-text build: interactive sessions (`>>>`,
/// with the output they show) and literal blocks after a paragraph ending in ':'.
pub fn sphinx_examples(src: &str) -> Vec<RawExample> {
    let lines: Vec<&str> = src.lines().collect();
    let indent = |l: &str| l.len() - l.trim_start().len();
    let underline = |l: &str| {
        let t = l.trim_end();
        t.len() >= 3
            && t.chars().all(|c| c == t.chars().next().unwrap())
            && "*=-~^\"#+".contains(t.chars().next().unwrap())
    };
    let mut out = Vec::new();
    let (mut page, mut title) = (String::new(), String::new());
    // Indent of the paragraph before, and whether it ended with ':'.
    let mut before: Option<(usize, bool)> = None;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let t = line.trim();
        if t.is_empty() {
            i += 1;
            continue;
        }
        if i + 1 < lines.len() && underline(lines[i + 1]) && indent(line) == 0 && !underline(line) {
            title = t.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.').trim_start().to_string();
            if page.is_empty() {
                page = title.clone();
            }
            before = None;
            i += 2;
            continue;
        }
        let k = indent(line);
        if t.starts_with(">>> ") || t == ">>>" {
            let (mut code, mut output) = (Vec::new(), Vec::new());
            while i < lines.len() && !lines[i].trim().is_empty() {
                let l = lines[i].get(k..).unwrap_or(lines[i].trim_start());
                if let Some(c) = l.strip_prefix(">>> ").or_else(|| l.strip_prefix("... ")) {
                    code.push(c.to_string());
                } else if l == ">>>" || l == "..." {
                    code.push(String::new());
                } else {
                    output.push(l.to_string());
                }
                i += 1;
            }
            let code = code.join("\n");
            if code.trim().len() >= 10 && code.len() <= MAX_EXAMPLE {
                let output = output.join("\n");
                out.push(RawExample { title: title.clone(), page: page.clone(), lang: None, code, output });
            }
            before = None;
            continue;
        }
        if let Some((_, true)) = before.filter(|(at, _)| k > *at) {
            // A literal block: every line indented at least this much, blank lines included.
            let start = i;
            while i < lines.len() && (lines[i].trim().is_empty() || indent(lines[i]) >= k) {
                i += 1;
            }
            let mut block: Vec<&str> = lines[start..i].iter().map(|l| l.get(k..).unwrap_or("")).collect();
            while block.last().is_some_and(|l| l.trim().is_empty()) {
                block.pop();
            }
            let code = block.join("\n");
            let shell = ["$ ", "% ", "C:\\", "> "].iter().any(|p| code.starts_with(p));
            let codey = ["(", "=", "import ", "def ", "class ", "print"].iter().any(|c| code.contains(c));
            // A quoted passage is indented too; it reads as sentences.
            let first = code.lines().next().unwrap_or("");
            let quote = first.split_whitespace().count() >= 6 && first.trim_end().ends_with('.');
            if !shell && codey && !quote && code.len() >= 10 && code.len() <= MAX_EXAMPLE {
                out.push(RawExample {
                    title: title.clone(),
                    page: page.clone(),
                    lang: None,
                    code,
                    output: String::new(),
                });
            }
            before = None;
            continue;
        }
        // A paragraph (or an API entry's signature, which names what follows).
        if let Some(name) = api_name(line).filter(|_| lines.get(i + 1).is_some_and(|l| l.trim().is_empty())) {
            title = name;
        }
        let mut last = t;
        while i < lines.len() && !lines[i].trim().is_empty() && !lines[i].trim().starts_with(">>>") {
            last = lines[i].trim();
            i += 1;
        }
        before = Some((k, last.ends_with(':')));
    }
    out
}

/// HTML with its tags taken out and entities decoded, keeping its line breaks (for `<pre>`).
fn strip_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut tag = false;
    for c in html.chars() {
        match c {
            '<' => tag = true,
            '>' if tag => tag = false,
            _ if !tag => out.push(c),
            _ => {}
        }
    }
    decode_entities(&out)
}

/// The complete example programs of a cppreference page (the ones with a `main`), with the
/// output the page shows for them.
pub fn cppreference_examples(html: &str) -> Vec<RawExample> {
    let Some(title) = html.split_once("<title>").and_then(|t| t.1.split_once("</title>")) else { return Vec::new() };
    let title = decode_entities(title.0.trim_end_matches(" - cppreference.com").trim());
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(at) = rest.find("source-c") {
        rest = &rest[at..];
        let lang = if rest.starts_with("source-cpp") { "c++" } else { "c" };
        let Some(open) = rest.find("<pre") else { break };
        let Some(gt) = rest[open..].find('>') else { break };
        let body = &rest[open + gt + 1..];
        let Some(close) = body.find("</pre>") else { break };
        let code = strip_tags(&body[..close]).trim_matches('\n').to_string();
        rest = &body[close..];
        if !code.contains("main(") || code.len() > MAX_EXAMPLE {
            continue;
        }
        // "Output:" or "Possible output:" and the block of text after it, before another example.
        let mut output = String::new();
        let mut end = rest.len().min(800);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        let near = rest[..end].to_ascii_lowercase();
        if let Some(o) = near.find("output") {
            let after = &rest[o..];
            let next = after.find("source-c").unwrap_or(after.len());
            if let Some(p) = after.find("<pre").filter(|p| *p < next) {
                let b = &after[p..];
                if let (Some(gt), Some(end)) = (b.find('>'), b.find("</pre>")) {
                    output = strip_tags(&b[gt + 1..end]).trim_matches('\n').to_string();
                }
            }
        }
        out.push(RawExample { title: title.clone(), page: String::new(), lang: Some(lang.into()), code, output });
    }
    out
}

/// The words of code, its identifiers split ("read_to_string" -> read, to, string;
/// "readAsString" -> read, as, string), for finding examples.
pub fn code_words(code: &str) -> Vec<String> {
    let mut spaced = String::with_capacity(code.len() + 16);
    let mut prev_lower = false;
    for c in code.chars() {
        if c.is_uppercase() && prev_lower {
            spaced.push(' ');
        }
        prev_lower = c.is_lowercase() || c.is_ascii_digit();
        spaced.push(if c == '_' { ' ' } else { c });
    }
    words(&spaced)
}

// ---------------------------------------------------------------------------------------
// Words

const STOP: &[&str] = &[
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "it", "its", "with", "by", "as",
    "at", "from", "that", "this", "how", "do", "does", "i", "you", "we", "can", "what", "which", "when", "why", "use",
    "into", "about", "me", "my", "your", "if", "not", "no", "using", "used",
];

/// The words of a text, lowercase, with plain endings stripped ("Reading Files" -> read, file).
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '+'))
        .filter(|w| !w.is_empty())
        .map(|w| stem(&w.to_lowercase()))
        .filter(|w| !STOP.contains(&w.as_str()) && w.len() < 40)
        .collect()
}

/// A crude stem, the same for "write", "writes" and "writing".
fn stem(w: &str) -> String {
    let mut s = w.to_string();
    for (end, with) in [("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")] {
        if let Some(b) = w.strip_suffix(end) {
            if b.len() >= 3 && !w.ends_with("ss") {
                s = format!("{b}{with}");
                break;
            }
        }
    }
    if s.len() > 3 && s.ends_with('e') {
        s.pop();
    }
    s
}

// ---------------------------------------------------------------------------------------
// The pack

/// id -> "title \x1f label \x1f lang \x1f first key \x1f text".
const TOPICS: TableDefinition<u32, &str> = TableDefinition::new("topics");
const KEYS: MultimapTableDefinition<&str, u32> = MultimapTableDefinition::new("keys");
/// (word, topic) -> the title's word count when the word is in the title, 0 when only in the text.
const WORDS: TableDefinition<(&str, u32), u8> = TableDefinition::new("words");
/// Topics each word is in.
const DF: TableDefinition<&str, u32> = TableDefinition::new("df");
const META: TableDefinition<&str, &str> = TableDefinition::new("meta");
/// id -> "lang \x1f title \x1f page \x1f label \x1f code \x1f output".
const EXAMPLES: TableDefinition<u32, &str> = TableDefinition::new("examples");
/// (word, example) -> 2 when the word is in its title or page, 1 when only in its code.
const EX_WORDS: TableDefinition<(&str, u32), u8> = TableDefinition::new("example_words");
/// Examples each word is in.
const EX_DF: TableDefinition<&str, u32> = TableDefinition::new("example_df");
/// A deprecated name -> "lang \x1f what the documentation says \x1f topic title".
const DEPRECATED: MultimapTableDefinition<&str, &str> = MultimapTableDefinition::new("deprecated");

/// What a build made.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildReport {
    pub files: u64,
    pub topics: u64,
    /// Code examples kept (see [`Store::examples`]).
    pub examples: u64,
    /// Topics from each source, by label.
    pub per_source: Vec<(String, u64)>,
}

/// The topics of one file, by its kind (`.md`, `.txt`, `.html`).
pub fn read_file(path: &Path) -> Vec<Topic> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let Ok(bytes) = std::fs::read(path) else { return Vec::new() };
    let text = String::from_utf8_lossy(&bytes);
    match ext.as_str() {
        "md" | "markdown" => read_markdown(&text),
        "txt" => read_sphinx_text(&text),
        "html" | "htm" => read_cppreference(&text).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// The code examples of one file, by its kind.
pub fn read_examples(path: &Path) -> Vec<RawExample> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let Ok(bytes) = std::fs::read(path) else { return Vec::new() };
    let text = String::from_utf8_lossy(&bytes);
    match ext.as_str() {
        "md" | "markdown" => markdown_examples(&text, path.parent()),
        "txt" => sphinx_examples(&text),
        "html" | "htm" => cppreference_examples(&text),
        _ => Vec::new(),
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = e.file_name();
        let name = name.to_string_lossy();
        // Hidden folders (.git, .github) and build output are not documentation.
        if name.starts_with('.') || name == "node_modules" || name == "target" {
            continue;
        }
        let path = e.path();
        match e.file_type() {
            Ok(t) if t.is_dir() => walk(&path, out),
            Ok(t) if t.is_file() => out.push(path),
            _ => {}
        }
    }
}

/// Reads every source and writes the pack to `dest` (replacing what is there, once complete).
/// `progress` is told each source's label and how many files it has read, and stops the build
/// when it returns false.
pub fn build(
    sources: &[Source],
    dest: &Path,
    progress: &mut dyn FnMut(&str, u64) -> bool,
) -> Result<BuildReport, String> {
    let mut topics: Vec<(Topic, usize)> = Vec::new();
    let mut examples: Vec<(RawExample, usize)> = Vec::new();
    let mut seen: HashSet<(String, String, usize)> = HashSet::new();
    let mut seen_code: HashSet<String> = HashSet::new();
    let mut report = BuildReport::default();
    for (s, source) in sources.iter().enumerate() {
        if !source.root.is_dir() {
            return Err(format!("{} is not a folder", source.root.display()));
        }
        let mut files = Vec::new();
        walk(&source.root, &mut files);
        let before = topics.len();
        for (n, f) in files.iter().enumerate() {
            if n % 500 == 0 && !progress(&source.label, n as u64) {
                return Err("cancelled".into());
            }
            let found = read_file(f);
            if !found.is_empty() {
                report.files += 1;
            }
            for t in found {
                if seen.insert((t.title.clone(), t.text.clone(), s)) {
                    topics.push((t, s));
                }
            }
            for x in read_examples(f) {
                if seen_code.insert(x.code.clone()) {
                    examples.push((x, s));
                }
            }
        }
        report.per_source.push((source.label.clone(), (topics.len() - before) as u64));
    }
    report.topics = topics.len() as u64;
    report.examples = examples.len() as u64;
    write(dest, sources, &topics, &examples)?;
    Ok(report)
}

fn write(
    dest: &Path,
    sources: &[Source],
    topics: &[(Topic, usize)],
    examples: &[(RawExample, usize)],
) -> Result<(), String> {
    let part = crate::commonsense::part_path(dest);
    let _ = std::fs::remove_file(&part);
    let e = |e: &dyn std::fmt::Display| format!("writing the documentation pack: {e}");
    {
        let db = Database::create(&part).map_err(|x| e(&x))?;
        let tx = db.begin_write().map_err(|x| e(&x))?;
        {
            let mut t = tx.open_multimap_table(KEYS).map_err(|x| e(&x))?;
            let mut tt = tx.open_table(TOPICS).map_err(|x| e(&x))?;
            let mut w = tx.open_table(WORDS).map_err(|x| e(&x))?;
            let mut df: HashMap<String, u32> = HashMap::new();
            for (id, (topic, s)) in topics.iter().enumerate() {
                let id = id as u32;
                let src = &sources[*s];
                let first = topic.keys.first().map_or("", String::as_str);
                let row = format!("{}\x1f{}\x1f{}\x1f{first}\x1f{}", topic.title, src.label, src.lang, topic.text);
                tt.insert(id, row.as_str()).map_err(|x| e(&x))?;
                for k in topic.keys.iter().collect::<BTreeSet<_>>() {
                    t.insert(k.as_str(), id).map_err(|x| e(&x))?;
                }
                let title: BTreeSet<String> = words(&topic.title).into_iter().collect();
                let mut all = title.clone();
                all.extend(words(&topic.text));
                for word in &all {
                    let in_title = if title.contains(word) { title.len().clamp(1, 255) as u8 } else { 0 };
                    w.insert((word.as_str(), id), in_title).map_err(|x| e(&x))?;
                    *df.entry(word.clone()).or_default() += 1;
                }
            }
            let mut d = tx.open_table(DF).map_err(|x| e(&x))?;
            for (word, n) in &df {
                d.insert(word.as_str(), *n).map_err(|x| e(&x))?;
            }
            let mut dep = tx.open_multimap_table(DEPRECATED).map_err(|x| e(&x))?;
            for (topic, s) in topics {
                if let Some(note) = &topic.deprecated {
                    let row = format!("{}\x1f{note}\x1f{}", sources[*s].lang, topic.title);
                    for k in topic.keys.iter().collect::<BTreeSet<_>>() {
                        dep.insert(k.as_str(), row.as_str()).map_err(|x| e(&x))?;
                    }
                }
            }
            let mut ex = tx.open_table(EXAMPLES).map_err(|x| e(&x))?;
            let mut ew = tx.open_table(EX_WORDS).map_err(|x| e(&x))?;
            let mut edf: HashMap<String, u32> = HashMap::new();
            for (id, (x, s)) in examples.iter().enumerate() {
                let id = id as u32;
                let src = &sources[*s];
                let lang = x.lang.as_deref().filter(|l| !l.is_empty()).unwrap_or(&src.lang);
                let clean = |t: &str| t.replace('\x1f', " ");
                let row = format!(
                    "{lang}\x1f{}\x1f{}\x1f{}\x1f{}\x1f{}",
                    clean(&x.title),
                    clean(&x.page),
                    src.label,
                    clean(&x.code),
                    clean(&x.output)
                );
                ex.insert(id, row.as_str()).map_err(|x| e(&x))?;
                let named: BTreeSet<String> = words(&format!("{} {}", x.title, x.page)).into_iter().collect();
                let mut all: BTreeSet<String> = code_words(&x.code).into_iter().take(400).collect();
                all.extend(named.iter().cloned());
                for word in &all {
                    let weight = if named.contains(word) { 2 } else { 1 };
                    ew.insert((word.as_str(), id), weight).map_err(|x| e(&x))?;
                    *edf.entry(word.clone()).or_default() += 1;
                }
            }
            let mut d = tx.open_table(EX_DF).map_err(|x| e(&x))?;
            for (word, n) in &edf {
                d.insert(word.as_str(), *n).map_err(|x| e(&x))?;
            }
            let mut m = tx.open_table(META).map_err(|x| e(&x))?;
            let count = topics.len().to_string();
            m.insert("topics", count.as_str()).map_err(|x| e(&x))?;
            let count = examples.len().to_string();
            m.insert("examples", count.as_str()).map_err(|x| e(&x))?;
            let langs: BTreeSet<&str> = sources.iter().map(|s| s.lang.as_str()).collect();
            let langs = langs.into_iter().collect::<Vec<_>>().join(",");
            m.insert("langs", langs.as_str()).map_err(|x| e(&x))?;
        }
        tx.commit().map_err(|x| e(&x))?;
        let mut db = db;
        let _ = db.compact();
    }
    if dest.exists() {
        std::fs::remove_file(dest).map_err(|x| e(&x))?;
    }
    std::fs::rename(&part, dest).map_err(|x| e(&x))
}

/// A topic found in the pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub title: String,
    pub label: String,
    pub lang: String,
    /// The name it is first known by ("len" for the built-in, "set.len" for the method).
    pub key: String,
    pub text: String,
}

/// A documentation pack on disk, read through a bounded page cache.
pub struct Store {
    db: Database,
    topics: u64,
    /// Code examples; 0 in a pack built before examples were kept.
    examples: u64,
    langs: Vec<String>,
}

/// A code example found in the pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
    pub lang: String,
    /// The heading, API entry or page it is under.
    pub title: String,
    pub page: String,
    /// Where it is from ("The Rust Programming Language").
    pub label: String,
    pub code: String,
    /// What the documentation shows it printing; empty when it shows nothing.
    pub output: String,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("docs::Store").field("topics", &self.topics).field("langs", &self.langs).finish()
    }
}

impl Store {
    pub fn open(path: &Path) -> Result<Store, String> {
        let db = redb::Builder::new()
            .set_cache_size(CACHE_BYTES)
            .open(path)
            .map_err(|e| format!("opening {}: {e}", path.display()))?;
        let (mut topics, mut examples, mut langs) = (0, 0, Vec::new());
        {
            let tx = db.begin_read().map_err(|e| e.to_string())?;
            let m = tx.open_table(META).map_err(|e| format!("{}: not a documentation pack ({e})", path.display()))?;
            if let Some(v) = m.get("topics").map_err(|e| e.to_string())? {
                topics = v.value().parse().unwrap_or(0);
            }
            if let Some(v) = m.get("langs").map_err(|e| e.to_string())? {
                langs = v.value().split(',').map(String::from).collect();
            }
            if let Some(v) = m.get("examples").map_err(|e| e.to_string())? {
                examples = v.value().parse().unwrap_or(0);
            }
        }
        Ok(Store { db, topics, examples, langs })
    }

    pub fn topics(&self) -> u64 {
        self.topics
    }

    /// How many code examples it keeps (0 for a pack built before examples were kept).
    pub fn example_count(&self) -> u64 {
        self.examples
    }

    fn example(&self, id: u32) -> Option<Example> {
        let tx = self.db.begin_read().ok()?;
        let t = tx.open_table(EXAMPLES).ok()?;
        let row = t.get(id).ok()??;
        let mut f = row.value().splitn(6, '\x1f');
        Some(Example {
            lang: f.next()?.to_string(),
            title: f.next()?.to_string(),
            page: f.next()?.to_string(),
            label: f.next()?.to_string(),
            code: f.next()?.to_string(),
            output: f.next().unwrap_or("").to_string(),
        })
    }

    /// The code examples of `lang` that best match `query` (the words of what is wanted), best
    /// first: each shared word counts by its rarity, three times over when it is in the
    /// example's heading. An example must share at least half the query's weight.
    pub fn examples(&self, query: &str, lang: &str, limit: usize) -> Vec<Example> {
        let q: BTreeSet<String> = words(query).into_iter().collect();
        if q.is_empty() || self.examples == 0 {
            return Vec::new();
        }
        let Ok(tx) = self.db.begin_read() else { return Vec::new() };
        let (Ok(w), Ok(df)) = (tx.open_table(EX_WORDS), tx.open_table(EX_DF)) else { return Vec::new() };
        let n = self.examples.max(1) as f32;
        let mut scores: HashMap<u32, (f32, f32)> = HashMap::new();
        let mut total = 0.0;
        for word in &q {
            let Some(d) = df.get(word.as_str()).ok().flatten().map(|v| v.value()) else { continue };
            let idf = (n / d as f32).ln().max(0.1);
            total += idf;
            let Ok(range) = w.range((word.as_str(), 0)..=(word.as_str(), u32::MAX)) else { continue };
            for (k, v) in range.take(MAX_POSTINGS).filter_map(|r| r.ok()) {
                let e = scores.entry(k.value().1).or_default();
                e.0 += if v.value() > 1 { 3.0 * idf } else { idf };
                e.1 += idf;
            }
        }
        let mut best: Vec<(u32, f32)> = scores
            .into_iter()
            .filter(|(_, (_, matched))| *matched >= total * 0.5)
            .map(|(id, (s, _))| (id, s))
            .collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        best.into_iter()
            .take(400)
            .filter_map(|(id, _)| self.example(id))
            .filter(|x| x.lang == lang)
            .take(limit)
            .collect()
    }

    /// What the documentation of `lang` says about `name` being deprecated or removed, with the
    /// title of its topic: `("std::auto_ptr", "cppreference marks it … (removed in C++17)")`.
    pub fn deprecated(&self, name: &str, lang: &str) -> Option<(String, String)> {
        let tx = self.db.begin_read().ok()?;
        let t = tx.open_multimap_table(DEPRECATED).ok()?;
        let rows = t.get(name.to_lowercase().as_str()).ok()?;
        for row in rows.filter_map(|r| r.ok()) {
            let mut f = row.value().splitn(3, '\x1f');
            let (l, note, title) = (f.next()?, f.next()?, f.next()?);
            if l == lang {
                return Some((title.to_string(), note.to_string()));
            }
        }
        None
    }

    /// The languages it documents.
    pub fn langs(&self) -> &[String] {
        &self.langs
    }

    fn topic(&self, id: u32) -> Option<Hit> {
        let tx = self.db.begin_read().ok()?;
        let t = tx.open_table(TOPICS).ok()?;
        let row = t.get(id).ok()??;
        let mut f = row.value().splitn(5, '\x1f');
        Some(Hit {
            title: f.next()?.to_string(),
            label: f.next()?.to_string(),
            lang: f.next()?.to_string(),
            key: f.next()?.to_string(),
            text: f.next()?.to_string(),
        })
    }

    /// The topic named exactly `key` (of `lang`, when given), preferring one first known by that
    /// name.
    pub fn named(&self, key: &str, lang: Option<&str>) -> Option<Hit> {
        let tx = self.db.begin_read().ok()?;
        let t = tx.open_multimap_table(KEYS).ok()?;
        let ids_of = |k: &str| -> Vec<u32> {
            t.get(k).map(|v| v.filter_map(|v| v.ok()).map(|v| v.value()).take(200).collect()).unwrap_or_default()
        };
        // "what is a closure" names the section "Closures".
        let mut ids = ids_of(key);
        if ids.is_empty() && !key.ends_with('s') {
            ids = ids_of(&format!("{key}s"));
        }
        let hits: Vec<Hit> = ids.into_iter().filter_map(|id| self.topic(id)).collect();
        let mut hits: Vec<Hit> = hits.into_iter().filter(|h| lang.is_none_or(|l| h.lang == l)).collect();
        // Of the same standing, the first read (the built-in len before set's).
        hits.sort_by_key(|h| h.key != key);
        hits.into_iter().next()
    }

    /// The topic of `lang` whose title shares the rarest words with `query`, when the title has
    /// most of the query's words and the topic has all of them.
    pub fn search(&self, query: &str, lang: &str) -> Option<Hit> {
        let q: BTreeSet<String> = words(query).into_iter().collect();
        if q.is_empty() {
            return None;
        }
        let tx = self.db.begin_read().ok()?;
        let (w, df) = (tx.open_table(WORDS).ok()?, tx.open_table(DF).ok()?);
        let n = self.topics.max(1) as f32;
        // topic -> (score, words matched, idf in title, title's word count)
        let mut scores: HashMap<u32, (f32, usize, f32, u8)> = HashMap::new();
        let mut total = 0.0;
        for word in &q {
            let Some(d) = df.get(word.as_str()).ok()?.map(|v| v.value()) else { continue };
            let idf = (n / d as f32).ln().max(0.1);
            total += idf;
            let Ok(range) = w.range((word.as_str(), 0)..=(word.as_str(), u32::MAX)) else { continue };
            for (k, v) in range.take(MAX_POSTINGS).filter_map(|r| r.ok()) {
                let in_title = v.value() > 0;
                let e = scores.entry(k.value().1).or_default();
                e.3 = e.3.max(v.value());
                e.0 += if in_title { 3.0 * idf } else { idf };
                e.1 += 1;
                if in_title {
                    e.2 += idf;
                }
            }
        }
        let mut best: Vec<(u32, f32, u8)> = scores
            .into_iter()
            .filter(|(_, (_, matched, title, _))| *matched == q.len() && *title >= total * 0.5)
            .map(|(id, (s, _, _, len))| (id, s, len))
            .collect();
        // The best score; of equal ones, the title that says least else.
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)).then(a.0.cmp(&b.0)));
        best.into_iter().take(50).filter_map(|(id, _, _)| self.topic(id)).find(|h| h.lang == lang)
    }
}

// ---------------------------------------------------------------------------------------
// Questions

/// How questions name languages.
const LANGS: &[(&str, &str)] = &[
    ("python", "python"),
    ("python3", "python"),
    ("c++", "c++"),
    ("cpp", "c++"),
    ("cplusplus", "c++"),
    ("c", "c"),
    ("rust", "rust"),
    ("dart", "dart"),
];

/// Openings of the questions read, longest first.
const FRAMES: &[&str] = &[
    "tell me about",
    "what do you know about",
    "what is the",
    "what are the",
    "what is an",
    "what is a",
    "what is",
    "what are",
    "what's",
    "whats",
    "what does",
    "what do",
    "how do i",
    "how do you",
    "how can i",
    "how to",
    "how does",
    "explain",
    "define",
    "describe",
];

/// The phrase a question asks about, and the language it names: "what does std::vector::push_back
/// do in c++?" -> ("std::vector::push_back", Some("c++")).
fn parse(text: &str) -> Option<(String, Option<&'static str>, bool)> {
    let t = text.trim().trim_end_matches(['?', '.', '!']).trim().to_lowercase();
    let t = t.strip_prefix("sigma").map(|r| r.trim_start_matches([',', ' '])).unwrap_or(&t).to_string();
    let frame = FRAMES.iter().find(|f| t.starts_with(*f) && t[f.len()..].starts_with(' '))?;
    let how = frame.starts_with("how");
    let mut w: Vec<&str> = t[frame.len()..].split_whitespace().collect();
    let mut lang = None;
    // "... in python", "... in c++".
    if w.len() >= 3 && w[w.len() - 2] == "in" {
        if let Some((_, l)) = LANGS.iter().find(|(n, _)| *n == w[w.len() - 1]) {
            lang = Some(*l);
            w.truncate(w.len() - 2);
        }
    }
    // "python's str.split", "the rust book's ownership", "python str.split".
    if lang.is_none() && w.len() >= 2 {
        let first = w[0].trim_end_matches("'s");
        if let Some((_, l)) = LANGS.iter().find(|(n, _)| *n == first && *n != "c") {
            lang = Some(*l);
            w.remove(0);
        }
    }
    while w.last().is_some_and(|x| ["do", "does", "mean", "means", "work", "works", "for"].contains(x)) {
        w.pop();
    }
    let phrase = w.join(" ").trim_matches(['"', '\'', '`']).trim_end_matches("()").to_string();
    (!phrase.is_empty()).then_some((phrase, lang, how))
}

/// Whether a phrase is written like code (`str.split`, `std::sort`, `push_back`, `len()`).
fn code_like(phrase: &str) -> bool {
    !phrase.contains(' ')
        && (phrase.contains("::") || phrase.contains('.') || phrase.contains('_') || phrase.contains('('))
}

impl SigmaEngine {
    /// The installed documentation pack, if the user built one.
    pub fn docs(&self) -> Option<&std::sync::Arc<Store>> {
        self.docs.as_ref()
    }

    /// Installs (or with `None` removes) the documentation pack.
    pub fn set_docs(&mut self, store: Option<std::sync::Arc<Store>>) {
        self.docs = store;
    }

    /// Answers a question about programming from the documentation pack, or `None` when none
    /// is installed or it has no topic the question clearly asks about. See [`crate::docs`].
    pub fn answer_docs(&self, text: &str) -> Option<String> {
        let docs = self.docs.as_deref()?;
        let (phrase, lang, how) = parse(text)?;
        // A language the pack does not document is not guessed at.
        if lang.is_some_and(|l| !docs.langs.iter().any(|x| x == l)) {
            return None;
        }
        let named = if how { None } else { docs.named(&phrase, lang) };
        // A plain word ("what is love?") is only taken from the docs when a language is named
        // or it is written like code.
        let hit = named
            .filter(|_| lang.is_some() || code_like(&phrase) || phrase.contains(' '))
            .or_else(|| docs.search(&phrase, lang?))?;
        Some(format!("{} (from {}: {})", hit.text, hit.label, hit.title))
    }
}
