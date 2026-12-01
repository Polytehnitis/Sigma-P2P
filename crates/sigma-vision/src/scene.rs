//! A screenshot understood: its text, its unlabelled shapes and what the platform named, and
//! the questions Sigma answers about it.

use crate::reference::{Ordinal, Query, Region, Relation, Size, Want};
use crate::{layout, Element, Image, Kind, Named, Rect, TextLine};

/// Lines read aloud by [`Scene::read`], at most.
const MAX_READ_LINES: usize = 80;
/// Characters read aloud by [`Scene::read`], at most.
const MAX_READ_CHARS: usize = 2400;
/// How deep "the icon left of the button below Name" may nest.
const MAX_NESTING: usize = 3;

/// One screenshot, looked at.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub width: u32,
    pub height: u32,
    /// Text the OCR read, one line each, in reading order.
    pub lines: Vec<TextLine>,
    /// Everything that can be pointed at: text lines, named things, shapes.
    pub elements: Vec<Element>,
    /// Whether text was read at all (there is an OCR on this device).
    pub read_text: bool,
}

/// What [`Scene::find`] found.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub element: Element,
    /// Where to click.
    pub point: (i32, i32),
    /// How many things fit the words (1 when it was unambiguous).
    pub of: usize,
}

impl Scene {
    pub(crate) fn build(image: &Image, mut lines: Vec<TextLine>, named: Vec<Named>) -> Scene {
        lines.retain(|l| !l.words.is_empty());
        reading_order(&mut lines, |l| l.rect());
        let read: Vec<Rect> = lines.iter().flat_map(|l| l.words.iter().map(|w| w.rect)).collect();
        let mut elements: Vec<Element> = lines
            .iter()
            .map(|l| Element {
                kind: Kind::Text,
                rect: l.rect(),
                text: Some(l.text()),
                looks_like: None,
                color: layout::main_colour(image, l.rect()),
            })
            .collect();
        let mut shapes = layout::detect(image, &read);
        // A box with text in it is a button (or a filled field) that says it.
        for s in shapes.iter_mut().filter(|s| s.kind == Kind::Box) {
            let inside: Vec<String> =
                lines.iter().filter(|l| l.rect().covered_by(&s.rect) > 0.8).map(TextLine::text).collect();
            if !inside.is_empty() {
                s.text = Some(inside.join(" "));
            }
        }
        // Shapes the platform named already are the named thing.
        shapes.retain(|s| !named.iter().any(|n| n.rect.covered_by(&s.rect) > 0.6 && s.rect.covered_by(&n.rect) > 0.6));
        elements.extend(named.into_iter().map(|n| Element {
            kind: Kind::Named(n.role),
            rect: n.rect,
            text: Some(n.name),
            looks_like: None,
            color: None,
        }));
        elements.extend(shapes);
        Scene { width: image.width, height: image.height, read_text: false, lines, elements }
    }

    /// Marks that an OCR read this scene (so "no text" means none, not "cannot read").
    pub fn with_text_read(mut self, read: bool) -> Self {
        self.read_text = read;
        self
    }

    /// The thing `words` point at: a name or text on screen ("Save"), or a reference ("the
    /// icon left of Save", "the second picture", "the gear icon at the top right").
    pub fn find(&self, words: &str) -> Result<Found, String> {
        self.find_nested(words, 0)
    }

    fn find_nested(&self, words: &str, depth: usize) -> Result<Found, String> {
        let words = words.trim().trim_end_matches(['?', '.', '!']).trim();
        if let Some(e) = self.by_name(words) {
            return Ok(Found { point: e.center(), element: e, of: 1 });
        }
        let Some(q) = Query::parse(words) else {
            // "Settings" with nothing named so: an icon that looks like a gear.
            if let Some(shape) = crate::icons::shape_for(strip_kind(words)) {
                let mut icons: Vec<&Element> = self.elements.iter().filter(|e| e.looks_like == Some(shape)).collect();
                reading_order(&mut icons, |e| e.rect);
                if let Some(e) = icons.first() {
                    return Ok(Found { point: e.center(), element: (*e).clone(), of: icons.len() });
                }
            }
            return Err(format!("I can't see \"{words}\" on the screen"));
        };
        self.resolve(&q, words, depth)
    }

    /// Something named or written `name`: the platform's names first, then the text read,
    /// exact before close (OCR misreads a letter now and then).
    fn by_name(&self, name: &str) -> Option<Element> {
        let want = norm_words(strip_kind(name));
        if want.is_empty() {
            return None;
        }
        let named = || self.elements.iter().filter(|e| matches!(e.kind, Kind::Named(_)));
        let same = |e: &&Element| e.text.as_deref().is_some_and(|t| norm_words(t) == want);
        if let Some(e) = named().find(same) {
            return Some(e.clone());
        }
        // Words in a line: the words' own box, so the click lands on them.
        for close in [false, true] {
            for line in &self.lines {
                let got: Vec<String> = line.words.iter().map(|w| norm(&w.text)).collect();
                let Some(start) = (0..got.len()).find(|&s| {
                    s + want.len() <= got.len()
                        && want.iter().zip(&got[s..]).all(|(a, b)| a == b || (close && similar(a, b)))
                }) else {
                    continue;
                };
                let words = &line.words[start..start + want.len()];
                let rect = words.iter().skip(1).fold(words[0].rect, |r, w| r.union(&w.rect));
                let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
                return Some(Element { kind: Kind::Text, rect, text: Some(text), looks_like: None, color: None });
            }
            if !close {
                // Named things whose name starts with the words ("Projects" for "Projects (D:)").
                let starts = |e: &&Element| e.text.as_deref().is_some_and(|t| norm_words(t).starts_with(&want));
                if let Some(e) = named().find(starts) {
                    return Some(e.clone());
                }
                // A button that says it.
                if let Some(e) = self
                    .elements
                    .iter()
                    .find(|e| e.kind == Kind::Box && e.text.as_deref().is_some_and(|t| norm_words(t) == want))
                {
                    return Some(e.clone());
                }
            }
        }
        None
    }

    fn resolve(&self, q: &Query, said: &str, depth: usize) -> Result<Found, String> {
        let mut candidates: Vec<&Element> = self.elements.iter().filter(|e| accepts(q.want, e)).collect();
        if let Some(c) = q.color {
            candidates.retain(|e| e.color == Some(c));
        }
        if let Some(label) = &q.label {
            let want = norm_words(label);
            candidates.retain(|e| {
                let looks = e.looks_like.is_some_and(|l| crate::icons::means(l, &want.join(" ")));
                let says = e.text.as_deref().is_some_and(|t| {
                    let t = norm_words(t);
                    t.windows(want.len().max(1)).any(|w| w.iter().zip(&want).all(|(a, b)| a == b || similar(a, b)))
                });
                looks || says
            });
        }
        if let Some(r) = q.region {
            candidates.retain(|e| in_region(r, e.center(), self.width, self.height));
        }
        let anchor = match &q.relation {
            Some((rel, anchor)) => {
                if depth >= MAX_NESTING {
                    return Err("that description is too deeply nested for me".into());
                }
                let a = self.find_nested(anchor, depth + 1)?;
                // A named link often spans its icon and its words ("Saved" in a side menu):
                // the words themselves are the anchor, so the icon is left of it.
                let at = self.words_within(&a.element).unwrap_or(a.element.rect);
                candidates.retain(|e| {
                    e.rect != a.element.rect && at.covered_by(&e.rect) < 0.5 && related(*rel, &at, &e.rect)
                });
                // Nearest first.
                candidates.sort_by_key(|e| gap(*rel, &at, &e.rect));
                Some(*rel)
            }
            None => None,
        };
        if candidates.is_empty() {
            return Err(format!("I can't see {} on the screen", the(said)));
        }
        let of = candidates.len();
        if anchor.is_none() {
            match (q.ordinal, q.region) {
                // "the icon at the top right": the one nearest that corner.
                (None, Some(r)) => {
                    let (tx, ty) = region_point(r, self.width, self.height);
                    candidates.sort_by_key(|e| {
                        let (x, y) = e.center();
                        i64::from(x - tx).pow(2) + i64::from(y - ty).pow(2)
                    });
                }
                // A column on its own ("the second icon on the left") counts top to bottom.
                (Some(_), Some(Region { row: None, col: Some(_) })) => candidates.sort_by_key(|e| (e.rect.y, e.rect.x)),
                _ => reading_order(&mut candidates, |e| e.rect),
            }
        }
        if let Some(size) = q.size {
            candidates.sort_by_key(|e| match size {
                Size::Small => e.rect.area(),
                Size::Large => -e.rect.area(),
            });
        } else if q.want == Some(Want::Picture) && q.ordinal.is_none() && anchor.is_none() && q.region.is_none() {
            // "the picture": the main one.
            candidates.sort_by_key(|e| -e.rect.area());
        }
        let pick = match q.ordinal {
            Some(Ordinal::Nth(n)) => candidates.get(n),
            Some(Ordinal::FromEnd(n)) => candidates.len().checked_sub(n + 1).and_then(|i| candidates.get(i)),
            None => candidates.first(),
        };
        let e = pick.ok_or_else(|| format!("I only see {of} that fit \"{said}\""))?;
        Ok(Found { element: (*e).clone(), point: e.center(), of: if q.ordinal.is_some() { 1 } else { of } })
    }

    /// Where the words a named element says were read inside it, if they were.
    fn words_within(&self, e: &Element) -> Option<Rect> {
        if !matches!(e.kind, Kind::Named(_)) {
            return None;
        }
        let said = norm_words(e.text.as_deref()?);
        let mut rects = self
            .lines
            .iter()
            .flat_map(|l| &l.words)
            .filter(|w| w.rect.covered_by(&e.rect) > 0.8 && said.contains(&norm(&w.text)))
            .map(|w| w.rect);
        let first = rects.next()?;
        Some(rects.fold(first, |r, w| r.union(&w)))
    }

    /// The text on the screen in reading order, one line each, cut short when long.
    pub fn read(&self) -> String {
        if self.lines.is_empty() {
            return if self.read_text {
                "I don't see any text on the screen.".into()
            } else {
                "I can't read text on this computer yet.".into()
            };
        }
        let mut out = String::from("On the screen it says:");
        let mut used = 0;
        for (k, l) in self.lines.iter().enumerate() {
            let t = l.text();
            if k == MAX_READ_LINES || used + t.len() > MAX_READ_CHARS {
                out.push_str(&format!("\n… and {} more lines.", self.lines.len() - k));
                break;
            }
            used += t.len();
            out.push('\n');
            out.push_str(&t);
        }
        out
    }

    /// Where `words` is on the screen, in words: "\"Save\" is at the top left of the screen."
    pub fn locate(&self, words: &str) -> String {
        match self.find(words) {
            Ok(f) => {
                let (x, y) = f.point;
                let mut s = format!("{} is {}", capital(&f.element.say()), place_words(x, y, self.width, self.height));
                if let Some(next) = self.neighbour(&f.element) {
                    s.push_str(&format!(", next to {}", next.say()));
                }
                s.push('.');
                s
            }
            Err(e) => format!("{e}."),
        }
    }

    /// The nearest thing with text on the same row (to say where something is).
    fn neighbour(&self, e: &Element) -> Option<&Element> {
        self.elements
            .iter()
            .filter(|o| o.rect != e.rect && o.text.is_some() && o.rect.vertical_overlap(&e.rect) > 0.5)
            .filter(|o| o.rect.covered_by(&e.rect) < 0.5 && e.rect.covered_by(&o.rect) < 0.5)
            .min_by_key(|o| gap(Relation::Near, &e.rect, &o.rect))
            .filter(|o| gap(Relation::Near, &e.rect, &o.rect) < 200)
    }

    /// What the screen looks like, region by region.
    pub fn describe(&self) -> String {
        let icons = self.count(|e| e.kind == Kind::Icon);
        let pictures = self.count(|e| e.kind == Kind::Picture);
        let boxes = self.count(|e| e.kind == Kind::Box && e.text.is_none());
        let buttons = self.count(|e| e.kind == Kind::Box && e.text.is_some())
            + self.count(|e| e.kind == Kind::Named("button".into()));
        let words: usize = self.lines.iter().map(|l| l.words.len()).sum();
        let mut totals = Vec::new();
        if words > 0 {
            totals.push(plural(words, "word"));
        }
        for (n, what) in [(buttons, "button"), (icons, "icon"), (pictures, "picture"), (boxes, "empty box")] {
            if n > 0 {
                totals.push(plural(n, what));
            }
        }
        if totals.is_empty() {
            return if self.read_text {
                "The screen looks empty to me.".into()
            } else {
                "I don't see anything I can point at on the screen.".into()
            };
        }
        let mut out = format!("I see {}.", list(&totals));
        if !self.read_text {
            out.push_str(" I can't read text on this computer yet.");
        }
        let names = [
            ((-1, -1), "At the top left"),
            ((-1, 0), "At the top"),
            ((-1, 1), "At the top right"),
            ((0, -1), "On the left"),
            ((0, 0), "In the middle"),
            ((0, 1), "On the right"),
            ((1, -1), "At the bottom left"),
            ((1, 0), "At the bottom"),
            ((1, 1), "At the bottom right"),
        ];
        for ((row, col), name) in names {
            let region = Region { row: Some(row), col: Some(col) };
            let here: Vec<&Element> =
                self.elements.iter().filter(|e| in_region(region, e.center(), self.width, self.height)).collect();
            if here.is_empty() {
                continue;
            }
            let mut parts = Vec::new();
            let texts: Vec<String> = here
                .iter()
                .filter(|e| matches!(e.kind, Kind::Text | Kind::Box | Kind::Named(_)))
                .filter_map(|e| e.text.as_deref())
                .filter(|t| t.chars().any(char::is_alphanumeric))
                .map(short)
                .collect();
            let shown = texts.len().min(6);
            if shown > 0 {
                let mut t: Vec<String> = texts[..shown].iter().map(|s| format!("\"{s}\"")).collect();
                if texts.len() > shown {
                    t.push(format!("{} more", texts.len() - shown));
                }
                parts.push(list(&t));
            }
            let icons: Vec<&Element> = here.iter().copied().filter(|e| e.kind == Kind::Icon).collect();
            if !icons.is_empty() {
                let mut known: Vec<&str> = icons.iter().filter_map(|e| e.looks_like).collect();
                known.sort_unstable();
                known.dedup();
                let row = if icons.len() >= 3 && in_a_row(&icons) { " in a row" } else { "" };
                let what = if known.is_empty() {
                    format!("{}{row}", plural(icons.len(), "icon"))
                } else {
                    format!(
                        "{}{row} (I recognise {})",
                        plural(icons.len(), "icon"),
                        list(&known.iter().map(|k| format!("a {k}")).collect::<Vec<_>>())
                    )
                };
                parts.push(what);
            }
            let pictures: Vec<&Element> = here.iter().copied().filter(|e| e.kind == Kind::Picture).collect();
            if !pictures.is_empty() {
                let colours: Vec<&str> = pictures.iter().filter_map(|e| e.color).collect();
                let p = plural(pictures.len(), "picture");
                parts.push(match colours.as_slice() {
                    [c] if pictures.len() == 1 => format!("a mostly {c} picture"),
                    _ => p,
                });
            }
            let boxes = here.iter().filter(|e| e.kind == Kind::Box && e.text.is_none()).count();
            if boxes > 0 {
                parts.push(plural(boxes, "empty box"));
            }
            if !parts.is_empty() {
                out.push_str(&format!(" {name}: {}.", list(&parts)));
            }
        }
        out
    }

    fn count(&self, f: impl Fn(&Element) -> bool) -> usize {
        self.elements.iter().filter(|e| f(e)).count()
    }
}

/// Whether `e` is a kind of thing `want` asks for (any thing that can be pointed at when
/// the words say no kind).
fn accepts(want: Option<Want>, e: &Element) -> bool {
    let role = match &e.kind {
        Kind::Named(r) => Some(r.as_str()),
        _ => None,
    };
    match want {
        None => true,
        Some(Want::Icon) => e.kind == Kind::Icon || role == Some("item"),
        Some(Want::Picture) => e.kind == Kind::Picture,
        Some(Want::Text) => e.kind == Kind::Text,
        Some(Want::Button) => {
            matches!(e.kind, Kind::Box | Kind::Icon)
                || matches!(role, Some("button" | "menu item" | "check box" | "option"))
        }
        Some(Want::Field) => e.kind == Kind::Box || matches!(role, Some("check box" | "option")),
        Some(Want::Item) => role == Some("item") || e.kind == Kind::Icon,
        Some(Want::Link) => role == Some("link") || e.kind == Kind::Text,
        Some(Want::Tab) => role == Some("tab") || e.kind == Kind::Text,
    }
}

/// Whether `e` lies `rel` from `a`: to its left on the same row, above in the same column…
fn related(rel: Relation, a: &Rect, e: &Rect) -> bool {
    let (ax, ay) = a.center();
    let (ex, ey) = e.center();
    // Rows and columns are loose: a label beside a field is rarely exactly level with it.
    let same_row = e.vertical_overlap(a) > 0.3 || (ey - ay).abs() <= a.h.max(e.h);
    let same_col = e.horizontal_overlap(a) > 0.3 || (ex - ax).abs() <= a.w.max(e.w) / 2 + 24;
    match rel {
        Relation::LeftOf => ex < ax && e.x < a.x && same_row,
        Relation::RightOf => ex > ax && e.right() > a.right() && same_row,
        Relation::Above => ey < ay && e.y < a.y && same_col,
        Relation::Below => ey > ay && e.bottom() > a.bottom() && same_col,
        Relation::Near => gap(Relation::Near, a, e) < 120 && e.covered_by(a) < 0.5 && a.covered_by(e) < 0.5,
    }
}

/// How far `e` is from `a`, for nearest first.
fn gap(rel: Relation, a: &Rect, e: &Rect) -> i64 {
    let dx = i64::from((a.x - e.right()).max(e.x - a.right()).max(0));
    let dy = i64::from((a.y - e.bottom()).max(e.y - a.bottom()).max(0));
    match rel {
        Relation::LeftOf | Relation::RightOf => dx + 3 * dy,
        Relation::Above | Relation::Below => dy + 3 * dx,
        Relation::Near => ((dx * dx + dy * dy) as f64).sqrt() as i64,
    }
}

fn third(v: i32, size: u32) -> i8 {
    let s = size.max(1) as i32;
    if v < s / 3 {
        -1
    } else if v < 2 * s / 3 {
        0
    } else {
        1
    }
}

fn in_region(r: Region, (x, y): (i32, i32), w: u32, h: u32) -> bool {
    r.row.is_none_or(|row| third(y, h) == row) && r.col.is_none_or(|col| third(x, w) == col)
}

/// The point a region is about: a corner, an edge's middle, the centre.
fn region_point(r: Region, w: u32, h: u32) -> (i32, i32) {
    let at = |v: Option<i8>, size: u32, other_unset: bool| match v {
        Some(-1) => 0,
        Some(1) => size as i32,
        // "the top icon": nearest the top edge, anywhere along it.
        None if other_unset => size as i32 / 2,
        _ => size as i32 / 2,
    };
    (at(r.col, w, r.row.is_none()), at(r.row, h, r.col.is_none()))
}

fn place_words(x: i32, y: i32, w: u32, h: u32) -> &'static str {
    match (third(y, h), third(x, w)) {
        (-1, -1) => "at the top left of the screen",
        (-1, 0) => "at the top of the screen",
        (-1, _) => "at the top right of the screen",
        (0, -1) => "on the left of the screen",
        (0, 0) => "in the middle of the screen",
        (0, _) => "on the right of the screen",
        (_, -1) => "at the bottom left of the screen",
        (_, 0) => "at the bottom of the screen",
        _ => "at the bottom right of the screen",
    }
}

/// Sorts into rows, top to bottom, then left to right within a row.
fn reading_order<T>(items: &mut [T], rect: impl Fn(&T) -> Rect) {
    items.sort_by_key(|i| (rect(i).y, rect(i).x));
    // Things whose boxes overlap vertically by half share a row: order them by x.
    let mut start = 0;
    while start < items.len() {
        let mut band = rect(&items[start]);
        let mut end = start + 1;
        while end < items.len() && rect(&items[end]).vertical_overlap(&band) > 0.5 {
            band = band.union(&rect(&items[end]));
            end += 1;
        }
        items[start..end].sort_by_key(|i| rect(i).x);
        start = end;
    }
}

fn in_a_row(icons: &[&Element]) -> bool {
    let first = icons[0].rect;
    icons.iter().filter(|e| e.rect.vertical_overlap(&first) > 0.5).count() * 2 > icons.len()
}

/// Lowercase letters and digits only.
fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

fn norm_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(norm).filter(|w| !w.is_empty()).collect()
}

/// "the Save button" -> "Save": the kind word and article people add to a name.
fn strip_kind(name: &str) -> &str {
    let mut n = name.trim();
    for lead in ["the ", "The ", "my ", "My "] {
        n = n.strip_prefix(lead).unwrap_or(n);
    }
    for kind in [" button", " icon", " link", " tab", " text", " field", " box", " folder", " file", " menu"] {
        if n.len() > kind.len() && n.to_lowercase().ends_with(kind) {
            return n[..n.len() - kind.len()].trim();
        }
    }
    n
}

/// Close enough for OCR: one letter off in a word of four or more, two in eight or more.
fn similar(a: &str, b: &str) -> bool {
    let n = a.chars().count().min(b.chars().count());
    let allowed = if n >= 8 {
        2
    } else if n >= 4 {
        1
    } else {
        0
    };
    allowed > 0 && edit_distance(a, b) <= allowed
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != *cb)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

fn short(t: &str) -> String {
    let words: Vec<&str> = t.split_whitespace().collect();
    if words.len() <= 6 {
        t.to_string()
    } else {
        format!("{}…", words[..6].join(" "))
    }
}

fn plural(n: usize, what: &str) -> String {
    if n == 1 {
        format!("1 {what}")
    } else if what.ends_with('x') {
        format!("{n} {what}es")
    } else {
        format!("{n} {what}s")
    }
}

fn list<S: AsRef<str>>(items: &[S]) -> String {
    match items {
        [] => String::new(),
        [one] => one.as_ref().to_string(),
        [rest @ .., last] => {
            format!("{} and {}", rest.iter().map(AsRef::as_ref).collect::<Vec<_>>().join(", "), last.as_ref())
        }
    }
}

fn the(said: &str) -> String {
    let l = said.to_lowercase();
    if l.starts_with("the ") || l.starts_with("a ") || l.starts_with("an ") {
        said.to_string()
    } else {
        format!("\"{said}\"")
    }
}

fn capital(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}
