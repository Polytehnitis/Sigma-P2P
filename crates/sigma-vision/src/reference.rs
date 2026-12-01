//! What the user says to point at something: "the icon left of Save", "the second picture",
//! "the red button at the top right", "the gear icon", "the box below Password".

/// Where on the screen, in thirds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// -1 top, 0 middle, 1 bottom; `None` any.
    pub row: Option<i8>,
    /// -1 left, 0 middle, 1 right; `None` any.
    pub col: Option<i8>,
}

/// Where the thing is from another one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    LeftOf,
    RightOf,
    Above,
    Below,
    Near,
}

/// Which kinds a reference accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    Icon,
    Picture,
    Text,
    /// A button: a named button, a framed box or an icon (most toolbar buttons are icons).
    Button,
    /// A text field or another framed box.
    Field,
    /// A folder, file or list entry the platform named.
    Item,
    Link,
    Tab,
}

/// Which one of several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ordinal {
    /// 0 is the first.
    Nth(usize),
    /// 0 is the last.
    FromEnd(usize),
}

/// A reference to one thing on the screen, read from words.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Query {
    pub want: Option<Want>,
    pub color: Option<&'static str>,
    /// Words naming it: its text, or what an icon looks like ("gear", "settings").
    pub label: Option<String>,
    pub ordinal: Option<Ordinal>,
    pub region: Option<Region>,
    pub size: Option<Size>,
    /// Where it is from another thing, described in words (itself a reference).
    pub relation: Option<(Relation, String)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    Small,
    Large,
}

const COLOURS: [&str; 11] =
    ["red", "orange", "yellow", "green", "blue", "purple", "pink", "white", "black", "gray", "grey"];

fn ordinal(w: &str) -> Option<Ordinal> {
    let n = match w {
        "first" | "1st" => 0,
        "second" | "2nd" => 1,
        "third" | "3rd" => 2,
        "fourth" | "4th" => 3,
        "fifth" | "5th" => 4,
        "sixth" | "6th" => 5,
        "seventh" | "7th" => 6,
        "eighth" | "8th" => 7,
        "ninth" | "9th" => 8,
        "tenth" | "10th" => 9,
        "last" => return Some(Ordinal::FromEnd(0)),
        _ => return None,
    };
    Some(Ordinal::Nth(n))
}

fn want(w: &str) -> Option<Want> {
    Some(match w {
        "icon" | "icons" | "symbol" | "logo" => Want::Icon,
        "picture" | "pictures" | "image" | "images" | "photo" | "photos" | "thumbnail" | "video" => Want::Picture,
        "text" | "word" | "words" | "label" | "heading" | "title" => Want::Text,
        "button" | "buttons" => Want::Button,
        "box" | "field" | "textbox" | "input" | "checkbox" => Want::Field,
        "folder" | "file" | "item" | "entry" => Want::Item,
        "link" => Want::Link,
        "tab" => Want::Tab,
        _ => return None,
    })
}

/// Words that say nothing about which thing.
const FILLER: [&str; 22] = [
    "the", "a", "an", "at", "in", "on", "of", "that", "which", "is", "screen", "side", "row", "toolbar", "one",
    "thing", "corner", "part", "my", "this", "to", "there",
];

impl Query {
    /// Reads a reference. `None` when the words are only a name ("Save", "My Projects"):
    /// then the thing is looked for by name.
    pub fn parse(text: &str) -> Option<Query> {
        let raw: Vec<&str> = text.split_whitespace().collect();
        let words: Vec<String> =
            raw.iter().map(|w| w.to_lowercase().trim_matches(|c: char| !c.is_alphanumeric()).to_string()).collect();
        let mut q = Query::default();
        // The relation and its anchor: everything after "left of", "below", "next to".
        let mut head_end = words.len();
        let mut i = 0;
        while i < words.len() {
            let w = words[i].as_str();
            let next = words.get(i + 1).map(String::as_str);
            let (rel, len) = match (w, next) {
                ("left", Some("of")) => (Relation::LeftOf, 2),
                ("right", Some("of")) => (Relation::RightOf, 2),
                ("above" | "over", _) => (Relation::Above, 1),
                ("below" | "under" | "underneath" | "beneath", _) => (Relation::Below, 1),
                ("next", Some("to")) | ("close", Some("to")) => (Relation::Near, 2),
                ("beside" | "near" | "by", _) => (Relation::Near, 1),
                ("on", Some("top")) if words.get(i + 2).map(String::as_str) == Some("of") => (Relation::Above, 3),
                _ => {
                    i += 1;
                    continue;
                }
            };
            let anchor = raw[i + len..].join(" ");
            let anchor = anchor.trim().trim_end_matches(['?', '.', '!']).to_string();
            if anchor.is_empty() {
                break;
            }
            // "to the left of", "on the right of": the lead words belong to the relation.
            head_end = i;
            while head_end > 0
                && ["to", "the", "on", "just", "right", "directly", "immediately"]
                    .contains(&words[head_end - 1].as_str())
            {
                // "right" is a lead only before "above"/"below" ("right above Save").
                if words[head_end - 1] == "right" && !matches!(rel, Relation::Above | Relation::Below) {
                    break;
                }
                head_end -= 1;
            }
            q.relation = Some((rel, anchor));
            break;
        }
        let mut label = Vec::new();
        let head: Vec<(&str, &str)> =
            words[..head_end].iter().map(String::as_str).zip(raw[..head_end].iter().copied()).collect();
        let mut row = None;
        let mut col = None;
        let mut k = 0;
        while k < head.len() {
            let (w, said) = head[k];
            let next = head.get(k + 1).map(|p| p.0);
            if w == "number" {
                if let Some(n) = next.and_then(|n| n.parse::<usize>().ok()).filter(|n| *n > 0) {
                    q.ordinal = Some(Ordinal::Nth(n - 1));
                    k += 2;
                    continue;
                }
            }
            if let Some(o) = ordinal(w) {
                // "second to last", "second last".
                q.ordinal = Some(match (o, next) {
                    (Ordinal::Nth(n), Some("last")) => {
                        k += 1;
                        Ordinal::FromEnd(n)
                    }
                    (Ordinal::Nth(n), Some("to")) if head.get(k + 2).map(|p| p.0) == Some("last") => {
                        k += 2;
                        Ordinal::FromEnd(n)
                    }
                    _ => o,
                });
            } else if let Some(t) = want(w) {
                q.want = Some(t);
            } else if COLOURS.contains(&w) {
                q.color = Some(if w == "grey" {
                    "gray"
                } else {
                    COLOURS.iter().find(|c| **c == w).copied().unwrap_or("gray")
                });
            } else if ["top", "upper", "uppermost", "topmost"].contains(&w) {
                row = Some(-1);
            } else if ["bottom", "lower", "lowest", "bottommost"].contains(&w) {
                row = Some(1);
            } else if ["left", "leftmost"].contains(&w) {
                col = Some(-1);
            } else if ["right", "rightmost"].contains(&w) {
                col = Some(1);
            } else if ["middle", "center", "centre", "central"].contains(&w) {
                // "top middle": the middle column; "the middle": the centre.
                if row.is_some() {
                    col = Some(0);
                } else {
                    row = Some(0);
                    col = Some(0);
                }
            } else if ["small", "little", "tiny", "smallest"].contains(&w) {
                q.size = Some(Size::Small);
            } else if ["big", "large", "huge", "biggest", "largest"].contains(&w) {
                q.size = Some(Size::Large);
            } else if !FILLER.contains(&w) && !w.is_empty() {
                label.push(said.trim_matches(|c: char| !c.is_alphanumeric()));
            }
            k += 1;
        }
        if row.is_some() || col.is_some() {
            // "the middle icon" said with no row means the middle of the screen.
            q.region = Some(Region { row, col });
        }
        if !label.is_empty() {
            q.label = Some(label.join(" "));
        }
        let only_a_name = q.want.is_none()
            && q.color.is_none()
            && q.ordinal.is_none()
            && q.region.is_none()
            && q.size.is_none()
            && q.relation.is_none();
        (!only_a_name).then_some(q)
    }
}
