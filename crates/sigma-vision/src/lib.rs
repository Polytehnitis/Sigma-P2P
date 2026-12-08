//! Sigma's eyes: what is on the screen beyond the names the platform gives things.
//!
//! [`see`] turns one screenshot into a [`Scene`]:
//!
//! * **Text**, read by a [`TextReader`] on the device (see [`native_reader`]): the system's
//!   own OCR on Windows (`Windows.Media.Ocr`) and macOS (Vision), Tesseract on Linux. Nothing
//!   is sent anywhere.
//! * **Icons, pictures and boxes**, found by [`layout::detect`] from the pixels alone:
//!   edges, connected shapes and how they are filled. No model, no labels needed, so an
//!   unnamed toolbar icon or a picture in a web page is still something Sigma can point at.
//!   Each one gets its main colour, and icons get what they look like when
//!   [`icons::recognize`] knows the shape (a gear, a magnifier, a cross).
//! * **Named things** the caller already knows (the buttons and items of UI Automation,
//!   the macOS Accessibility API or AT-SPI).
//!
//! A scene answers three kinds of question: [`Scene::find`] resolves what the user said ("the
//! icon left of Save", "the second picture", "the red button at the top right", "the gear
//! icon") to one element to click; [`Scene::describe`] says what the screen looks like, region
//! by region; [`Scene::read`] reads its text in reading order. Frames are looked at and
//! dropped: nothing here stores or sends them.

pub mod icons;
pub mod layout;
mod ocr;
mod question;
mod reference;
mod scene;
#[cfg(all(target_os = "macos", feature = "native"))]
mod vision_ocr;

pub use ocr::native_reader;
pub use question::Question;
pub use reference::{Query, Region, Relation};
pub use scene::{Found, Scene};

/// An RGBA image, row-major, borrowed from a screen capture.
#[derive(Clone, Copy)]
pub struct Image<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

impl<'a> Image<'a> {
    /// `None` when `rgba` is too short for the size.
    pub fn new(width: u32, height: u32, rgba: &'a [u8]) -> Option<Self> {
        (rgba.len() >= width as usize * height as usize * 4).then_some(Self { width, height, rgba })
    }

    /// The pixel at (x, y), RGB; black outside the image.
    pub fn rgb(&self, x: i32, y: i32) -> [u8; 3] {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return [0; 3];
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2]]
    }
}

/// A rectangle in image pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self { x, y, w, h }
    }

    pub fn right(&self) -> i32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> i32 {
        self.y + self.h
    }

    pub fn center(&self) -> (i32, i32) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    pub fn area(&self) -> i64 {
        i64::from(self.w.max(0)) * i64::from(self.h.max(0))
    }

    /// The smallest rectangle holding both.
    pub fn union(&self, o: &Rect) -> Rect {
        let (x, y) = (self.x.min(o.x), self.y.min(o.y));
        Rect::new(x, y, self.right().max(o.right()) - x, self.bottom().max(o.bottom()) - y)
    }

    pub fn intersection(&self, o: &Rect) -> Option<Rect> {
        let (x, y) = (self.x.max(o.x), self.y.max(o.y));
        let (r, b) = (self.right().min(o.right()), self.bottom().min(o.bottom()));
        (r > x && b > y).then(|| Rect::new(x, y, r - x, b - y))
    }

    /// Share of this rectangle that `o` covers, in [0, 1].
    pub fn covered_by(&self, o: &Rect) -> f32 {
        match (self.intersection(o), self.area()) {
            (Some(i), a) if a > 0 => i.area() as f32 / a as f32,
            _ => 0.0,
        }
    }

    pub fn contains_point(&self, (px, py): (i32, i32)) -> bool {
        px >= self.x && py >= self.y && px < self.right() && py < self.bottom()
    }

    /// Grown by `d` on every side.
    pub fn grown(&self, d: i32) -> Rect {
        Rect::new(self.x - d, self.y - d, self.w + 2 * d, self.h + 2 * d)
    }

    /// How much the two overlap along y, as a share of the shorter one.
    pub fn vertical_overlap(&self, o: &Rect) -> f32 {
        let overlap = self.bottom().min(o.bottom()) - self.y.max(o.y);
        overlap.max(0) as f32 / self.h.min(o.h).max(1) as f32
    }

    /// How much the two overlap along x, as a share of the narrower one.
    pub fn horizontal_overlap(&self, o: &Rect) -> f32 {
        let overlap = self.right().min(o.right()) - self.x.max(o.x);
        overlap.max(0) as f32 / self.w.min(o.w).max(1) as f32
    }
}

/// One word the OCR read, where it is.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub rect: Rect,
}

/// One line of words the OCR read.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct TextLine {
    pub words: Vec<Word>,
}

impl TextLine {
    pub fn text(&self) -> String {
        self.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
    }

    pub fn rect(&self) -> Rect {
        let mut it = self.words.iter().map(|w| w.rect);
        let first = it.next().unwrap_or_default();
        it.fold(first, |r, w| r.union(&w))
    }
}

/// Reads the text in an image, on the device.
pub trait TextReader: Send {
    fn read(&mut self, image: &Image) -> Result<Vec<TextLine>, String>;
}

/// Something the platform already named, in image pixels: a button, a desktop icon.
#[derive(Clone, Debug, PartialEq)]
pub struct Named {
    pub name: String,
    /// The platform's word for it: "button", "item", "tab", "link", "menu item".
    pub role: String,
    pub rect: Rect,
}

/// What an element is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A line of text the OCR read (or, with no OCR, a strip that looks like text).
    Text,
    /// A small, compact shape: a toolbar icon, a desktop icon's picture, a logo.
    Icon,
    /// A large, colourful area: a photo, a thumbnail, a video.
    Picture,
    /// A small framed rectangle: a button, a text field, a check box.
    Box,
    /// Something the platform named; its role says what ("button", "item").
    Named(String),
}

impl Kind {
    /// The word for it.
    pub fn word(&self) -> &str {
        match self {
            Kind::Text => "text",
            Kind::Icon => "icon",
            Kind::Picture => "picture",
            Kind::Box => "box",
            Kind::Named(role) => role,
        }
    }
}

/// One thing on the screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    pub kind: Kind,
    pub rect: Rect,
    /// What it says (text, a named thing's name, or the text inside a box).
    pub text: Option<String>,
    /// What an icon looks like, when [`icons::recognize`] knows the shape ("gear").
    pub looks_like: Option<&'static str>,
    /// Its main colour, in words ("red"), when it has one.
    pub color: Option<&'static str>,
}

impl Element {
    pub fn center(&self) -> (i32, i32) {
        self.rect.center()
    }

    /// How to say it: `"Save"`, `the gear icon`, `a blue picture`.
    pub fn say(&self) -> String {
        if let Some(t) = &self.text {
            return format!("\"{t}\"");
        }
        let mut s = String::from("the ");
        if let Some(c) = self.color {
            s.push_str(c);
            s.push(' ');
        }
        if let Some(l) = self.looks_like {
            s.push_str(l);
            s.push(' ');
        }
        s.push_str(self.kind.word());
        s
    }
}

/// Looks at one screenshot. `lines` is what a [`TextReader`] read in it (empty when there is
/// none), `named` what the platform named on it, both in image pixels.
pub fn see(image: &Image, lines: Vec<TextLine>, named: Vec<Named>) -> Scene {
    Scene::build(image, lines, named)
}

#[cfg(test)]
mod tests;
