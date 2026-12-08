//! Text on the simulated screen: drawn into its pixels, and read back off them.
//!
//! The simulated desktop ([`crate::screen`]) draws its windows, pop-up and buttons into a
//! screenshot, with their text in a small bitmap font ([`draw_text`]) and a little noise on
//! every pixel. Sigma gets nothing else: the desktop names nothing on screen, as macOS and Linux
//! do not yet for Sigma, so what a button says is only in the pixels. [`Reader`] is the OCR that
//! reads them, a [`TextReader`] like the system's own OCR on Windows:
//!
//! 1. **Ink.** A pixel is ink when it is darker than the pixels around it (the mean of a 15 by
//!    15 window, from an integral image), so dark text reads on any light background, whatever
//!    the noise.
//! 2. **Glyphs.** Ink is split into connected pieces; pieces too large to be a character
//!    (frames, borders) are dropped, and pieces stacked in one column (the dot of an "i") are
//!    joined.
//! 3. **Lines and words.** Glyphs side by side at one height are a line, split where the gap is
//!    wider than a few characters (two buttons in a row are two lines); a gap wider than a
//!    character is a space.
//! 4. **Characters.** Each glyph is matched against every character of the font at every
//!    scale it could be drawn at, cell by cell, with where it sits on the line's baseline (a
//!    "-" and a "_" look alike otherwise); the closest wins when it is close enough.
//!
//! It reads this font only, as an OCR trained on one typeface would; that is what the screen
//! draws. The rendering and the reading share nothing but the font.

use sigma_vision::{Image, Rect, TextLine, TextReader, Word};
use std::sync::OnceLock;

/// Cells of one character: 5 wide, 9 tall, the baseline under row [`BASELINE`] (capitals
/// fill rows 0 to 6, lowercase letters rows 2 to 6, descenders reach row 8).
const CELL_W: usize = 5;
const CELL_H: usize = 9;
const BASELINE: usize = 6;
/// Cells from one character to the next, and of a space.
const ADVANCE: i32 = 6;

/// The font: each character as nine rows of five cells (`#` ink), characters side by side,
/// one space between them.
const FONT: &[(&str, [&str; CELL_H])] = &[
    (
        "ABCDEFGHIJKLM",
        [
            ".###. ####. .###. ####. ##### ##### .###. #...# .###. ..### #...# #.... #...#",
            "#...# #...# #...# #...# #.... #.... #...# #...# ..#.. ...#. #..#. #.... ##.##",
            "#...# #...# #.... #...# #.... #.... #.... #...# ..#.. ...#. #.#.. #.... #.#.#",
            "##### ####. #.... #...# ####. ####. #.### ##### ..#.. ...#. ##... #.... #.#.#",
            "#...# #...# #.... #...# #.... #.... #...# #...# ..#.. ...#. #.#.. #.... #...#",
            "#...# #...# #...# #...# #.... #.... #...# #...# ..#.. #..#. #..#. #.... #...#",
            "#...# ####. .###. ####. ##### #.... .#### #...# .###. .##.. #...# ##### #...#",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
        ],
    ),
    (
        "NOPQRSTUVWXYZ",
        [
            "#...# .###. ####. .###. ####. .#### ##### #...# #...# #...# #...# #...# #####",
            "#...# #...# #...# #...# #...# #.... ..#.. #...# #...# #...# #...# #...# ....#",
            "##..# #...# #...# #...# #...# #.... ..#.. #...# #...# #...# .#.#. .#.#. ...#.",
            "#.#.# #...# ####. #...# ####. .###. ..#.. #...# #...# #.#.# ..#.. ..#.. ..#..",
            "#..## #...# #.... #.#.# #.#.. ....# ..#.. #...# #...# #.#.# .#.#. ..#.. .#...",
            "#...# #...# #.... #..#. #..#. ....# ..#.. #...# .#.#. #.#.# #...# ..#.. #....",
            "#...# .###. #.... .##.# #...# ####. ..#.. .###. ..#.. .#.#. #...# ..#.. #####",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
        ],
    ),
    (
        "abcdefghijklm",
        [
            "..... #.... ..... ....# ..... ..##. ..... #.... ..#.. ...#. #.... .#... .....",
            "..... #.... ..... ....# ..... .#... ..... #.... ..... ..... #.... .#... .....",
            ".###. ####. .###. .#### .###. ####. .#### ####. .##.. ..##. #..#. .#... ##.#.",
            "....# #...# #.... #...# #...# .#... #...# #...# ..#.. ...#. #.#.. .#... #.#.#",
            ".#### #...# #.... #...# ##### .#... #...# #...# ..#.. ...#. ##... .#... #.#.#",
            "#...# #...# #.... #...# #.... .#... #...# #...# ..#.. ...#. #.#.. .#... #.#.#",
            ".#### ####. .###. .#### .###. .#... .#### #...# .###. ...#. #..#. ..##. #.#.#",
            "..... ..... ..... ..... ..... ..... ....# ..... ..... #..#. ..... ..... .....",
            "..... ..... ..... ..... ..... ..... .###. ..... ..... .##.. ..... ..... .....",
        ],
    ),
    (
        "nopqrstuvwxyz",
        [
            "..... ..... ..... ..... ..... ..... .#... ..... ..... ..... ..... ..... .....",
            "..... ..... ..... ..... ..... ..... .#... ..... ..... ..... ..... ..... .....",
            "####. .###. ####. .#### #.##. .#### ####. #...# #...# #...# #...# #...# #####",
            "#...# #...# #...# #...# ##..# #.... .#... #...# #...# #...# .#.#. #...# ...#.",
            "#...# #...# #...# #...# #.... .###. .#... #...# #...# #.#.# ..#.. #...# ..#..",
            "#...# #...# #...# #...# #.... ....# .#..# #..## .#.#. #.#.# .#.#. .#### .#...",
            "#...# .###. ####. .#### #.... ####. ..##. .##.# ..#.. .#.#. #...# ....# #####",
            "..... ..... #.... ....# ..... ..... ..... ..... ..... ..... ..... ....# .....",
            "..... ..... #.... ....# ..... ..... ..... ..... ..... ..... ..... .###. .....",
        ],
    ),
    (
        "0123456789",
        [
            ".###. ..#.. .###. ####. ...#. ##### ..##. ##### .###. .###.",
            "#...# .##.. #...# ....# ..##. #.... .#... ....# #...# #...#",
            "#..## ..#.. ....# ....# .#.#. ####. #.... ...#. #...# #...#",
            "#.#.# ..#.. ...#. .###. #..#. ....# ####. ..#.. .###. .####",
            "##..# ..#.. ..#.. ....# ##### ....# #...# .#... #...# ....#",
            "#...# ..#.. .#... ....# ...#. #...# #...# .#... #...# ...#.",
            ".###. .###. ##### ####. ...#. .###. .###. .#... .###. .##..",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
        ],
    ),
    (
        ".,-*:!?'()_/",
        [
            "..... ..... ..... ..... ..... ..#.. .###. ..#.. ...#. .#... ..... ....#",
            "..... ..... ..... ..#.. .##.. ..#.. #...# ..#.. ..#.. ..#.. ..... ....#",
            "..... ..... ..... #.#.# .##.. ..#.. ....# .#... .#... ...#. ..... ...#.",
            "..... ..... ##### .###. ..... ..#.. ...#. ..... .#... ...#. ..... ..#..",
            "..... ..... ..... #.#.# .##.. ..#.. ..#.. ..... .#... ...#. ..... .#...",
            ".##.. .##.. ..... ..#.. .##.. ..... ..... ..... ..#.. ..#.. ..... #....",
            ".##.. .##.. ..... ..... ..... ..#.. ..#.. ..... ...#. .#... ##### #....",
            "..... ..#.. ..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
            "..... ..... ..... ..... ..... ..... ..... ..... ..... ..... ..... .....",
        ],
    ),
];

/// One character of the font: its cells, and the box its ink fills.
struct Glyph {
    ch: char,
    cells: [[bool; CELL_W]; CELL_H],
    /// First and last ink column and row.
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
}

fn font() -> &'static [Glyph] {
    static FONT_GLYPHS: OnceLock<Vec<Glyph>> = OnceLock::new();
    FONT_GLYPHS.get_or_init(|| {
        let mut out = Vec::new();
        for (chars, rows) in FONT {
            for (k, ch) in chars.chars().enumerate() {
                let mut cells = [[false; CELL_W]; CELL_H];
                for (y, row) in rows.iter().enumerate() {
                    let piece = &row[k * (CELL_W + 1)..k * (CELL_W + 1) + CELL_W];
                    for (x, c) in piece.chars().enumerate() {
                        cells[y][x] = c == '#';
                    }
                }
                let ink: Vec<(usize, usize)> =
                    (0..CELL_H).flat_map(|y| (0..CELL_W).map(move |x| (x, y))).filter(|&(x, y)| cells[y][x]).collect();
                let x0 = ink.iter().map(|p| p.0).min().unwrap_or(0);
                let x1 = ink.iter().map(|p| p.0).max().unwrap_or(0);
                let y0 = ink.iter().map(|p| p.1).min().unwrap_or(0);
                let y1 = ink.iter().map(|p| p.1).max().unwrap_or(0);
                out.push(Glyph { ch, cells, x0, x1, y0, y1 });
            }
        }
        out
    })
}

/// An RGBA picture being drawn.
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Canvas {
    pub fn new(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let mut rgba = vec![255u8; (width * height * 4) as usize];
        for px in rgba.chunks_mut(4) {
            px[..3].copy_from_slice(&rgb);
        }
        Canvas { width, height, rgba }
    }

    /// Fills a rectangle (clipped to the canvas).
    pub fn fill(&mut self, r: Rect, rgb: [u8; 3]) {
        let (x0, y0) = (r.x.max(0), r.y.max(0));
        let (x1, y1) = (r.right().min(self.width as i32), r.bottom().min(self.height as i32));
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y as u32 * self.width + x as u32) * 4) as usize;
                self.rgba[i..i + 3].copy_from_slice(&rgb);
            }
        }
    }

    /// A rectangle's outline, `t` pixels thick.
    pub fn frame(&mut self, r: Rect, t: i32, rgb: [u8; 3]) {
        self.fill(Rect::new(r.x, r.y, r.w, t), rgb);
        self.fill(Rect::new(r.x, r.bottom() - t, r.w, t), rgb);
        self.fill(Rect::new(r.x, r.y, t, r.h), rgb);
        self.fill(Rect::new(r.right() - t, r.y, t, r.h), rgb);
    }

    /// Adds noise of up to `amount` to every channel, the same for the same `seed`.
    pub fn noise(&mut self, seed: u64, amount: u8) {
        let mut s = seed | 1;
        for px in self.rgba.chunks_mut(4) {
            // xorshift64
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            for (c, v) in px[..3].iter_mut().enumerate() {
                let r = ((s >> (8 * c)) & 0xff) as i32 % (2 * amount as i32 + 1) - amount as i32;
                *v = (*v as i32 + r).clamp(0, 255) as u8;
            }
        }
    }

    pub fn image(&self) -> Image<'_> {
        Image { width: self.width, height: self.height, rgba: &self.rgba }
    }
}

/// How wide `text` is drawn at `scale` (pixels).
pub fn text_width(text: &str, scale: i32) -> i32 {
    (text.chars().count() as i32 * ADVANCE - 1).max(0) * scale
}

/// How tall a line of text is drawn at `scale` (pixels), descenders included.
pub fn text_height(scale: i32) -> i32 {
    CELL_H as i32 * scale
}

/// Draws `text` with its top left corner at (x, y), each cell `scale` pixels square.
/// Characters the font lacks are left blank.
pub fn draw_text(canvas: &mut Canvas, x: i32, y: i32, text: &str, scale: i32, rgb: [u8; 3]) {
    for (k, ch) in text.chars().enumerate() {
        let Some(g) = font().iter().find(|g| g.ch == ch) else { continue };
        let gx = x + k as i32 * ADVANCE * scale;
        for (cy, row) in g.cells.iter().enumerate() {
            for (cx, &on) in row.iter().enumerate() {
                if on {
                    canvas.fill(Rect::new(gx + cx as i32 * scale, y + cy as i32 * scale, scale, scale), rgb);
                }
            }
        }
    }
}

/// Least darkness under the local mean (0 to 255) that makes a pixel ink.
const INK_CONTRAST: i32 = 36;
/// Half the side of the window the local mean is taken over.
const WINDOW: i32 = 7;
/// Largest scale a character is looked for at.
const MAX_SCALE: i32 = 4;
/// Share of a character's cells that may differ for it still to be read.
const MAX_MISMATCH: f32 = 0.12;

/// The OCR for the simulated screen's font (see the module docs).
#[derive(Default)]
pub struct Reader;

/// A piece of ink: its box and how many pixels it has.
#[derive(Clone, Copy, Debug)]
struct Blob {
    rect: Rect,
}

impl TextReader for Reader {
    fn read(&mut self, image: &Image) -> Result<Vec<TextLine>, String> {
        Ok(read_text(image))
    }
}

/// Reads every line of text in `image`.
pub fn read_text(image: &Image) -> Vec<TextLine> {
    let (w, h) = (image.width as usize, image.height as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let ink = ink_mask(image);
    let mut blobs = components(&ink, w, h);
    let max_w = CELL_W as i32 * MAX_SCALE + 1;
    let max_h = CELL_H as i32 * MAX_SCALE + 1;
    blobs.retain(|b| b.rect.w <= max_w && b.rect.h <= max_h);
    join_stacked(&mut blobs);
    let mut lines = Vec::new();
    for group in group_lines(blobs) {
        if let Some(line) = read_line(&ink, w, &group) {
            lines.push(line);
        }
    }
    lines
}

/// Whether each pixel is ink: darker than the mean around it by [`INK_CONTRAST`].
fn ink_mask(image: &Image) -> Vec<bool> {
    let (w, h) = (image.width as usize, image.height as usize);
    let lum: Vec<i64> = image
        .rgba
        .chunks(4)
        .take(w * h)
        .map(|p| (299 * p[0] as i64 + 587 * p[1] as i64 + 114 * p[2] as i64) / 1000)
        .collect();
    // Integral image, one row and column of zeros first.
    let mut sum = vec![0i64; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += lum[y * w + x];
            sum[(y + 1) * (w + 1) + x + 1] = sum[y * (w + 1) + x + 1] + row;
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, y0) = ((x as i32 - WINDOW).max(0) as usize, (y as i32 - WINDOW).max(0) as usize);
            let (x1, y1) =
                ((x as i32 + WINDOW + 1).min(w as i32) as usize, (y as i32 + WINDOW + 1).min(h as i32) as usize);
            let total =
                sum[y1 * (w + 1) + x1] - sum[y0 * (w + 1) + x1] - sum[y1 * (w + 1) + x0] + sum[y0 * (w + 1) + x0];
            let mean = total / ((x1 - x0) * (y1 - y0)) as i64;
            out[y * w + x] = lum[y * w + x] + (INK_CONTRAST as i64) < mean;
        }
    }
    out
}

/// The 8-connected pieces of ink.
fn components(ink: &[bool], w: usize, h: usize) -> Vec<Blob> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !ink[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if ink[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(Blob { rect: Rect::new(x0 as i32, y0 as i32, (x1 - x0 + 1) as i32, (y1 - y0 + 1) as i32) });
    }
    out
}

/// Joins pieces stacked in one column close above each other: the dot and stem of an "i", the
/// two dots of a ":".
fn join_stacked(blobs: &mut Vec<Blob>) {
    let mut k = 0;
    while k < blobs.len() {
        let a = blobs[k].rect;
        let partner = blobs.iter().enumerate().position(|(j, b)| {
            let b = b.rect;
            if j == k {
                return false;
            }
            let overlap = a.right().min(b.right()) - a.x.max(b.x);
            let narrow = a.w.min(b.w);
            let gap = (b.y - a.bottom()).max(a.y - b.bottom());
            overlap * 2 >= narrow && gap >= 0 && gap <= a.h.min(b.h).max(2)
        });
        match partner {
            Some(j) => {
                let u = a.union(&blobs[j].rect);
                blobs[k].rect = u;
                blobs.remove(j);
                if j < k {
                    k -= 1;
                }
                if u.w > CELL_W as i32 * MAX_SCALE + 1 || u.h > CELL_H as i32 * MAX_SCALE + 1 {
                    blobs.remove(k);
                    continue;
                }
            }
            None => k += 1,
        }
    }
}

/// Glyphs side by side at one height, left to right; a wide gap starts another line.
fn group_lines(mut blobs: Vec<Blob>) -> Vec<Vec<Blob>> {
    blobs.sort_by_key(|b| (b.rect.x, b.rect.y));
    let mut lines: Vec<(Rect, Vec<Blob>)> = Vec::new();
    for b in blobs {
        let r = b.rect;
        let fit = lines.iter_mut().rev().find(|(lr, members)| {
            let last = members.last().map(|m| m.rect).unwrap_or(*lr);
            let overlap = lr.bottom().min(r.bottom()) - lr.y.max(r.y);
            let gap = r.x - last.right();
            let height = members.iter().map(|m| m.rect.h).max().unwrap_or(r.h).max(r.h);
            overlap * 2 >= r.h.min(lr.h) && gap <= 2 * height
        });
        match fit {
            Some((lr, members)) => {
                *lr = lr.union(&r);
                members.push(b);
            }
            None => lines.push((r, vec![b])),
        }
    }
    lines.into_iter().map(|(_, m)| m).collect()
}

/// The best character for the glyph in `r` drawn at `scale`, with how many cells differ; `None`
/// when no character of the font has that size there.
fn classify(ink: &[bool], w: usize, r: Rect, scale: i32, baseline: i32) -> Option<(char, usize, usize)> {
    let mut best: Option<(char, usize, usize)> = None;
    for g in font() {
        let (gw, gh) = ((g.x1 - g.x0 + 1) as i32, (g.y1 - g.y0 + 1) as i32);
        if (r.w - gw * scale).abs() > 1 || (r.h - gh * scale).abs() > 1 {
            continue;
        }
        // Where the glyph's ink ends against the baseline, in cells.
        let bottom = (r.bottom() - 1 - baseline) as f32 / scale as f32;
        let want = g.y1 as f32 - BASELINE as f32;
        let off = (bottom - want).abs().round() as usize;
        let mut wrong = 0;
        let mut cells = 0;
        for cy in g.y0..=g.y1 {
            for cx in g.x0..=g.x1 {
                let px = r.x + (cx - g.x0) as i32 * scale + scale / 2;
                let py = r.y + (cy - g.y0) as i32 * scale + scale / 2;
                let on =
                    px >= 0 && py >= 0 && (px as usize) < w && ink.get(py as usize * w + px as usize) == Some(&true);
                cells += 1;
                if on != g.cells[cy][cx] {
                    wrong += 1;
                }
            }
        }
        // A whole column or row of cells more or fewer than the character has (at scale 1 an
        // "o" fits where a "c" would, one column narrower).
        let (dw, dh) = ((r.w - gw * scale).unsigned_abs() as usize, (r.h - gh * scale).unsigned_abs() as usize);
        let missing = dw / scale as usize * gh as usize + dh / scale as usize * gw as usize;
        let score = wrong + missing + 2 * off;
        if best.is_none_or(|(_, s, _)| score < s) {
            best = Some((g.ch, score, cells));
        }
    }
    best
}

/// Reads one line of glyphs into words, or `None` when they do not read as this font.
fn read_line(ink: &[bool], w: usize, glyphs: &[Blob]) -> Option<TextLine> {
    // The baseline: where most glyphs end.
    let mut bottoms: Vec<i32> = glyphs.iter().map(|b| b.rect.bottom() - 1).collect();
    bottoms.sort_unstable();
    let baseline = mode(&bottoms)?;
    // The scale that reads the line best.
    let mut best: Option<(i32, Vec<char>, usize)> = None;
    for scale in 1..=MAX_SCALE {
        let mut chars = Vec::new();
        let mut wrong = 0;
        let mut ok = true;
        for b in glyphs {
            match classify(ink, w, b.rect, scale, baseline) {
                Some((c, s, cells)) if (s as f32) <= MAX_MISMATCH * cells as f32 + 0.5 => {
                    chars.push(c);
                    wrong += s;
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && best.as_ref().is_none_or(|(_, _, s)| wrong < *s) {
            best = Some((scale, chars, wrong));
        }
    }
    let (scale, chars, _) = best?;
    let mut words: Vec<Word> = Vec::new();
    let mut prev: Option<Rect> = None;
    for (b, c) in glyphs.iter().zip(chars) {
        let r = b.rect;
        let space = prev.is_some_and(|p| r.x - p.right() >= ADVANCE * scale);
        match words.last_mut() {
            Some(word) if !space => {
                word.text.push(c);
                word.rect = word.rect.union(&r);
            }
            _ => words.push(Word { text: c.to_string(), rect: r }),
        }
        prev = Some(r);
    }
    Some(TextLine { words })
}

/// The most common value of a sorted list (the smallest of equals).
fn mode(sorted: &[i32]) -> Option<i32> {
    let mut best: Option<(i32, usize)> = None;
    let mut k = 0;
    while k < sorted.len() {
        let n = sorted[k..].iter().take_while(|&&v| v == sorted[k]).count();
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((sorted[k], n));
        }
        k += n;
    }
    best.map(|b| b.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No two characters of the font look alike: each differs from every other in at least
    /// two cells, or in its size or place on the line.
    #[test]
    fn every_character_is_its_own() {
        let f = font();
        for (i, a) in f.iter().enumerate() {
            for b in &f[i + 1..] {
                let differ = (0..CELL_H)
                    .flat_map(|y| (0..CELL_W).map(move |x| (x, y)))
                    .filter(|&(x, y)| a.cells[y][x] != b.cells[y][x])
                    .count();
                let sized = (a.x0, a.x1, a.y0, a.y1) != (b.x0, b.x1, b.y0, b.y1);
                assert!(differ >= 2 || sized, "{:?} and {:?} differ in {differ} cells", a.ch, b.ch);
            }
        }
    }

    /// Text drawn at any scale, in any dark colour, on any light background, with noise, reads
    /// back as drawn: every character of the font, and words apart.
    #[test]
    fn what_is_drawn_reads_back() {
        let all: String = FONT.iter().flat_map(|(c, _)| c.chars()).collect();
        let samples = [all.as_str(), "Updates are ready", "Restart now", "*budget.xlsx - Sheets", "jumpy quiz, (66)!"];
        for (k, text) in samples.iter().enumerate() {
            for scale in 1..=3 {
                let width = (text_width(text, scale) + 40) as u32;
                let mut c = Canvas::new(width, 60, [235 - 10 * k as u8, 232, 225]);
                draw_text(&mut c, 20, 10, text, scale, [20 + 15 * scale as u8, 25, 40]);
                c.noise(7 + k as u64, 10);
                let lines = read_text(&c.image());
                assert_eq!(lines.len(), 1, "{text:?} at scale {scale}: {lines:?}");
                assert_eq!(lines[0].text(), *text, "at scale {scale}");
            }
        }
    }

    /// Two labels on one row, far apart, are two lines (two buttons); frames around them are not
    /// text.
    #[test]
    fn labels_apart_are_lines_of_their_own() {
        let mut c = Canvas::new(400, 80, [240, 240, 240]);
        c.frame(Rect::new(10, 10, 120, 40), 1, [90, 90, 90]);
        draw_text(&mut c, 30, 21, "Later", 2, [20, 20, 20]);
        c.frame(Rect::new(180, 10, 200, 40), 1, [90, 90, 90]);
        draw_text(&mut c, 196, 21, "Restart now", 2, [20, 20, 20]);
        c.noise(3, 10);
        let lines: Vec<String> = read_text(&c.image()).iter().map(TextLine::text).collect();
        assert_eq!(lines, vec!["Later".to_string(), "Restart now".to_string()]);
    }
}
