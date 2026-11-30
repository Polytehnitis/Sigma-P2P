//! Finds the things on a screenshot that nobody labelled, from the pixels alone.
//!
//! 1. **Edges.** A pixel is an edge where its colour differs from its right or lower
//!    neighbour by more than [`EDGE`] in some channel. Flat backgrounds and soft gradients
//!    have none; glyphs, icons, frames and photos have many. Text the OCR already read is
//!    blanked first, so a label next to an icon does not merge with it.
//! 2. **Shapes.** Edges are joined across small gaps ([`JOIN_X`], [`JOIN_Y`]) so the strokes
//!    of one icon become one shape, and the connected shapes are collected with their boxes.
//! 3. **Kinds.** A shape whose middle is empty is a frame: a [`Kind::Box`] (button, field)
//!    when it is small, a panel (left out) when large. A large, colourful one is a
//!    [`Kind::Picture`]; a small compact one an [`Kind::Icon`]; a wide short strip
//!    [`Kind::Text`] the OCR did not read. Specks and separator lines are dropped.

use crate::{icons, Element, Image, Kind, Rect};

/// Least colour difference (one channel, 0 to 255) between neighbours that makes an edge.
pub const EDGE: u8 = 40;
/// Edges this far apart (pixels) along a row belong to one shape.
pub const JOIN_X: usize = 2;
/// Edges this far apart (pixels) along a column belong to one shape.
pub const JOIN_Y: usize = 1;
/// Icons are at most this big each way (pixels), and at least [`MIN_ICON`].
pub const MAX_ICON: i32 = 96;
pub const MIN_ICON: i32 = 8;
/// Shapes returned, at most (the largest first are not wanted: they are panels).
pub const MAX_SHAPES: usize = 600;

/// The unlabelled things in `image`. `read` is text already read (left out of the shapes).
pub fn detect(image: &Image, read: &[Rect]) -> Vec<Element> {
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 2 || h < 2 {
        return Vec::new();
    }
    let edges = edge_map(image, read);
    let joined = join(&edges, w, h);
    let (labels, mut shapes) = components(&joined, w, h);
    merge_fragments(&mut shapes);
    let screen = (w * h) as f32;
    let mut out = Vec::new();
    for s in shapes {
        let r = s.rect;
        if r.w < 6 && r.h < 6 {
            continue; // a speck
        }
        if (r.h <= 4 && r.w >= 3 * r.h) || (r.w <= 4 && r.h >= 3 * r.w) {
            continue; // a separator line
        }
        if r.area() as f32 > screen * 0.5 {
            continue; // the window itself
        }
        let fill = s.count as f32 / r.area().max(1) as f32;
        let hollow = !s.merged && r.w >= 16 && r.h >= 12 && fill < 0.45 && middle_is_empty(&labels, w, &s);
        // A dark or soft video or photo has edges mostly at its border, so it looks like a
        // frame; its many colours inside say it is a picture.
        let colourful = r.w >= 48 && r.h >= 40 && colours(image, r.grown(-2)) >= 40;
        let kind = if hollow && colourful {
            Kind::Picture
        } else if hollow {
            if r.h <= 80 && r.w <= 640 {
                Kind::Box
            } else {
                continue; // a panel: its contents are shapes of their own
            }
        } else if colourful {
            Kind::Picture
        } else if (MIN_ICON..=MAX_ICON).contains(&r.w)
            && (MIN_ICON..=MAX_ICON).contains(&r.h)
            && r.w * 3 >= r.h
            && r.h * 3 >= r.w
        {
            Kind::Icon
        } else if r.h <= 48 && r.w > 2 * r.h {
            Kind::Text
        } else {
            continue;
        };
        let looks_like = if kind == Kind::Icon { icons::recognize(image, r) } else { None };
        out.push(Element { kind, rect: r, text: None, looks_like, color: main_colour(image, r) });
        if out.len() == MAX_SHAPES {
            break;
        }
    }
    out
}

/// 1 where a pixel differs enough from its right or lower neighbour; 0 inside `blank`.
fn edge_map(image: &Image, blank: &[Rect]) -> Vec<u8> {
    let (w, h) = (image.width as usize, image.height as usize);
    let px = image.rgba;
    let mut e = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            let differs = |j: usize| (0..3).any(|c| px[i + c].abs_diff(px[j + c]) > EDGE);
            if (x + 1 < w && differs(i + 4)) || (y + 1 < h && differs(i + w * 4)) {
                e[y * w + x] = 1;
            }
        }
    }
    for r in blank {
        let r = r.grown(2);
        let (x0, y0) = (r.x.max(0) as usize, r.y.max(0) as usize);
        let (x1, y1) = ((r.right().max(0) as usize).min(w), (r.bottom().max(0) as usize).min(h));
        for y in y0..y1 {
            e[y * w + x0.min(x1)..y * w + x1].fill(0);
        }
    }
    e
}

/// The edge map dilated by JOIN_X along rows and JOIN_Y along columns.
fn join(e: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut rows = vec![0u8; w * h];
    for y in 0..h {
        let row = &e[y * w..(y + 1) * w];
        let mut last: Option<usize> = None;
        // Distance to the nearest edge on the left, then on the right.
        for x in 0..w {
            if row[x] != 0 {
                last = Some(x);
            }
            if last.is_some_and(|l| x - l <= JOIN_X) {
                rows[y * w + x] = 1;
            }
        }
        last = None;
        for x in (0..w).rev() {
            if row[x] != 0 {
                last = Some(x);
            }
            if last.is_some_and(|l| l - x <= JOIN_X) {
                rows[y * w + x] = 1;
            }
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(JOIN_Y), (y + JOIN_Y).min(h - 1));
        for x in 0..w {
            if (y0..=y1).any(|yy| rows[yy * w + x] != 0) {
                out[y * w + x] = 1;
            }
        }
    }
    out
}

struct Shape {
    label: u32,
    rect: Rect,
    count: u32,
    /// Made of several shapes (see [`merge_fragments`]): never a frame.
    merged: bool,
}

/// Most pixels between the parts of one icon (the lines of a menu icon, the dots of "…").
pub const FRAGMENT_GAP: i32 = 5;
/// Parts are joined only while the whole stays this small (toolbar icons are 16 to 32).
pub const FRAGMENT_MAX: i32 = 32;

/// Joins small shapes lying close together into one: an icon drawn as separate strokes.
fn merge_fragments(shapes: &mut Vec<Shape>) {
    let small = |r: &Rect| r.w <= FRAGMENT_MAX && r.h <= FRAGMENT_MAX;
    for _ in 0..4 {
        shapes.sort_by_key(|s| (s.rect.x, s.rect.y));
        let mut changed = false;
        let mut i = 0;
        while i < shapes.len() {
            if !small(&shapes[i].rect) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < shapes.len() && shapes[j].rect.x <= shapes[i].rect.right() + FRAGMENT_GAP {
                let (a, b) = (shapes[i].rect, shapes[j].rect);
                let dx = (a.x - b.right()).max(b.x - a.right());
                let dy = (a.y - b.bottom()).max(b.y - a.bottom());
                let u = a.union(&b);
                if small(&b) && dx <= FRAGMENT_GAP && dy <= FRAGMENT_GAP && small(&u) {
                    let b = shapes.remove(j);
                    let s = &mut shapes[i];
                    s.rect = u;
                    s.count += b.count;
                    s.merged = true;
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        if !changed {
            break;
        }
    }
}

/// Whether the middle half of the shape's box holds hardly any of its own pixels (a frame).
fn middle_is_empty(labels: &[u32], w: usize, s: &Shape) -> bool {
    let r = s.rect;
    let (mx, my) = (r.x + r.w / 4, r.y + r.h / 4);
    let (mw, mh) = ((r.w / 2).max(1), (r.h / 2).max(1));
    let mut own = 0;
    for y in my..my + mh {
        for x in mx..mx + mw {
            if labels[y as usize * w + x as usize] == s.label {
                own += 1;
            }
        }
    }
    (own as f32) < (mw * mh) as f32 * 0.05
}

/// The 4-connected shapes of `mask`, with their boxes and pixel counts, and each pixel's
/// shape label (0 for none).
fn components(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, Vec<Shape>) {
    let mut labels = vec![0u32; w * h];
    let mut parent: Vec<u32> = vec![0];
    fn find(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if mask[i] == 0 {
                continue;
            }
            let left = if x > 0 { labels[i - 1] } else { 0 };
            let up = if y > 0 { labels[i - w] } else { 0 };
            labels[i] = match (left, up) {
                (0, 0) => {
                    let n = parent.len() as u32;
                    parent.push(n);
                    n
                }
                (l, 0) | (0, l) => l,
                (l, u) => {
                    let (a, b) = (find(&mut parent, l), find(&mut parent, u));
                    if a != b {
                        parent[a.max(b) as usize] = a.min(b);
                    }
                    a.min(b)
                }
            };
        }
    }
    // Per label: x0, y0, x1, y1 and pixel count.
    type Extent = (i32, i32, i32, i32, u32);
    let mut boxes: Vec<Option<Extent>> = vec![None; parent.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if labels[i] == 0 {
                continue;
            }
            let root = find(&mut parent, labels[i]);
            labels[i] = root;
            let (x, y) = (x as i32, y as i32);
            let b = boxes[root as usize].get_or_insert((x, y, x, y, 0));
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
            b.4 += 1;
        }
    }
    let shapes = boxes
        .into_iter()
        .enumerate()
        .filter_map(|(label, b)| {
            let (x0, y0, x1, y1, count) = b?;
            Some(Shape { label: label as u32, rect: Rect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1), count, merged: false })
        })
        .collect();
    (labels, shapes)
}

/// Distinct colours (4 bits a channel) among up to about 1,000 pixels of `r`.
fn colours(image: &Image, r: Rect) -> usize {
    let mut seen = [0u64; 64];
    let step = ((r.area() as f64 / 1024.0).sqrt() as i32).max(1);
    for y in (r.y..r.bottom()).step_by(step as usize) {
        for x in (r.x..r.right()).step_by(step as usize) {
            let [red, g, b] = image.rgb(x, y);
            let q = (usize::from(red >> 4) << 8) | (usize::from(g >> 4) << 4) | usize::from(b >> 4);
            seen[q / 64] |= 1 << (q % 64);
        }
    }
    seen.iter().map(|s| s.count_ones() as usize).sum()
}

/// The colour of what is drawn in `r` (pixels unlike its border), in words.
pub fn main_colour(image: &Image, r: Rect) -> Option<&'static str> {
    let bg = image.rgb(r.x, r.y);
    let far = |p: [u8; 3]| p.iter().zip(bg).map(|(a, b)| i32::from(a.abs_diff(b))).sum::<i32>() > 90;
    let step = ((r.area() as f64 / 2048.0).sqrt() as i32).max(1);
    let (mut sum, mut n) = ([0u64; 3], 0u64);
    for y in (r.y..r.bottom()).step_by(step as usize) {
        for x in (r.x..r.right()).step_by(step as usize) {
            let p = image.rgb(x, y);
            if far(p) {
                for c in 0..3 {
                    sum[c] += u64::from(p[c]);
                }
                n += 1;
            }
        }
    }
    if n == 0 {
        return None;
    }
    Some(colour_name(sum.map(|s| (s / n) as u8)))
}

/// The everyday name of an RGB colour.
pub fn colour_name([r, g, b]: [u8; 3]) -> &'static str {
    let (r, g, b) = (f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let s = if max > 0.0 { (max - min) / max } else { 0.0 };
    if s < 0.25 || max < 0.2 {
        return if max < 0.25 {
            "black"
        } else if max > 0.85 && s < 0.1 {
            "white"
        } else {
            "gray"
        };
    }
    let d = max - min;
    let hue = if max == r {
        60.0 * ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    match hue {
        h if !(15.0..345.0).contains(&h) => "red",
        h if h < 40.0 => "orange",
        h if h < 70.0 => "yellow",
        h if h < 165.0 => "green",
        h if h < 260.0 => "blue",
        h if h < 290.0 => "purple",
        _ => "pink",
    }
}
