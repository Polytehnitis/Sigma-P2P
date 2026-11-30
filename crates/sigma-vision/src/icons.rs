//! What an unlabelled icon looks like: a gear, a magnifier, a cross, a trash can.
//!
//! A small convolutional network (three 3x3 convolutions with max pooling, two dense layers,
//! about 85,000 weights stored as 8-bit integers in `icons.bin`, 85 KB) looks at the icon's
//! ink on a 24x24 grid and names one of [`SHAPES`], or nothing. It was trained on icons
//! rendered from five open icon sets (Microsoft's Fluent System Icons, Google's Material
//! Icons, Bootstrap Icons, Font Awesome Free; see `training/README.md`), in many sizes and
//! colours, against thousands of other icons, letters and plain shapes that must come out as
//! nothing. On an icon set it never saw it named 69% of the icons and got every one of those
//! right. It runs on the CPU in well under a millisecond an icon: no runtime, no download.

use crate::{Image, Rect};
use std::sync::OnceLock;

/// The shapes the network knows, in its output order (then one for "something else").
pub const SHAPES: [&str; 47] = [
    "close",
    "minimize",
    "maximize",
    "gear",
    "magnifier",
    "menu",
    "dots",
    "back arrow",
    "forward arrow",
    "refresh",
    "undo",
    "plus",
    "trash can",
    "house",
    "play",
    "pause",
    "download",
    "upload",
    "share",
    "star",
    "heart",
    "bell",
    "person",
    "folder",
    "pencil",
    "microphone",
    "paperclip",
    "padlock",
    "info",
    "question mark",
    "tick",
    "copy",
    "floppy disk",
    "printer",
    "paper plane",
    "camera",
    "envelope",
    "calendar",
    "funnel",
    "speaker",
    "wifi",
    "link",
    "grid",
    "chevron down",
    "chevron up",
    "chevron left",
    "chevron right",
];

/// What people call each shape, or what it is for (same order as [`SHAPES`]).
const MEANS: [&[&str]; 47] = [
    &["close", "x", "cross", "exit", "dismiss"],
    &["minimize", "minimise", "minus", "dash"],
    &["maximize", "maximise", "square", "restore", "full screen", "fullscreen"],
    &["gear", "cog", "settings", "options", "preferences"],
    &["magnifier", "search", "magnifying glass", "find", "lookup"],
    &["menu", "hamburger", "three lines"],
    &["dots", "more", "three dots", "ellipsis"],
    &["back arrow", "back", "left arrow", "previous"],
    &["forward arrow", "forward", "right arrow", "next"],
    &["refresh", "reload", "sync"],
    &["undo"],
    &["plus", "add", "new"],
    &["trash can", "trash", "bin", "delete", "remove", "rubbish", "recycle", "wastebasket"],
    &["house", "home"],
    &["play", "start"],
    &["pause"],
    &["download"],
    &["upload"],
    &["share"],
    &["star", "favourite", "favorite", "bookmark"],
    &["heart", "like", "love"],
    &["bell", "notifications", "notification", "alerts"],
    &["person", "profile", "account", "user", "avatar"],
    &["folder"],
    &["pencil", "pen", "edit", "rename"],
    &["microphone", "mic", "voice"],
    &["paperclip", "attach", "attachment", "clip"],
    &["padlock", "lock"],
    &["info", "information"],
    &["question mark", "help", "question"],
    &["tick", "check", "checkmark", "check mark", "done", "ok"],
    &["copy"],
    &["floppy disk", "save", "floppy", "disk"],
    &["printer", "print"],
    &["paper plane", "send"],
    &["camera", "photo"],
    &["envelope", "mail", "email", "e mail", "message"],
    &["calendar", "date"],
    &["funnel", "filter"],
    &["speaker", "volume", "sound"],
    &["wifi", "wi fi", "network", "wireless"],
    &["link", "chain"],
    &["grid", "apps"],
    &["chevron down", "down arrow", "expand", "dropdown", "drop down"],
    &["chevron up", "up arrow", "collapse"],
    &["chevron left", "left chevron"],
    &["chevron right", "right chevron"],
];

/// Least confidence to name a shape.
const CONFIDENCE: f32 = 0.6;
/// The grid the network sees.
const N: usize = 24;
/// Ink stronger than this is part of the icon (the same as the layout's edges).
const INK: i32 = 40;

/// What the icon at `r` looks like, when the network is sure enough.
pub fn recognize(image: &Image, r: Rect) -> Option<&'static str> {
    let x = features(image, r)?;
    let (k, p) = classify(&x);
    (k < SHAPES.len() && p >= CONFIDENCE).then(|| SHAPES[k])
}

/// Whether an icon that looks like `shape` is what `words` asks for ("settings" is a gear).
pub fn means(shape: &str, words: &str) -> bool {
    let words = words.trim().to_lowercase().replace(['-', '_'], " ");
    let Some(k) = SHAPES.iter().position(|s| *s == shape) else { return false };
    MEANS[k].iter().any(|m| {
        *m == words || words.split(' ').collect::<Vec<_>>().windows(m.split(' ').count()).any(|w| w.join(" ") == *m)
    })
}

/// The shape a word names ("settings" -> gear), if any.
pub fn shape_for(words: &str) -> Option<&'static str> {
    SHAPES.iter().copied().find(|s| means(s, words))
}

/// The network's input for the icon at `r`: the ink (difference from the background, the
/// median of the border) inside its tight box, padded square, sampled to 24x24 (4x4 nearest
/// samples a cell, averaged) and scaled to a peak of 1. The same steps as
/// `training/data.py`.
fn features(image: &Image, r: Rect) -> Option<Vec<f32>> {
    let r = r.grown(2);
    let (x0, y0) = (r.x.max(0), r.y.max(0));
    let (x1, y1) = (r.right().min(image.width as i32), r.bottom().min(image.height as i32));
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    if w < 3 || h < 3 {
        return None;
    }
    let px = |x: usize, y: usize| image.rgb(x0 + x as i32, y0 + y as i32);
    let mut border = Vec::with_capacity(2 * (w + h));
    for x in 0..w {
        border.push(px(x, 0));
        border.push(px(x, h - 1));
    }
    for y in 0..h {
        border.push(px(0, y));
        border.push(px(w - 1, y));
    }
    let bg: [i32; 3] = std::array::from_fn(|c| {
        let mut v: Vec<u8> = border.iter().map(|p| p[c]).collect();
        v.sort_unstable();
        let m = v.len() / 2;
        // numpy's median, truncated as the training data was.
        if v.len().is_multiple_of(2) {
            (i32::from(v[m - 1]) + i32::from(v[m])) / 2
        } else {
            i32::from(v[m])
        }
    });
    let mut ink = vec![0f32; w * h];
    let (mut bx0, mut by0, mut bx1, mut by1) = (usize::MAX, usize::MAX, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let p = px(x, y);
            let d = (0..3).map(|c| (i32::from(p[c]) - bg[c]).abs()).max().unwrap_or(0);
            ink[y * w + x] = d as f32;
            if d > INK {
                bx0 = bx0.min(x);
                by0 = by0.min(y);
                bx1 = bx1.max(x + 1);
                by1 = by1.max(y + 1);
            }
        }
    }
    if bx0 == usize::MAX {
        return None;
    }
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let side = bw.max(bh) as f64;
    let sx = bx0 as f64 - (side - bw as f64) / 2.0;
    let sy = by0 as f64 - (side - bh as f64) / 2.0;
    let at = |start: f64, k: usize| (start + (k as f64 + 0.5) / 4.0 * side / N as f64).floor() as i64;
    let mut out = vec![0f32; N * N];
    for i in 0..N {
        for j in 0..N {
            let mut acc = 0.0;
            for a in 0..4 {
                let y = at(sy, i * 4 + a);
                if y < 0 || y >= h as i64 {
                    continue;
                }
                for b in 0..4 {
                    let x = at(sx, j * 4 + b);
                    if x >= 0 && x < w as i64 {
                        acc += ink[y as usize * w + x as usize];
                    }
                }
            }
            out[i * N + j] = acc / 16.0;
        }
    }
    let peak = out.iter().copied().fold(0.0, f32::max);
    if peak <= 0.0 {
        return None;
    }
    out.iter_mut().for_each(|v| *v /= peak);
    Some(out)
}

/// One layer's weights: `out` rows of `inputs` each, and a bias per row.
struct Layer {
    out: usize,
    inputs: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

fn net() -> &'static [Layer] {
    static NET: OnceLock<Vec<Layer>> = OnceLock::new();
    NET.get_or_init(|| load(include_bytes!("icons.bin")).expect("icons.bin is well formed"))
}

fn load(bytes: &[u8]) -> Option<Vec<Layer>> {
    let mut at = 8;
    if bytes.get(..4)? != b"SGIC" {
        return None;
    }
    let mut take = |n: usize| {
        let s = bytes.get(at..at + n);
        at += n;
        s
    };
    let u32le = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize;
    let f32s =
        |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect::<Vec<_>>();
    let mut layers = Vec::new();
    for _ in 0..5 {
        let out = u32le(take(4)?);
        let inputs = u32le(take(4)?);
        let scale = f32s(take(out * 4)?);
        let q = take(out * inputs)?;
        let w = q.iter().enumerate().map(|(i, v)| f32::from(*v as i8) * scale[i / inputs]).collect();
        let b = f32s(take(out * 4)?);
        layers.push(Layer { out, inputs, w, b });
    }
    Some(layers)
}

/// 3x3 convolution with same padding and ReLU, then 2x2 max pooling. `x` is channels x
/// side x side.
fn conv_pool(l: &Layer, x: &[f32], side: usize) -> Vec<f32> {
    let cin = l.inputs / 9;
    let mut conv = vec![0f32; l.out * side * side];
    for o in 0..l.out {
        let w = &l.w[o * l.inputs..(o + 1) * l.inputs];
        let plane = &mut conv[o * side * side..(o + 1) * side * side];
        plane.fill(l.b[o]);
        for c in 0..cin {
            let input = &x[c * side * side..(c + 1) * side * side];
            for dy in 0..3 {
                for dx in 0..3 {
                    let k = w[c * 9 + dy * 3 + dx];
                    for y in 0..side {
                        let sy = y as i64 + dy as i64 - 1;
                        if sy < 0 || sy >= side as i64 {
                            continue;
                        }
                        for xx in 0..side {
                            let sx = xx as i64 + dx as i64 - 1;
                            if sx >= 0 && sx < side as i64 {
                                plane[y * side + xx] += k * input[sy as usize * side + sx as usize];
                            }
                        }
                    }
                }
            }
        }
    }
    let half = side / 2;
    let mut out = vec![0f32; l.out * half * half];
    for o in 0..l.out {
        for y in 0..half {
            for x in 0..half {
                let p = |dy: usize, dx: usize| conv[o * side * side + (2 * y + dy) * side + 2 * x + dx].max(0.0);
                out[o * half * half + y * half + x] = p(0, 0).max(p(0, 1)).max(p(1, 0)).max(p(1, 1));
            }
        }
    }
    out
}

fn dense(l: &Layer, x: &[f32], relu: bool) -> Vec<f32> {
    (0..l.out)
        .map(|o| {
            let v = l.b[o] + l.w[o * l.inputs..(o + 1) * l.inputs].iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
            if relu {
                v.max(0.0)
            } else {
                v
            }
        })
        .collect()
}

fn logits(x: &[f32]) -> Vec<f32> {
    let l = net();
    let x = conv_pool(&l[0], x, 24);
    let x = conv_pool(&l[1], &x, 12);
    let x = conv_pool(&l[2], &x, 6);
    let x = dense(&l[3], &x, true);
    dense(&l[4], &x, false)
}

/// The most likely class and its probability.
fn classify(x: &[f32]) -> (usize, f32) {
    let z = logits(x);
    let max = z.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = z.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = e.iter().sum();
    let (k, best) = e.iter().enumerate().fold((0, 0.0), |a, (i, v)| if *v > a.1 { (i, *v) } else { a });
    (k, best / sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_trained_network() {
        let bytes = include_bytes!("icons_fixture.bin");
        let floats: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (inputs, expected) = floats.split_at(3 * N * N);
        for k in 0..3 {
            let got = logits(&inputs[k * N * N..(k + 1) * N * N]);
            let want = &expected[k * 48..(k + 1) * 48];
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-3, "{g} vs {w}");
            }
        }
        assert_eq!(net()[4].out, SHAPES.len() + 1);
    }

    #[test]
    fn words_for_shapes() {
        assert!(means("gear", "settings"));
        assert!(means("magnifier", "search"));
        assert!(means("trash can", "delete"));
        assert!(means("close", "close"));
        assert!(!means("gear", "search"));
        assert_eq!(shape_for("Settings"), Some("gear"));
        assert_eq!(shape_for("down arrow"), Some("chevron down"));
        assert_eq!(shape_for("banana"), None);
    }
}
