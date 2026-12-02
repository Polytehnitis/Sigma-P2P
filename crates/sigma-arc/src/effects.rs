//! What actions do to objects, and what winning looked like: Sigma's model of a game's rules,
//! learned from its own play and carried from level to level.
//!
//! * **Which key moves what.** After a key press, every object (one-color region) that changed
//!   is looked for again a few cells away. If it reappears whole at an offset, that key moved
//!   objects of that color by that offset. A color that two or more keys move, each always the
//!   same way, is the *avatar*: what the player steers.
//! * **What a win looked like.** When a level is completed, Sigma looks at the step that did
//!   it: the colors the avatar moved onto, or the color of the object clicked. Those are *goal*
//!   colors, a guess at what the game wants.
//! * **Steering.** In later levels the avatar's distance to the nearest goal-colored object is a
//!   heuristic: keys predicted to bring it nearer are tried first, and nearer states are
//!   preferred as frontiers. Clicks on goal-colored objects are tried first.

use crate::frame::{Frame, Mask, Segment};
use std::collections::HashMap;

/// How far an object may move in one step and still be recognised.
const MAX_SHIFT: i32 = 8;
/// The share of an object's cells that must reappear at the offset.
const MATCH: f32 = 0.8;

#[derive(Clone, Debug, Default)]
pub struct Effects {
    /// For each key and color, how often each displacement was seen.
    moves: HashMap<(u8, u8), HashMap<(i32, i32), u32>>,
    /// Sizes of the objects seen moving, by color.
    sizes: HashMap<u8, Vec<usize>>,
    /// Colors seen at the winning step: moved onto, or clicked.
    goal_colors: HashMap<u8, u32>,
    click_goals: HashMap<u8, u32>,
}

impl Effects {
    /// Learns from a key press that changed `prev` into `next`.
    pub fn observe_key(&mut self, key: u8, prev: &Frame, next: &Frame, mask: &Mask) {
        for (color, size, shift) in motions(prev, next, mask) {
            *self.moves.entry((key, color)).or_default().entry(shift).or_default() += 1;
            let sizes = self.sizes.entry(color).or_default();
            if sizes.len() < 64 {
                sizes.push(size);
            }
        }
    }

    /// The displacement this key most often gave objects of this color, if any.
    pub fn shift(&self, key: u8, color: u8) -> Option<(i32, i32)> {
        let seen = self.moves.get(&(key, color))?;
        let total: u32 = seen.values().sum();
        let (&shift, &n) = seen.iter().max_by_key(|(s, n)| (**n, -(s.0.abs() + s.1.abs())))?;
        (n * 2 > total).then_some(shift)
    }

    /// The color the player steers: moved by at least two keys, each consistently.
    pub fn avatar(&self) -> Option<u8> {
        let mut keys_per_color: HashMap<u8, (u32, u32)> = HashMap::new();
        for &(key, color) in self.moves.keys() {
            if self.shift(key, color).is_some() {
                let n: u32 = self.moves[&(key, color)].values().sum();
                let e = keys_per_color.entry(color).or_default();
                e.0 += 1;
                e.1 += n;
            }
        }
        keys_per_color.into_iter().filter(|(_, (k, _))| *k >= 2).max_by_key(|(c, (k, n))| (*k, *n, *c)).map(|(c, _)| c)
    }

    /// Where the avatar is in this frame: the object of its color nearest the size it moved at.
    pub fn avatar_segment<'a>(&self, segments: &'a [Segment]) -> Option<&'a Segment> {
        let color = self.avatar()?;
        let mut sizes = self.sizes.get(&color)?.clone();
        sizes.sort_unstable();
        let typical = sizes[sizes.len() / 2];
        segments.iter().filter(|s| s.color == color).min_by_key(|s| (s.size.abs_diff(typical), s.click))
    }

    /// Learns from the step that completed a level.
    pub fn observe_win(&mut self, prev: &Frame, action: u8, click: Option<(usize, usize)>) {
        if let Some((x, y)) = click {
            if x < prev.width && y < prev.height {
                *self.click_goals.entry(prev.at(x, y)).or_default() += 1;
            }
            return;
        }
        let segments = prev.segments();
        let Some(avatar) = self.avatar_segment(&segments) else { return };
        let background = background(prev);
        let (dx, dy) = self.shift(action, avatar.color).unwrap_or((0, 0));
        // The cells the avatar moved onto (or, not knowing how it moved, the ones around it).
        let pad = if (dx, dy) == (0, 0) { 1 } else { 0 };
        let (x0, y0, x1, y1) = avatar.bbox;
        let mut seen: HashMap<u8, u32> = HashMap::new();
        for y in (y0 as i32 + dy - pad)..=(y1 as i32 + dy + pad) {
            for x in (x0 as i32 + dx - pad)..=(x1 as i32 + dx + pad) {
                if x < 0 || y < 0 || x as usize >= prev.width || y as usize >= prev.height {
                    continue;
                }
                let c = prev.at(x as usize, y as usize);
                if c != avatar.color && c != background {
                    *seen.entry(c).or_default() += 1;
                }
            }
        }
        for (c, _) in seen {
            *self.goal_colors.entry(c).or_default() += 1;
        }
    }

    /// How far the avatar is from the nearest goal-colored cell, if both are known.
    pub fn goal_distance(&self, frame: &Frame, segments: &[Segment]) -> Option<f32> {
        if self.goal_colors.is_empty() {
            return None;
        }
        let avatar = self.avatar_segment(segments)?;
        let (ax, ay) = (avatar.click.0 as f32, avatar.click.1 as f32);
        self.distance_from(frame, avatar, ax, ay)
    }

    /// The same distance after the avatar moves by `shift`.
    pub fn goal_distance_after(&self, frame: &Frame, segments: &[Segment], shift: (i32, i32)) -> Option<f32> {
        if self.goal_colors.is_empty() {
            return None;
        }
        let avatar = self.avatar_segment(segments)?;
        let (ax, ay) = (avatar.click.0 as f32 + shift.0 as f32, avatar.click.1 as f32 + shift.1 as f32);
        self.distance_from(frame, avatar, ax, ay)
    }

    fn distance_from(&self, frame: &Frame, avatar: &Segment, ax: f32, ay: f32) -> Option<f32> {
        let (x0, y0, x1, y1) = avatar.bbox;
        let mut best: Option<f32> = None;
        for y in 0..frame.height {
            for x in 0..frame.width {
                if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                    continue;
                }
                if self.goal_colors.contains_key(&frame.at(x, y)) {
                    let d = (x as f32 - ax).abs() + (y as f32 - ay).abs();
                    if best.is_none_or(|b| d < b) {
                        best = Some(d);
                    }
                }
            }
        }
        best
    }

    /// Whether clicking objects of this color has completed a level before.
    pub fn is_click_goal(&self, color: u8) -> bool {
        self.click_goals.contains_key(&color)
    }

    /// One line for logs.
    pub fn summary(&self) -> String {
        let mut goals: Vec<_> = self.goal_colors.keys().copied().collect();
        goals.sort_unstable();
        let mut clicks: Vec<_> = self.click_goals.keys().copied().collect();
        clicks.sort_unstable();
        format!("avatar {:?} | goal colors {:?} | winning clicks {:?}", self.avatar(), goals, clicks)
    }
}

/// The most common color.
pub fn background(frame: &Frame) -> u8 {
    let counts = frame.color_counts();
    (0..16u8).max_by_key(|&c| counts[c as usize]).unwrap_or(0)
}

/// Objects of `prev` that reappear whole, shifted, in `next`: `(color, size, (dx, dy))`.
pub fn motions(prev: &Frame, next: &Frame, mask: &Mask) -> Vec<(u8, usize, (i32, i32))> {
    if prev.width != next.width || prev.height != next.height {
        return Vec::new();
    }
    let changed: Vec<(usize, usize)> = next.diff(prev).into_iter().filter(|&(x, y)| !mask.hides(x, y)).collect();
    if changed.is_empty() {
        return Vec::new();
    }
    let total = (prev.width * prev.height) as f32;
    let mut out = Vec::new();
    let mut seen_colors = Vec::new();
    for seg in prev.segments() {
        // Only objects that something happened to, and not the background.
        if seg.size as f32 > total / 8.0 || seg.size > 400 || seen_colors.contains(&seg.color) {
            continue;
        }
        let (x0, y0, x1, y1) = seg.bbox;
        let touched =
            changed.iter().any(|&(x, y)| x >= x0 && x <= x1 && y >= y0 && y <= y1 && prev.at(x, y) == seg.color);
        if !touched {
            continue;
        }
        let cells: Vec<(usize, usize)> = (y0..=y1)
            .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
            .filter(|&(x, y)| prev.at(x, y) == seg.color)
            .collect();
        let mut best: Option<((i32, i32), f32)> = None;
        for dy in -MAX_SHIFT..=MAX_SHIFT {
            for dx in -MAX_SHIFT..=MAX_SHIFT {
                if (dx, dy) == (0, 0) {
                    continue;
                }
                let hit = cells
                    .iter()
                    .filter(|&&(x, y)| {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        nx >= 0
                            && ny >= 0
                            && (nx as usize) < next.width
                            && (ny as usize) < next.height
                            && next.at(nx as usize, ny as usize) == seg.color
                    })
                    .count() as f32
                    / cells.len() as f32;
                let better = match best {
                    None => true,
                    Some((s, h)) => {
                        hit > h + 1e-6 || ((hit - h).abs() <= 1e-6 && dx.abs() + dy.abs() < s.0.abs() + s.1.abs())
                    }
                };
                if better {
                    best = Some(((dx, dy), hit));
                }
            }
        }
        if let Some((shift, hit)) = best {
            // It must have left where it was (not just grown), and reappeared whole.
            let stayed = cells.iter().filter(|&&(x, y)| next.at(x, y) == seg.color).count() as f32 / cells.len() as f32;
            if hit >= MATCH && stayed < 0.999 {
                out.push((seg.color, seg.size, shift));
                seen_colors.push(seg.color);
            }
        }
    }
    out
}
