//! What Sigma sees of an ARC-AGI-3 game: a grid of up to 64×64 cells, each one of 16 colors,
//! split into objects, with the parts that only count time (step and energy bars) told apart
//! from the parts that are the game.

use std::collections::BTreeSet;

/// The largest side of a frame.
pub const MAX_SIDE: usize = 64;

/// One frame: the last image the game showed after an action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    /// Row-major colors, `0..16`.
    pub cells: Vec<u8>,
}

impl Frame {
    pub fn new(width: usize, height: usize, cells: Vec<u8>) -> Frame {
        assert_eq!(cells.len(), width * height, "a frame has width × height cells");
        Frame { width, height, cells }
    }

    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.cells[y * self.width + x]
    }

    /// The cells that differ from `other` (both frames the same size), as `(x, y)`.
    pub fn diff(&self, other: &Frame) -> Vec<(usize, usize)> {
        if self.width != other.width || self.height != other.height {
            return (0..self.height).flat_map(|y| (0..self.width).map(move |x| (x, y))).collect();
        }
        self.cells
            .iter()
            .zip(&other.cells)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| (i % self.width, i / self.width))
            .collect()
    }

    /// A hash of the frame with the masked rows and columns left out, so two frames that differ
    /// only in a step counter are the same state.
    pub fn key(&self, mask: &Mask) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut feed = |b: u8| {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        feed(self.width as u8);
        feed(self.height as u8);
        for y in 0..self.height {
            for x in 0..self.width {
                let c = if mask.hides(x, y) { 0xff } else { self.at(x, y) };
                feed(c);
            }
        }
        h
    }

    /// Objects: 4-connected regions of one color, largest first.
    pub fn segments(&self) -> Vec<Segment> {
        let (w, h) = (self.width, self.height);
        let mut seen = vec![false; w * h];
        let mut out = Vec::new();
        let mut stack = Vec::new();
        for start in 0..w * h {
            if seen[start] {
                continue;
            }
            let color = self.cells[start];
            seen[start] = true;
            stack.push(start);
            let mut pixels = Vec::new();
            while let Some(i) = stack.pop() {
                pixels.push(i);
                let (x, y) = (i % w, i / w);
                let mut push = |j: usize| {
                    if !seen[j] && self.cells[j] == color {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if x > 0 {
                    push(i - 1);
                }
                if x + 1 < w {
                    push(i + 1);
                }
                if y > 0 {
                    push(i - w);
                }
                if y + 1 < h {
                    push(i + w);
                }
            }
            out.push(Segment::from_pixels(color, &pixels, w));
        }
        out.sort_by(|a, b| b.size.cmp(&a.size).then(a.click.cmp(&b.click)));
        out
    }

    /// How many cells each color covers.
    pub fn color_counts(&self) -> [u32; 16] {
        let mut n = [0u32; 16];
        for &c in &self.cells {
            n[(c & 15) as usize] += 1;
        }
        n
    }
}

/// A region of one color.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub color: u8,
    pub size: usize,
    /// Inclusive bounding box: `(x0, y0, x1, y1)`.
    pub bbox: (usize, usize, usize, usize),
    /// A cell of the segment nearest its center, where Sigma clicks it.
    pub click: (usize, usize),
}

impl Segment {
    fn from_pixels(color: u8, pixels: &[usize], w: usize) -> Segment {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        let (mut sx, mut sy) = (0usize, 0usize);
        for &i in pixels {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            sx += x;
            sy += y;
        }
        let n = pixels.len();
        let (cx, cy) = (sx as f32 / n as f32, sy as f32 / n as f32);
        let click = pixels
            .iter()
            .map(|&i| (i % w, i / w))
            .min_by(|a, b| {
                let da = (a.0 as f32 - cx).powi(2) + (a.1 as f32 - cy).powi(2);
                let db = (b.0 as f32 - cx).powi(2) + (b.1 as f32 - cy).powi(2);
                da.partial_cmp(&db).unwrap().then(a.cmp(b))
            })
            .unwrap();
        Segment { color, size: n, bbox: (x0, y0, x1, y1), click }
    }

    pub fn width(&self) -> usize {
        self.bbox.2 - self.bbox.0 + 1
    }

    pub fn height(&self) -> usize {
        self.bbox.3 - self.bbox.1 + 1
    }

    /// Whether the segment fills its bounding box.
    pub fn is_rect(&self) -> bool {
        self.size == self.width() * self.height()
    }
}

/// Rows and columns that only count time, learned from what changes.
///
/// Most ARC-AGI-3 games show a step or energy bar that moves one or two cells with every action,
/// whatever the action did. If it were part of the state, no state would ever repeat and Sigma
/// could not tell that an action led back where it was. A line (row or column) is a counter when
/// it changes in a few cells, never more, in nearly every step that changed anything at all:
/// the player's own sprite changes its rows only when it moves that way, and by more cells.
#[derive(Clone, Debug)]
pub struct Mask {
    rows: BTreeSet<usize>,
    cols: BTreeSet<usize>,
    /// Steps that changed something.
    steps: u32,
    /// For each line, the steps in which it changed in at most [`TICK`] cells, and the steps in
    /// which it changed in more.
    row_ticks: Vec<u32>,
    row_big: Vec<u32>,
    col_ticks: Vec<u32>,
    col_big: Vec<u32>,
}

/// A counter changes at most this many cells of its line per step.
const TICK: usize = 3;
/// Steps that must be seen before any line is called a counter.
const MIN_STEPS: u32 = 6;
/// More lines than this ticking along one axis are an animation, not a counter.
const MAX_COUNTER_LINES: usize = 4;
/// The share of changing steps in which a counter line ticks.
const TICK_RATE: f32 = 0.8;

impl Default for Mask {
    fn default() -> Mask {
        Mask {
            rows: BTreeSet::new(),
            cols: BTreeSet::new(),
            steps: 0,
            row_ticks: vec![0; MAX_SIDE],
            row_big: vec![0; MAX_SIDE],
            col_ticks: vec![0; MAX_SIDE],
            col_big: vec![0; MAX_SIDE],
        }
    }
}

impl Mask {
    pub fn hides(&self, x: usize, y: usize) -> bool {
        self.rows.contains(&y) || self.cols.contains(&x)
    }

    pub fn rows(&self) -> &BTreeSet<usize> {
        &self.rows
    }

    pub fn cols(&self) -> &BTreeSet<usize> {
        &self.cols
    }

    /// Learns from one step's changed cells. Returns whether the mask grew.
    pub fn observe(&mut self, changed: &[(usize, usize)]) -> bool {
        if changed.is_empty() {
            return false;
        }
        self.steps += 1;
        let mut per_row = [0usize; MAX_SIDE];
        let mut per_col = [0usize; MAX_SIDE];
        for &(x, y) in changed {
            if x < MAX_SIDE && y < MAX_SIDE {
                per_row[y] += 1;
                per_col[x] += 1;
            }
        }
        for i in 0..MAX_SIDE {
            match per_row[i] {
                0 => {}
                1..=TICK => self.row_ticks[i] += 1,
                _ => self.row_big[i] += 1,
            }
            match per_col[i] {
                0 => {}
                1..=TICK => self.col_ticks[i] += 1,
                _ => self.col_big[i] += 1,
            }
        }
        if self.steps < MIN_STEPS {
            return false;
        }
        let need = TICK_RATE * self.steps as f32;
        let ticking = |ticks: &[u32], big: &[u32]| -> Vec<usize> {
            // A counter's line is never changed wholesale.
            (0..MAX_SIDE).filter(|&i| ticks[i] as f32 >= need && big[i] <= self.steps / 10).collect()
        };
        let rows = ticking(&self.row_ticks, &self.row_big);
        let cols = ticking(&self.col_ticks, &self.col_big);
        let mut grew = false;
        // Many lines ticking at once is something animated, not a counter: hiding it would hide
        // the game.
        if rows.len() <= MAX_COUNTER_LINES {
            for i in rows {
                grew |= self.rows.insert(i);
            }
        }
        if cols.len() <= MAX_COUNTER_LINES {
            for i in cols {
                grew |= self.cols.insert(i);
            }
        }
        grew
    }

    /// The changed cells that are not on a counter line.
    pub fn visible(&self, changed: &[(usize, usize)]) -> usize {
        changed.iter().filter(|&&(x, y)| !self.hides(x, y)).count()
    }
}

/// Groups changed cells into 8-connected regions.
pub fn regions(cells: &[(usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let set: BTreeSet<(usize, usize)> = cells.iter().copied().collect();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for &c in cells {
        if !seen.insert(c) {
            continue;
        }
        let mut region = vec![c];
        let mut stack = vec![c];
        while let Some((x, y)) = stack.pop() {
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 {
                        continue;
                    }
                    let n = (nx as usize, ny as usize);
                    if set.contains(&n) && seen.insert(n) {
                        region.push(n);
                        stack.push(n);
                    }
                }
            }
        }
        out.push(region);
    }
    out
}
