//! Piecewise-linear functions (PLMs), as in Sigma's hybrid mixed models.
//!
//! A [`Plm`] is a function over `n` dimensions. Each dimension is cut by *slices* only where
//! the function changes, and the slices of all dimensions split the space into
//! hyper-rectangular regions, each holding a linear function `c0 + Σ ci·xi`. A discrete
//! dimension of size `d` has one unit slice `[i, i+1)` per value, with no slope along it.
//!
//! Sum-product messages are computed exactly on this representation: multiplying a factor by
//! an incoming one-dimensional message and integrating that dimension out keeps the result
//! linear in the remaining dimensions, so a factor-to-variable message is the exact integral
//! (or, with [`Plm::max_out`], the exact maximum per slice). Only the product of two sloped
//! one-dimensional messages, which is quadratic, is approximated: the region is split until
//! the quadratic part is small, and each piece is replaced by the linear function with the
//! same integral and the same gradient at its centre.

use serde::{Deserialize, Serialize};

/// Most slices along one dimension of a message.
pub const MAX_SLICES: usize = 1024;
/// Largest number of regions in one piecewise-linear function.
pub const MAX_REGIONS: usize = 1 << 18;
/// Relative size of the quadratic part of a product below which a region is not split.
const SPLIT_TOLERANCE: f64 = 1e-3;
const EPS: f64 = 1e-12;

/// An `n`-dimensional piecewise-linear function over a grid of slices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plm {
    /// Per dimension, the sorted slice boundaries `b0 < b1 < … < bk` (k slices).
    pub bounds: Vec<Vec<f64>>,
    /// Row-major over slice indices: each region's coefficients `[c0, c1, …, cn]`.
    pub coef: Vec<f64>,
}

impl Plm {
    /// The constant function `value` over the given slices.
    pub fn constant(bounds: Vec<Vec<f64>>, value: f64) -> Self {
        let n = bounds.len();
        let regions: usize = bounds.iter().map(|b| b.len() - 1).product();
        let mut coef = vec![0.0; regions * (n + 1)];
        coef.iter_mut().step_by(n + 1).for_each(|c| *c = value);
        Plm { bounds, coef }
    }

    /// A one-dimensional function, constant `values[i]` on slice `[bounds[i], bounds[i+1])`.
    pub fn steps(bounds: Vec<f64>, values: &[f64]) -> Self {
        let coef = values.iter().flat_map(|&v| [v, 0.0]).collect();
        Plm { bounds: vec![bounds], coef }
    }

    /// A one-dimensional function with one linear piece `c0 + c1·x` per slice.
    pub fn linear_pieces(bounds: Vec<f64>, pieces: &[(f64, f64)]) -> Self {
        Plm { bounds: vec![bounds], coef: pieces.iter().flat_map(|&(a, b)| [a, b]).collect() }
    }

    pub fn dims(&self) -> usize {
        self.bounds.len()
    }

    fn slices(&self, d: usize) -> usize {
        self.bounds[d].len() - 1
    }

    fn shape(&self) -> Vec<usize> {
        (0..self.dims()).map(|d| self.slices(d)).collect()
    }

    pub fn regions(&self) -> usize {
        self.coef.len() / (self.dims() + 1)
    }

    fn region(&self, r: usize) -> &[f64] {
        let n = self.dims() + 1;
        &self.coef[r * n..(r + 1) * n]
    }

    /// The slice of dimension `d` that contains `x`, if any. Slices are half-open `[b_i, b_i+1)`
    /// except the last, which also holds the domain's upper end: a continuous variable's range
    /// is closed, and there the function takes its last piece's limit from below (a reading at
    /// the top of the range is not outside it).
    pub fn slice_of(&self, d: usize, x: f64) -> Option<usize> {
        let b = &self.bounds[d];
        if !(x >= b[0] && x <= b[b.len() - 1]) {
            return None;
        }
        Some((b.partition_point(|&e| e <= x) - 1).min(b.len() - 2))
    }

    /// The function's value at `x` (0 outside its domain).
    pub fn eval(&self, x: &[f64]) -> f64 {
        let mut r = 0;
        for (d, &xd) in x.iter().enumerate() {
            match self.slice_of(d, xd) {
                Some(k) => r = r * self.slices(d) + k,
                None => return 0.0,
            }
        }
        let c = self.region(r);
        c[0] + c[1..].iter().zip(x).map(|(a, b)| a * b).sum::<f64>()
    }

    /// Fixes dimension `d` at `x`, leaving a function of the other dimensions (zero when `x`
    /// lies outside the dimension's domain).
    pub fn substitute(&self, d: usize, x: f64) -> Plm {
        let n = self.dims();
        let mut bounds = self.bounds.clone();
        bounds.remove(d);
        let mut out = Plm::constant(bounds, 0.0);
        let Some(k) = self.slice_of(d, x) else { return out };
        let shape = self.shape();
        for_each_index(&out.shape(), |r_out, idx| {
            let mut full = idx.to_vec();
            full.insert(d, k);
            let c = self.region(flat(&full, &shape));
            let o = &mut out.coef[r_out * n..(r_out + 1) * n];
            o[0] = c[0] + c[d + 1] * x;
            let mut j = 1;
            for (i, &ci) in c[1..].iter().enumerate() {
                if i != d {
                    o[j] = ci;
                    j += 1;
                }
            }
        });
        out
    }

    /// Multiplies by `m(x_d)` (a one-dimensional function) and integrates dimension `d` out.
    /// Exact: the result is linear in the remaining dimensions on every region.
    pub fn mul_sum_out(&self, d: usize, m: &Plm) -> Plm {
        assert_eq!(m.dims(), 1, "messages are one-dimensional");
        // Per slice k of dimension d: ∫ m and ∫ x·m over the slice.
        let moments: Vec<(f64, f64)> = self.bounds[d].windows(2).map(|w| m.moments(w[0], w[1])).collect();
        self.reduce(d, |c, k| {
            let (m0, m1) = moments[k];
            (m0, c * m1)
        })
    }

    /// Integrates dimension `d` out (times a constant 1).
    pub fn sum_out(&self, d: usize) -> Plm {
        let moments: Vec<(f64, f64)> =
            self.bounds[d].windows(2).map(|w| (w[1] - w[0], (w[1] * w[1] - w[0] * w[0]) / 2.0)).collect();
        self.reduce(d, |c, k| (moments[k].0, c * moments[k].1))
    }

    /// Removes dimension `d`, summing over its slices. `weigh(c_d, k)` gives, for slice `k`,
    /// the factor multiplying the other coefficients and the extra constant from `c_d·x_d`.
    fn reduce(&self, d: usize, weigh: impl Fn(f64, usize) -> (f64, f64)) -> Plm {
        let n = self.dims();
        let mut bounds = self.bounds.clone();
        bounds.remove(d);
        let mut out = Plm::constant(bounds, 0.0);
        let shape = self.shape();
        for_each_index(&out.shape(), |r_out, idx| {
            let mut full = idx.to_vec();
            full.insert(d, 0);
            for k in 0..shape[d] {
                full[d] = k;
                let c = self.region(flat(&full, &shape));
                let (scale, extra) = weigh(c[d + 1], k);
                let o = &mut out.coef[r_out * n..(r_out + 1) * n];
                o[0] += c[0] * scale + extra;
                let mut j = 1;
                for (i, &ci) in c[1..].iter().enumerate() {
                    if i != d {
                        o[j] += ci * scale;
                        j += 1;
                    }
                }
            }
        });
        out
    }

    /// Multiplies by `m(x_d)` and maximizes dimension `d` out (max-product).
    ///
    /// Within a slice the product of a piece `c0 + c_d·x + c_y·y` with the message
    /// `α + β·x` is quadratic in `x`. Where `c_d·β ≥ 0` its maximum over the slice is at an end,
    /// so the slice gives two candidate linear functions of the remaining dimensions; where
    /// `c_d·β < 0` it may peak inside the slice, at a point that moves with `y`.
    ///
    /// When no dimension remains (a one-dimensional function) the result is the exact maximum:
    /// every slice's ends and its clipped interior stationary point.
    ///
    /// When one dimension remains (every message, and every two-slot factor):
    /// * a region whose slices all peak at their ends gets the exact upper envelope of its
    ///   candidates: one piece per stretch where a candidate is the largest;
    /// * a region with an interior peak gets the exact maximum (ends and clipped interior
    ///   stationary point of every slice) evaluated at knots placed by bisection, the worst
    ///   chord first, until every chord is within [`MAX_PRODUCT_TOLERANCE`] (relative) of it or
    ///   the result has [`MAX_PRODUCT_PIECES`] pieces (or one per region, if more). The maximum
    ///   of quadratics over `x` is convex in `y`, so the chords lie on or just above it.
    ///
    /// With two or more dimensions left the maximum is a convex function of them. Each cell
    /// gets the plane tangent to it at the cell's centre, and cells are cut in half until the
    /// plane matches the maximum at every corner within [`MAX_PRODUCT_TOLERANCE`] or the
    /// budget ([`MAX_REFINED_REGIONS`] cells, [`MAX_REFINE_ROUNDS`] rounds) runs out. The
    /// result never exceeds the true maximum; it is exact in cells that match, which includes
    /// every kink that follows an axis. A kink across the axes cannot be held by axis-aligned
    /// cells, so near one the result is off by about the slopes' difference times a cell's size.
    ///
    /// The function is never copied onto the slices of `d` and of `m` together: memory grows
    /// with their number plus the result's size, not with their product with the other
    /// dimensions' slices (which could pass [`MAX_REGIONS`] many times over).
    pub fn mul_max_out(&self, d: usize, m: &Plm) -> Plm {
        assert_eq!(m.dims(), 1, "messages are one-dimensional");
        let view = Aligned::new(self, d, m);
        match self.dims() {
            1 => view.max_all(),
            2 => view.max_quadratic().unwrap_or_else(|| view.max_envelope()),
            _ => view.max_nd(),
        }
    }

    /// The same function over the slices `bounds` of dimension `d`, each inside one old slice
    /// (zero where it lies outside the old domain).
    fn refine(&self, d: usize, bounds: &[f64]) -> Plm {
        let n = self.dims();
        let shape = self.shape();
        let mut nb = self.bounds.clone();
        nb[d] = bounds.to_vec();
        let mut out = Plm::constant(nb, 0.0);
        let os = out.shape();
        let map: Vec<usize> =
            bounds.windows(2).map(|w| self.slice_of(d, (w[0] + w[1]) / 2.0).unwrap_or(usize::MAX)).collect();
        for_each_index(&os, |r, idx| {
            let mut src = idx.to_vec();
            src[d] = map[idx[d]];
            if src[d] != usize::MAX {
                let c = self.region(flat(&src, &shape)).to_vec();
                out.coef[r * (n + 1)..(r + 1) * (n + 1)].copy_from_slice(&c);
            }
        });
        out
    }

    /// `∫ f` and `∫ x·f` over `[a, b)` of a one-dimensional function.
    pub fn moments(&self, a: f64, b: f64) -> (f64, f64) {
        let bd = &self.bounds[0];
        let (mut m0, mut m1) = (0.0, 0.0);
        for (k, w) in bd.windows(2).enumerate() {
            let (p, q) = (w[0].max(a), w[1].min(b));
            if q <= p {
                continue;
            }
            let (c0, c1) = (self.coef[2 * k], self.coef[2 * k + 1]);
            let (q2, p2, q3, p3) = (q * q, p * p, q * q * q, p * p * p);
            m0 += c0 * (q - p) + c1 * (q2 - p2) / 2.0;
            m1 += c0 * (q2 - p2) / 2.0 + c1 * (q3 - p3) / 3.0;
        }
        (m0, m1)
    }

    /// The integral over the whole domain.
    pub fn integral(&self) -> f64 {
        let mut p = self.clone();
        while p.dims() > 0 {
            p = p.sum_out(p.dims() - 1);
        }
        p.coef[0]
    }

    /// Scales the function to integrate to 1 (uniform when it has no mass).
    pub fn normalized(mut self) -> Plm {
        let z = self.integral();
        if z > EPS && z.is_finite() {
            self.coef.iter_mut().for_each(|c| *c /= z);
            self
        } else {
            let vol: f64 = self.bounds.iter().map(|b| b[b.len() - 1] - b[0]).product();
            Plm::constant(self.bounds, 1.0 / vol.max(EPS))
        }
    }

    /// The product of two one-dimensional functions over the same domain. Where both pieces
    /// slope, the region is split until the quadratic part is small, and each piece becomes the
    /// linear function with the product's integral and its gradient at the centre.
    pub fn mul_1d(&self, other: &Plm) -> Plm {
        let bounds = merge_bounds(&self.bounds[0], &other.bounds[0]);
        let mut out_b = vec![bounds[0]];
        let mut pieces = Vec::new();
        for w in bounds.windows(2) {
            let mid = (w[0] + w[1]) / 2.0;
            let piece = |p: &Plm| match p.slice_of(0, mid) {
                Some(k) => (p.coef[2 * k], p.coef[2 * k + 1]),
                None => (0.0, 0.0),
            };
            let (a0, a1) = piece(self);
            let (b0, b1) = piece(other);
            // Split so that the quadratic term a1·b1·w²/4 stays small against the product.
            let scale = ((a0 + a1 * mid) * (b0 + b1 * mid)).abs().max(EPS);
            let quad = (a1 * b1).abs() * (w[1] - w[0]).powi(2) / 4.0;
            let parts = if quad <= SPLIT_TOLERANCE * scale {
                1
            } else {
                ((quad / (SPLIT_TOLERANCE * scale)).sqrt().ceil() as usize).clamp(1, 16)
            };
            let step = (w[1] - w[0]) / parts as f64;
            for i in 0..parts {
                let (p, q) = (w[0] + i as f64 * step, if i + 1 == parts { w[1] } else { w[0] + (i + 1) as f64 * step });
                let c = (p + q) / 2.0;
                let (fa, fb) = (a0 + a1 * c, b0 + b1 * c);
                // ∫ over [p,q) of (fa + a1 t)(fb + b1 t) dt / (q-p) = fa·fb + a1·b1·(q-p)²/12.
                let mean = fa * fb + a1 * b1 * (q - p).powi(2) / 12.0;
                let slope = a1 * fb + b1 * fa;
                pieces.push((mean - slope * c, slope));
                out_b.push(q);
            }
        }
        Plm::linear_pieces(out_b, &pieces).nonnegative().simplified().capped()
    }

    /// Makes every slice that dips below zero non-negative, keeping its mass (see
    /// [`nonnegative_line`]).
    fn nonnegative(mut self) -> Plm {
        if self.dims() != 1 {
            return self;
        }
        for k in 0..self.slices(0) {
            let (a, b) = (self.bounds[0][k], self.bounds[0][k + 1]);
            let (c0, c1) = (self.coef[2 * k], self.coef[2 * k + 1]);
            if (c0 + c1 * a).min(c0 + c1 * b) < 0.0 {
                let mid = (a + b) / 2.0;
                let (mean, slope) = nonnegative_line(c0 + c1 * mid, c1, b - a);
                self.coef[2 * k] = mean - slope * mid;
                self.coef[2 * k + 1] = slope;
            }
        }
        self
    }

    /// Merges adjacent slices whose regions hold the same linear function, in every dimension:
    /// slices remain only where the function changes.
    ///
    /// "The same" is relative, to each coefficient and to the function's largest (below a
    /// 1e-12 share of that, coefficients are noise): scaling a function scales nothing else, so
    /// a product of messages whose values are all small keeps its shape.
    pub fn simplified(mut self) -> Plm {
        let n = self.dims();
        let floor = 1e-12 * self.coef.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        for d in 0..n {
            let shape = self.shape();
            // Flat positions of slice 0 along d; slice k adds k·stride.
            let stride: usize = shape[d + 1..].iter().product();
            let starts: Vec<usize> = (0..self.regions()).filter(|&r| unflat(r, &shape)[d] == 0).collect();
            let same = |a: usize, b: usize| {
                starts.iter().all(|&r0| {
                    let (x, y) = (self.region(r0 + a * stride), self.region(r0 + b * stride));
                    x.iter().zip(y).all(|(x, y)| (x - y).abs() <= 1e-9 * x.abs().max(y.abs()) + floor)
                })
            };
            let mut keep = vec![true; shape[d] + 1];
            let mut prev = 0;
            for (k, kept) in keep.iter_mut().enumerate().take(shape[d]).skip(1) {
                if same(prev, k) {
                    *kept = false;
                } else {
                    prev = k;
                }
            }
            if keep.iter().all(|&k| k) {
                continue;
            }
            let bounds: Vec<f64> = self.bounds[d].iter().zip(&keep).filter(|(_, &k)| k).map(|(b, _)| *b).collect();
            let map: Vec<usize> =
                (0..bounds.len() - 1).map(|i| self.slice_of(d, bounds[i]).expect("kept boundary is inside")).collect();
            let mut nb = self.bounds.clone();
            nb[d] = bounds;
            let mut out = Plm::constant(nb, 0.0);
            let os = out.shape();
            for_each_index(&os, |r, idx| {
                let mut src = idx.to_vec();
                src[d] = map[idx[d]];
                let c = self.region(flat(&src, &shape)).to_vec();
                out.coef[r * (n + 1)..(r + 1) * (n + 1)].copy_from_slice(&c);
            });
            self = out;
        }
        self
    }

    /// Keeps a one-dimensional message within [`MAX_SLICES`] by merging the narrowest
    /// neighbouring slices. Each merge keeps the pair's integral, and its first moment as far
    /// as a non-negative line can: the line with both moments goes negative at one end when the
    /// pair's centre of mass lies outside its middle third, and is then tilted back until it
    /// touches zero there (see [`nonnegative_line`]).
    fn capped(mut self) -> Plm {
        while self.dims() == 1 && self.slices(0) > MAX_SLICES {
            let b = &self.bounds[0];
            let k = (0..b.len() - 2)
                .min_by(|&i, &j| (b[i + 2] - b[i]).total_cmp(&(b[j + 2] - b[j])))
                .expect("more than one slice");
            let (a, c) = (b[k], b[k + 2]);
            let (m0, m1) = self.moments(a, c);
            // The linear function on [a, c) with these two moments, kept non-negative.
            let (w, mid) = (c - a, (a + c) / 2.0);
            let (mean, slope) = nonnegative_line(m0 / w, 12.0 * (m1 - mid * m0) / w.powi(3), w);
            self.bounds[0].remove(k + 1);
            self.coef.splice(2 * k..2 * k + 4, [mean - slope * mid, slope]);
        }
        self
    }

    /// `(1 - t)·self + t·other`, of two one-dimensional functions (exact: both are linear on
    /// every slice of the two together).
    pub fn mix_1d(&self, other: &Plm, t: f64) -> Plm {
        let bounds = merge_bounds(&self.bounds[0], &other.bounds[0]);
        let pieces: Vec<(f64, f64)> = bounds
            .windows(2)
            .map(|w| {
                let mid = (w[0] + w[1]) / 2.0;
                let piece = |p: &Plm| p.slice_of(0, mid).map_or((0.0, 0.0), |k| (p.coef[2 * k], p.coef[2 * k + 1]));
                let (a, b) = (piece(self), piece(other));
                ((1.0 - t) * a.0 + t * b.0, (1.0 - t) * a.1 + t * b.1)
            })
            .collect();
        Plm::linear_pieces(bounds, &pieces).simplified()
    }

    /// Draws a point from a one-dimensional density: a slice by its mass, then the point inside
    /// it by inverting the slice's (quadratic) distribution function exactly. `None` when the
    /// density has no mass.
    pub fn sample_1d(&self, rng: &mut impl rand::Rng) -> Option<f64> {
        let b = &self.bounds[0];
        let masses = self.masses(b);
        let total: f64 = masses.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            return None;
        }
        let mut u = rng.gen::<f64>() * total;
        let k = masses.iter().position(|&m| {
            u -= m;
            u < 0.0
        });
        let k = k.unwrap_or_else(|| masses.iter().rposition(|&m| m > 0.0).expect("some slice has mass"));
        let (a, w) = (b[k], b[k + 1] - b[k]);
        // Density p0 + c1·s at s = x - a; its integral from 0 to s is p0·s + c1·s²/2 = t.
        let (c0, c1) = (self.coef[2 * k], self.coef[2 * k + 1]);
        let p0 = (c0 + c1 * a).max(0.0);
        let t = rng.gen::<f64>() * masses[k];
        let root = (p0 * p0 + 2.0 * c1 * t).max(0.0).sqrt();
        let s = if p0 + root > 0.0 { 2.0 * t / (p0 + root) } else { 0.0 };
        Some(a + s.clamp(0.0, w * (1.0 - 1e-12)))
    }

    /// The largest value of a one-dimensional function on each of the given slices (a linear
    /// piece is largest at an end; the supremum is taken at a slice's open end).
    pub fn maxima(&self, bounds: &[f64]) -> Vec<f64> {
        let cuts = merge_bounds(&self.bounds[0], bounds);
        let mut out = vec![0.0f64; bounds.len() - 1];
        for w in cuts.windows(2) {
            let mid = (w[0] + w[1]) / 2.0;
            let (Some(k), Some(r)) = (
                self.slice_of(0, mid),
                (mid >= bounds[0] && mid < bounds[bounds.len() - 1]).then(|| bounds.partition_point(|&e| e <= mid) - 1),
            ) else {
                continue;
            };
            let (c0, c1) = (self.coef[2 * k], self.coef[2 * k + 1]);
            out[r] = out[r].max((c0 + c1 * w[0]).max(c0 + c1 * w[1]));
        }
        out
    }

    /// Mass on each of the given one-dimensional slices.
    pub fn masses(&self, bounds: &[f64]) -> Vec<f64> {
        bounds.windows(2).map(|w| self.moments(w[0], w[1]).0.max(0.0)).collect()
    }

    /// The mean of a one-dimensional density.
    pub fn mean(&self) -> f64 {
        let b = &self.bounds[0];
        let (m0, m1) = self.moments(b[0], b[b.len() - 1]);
        if m0 > EPS {
            m1 / m0
        } else {
            (b[0] + b[b.len() - 1]) / 2.0
        }
    }

    /// The mean and variance of a one-dimensional density (exact for its linear pieces).
    pub fn mean_variance(&self) -> (f64, f64) {
        let b = &self.bounds[0];
        let (mut m0, mut m1, mut m2) = (0.0, 0.0, 0.0);
        for (k, w) in b.windows(2).enumerate() {
            let (p, q) = (w[0], w[1]);
            let (c0, c1) = (self.coef[2 * k], self.coef[2 * k + 1]);
            let pw = |e: i32| q.powi(e) - p.powi(e);
            m0 += c0 * pw(1) + c1 * pw(2) / 2.0;
            m1 += c0 * pw(2) / 2.0 + c1 * pw(3) / 3.0;
            m2 += c0 * pw(3) / 3.0 + c1 * pw(4) / 4.0;
        }
        if m0 <= EPS {
            let mid = (b[0] + b[b.len() - 1]) / 2.0;
            return (mid, (b[b.len() - 1] - b[0]).powi(2) / 12.0);
        }
        let mean = m1 / m0;
        (mean, (m2 / m0 - mean * mean).max(0.0))
    }

    /// `∫ |f - g|` of two one-dimensional functions.
    pub fn l1_distance(&self, other: &Plm) -> f64 {
        let bounds = merge_bounds(&self.bounds[0], &other.bounds[0]);
        bounds
            .windows(2)
            .map(|w| {
                let (fa, fb) = (self.eval(&[w[0]]) - other.eval(&[w[0]]), {
                    let x = w[1] - (w[1] - w[0]) * 1e-9;
                    self.eval(&[x]) - other.eval(&[x])
                });
                let len = w[1] - w[0];
                if fa * fb >= 0.0 {
                    (fa.abs() + fb.abs()) / 2.0 * len
                } else {
                    (fa * fa + fb * fb) / (2.0 * (fa.abs() + fb.abs())) * len
                }
            })
            .sum()
    }

    /// Maps dimension `d` through `x' = coef·x + offset`: the result `g` satisfies
    /// `g(…, coef·x + offset, …) = f(…, x, …)`. Exact (slices and slopes are transformed).
    pub fn affine(&self, d: usize, coef: f64, offset: f64) -> Plm {
        assert!(coef != 0.0, "affine coefficient must be non-zero");
        let n = self.dims();
        let shape = self.shape();
        let mut nb = self.bounds.clone();
        let mapped: Vec<f64> = self.bounds[d].iter().map(|b| coef * b + offset).collect();
        let reversed = coef < 0.0;
        nb[d] = if reversed { mapped.iter().rev().copied().collect() } else { mapped };
        let mut out = Plm::constant(nb, 0.0);
        for_each_index(&shape, |r, idx| {
            let mut dst = idx.to_vec();
            if reversed {
                dst[d] = shape[d] - 1 - idx[d];
            }
            let c = self.region(r);
            // f(x) = c0 + cd·x + …, with x = (x' - offset)/coef.
            let o = &mut out.coef[flat(&dst, &shape) * (n + 1)..(flat(&dst, &shape) + 1) * (n + 1)];
            o.copy_from_slice(c);
            o[d + 1] = c[d + 1] / coef;
            o[0] = c[0] - c[d + 1] * offset / coef;
        });
        out
    }

    /// Restricts dimension `d` to the domain `[lo, hi)` (zero outside, slices cut at the ends).
    pub fn clip(&self, d: usize, lo: f64, hi: f64) -> Plm {
        let mut b: Vec<f64> = self.bounds[d].iter().copied().filter(|&x| x > lo && x < hi).collect();
        b.insert(0, lo);
        b.push(hi);
        self.refine(d, &b)
    }
}

/// The non-negative line on a slice of width `w` nearest to the line with mean value `mean`
/// and slope `slope`, as `(mean, slope)`: the mass `mean·w` is kept (when it is not negative),
/// and the slope is limited to `|slope| ≤ 2·mean/w`, where the line touches zero at one end.
/// The first moment about the slice's centre is `slope·w³/12`, so among the non-negative lines
/// with this mass this one has the nearest first moment.
fn nonnegative_line(mean: f64, slope: f64, w: f64) -> (f64, f64) {
    let mean = if mean.is_finite() { mean.max(0.0) } else { 0.0 };
    let limit = 2.0 * mean / w;
    (mean, if slope.is_finite() { slope.clamp(-limit, limit) } else { 0.0 })
}

/// A function `f` and a one-dimensional message `m` along dimension `d` of `f`, seen on the
/// slices of `d` and of `m` together without copying `f` onto them (see
/// [`Plm::mul_max_out`]). On each of those slices `m` is one line and `f` is one piece per
/// region of the other dimensions.
struct Aligned<'a> {
    f: &'a Plm,
    d: usize,
    /// Per slice of `x_d` (the slices of `d` and of `m` together): `(a, b, α, β, k)`, the
    /// message being `α + β·x` there and `k` the slice of `f` holding it (`None` outside `f`'s
    /// domain, where `f` is zero).
    slices: Vec<(f64, f64, f64, f64, Option<usize>)>,
    /// The dimensions other than `d`, in order.
    others: Vec<usize>,
    shape: Vec<usize>,
    zero: Vec<f64>,
}

impl<'a> Aligned<'a> {
    fn new(f: &'a Plm, d: usize, m: &Plm) -> Self {
        let slices = merge_bounds(&f.bounds[d], &m.bounds[0])
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0], w[1]);
                let (xa, xb) = (a + (b - a) * 0.25, a + (b - a) * 0.75);
                let (ma, mb) = (m.eval(&[xa]), m.eval(&[xb]));
                let beta = (mb - ma) / (xb - xa);
                (a, b, ma - beta * xa, beta, f.slice_of(d, (a + b) / 2.0))
            })
            .collect();
        let others = (0..f.dims()).filter(|&i| i != d).collect();
        Aligned { f, d, slices, others, shape: f.shape(), zero: vec![0.0; f.dims() + 1] }
    }

    /// `f`'s coefficients `[c0, c1, …]` on the region at slices `idx` of the other dimensions
    /// (in order) and slice `k` of `x_d`.
    fn region(&self, idx: &[usize], k: usize) -> &[f64] {
        let Some(src) = self.slices[k].4 else { return &self.zero };
        let mut r = 0;
        let mut rest = idx.iter();
        for (i, &size) in self.shape.iter().enumerate() {
            let at = if i == self.d { src } else { *rest.next().expect("one index per other dimension") };
            r = r * size + at;
        }
        self.f.region(r)
    }

    /// The largest value of `(base + c_x·x)(α + β·x)` over slice `k` of `x_d`, and where: at an
    /// end, or where it peaks inside (it is quadratic in `x` with curvature `c_x·β`).
    fn slice_max(&self, k: usize, base: f64, cx: f64) -> (f64, f64) {
        let (a, b, alpha, beta, _) = self.slices[k];
        let g = |x: f64| (base + cx * x) * (alpha + beta * x);
        let b_in = b - (b - a) * 1e-9;
        let mut top = (g(a), a);
        let mut consider = |x: f64| {
            let v = g(x);
            if v > top.0 {
                top = (v, x);
            }
        };
        consider(b_in);
        let curvature = cx * beta;
        if curvature < 0.0 {
            consider((-(cx * alpha + beta * base) / (2.0 * curvature)).clamp(a, b_in));
        }
        top
    }

    /// The maximum over `x_d` of a one-dimensional function times the message: exact.
    fn max_all(&self) -> Plm {
        let top = (0..self.slices.len())
            .map(|k| {
                let c = self.region(&[], k);
                self.slice_max(k, c[0], c[self.d + 1]).0
            })
            .fold(f64::NEG_INFINITY, f64::max);
        Plm::constant(vec![], top)
    }

    /// One dimension `y` left, no slice peaking inside: the exact upper envelope of the slices'
    /// end candidates, region by region of `y`.
    fn max_envelope(&self) -> Plm {
        let (d, y) = (self.d, self.others[0]);
        let ys = &self.f.bounds[y];
        let mut pieces: Vec<(f64, f64, f64)> = Vec::new();
        let mut lines: Vec<(f64, f64)> = Vec::with_capacity(2 * self.slices.len());
        for r in 0..ys.len() - 1 {
            lines.clear();
            for (k, &(a, b, alpha, beta, _)) in self.slices.iter().enumerate() {
                let c = self.region(&[r], k);
                for x in [a, b - (b - a) * 1e-9] {
                    let mx = alpha + beta * x;
                    lines.push(((c[0] + c[d + 1] * x) * mx, c[y + 1] * mx));
                }
            }
            pieces.extend(upper_envelope(&lines, ys[r], ys[r + 1]));
        }
        pieces_to_plm(&pieces, ys[ys.len() - 1])
    }

    /// One dimension `y` left: the exact maximum laid out at knots, or `None` when no slice can
    /// peak inside (the end-point envelope is then exact).
    fn max_quadratic(&self) -> Option<Plm> {
        let (d, y) = (self.d, self.others[0]);
        let ys = &self.f.bounds[y];
        let regions = ys.len() - 1;
        let interior = self.slices.iter().enumerate().any(|(k, s)| {
            s.3 != 0.0 && s.4.is_some() && (0..regions).any(|r| self.region(&[r], k)[d + 1] * s.3 < -1e-12)
        });
        if !interior {
            return None;
        }
        // The exact maximum over x at y, in y region r.
        let best = |r: usize, at: f64| -> f64 {
            (0..self.slices.len())
                .map(|k| {
                    let c = self.region(&[r], k);
                    self.slice_max(k, c[0] + c[y + 1] * at, c[d + 1]).0
                })
                .fold(f64::NEG_INFINITY, f64::max)
        };
        // A stretch [a, b) of region r with the maximum at both ends and at its middle.
        #[derive(Clone, Copy)]
        struct Span {
            r: usize,
            a: f64,
            fa: f64,
            b: f64,
            fb: f64,
            fm: f64,
            depth: usize,
        }
        let span = |r: usize, a: f64, fa: f64, b: f64, fb: f64, depth: usize| Span {
            r,
            a,
            fa,
            b,
            fb,
            fm: best(r, 0.5 * (a + b)),
            depth,
        };
        // How far the chord misses the maximum at the middle, if by more than the tolerance.
        let miss = |s: &Span| -> Option<f64> {
            let gap = (0.5 * (s.fa + s.fb) - s.fm).abs();
            let scale = s.fa.abs().max(s.fb.abs()).max(s.fm.abs()).max(1e-300);
            (s.depth < MAX_BISECTIONS && gap > MAX_PRODUCT_TOLERANCE * scale).then_some(gap)
        };
        let mut spans: Vec<Span> = (0..regions)
            .map(|r| {
                let (lo, hi) = (ys[r], ys[r + 1] - (ys[r + 1] - ys[r]) * 1e-9);
                span(r, lo, best(r, lo), hi, best(r, hi), 0)
            })
            .collect();
        // Worst chord first, while the budget lasts (gaps are non-negative, so their bits sort
        // as they do).
        let budget = MAX_PRODUCT_PIECES.max(regions);
        let mut heap: std::collections::BinaryHeap<(u64, usize)> =
            spans.iter().enumerate().filter_map(|(i, s)| miss(s).map(|g| (g.to_bits(), i))).collect();
        while spans.len() < budget {
            let Some((_, i)) = heap.pop() else { break };
            let s = spans[i];
            let mid = 0.5 * (s.a + s.b);
            let (left, right) =
                (span(s.r, s.a, s.fa, mid, s.fm, s.depth + 1), span(s.r, mid, s.fm, s.b, s.fb, s.depth + 1));
            spans[i] = left;
            spans.push(right);
            for j in [i, spans.len() - 1] {
                if let Some(g) = miss(&spans[j]) {
                    heap.push((g.to_bits(), j));
                }
            }
        }
        spans.sort_by(|p, q| p.a.total_cmp(&q.a));
        let pieces: Vec<(f64, f64, f64)> = spans
            .iter()
            .map(|s| {
                let slope = (s.fb - s.fa) / (s.b - s.a);
                (s.a, s.fa - slope * s.a, slope)
            })
            .collect();
        Some(pieces_to_plm(&pieces, ys[ys.len() - 1]))
    }

    /// Two or more dimensions `y` left. For fixed `x` the product is linear in `y`, so
    /// `g(y) = max_x` of it is convex. In each cell the result is the plane tangent to `g` at
    /// the cell's centre (the product at the maximizing `x` there). A tangent plane never
    /// exceeds `g`, and `g` minus it is convex, so its largest gap is at a corner: a cell whose
    /// corners all match within [`MAX_PRODUCT_TOLERANCE`] (relative to the largest value) is
    /// within that tolerance everywhere. Cells that miss are cut in half along the dimension
    /// with the largest gap, for up to [`MAX_REFINE_ROUNDS`] rounds and [`MAX_REFINED_REGIONS`]
    /// cells. Where every peak lies at a slice end `g` is a maximum of planes, and a matching
    /// cell is exact. Beyond [`MAX_CORNER_DIMS`] dimensions left, cells are not checked or cut.
    fn max_nd(&self) -> Plm {
        let (f, d) = (self.f, self.d);
        let n = f.dims();
        let others = &self.others;
        let orig: Vec<Vec<f64>> = others.iter().map(|&i| f.bounds[i].clone()).collect();
        // The exact maximum over x at y in the region `idx` of y, and where it is.
        let best = |idx: &[usize], y: &[f64]| -> (f64, usize, f64) {
            let mut top = (f64::NEG_INFINITY, 0, 0.0);
            for k in 0..self.slices.len() {
                let c = self.region(idx, k);
                let base = c[0] + others.iter().zip(y).map(|(&i, &yi)| c[i + 1] * yi).sum::<f64>();
                let (v, x) = self.slice_max(k, base, c[d + 1]);
                if v > top.0 {
                    top = (v, k, x);
                }
            }
            top
        };
        // The plane tangent to the maximum at y0: the product at the maximizing x.
        let tangent = |idx: &[usize], y0: &[f64]| -> Vec<f64> {
            let (_, k, x) = best(idx, y0);
            let (_, _, alpha, beta, _) = self.slices[k];
            let c = self.region(idx, k);
            let mx = alpha + beta * x;
            let mut lin = Vec::with_capacity(n);
            lin.push((c[0] + c[d + 1] * x) * mx);
            lin.extend(others.iter().map(|&i| c[i + 1] * mx));
            lin
        };
        let value = |lin: &[f64], y: &[f64]| lin[0] + lin[1..].iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let rest = others.len();
        let mut cuts = orig.clone();
        for round in 0..=MAX_REFINE_ROUNDS {
            let mut out = Plm::constant(cuts.clone(), 0.0);
            let check = rest <= MAX_CORNER_DIMS && round < MAX_REFINE_ROUNDS;
            let mut scale = 0.0f64;
            // Cells that miss: (gap, dimension to cut, where).
            let mut misses: Vec<(f64, usize, f64)> = Vec::new();
            for_each_index(&out.shape(), |r, cell| {
                let lo: Vec<f64> = cell.iter().enumerate().map(|(j, &k)| cuts[j][k]).collect();
                let hi: Vec<f64> = cell.iter().enumerate().map(|(j, &k)| cuts[j][k + 1]).collect();
                let centre: Vec<f64> = lo.iter().zip(&hi).map(|(a, b)| 0.5 * (a + b)).collect();
                let idx: Vec<usize> = centre
                    .iter()
                    .enumerate()
                    .map(|(j, &y)| orig[j].partition_point(|&e| e <= y).saturating_sub(1).min(orig[j].len() - 2))
                    .collect();
                let lin = tangent(&idx, &centre);
                out.coef[r * n..(r + 1) * n].copy_from_slice(&lin);
                if !check {
                    return;
                }
                let mut gap = 0.0f64;
                for corner in 0..1usize << rest {
                    let y: Vec<f64> = (0..rest).map(|j| if corner >> j & 1 == 1 { hi[j] } else { lo[j] }).collect();
                    let g = best(&idx, &y).0;
                    scale = scale.max(g.abs());
                    gap = gap.max(g - value(&lin, &y));
                }
                if gap <= 0.0 {
                    return;
                }
                // Cut where the gap along an axis is largest (widest cell side on a tie).
                let (mut dim, mut along) = (0, f64::NEG_INFINITY);
                for j in 0..rest {
                    let mut y = centre.clone();
                    let mut g = 0.0f64;
                    for end in [lo[j], hi[j]] {
                        y[j] = end;
                        g = g.max(best(&idx, &y).0 - value(&lin, &y));
                    }
                    let span = orig[j][orig[j].len() - 1] - orig[j][0];
                    let key = g + 1e-15 * (hi[j] - lo[j]) / span.max(EPS);
                    if key > along {
                        (dim, along) = (j, key);
                    }
                }
                misses.push((gap, dim, centre[dim]));
            });
            let tolerance = MAX_PRODUCT_TOLERANCE * scale.max(1e-300);
            misses.retain(|q| q.0 > tolerance);
            if misses.is_empty() || !check {
                return out;
            }
            // Add the worst cells' cuts first while the grid stays within the budget.
            misses.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut added = false;
            for (_, j, at) in misses {
                if cuts[j].iter().any(|&e| (e - at).abs() < 1e-12) {
                    continue;
                }
                let size: usize = cuts.iter().enumerate().map(|(i, c)| c.len() - 1 + usize::from(i == j)).product();
                if size > MAX_REFINED_REGIONS {
                    continue;
                }
                let at_pos = cuts[j].partition_point(|&e| e < at);
                cuts[j].insert(at_pos, at);
                added = true;
            }
            if !added {
                return out;
            }
        }
        unreachable!("the last round returns")
    }
}

/// The upper envelope of lines `c0 + c1·y` over `[lo, hi)`, as pieces `(start, c0, c1)` in
/// order: from the largest line at `lo`, each next piece is the first steeper line to overtake
/// the current one. The maximum of lines is convex, so each line holds at most one stretch and
/// the slopes rise from piece to piece.
fn upper_envelope(lines: &[(f64, f64)], lo: f64, hi: f64) -> Vec<(f64, f64, f64)> {
    let at = |l: (f64, f64), y: f64| l.0 + l.1 * y;
    // The largest line at lo; among ties the steepest, which stays largest just after.
    let Some(mut cur) = (0..lines.len())
        .max_by(|&i, &j| at(lines[i], lo).total_cmp(&at(lines[j], lo)).then(lines[i].1.total_cmp(&lines[j].1)))
    else {
        return vec![(lo, 0.0, 0.0)];
    };
    let mut out = Vec::new();
    let mut y = lo;
    loop {
        out.push((y, lines[cur].0, lines[cur].1));
        let mut next: Option<(f64, usize)> = None;
        for (i, &l) in lines.iter().enumerate() {
            let rise = l.1 - lines[cur].1;
            // Only a steeper line can overtake this one (a NaN slope never does).
            if rise.is_nan() || rise <= 0.0 {
                continue;
            }
            let cross = (lines[cur].0 - l.0) / rise;
            let sooner = next.is_none_or(|(t, j)| cross < t || (cross == t && l.1 > lines[j].1));
            if cross > y && cross < hi && sooner {
                next = Some((cross, i));
            }
        }
        match next {
            Some((t, i)) => (y, cur) = (t, i),
            None => return out,
        }
    }
}

/// A one-dimensional function from consecutive linear pieces `(start, c0, c1)` ending at `end`.
fn pieces_to_plm(pieces: &[(f64, f64, f64)], end: f64) -> Plm {
    let mut cuts: Vec<f64> = pieces.iter().map(|q| q.0).collect();
    cuts.push(end);
    let coef: Vec<(f64, f64)> = pieces.iter().map(|q| (q.1, q.2)).collect();
    Plm::linear_pieces(cuts, &coef)
}

/// Relative accuracy of a max-product message where a slice's product peaks inside it.
pub const MAX_PRODUCT_TOLERANCE: f64 = 1e-6;
/// Most pieces of such a message (or one per region of the dimension left, if more): the
/// knots go first where the chord misses the maximum most.
pub const MAX_PRODUCT_PIECES: usize = 4 * MAX_SLICES;
/// Deepest bisection when placing those knots.
const MAX_BISECTIONS: usize = 24;
/// Most rounds of cutting cells in [`Plm::mul_max_out`] with two or more dimensions left.
pub const MAX_REFINE_ROUNDS: usize = 12;
/// Most cells of that result.
pub const MAX_REFINED_REGIONS: usize = 1 << 12;
/// Most dimensions left for which cells are checked at their corners.
pub const MAX_CORNER_DIMS: usize = 8;

/// The sorted union of two boundary lists (boundaries closer than `1e-12` are merged).
pub fn merge_bounds(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut all: Vec<f64> = a.iter().chain(b).copied().collect();
    all.sort_by(f64::total_cmp);
    all.dedup_by(|x, y| (*x - *y).abs() <= EPS * (1.0 + y.abs()));
    all
}

fn flat(idx: &[usize], shape: &[usize]) -> usize {
    idx.iter().zip(shape).fold(0, |acc, (&i, &d)| acc * d + i)
}

fn unflat(mut r: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0; shape.len()];
    for d in (0..shape.len()).rev() {
        idx[d] = r % shape[d];
        r /= shape[d];
    }
    idx
}

/// Visits every index of `shape` in row-major order, with its flat position.
fn for_each_index(shape: &[usize], mut f: impl FnMut(usize, &[usize])) {
    let total: usize = shape.iter().product();
    let mut idx = vec![0; shape.len()];
    for r in 0..total {
        f(r, &idx);
        for d in (0..shape.len()).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn integrals_of_linear_regions_are_exact() {
        // f(x, y) = 1 + 2x + 3y on [0,2) x [0,1), one region.
        let f = Plm { bounds: vec![vec![0.0, 2.0], vec![0.0, 1.0]], coef: vec![1.0, 2.0, 3.0] };
        assert!(close(f.integral(), 2.0 + 4.0 + 3.0));
        // ∫ f dx = 2 + 4 + 6y.
        let g = f.sum_out(0);
        assert!(close(g.eval(&[0.5]), 6.0 + 3.0));
        // Times m(x) = x on [0, 2): ∫ (1 + 2x + 3y) x dx = 2 + 16/3 + 6y.
        let m = Plm::linear_pieces(vec![0.0, 2.0], &[(0.0, 1.0)]);
        let h = f.mul_sum_out(0, &m);
        assert!(close(h.eval(&[0.0]), 2.0 + 16.0 / 3.0));
        assert!(close(h.eval(&[1.0 - 1e-12]) - h.eval(&[0.0]), 6.0 * (1.0 - 1e-12)));
        // Fixing y = 0.5: 2.5 + 2x.
        let s = f.substitute(1, 0.5);
        assert!(close(s.eval(&[1.0]), 4.5));
        assert_eq!(f.substitute(1, 7.0).integral(), 0.0, "outside the domain");
    }

    #[test]
    fn slices_appear_only_where_the_function_changes() {
        let f = Plm::steps(vec![0.0, 1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 2.0, 2.0]).simplified();
        assert_eq!(f.bounds[0], vec![0.0, 2.0, 4.0]);
        assert!(close(f.integral(), 6.0));
    }

    #[test]
    fn products_keep_their_integral() {
        // x · x on [0, 1): ∫ = 1/3.
        let x = Plm::linear_pieces(vec![0.0, 1.0], &[(0.0, 1.0)]);
        let p = x.mul_1d(&x);
        assert!((p.integral() - 1.0 / 3.0).abs() < 1e-9, "{}", p.integral());
        assert!(p.bounds[0].len() > 2, "split where the product curves");
        let n = p.clone().normalized();
        assert!(close(n.integral(), 1.0));
        assert!((n.mean() - 0.75).abs() < 1e-3, "mean of 3x^2 is 3/4: {}", n.mean());
    }

    #[test]
    fn affine_maps_are_exact() {
        // f(x) = x on [0, 2); g(x') with x' = 2x + 1 lives on [1, 5) and g(2x+1) = x.
        let f = Plm::linear_pieces(vec![0.0, 2.0], &[(0.0, 1.0)]);
        let g = f.affine(0, 2.0, 1.0);
        assert!(close(g.eval(&[3.0]), 1.0));
        let r = f.affine(0, -1.0, 0.0);
        assert_eq!(r.bounds[0], vec![-2.0, 0.0]);
        assert!(close(r.eval(&[-1.5]), 1.5));
    }

    #[test]
    fn capped_merges_stay_nonnegative() {
        // Audit 1.A.1: the narrowest pair, [1023, 1023.001) at 0 and [1023.001, 1023.002) at
        // 100, has its centre of mass at 3/4 of its width, outside the middle third, so the line
        // with both moments is -25 at its left end. The merge must keep the mass and stay >= 0.
        let mut bounds: Vec<f64> = (0..=1023).map(f64::from).collect();
        bounds.extend([1023.001, 1023.002]);
        let mut values = vec![1.0; 1023];
        values.extend([0.0, 100.0]);
        let f = Plm::steps(bounds, &values);
        assert_eq!(f.slices(0), MAX_SLICES + 1);
        let pair = (1023.0, 1023.002);
        let (m0, m1) = f.moments(pair.0, pair.1);
        let total = f.integral();
        let g = f.capped();
        assert_eq!(g.slices(0), MAX_SLICES);
        for k in 0..g.slices(0) {
            let (a, b) = (g.bounds[0][k], g.bounds[0][k + 1]);
            let (c0, c1) = (g.coef[2 * k], g.coef[2 * k + 1]);
            assert!((c0 + c1 * a).min(c0 + c1 * b) >= -1e-9, "slice {k} [{a}, {b}): {c0} + {c1}x");
        }
        // The merged slice is the triangle from 0 up to 100: its mass (0.1) is kept, and its
        // centre of mass moves from 3/4 of the width to 2/3, the nearest a non-negative line can
        // hold it. (Taken from its ends: in absolute coordinates its coefficients are ~5e7.)
        let (va, vb) = (g.eval(&[pair.0]), g.eval(&[pair.1]));
        assert!(va.abs() < 1e-5 && (vb - 100.0).abs() < 1e-5, "{va} .. {vb}");
        assert!(((va + vb) / 2.0 * 0.002 - m0).abs() < 1e-9, "mass {m0}");
        // The input pair really is lopsided (its centre at 3/4, well outside the middle third).
        assert!((m1 / m0 - (pair.0 + 0.75 * 0.002)).abs() < 1e-6, "the pair's centre of mass");
        assert!((g.integral() - total).abs() < 1e-6 * total);
        // A product that dips below zero when linearized keeps its mass too.
        let x = Plm::linear_pieces(vec![0.0, 1.0], &[(1.0, -1.0)]);
        let p = x.mul_1d(&x);
        assert!((p.integral() - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn one_dimensional_max_out_finds_interior_peaks() {
        // Audit 1.A.3: x · (1 - x) on [0, 1) peaks at 1/2 with 1/4; only the ends (0) were tried.
        let f = Plm::linear_pieces(vec![0.0, 1.0], &[(0.0, 1.0)]);
        let m = Plm::linear_pieces(vec![0.0, 1.0], &[(1.0, -1.0)]);
        let top = f.mul_max_out(0, &m);
        assert_eq!(top.dims(), 0);
        assert!((top.eval(&[]) - 0.25).abs() < 1e-12, "{}", top.eval(&[]));
    }

    #[test]
    fn max_out_never_copies_the_function_onto_the_message_slices() {
        // Audit 1.A.3: `mul_max_out` first copied the function onto the slices of `d` and of the
        // message together, for every region of the other dimensions: here 4096 message slices
        // times 65536 regions of y (over 6 GB). It now reads the function where it lies.
        let ys: Vec<f64> = (0..=1 << 16).map(|i| f64::from(i) / f64::from(1 << 16)).collect();
        let n = ys.len() - 1;
        let f = Plm { bounds: vec![vec![0.0, 1.0], ys], coef: (0..n).flat_map(|r| [r as f64, 1.0, 0.0]).collect() };
        let xs: Vec<f64> = (0..=4096).map(|i| f64::from(i) / 4096.0).collect();
        let m = Plm::steps(xs, &vec![1.0; 4096]);
        let g = f.mul_max_out(0, &m);
        // Each y region's maximum is at x → 1: r + 1.
        assert!((g.eval(&[0.5]) - (n / 2) as f64 - 1.0).abs() < 1e-6, "{}", g.eval(&[0.5]));
        // A message that peaks inside slices is laid out within the piece budget.
        let saw: Vec<(f64, f64)> = (0..4096).map(|k| (2.0 + 2.0 * f64::from(k) / 4096.0, -2.0)).collect();
        let m = Plm::linear_pieces((0..=4096).map(|i| f64::from(i) / 4096.0).collect(), &saw);
        let f = Plm { bounds: vec![vec![0.0, 1.0], vec![0.0, 1.0]], coef: vec![0.5, 1.0, 3.0] };
        let g = f.mul_max_out(0, &m);
        assert!(g.slices(0) <= MAX_PRODUCT_PIECES, "{} pieces", g.slices(0));
    }

    #[test]
    fn max_out_takes_the_largest_end() {
        // f(x, y) = x + y on [0,1)^2, max over x at x→1: 1 + y.
        let f = Plm { bounds: vec![vec![0.0, 1.0], vec![0.0, 1.0]], coef: vec![0.0, 1.0, 1.0] };
        let one = Plm::constant(vec![vec![0.0, 1.0]], 1.0);
        let g = f.mul_max_out(0, &one);
        assert!((g.eval(&[0.5]) - 1.5).abs() < 1e-6);
    }
}
