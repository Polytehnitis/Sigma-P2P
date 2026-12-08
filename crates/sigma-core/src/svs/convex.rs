//! Exact convex geometry for the scene graph (see [`super`]): the shape of a placed node, how
//! far apart two shapes are, whether one holds another, and how big one is.
//!
//! A placed object is a [`Solid`]: the convex hull of points (a convex node's vertices carried
//! through its world transform, or a single point), or an ellipsoid (a ball carried through its
//! world transform, which stays a ball only when that transform is a rotation times a uniform
//! scale). Nothing is replaced by a bounding box. Everything is worked out in `f64`.
//!
//! * Distance is GJK (Gilbert, Johnson and Keerthi) on support functions. On hulls of points it
//!   ends after finitely many steps with the exact distance. A ball is its centre plus a margin,
//!   so the distance from a ball to anything is exact as well: the distance from its centre,
//!   less its radius (for a box, the closed form `|c − clamp(c)| − r`). A true ellipsoid is
//!   smooth; there GJK stops once its upper and lower bounds agree to a relative 1e-9.
//! * Containment. A hull holds a solid when, along each outward facet normal, the solid reaches no
//!   farther than the facet. The facets come from an incremental 3-D convex hull; a flat polygon,
//!   a segment or a point gets facets of its own (both sides of its plane among them). An
//!   ellipsoid holds a set of points when it holds each of them. It holds another ellipsoid when
//!   the largest `|w + K·u|` over the unit ball is at most 1, with `w` and `K` the inner one in
//!   the outer one's unit coordinates. That is the trust-region problem, solved here exactly
//!   through its convex dual.
//! * Volume and centroid are those of the solid itself: the hull's (by cones from an interior
//!   point) or the ellipsoid's (`4/3·π·|det M|`, its centre).

use std::collections::BTreeSet;

/// A point or direction in world coordinates.
pub type Point = [f64; 3];
/// A 3×3 matrix, by rows.
pub type Matrix = [[f64; 3]; 3];

pub(super) const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
const ZERO: Matrix = [[0.0; 3]; 3];

/// GJK steps at most. A hull of `n` points ends well within `n` steps per feature; a smooth
/// ellipsoid converges long before this.
const GJK_STEPS: usize = 256;
/// GJK stops once its upper bound on the distance exceeds its lower bound by at most this
/// fraction.
const GJK_GAP: f64 = 1e-9;
/// Points of a hull closer than this fraction of its size to a plane (or line, or point) count
/// as on it.
const HULL_FLAT: f64 = 1e-9;

pub(super) fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(super) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Point, k: f64) -> Point {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn neg(a: Point) -> Point {
    [-a[0], -a[1], -a[2]]
}

pub(super) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(super) fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: Point) -> Point {
    scale(a, 1.0 / norm(a))
}

pub(super) fn mat_mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut m = ZERO;
    for (i, row) in m.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

pub(super) fn mat_vec(a: &Matrix, v: Point) -> Point {
    [dot(a[0], v), dot(a[1], v), dot(a[2], v)]
}

fn transpose(a: &Matrix) -> Matrix {
    [0, 1, 2].map(|i| [a[0][i], a[1][i], a[2][i]])
}

fn column(a: &Matrix, j: usize) -> Point {
    [a[0][j], a[1][j], a[2][j]]
}

fn det(a: &Matrix) -> f64 {
    dot(a[0], cross(a[1], a[2]))
}

/// A convex solid in world coordinates (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct Solid(Kind);

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    /// The convex hull of these points (never empty).
    Hull(Vec<Point>),
    /// `{ center + axes·u : |u| ≤ 1 }`; the columns of `axes` are conjugate semi-axes.
    Ellipsoid { center: Point, axes: Matrix },
}

impl Solid {
    /// The convex hull of `points`; `None` when there are none or one is not finite.
    pub fn hull(points: Vec<Point>) -> Option<Self> {
        (!points.is_empty() && points.iter().flatten().all(|x| x.is_finite())).then_some(Self(Kind::Hull(points)))
    }

    /// The ellipsoid `{ center + axes·u : |u| ≤ 1 }` (a ball of radius `r` when `axes` is `r`
    /// times a rotation); `None` unless every number is finite.
    pub fn ellipsoid(center: Point, axes: Matrix) -> Option<Self> {
        (center.iter().chain(axes.iter().flatten()).all(|x| x.is_finite()))
            .then_some(Self(Kind::Ellipsoid { center, axes }))
    }

    /// The point of the solid farthest along `d`.
    pub fn support(&self, d: Point) -> Point {
        match &self.0 {
            Kind::Hull(ps) => support_of_points(ps, d),
            Kind::Ellipsoid { center, axes } => support_of_ellipsoid(*center, axes, d),
        }
    }

    /// How far the solid reaches along `d`: the largest `d·x` over its points.
    pub fn reach(&self, d: Point) -> f64 {
        match &self.0 {
            Kind::Hull(ps) => ps.iter().map(|&p| dot(p, d)).fold(f64::NEG_INFINITY, f64::max),
            Kind::Ellipsoid { center, axes } => dot(*center, d) + norm(mat_vec(&transpose(axes), d)),
        }
    }

    /// Exact axis-aligned bounds `(min, max)`.
    pub fn bounds(&self) -> (Point, Point) {
        match &self.0 {
            Kind::Hull(ps) => bounds_of(ps),
            Kind::Ellipsoid { center, axes } => {
                // Reach along a world axis i is center_i + |row i of axes|.
                let ext = [0, 1, 2].map(|i| norm(axes[i]));
                (sub(*center, ext), add(*center, ext))
            }
        }
    }

    pub fn volume(&self) -> f64 {
        match &self.0 {
            Kind::Hull(ps) => polytope(ps).volume,
            Kind::Ellipsoid { axes, .. } => 4.0 / 3.0 * std::f64::consts::PI * det(axes).abs(),
        }
    }

    /// The centre of mass (uniform density; for a flat or thinner solid, of its area or length).
    pub fn centroid(&self) -> Point {
        match &self.0 {
            Kind::Hull(ps) => polytope(ps).centroid,
            Kind::Ellipsoid { center, .. } => *center,
        }
    }

    /// The distance between the two solids (0 when they touch or overlap).
    pub fn distance(&self, other: &Solid) -> f64 {
        self.gap(other).max(0.0)
    }

    /// Whether the solids overlap or come within `tol` of each other.
    pub fn intersects(&self, other: &Solid, tol: f64) -> bool {
        self.gap(other) <= tol
    }

    /// Distance between the cores less both margins: negative when the shapes overlap by more
    /// than the margins (the exact depth only for two balls).
    fn gap(&self, other: &Solid) -> f64 {
        let (a, b) = (self.body(), other.body());
        gjk(&a.core, &b.core).distance - a.margin - b.margin
    }

    /// The closest points of two solids, one on each (`None` when they overlap).
    pub fn closest_points(&self, other: &Solid) -> Option<(Point, Point)> {
        let (a, b) = (self.body(), other.body());
        let g = gjk(&a.core, &b.core);
        if g.distance <= a.margin + b.margin {
            return None;
        }
        let n = scale(sub(g.on_b, g.on_a), 1.0 / g.distance);
        Some((add(g.on_a, scale(n, a.margin)), sub(g.on_b, scale(n, b.margin))))
    }

    /// Whether `other` lies inside this solid, allowing it to stick out by at most `tol`.
    pub fn contains(&self, other: &Solid, tol: f64) -> bool {
        match (&self.0, &other.0) {
            (Kind::Hull(ps), _) => polytope(ps).planes.iter().all(|&(n, d)| other.reach(n) <= d + tol),
            (Kind::Ellipsoid { center, axes }, Kind::Hull(qs)) => {
                qs.iter().all(|&q| ellipsoid_holds(*center, axes, q, &ZERO, tol))
            }
            (Kind::Ellipsoid { center, axes }, Kind::Ellipsoid { center: c2, axes: m2 }) => {
                ellipsoid_holds(*center, axes, *c2, m2, tol)
            }
        }
    }

    /// What GJK runs on: a ball becomes its centre with its radius as a margin, so that it is
    /// handled exactly rather than as a smooth surface.
    fn body(&self) -> Body<'_> {
        match &self.0 {
            Kind::Hull(ps) => Body { core: Core::Points(ps), margin: 0.0 },
            Kind::Ellipsoid { center, axes } => match ball_radius(axes) {
                Some(r) => Body { core: Core::Points(std::slice::from_ref(center)), margin: r },
                None => Body { core: Core::Ellipsoid(*center, *axes), margin: 0.0 },
            },
        }
    }
}

fn support_of_points(ps: &[Point], d: Point) -> Point {
    let mut best = ps[0];
    let mut reach = dot(best, d);
    for &p in &ps[1..] {
        let r = dot(p, d);
        if r > reach {
            (best, reach) = (p, r);
        }
    }
    best
}

fn support_of_ellipsoid(center: Point, axes: &Matrix, d: Point) -> Point {
    // The farthest point along d is center + M·u for the unit u along Mᵀd.
    let k = mat_vec(&transpose(axes), d);
    let n = norm(k);
    if n == 0.0 {
        center
    } else {
        add(center, scale(mat_vec(axes, k), 1.0 / n))
    }
}

fn bounds_of(ps: &[Point]) -> (Point, Point) {
    ps.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| {
        ([0, 1, 2].map(|i| lo[i].min(p[i])), [0, 1, 2].map(|i| hi[i].max(p[i])))
    })
}

/// The radius when `axes` is a rotation (or reflection) times a uniform scale, so that the
/// ellipsoid is a ball.
fn ball_radius(axes: &Matrix) -> Option<f64> {
    let gram = mat_mul(&transpose(axes), axes);
    let s2 = (gram[0][0] + gram[1][1] + gram[2][2]) / 3.0;
    let off = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| (gram[i][j] - if i == j { s2 } else { 0.0 }).abs())
        .fold(0.0, f64::max);
    (off <= 1e-9 * s2).then(|| s2.sqrt())
}

// ---------------------------------------------------------------------------------------------
// GJK

#[derive(Clone, Copy)]
enum Core<'s> {
    Points(&'s [Point]),
    Ellipsoid(Point, Matrix),
}

impl Core<'_> {
    fn support(&self, d: Point) -> Point {
        match self {
            Core::Points(ps) => support_of_points(ps, d),
            Core::Ellipsoid(c, m) => support_of_ellipsoid(*c, m, d),
        }
    }
}

struct Body<'s> {
    core: Core<'s>,
    margin: f64,
}

/// A point of the Minkowski difference `A − B`, with the points of `A` and `B` it came from.
#[derive(Clone, Copy, Debug)]
struct Vertex {
    w: Point,
    a: Point,
    b: Point,
}

/// Vertices of a simplex, each with its barycentric weight in the simplex's point closest to
/// the origin.
type Simplex = Vec<(Vertex, f64)>;

struct Gjk {
    distance: f64,
    /// Closest points on `A` and on `B` (meaningful when `distance > 0`).
    on_a: Point,
    on_b: Point,
}

/// The distance between two convex cores and their closest points.
fn gjk(a: &Core, b: &Core) -> Gjk {
    let vertex = |d: Point| {
        let (pa, pb) = (a.support(d), b.support(neg(d)));
        Vertex { w: sub(pa, pb), a: pa, b: pb }
    };
    let mut simplex: Simplex = vec![(vertex([1.0, 0.0, 0.0]), 1.0)];
    let mut v = simplex[0].0.w;
    for _ in 0..GJK_STEPS {
        let vv = dot(v, v);
        if vv == 0.0 {
            break;
        }
        let w = vertex(neg(v));
        // |v| bounds the distance from above and v·w/|v| from below.
        if vv - dot(v, w.w) <= GJK_GAP * vv || simplex.iter().any(|(s, _)| s.w == w.w) {
            break;
        }
        let mut points: Vec<Vertex> = simplex.iter().map(|(s, _)| *s).collect();
        points.push(w);
        let next = match points[..] {
            [p, q] => on_segment(p, q),
            [p, q, r] => on_triangle(p, q, r),
            [p, q, r, s] => match on_tetrahedron(p, q, r, s) {
                Some(next) => next,
                None => return Gjk { distance: 0.0, on_a: w.a, on_b: w.a },
            },
            _ => unreachable!("a simplex has at most four vertices"),
        };
        let nv = point_of(&next);
        if dot(nv, nv) >= vv {
            break; // No progress left at f64 precision.
        }
        (simplex, v) = (next, nv);
    }
    let weigh = |f: fn(&Vertex) -> Point| simplex.iter().fold([0.0; 3], |acc, (s, l)| add(acc, scale(f(s), *l)));
    Gjk { distance: norm(v), on_a: weigh(|s| s.a), on_b: weigh(|s| s.b) }
}

fn point_of(s: &[(Vertex, f64)]) -> Point {
    s.iter().fold([0.0; 3], |acc, (x, l)| add(acc, scale(x.w, *l)))
}

fn nearest(candidates: impl IntoIterator<Item = Simplex>) -> Simplex {
    candidates
        .into_iter()
        .min_by(|x, y| dot(point_of(x), point_of(x)).total_cmp(&dot(point_of(y), point_of(y))))
        .expect("at least one candidate")
}

fn on_segment(a: Vertex, b: Vertex) -> Simplex {
    let ab = sub(b.w, a.w);
    let len2 = dot(ab, ab);
    let t = if len2 > 0.0 { -dot(a.w, ab) / len2 } else { 0.0 };
    if t <= 0.0 {
        vec![(a, 1.0)]
    } else if t >= 1.0 {
        vec![(b, 1.0)]
    } else {
        vec![(a, 1.0 - t), (b, t)]
    }
}

/// The point of triangle `abc` closest to the origin, by its Voronoi regions (Ericson,
/// *Real-Time Collision Detection*, 5.1.5). A degenerate (collinear) triangle is its edges.
fn on_triangle(a: Vertex, b: Vertex, c: Vertex) -> Simplex {
    let (ab, ac) = (sub(b.w, a.w), sub(c.w, a.w));
    let n = cross(ab, ac);
    if dot(n, n) <= 1e-20 * dot(ab, ab) * dot(ac, ac) {
        return nearest([on_segment(a, b), on_segment(b, c), on_segment(a, c)]);
    }
    let (d1, d2) = (-dot(ab, a.w), -dot(ac, a.w));
    if d1 <= 0.0 && d2 <= 0.0 {
        return vec![(a, 1.0)];
    }
    let (d3, d4) = (-dot(ab, b.w), -dot(ac, b.w));
    if d3 >= 0.0 && d4 <= d3 {
        return vec![(b, 1.0)];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return vec![(a, 1.0 - t), (b, t)];
    }
    let (d5, d6) = (-dot(ab, c.w), -dot(ac, c.w));
    if d6 >= 0.0 && d5 <= d6 {
        return vec![(c, 1.0)];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return vec![(a, 1.0 - t), (c, t)];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec![(b, 1.0 - t), (c, t)];
    }
    let total = va + vb + vc;
    let (v, w) = (vb / total, vc / total);
    vec![(a, 1.0 - v - w), (b, v), (c, w)]
}

/// The point of tetrahedron `abcd` closest to the origin, or `None` when it holds the origin.
/// A flat tetrahedron is its faces.
fn on_tetrahedron(a: Vertex, b: Vertex, c: Vertex, d: Vertex) -> Option<Simplex> {
    let (ab, ac, ad) = (sub(b.w, a.w), sub(c.w, a.w), sub(d.w, a.w));
    let flat = dot(ab, cross(ac, ad)).abs() <= 1e-10 * norm(ab) * norm(ac) * norm(ad);
    let faces = [(a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a)];
    let outside = faces.into_iter().filter(|(p, q, r, o)| {
        let n = cross(sub(q.w, p.w), sub(r.w, p.w));
        // The origin and the fourth vertex on opposite sides of the face's plane.
        flat || (-dot(p.w, n)) * dot(sub(o.w, p.w), n) < 0.0
    });
    let candidates: Vec<Simplex> = outside.map(|(p, q, r, _)| on_triangle(p, q, r)).collect();
    (!candidates.is_empty()).then(|| nearest(candidates))
}

// ---------------------------------------------------------------------------------------------
// Convex hulls

/// The convex hull of a set of points as half-spaces `n·x ≤ d` (unit outward `n`), with its
/// volume and centroid.
pub(super) struct Polytope {
    pub planes: Vec<(Point, f64)>,
    pub volume: f64,
    pub centroid: Point,
}

pub(super) fn polytope(ps: &[Point]) -> Polytope {
    let (lo, hi) = bounds_of(ps);
    let eps = HULL_FLAT * norm(sub(hi, lo));
    let p0 = ps[0];
    let farthest = |f: &dyn Fn(Point) -> f64| {
        ps.iter().enumerate().map(|(i, &p)| (i, f(p))).max_by(|x, y| x.1.total_cmp(&y.1)).expect("points")
    };
    let (i1, d1) = farthest(&|p| norm(sub(p, p0)));
    if d1 <= eps {
        return point_polytope(p0);
    }
    let e = unit(sub(ps[i1], p0));
    let (i2, d2) = farthest(&|p| norm(cross(sub(p, p0), e)));
    if d2 <= eps {
        return segment_polytope(ps, p0, e);
    }
    let n = unit(cross(sub(ps[i1], p0), sub(ps[i2], p0)));
    let (i3, d3) = farthest(&|p| dot(sub(p, p0), n).abs());
    if d3 <= eps {
        return polygon_polytope(ps, p0, e, n);
    }
    solid_polytope(ps, [0, i1, i2, i3], eps)
}

fn point_polytope(p: Point) -> Polytope {
    let planes = (0..3)
        .flat_map(|i| {
            let mut e = [0.0; 3];
            e[i] = 1.0;
            [(e, p[i]), (neg(e), -p[i])]
        })
        .collect();
    Polytope { planes, volume: 0.0, centroid: p }
}

fn segment_polytope(ps: &[Point], p0: Point, e: Point) -> Polytope {
    let ts = ps.iter().map(|&p| dot(sub(p, p0), e));
    let (t0, t1) = ts.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| (a.min(t), b.max(t)));
    let (a, b) = (add(p0, scale(e, t0)), add(p0, scale(e, t1)));
    // Two directions across the segment.
    let k = (0..3).min_by(|&i, &j| e[i].abs().total_cmp(&e[j].abs())).expect("three axes");
    let mut axis = [0.0; 3];
    axis[k] = 1.0;
    let w1 = unit(cross(e, axis));
    let w2 = cross(e, w1);
    let mut planes = vec![(e, dot(e, b)), (neg(e), -dot(e, a))];
    for w in [w1, w2] {
        planes.extend([(w, dot(w, p0)), (neg(w), -dot(w, p0))]);
    }
    Polytope { planes, volume: 0.0, centroid: scale(add(a, b), 0.5) }
}

fn polygon_polytope(ps: &[Point], p0: Point, u: Point, n: Point) -> Polytope {
    let v = cross(n, u);
    let mut flat: Vec<[f64; 2]> = ps.iter().map(|&p| [dot(sub(p, p0), u), dot(sub(p, p0), v)]).collect();
    flat.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    // Andrew's monotone chain, counter-clockwise about n.
    let turn = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let back: Vec<[f64; 2]> = flat.iter().rev().copied().collect();
    let mut ring: Vec<[f64; 2]> = Vec::new();
    for pass in [&flat, &back] {
        let start = ring.len();
        for &p in pass {
            while ring.len() >= start + 2 && turn(ring[ring.len() - 2], ring[ring.len() - 1], p) <= 0.0 {
                ring.pop();
            }
            ring.push(p);
        }
        ring.pop();
    }
    let lift = |q: [f64; 2]| add(p0, add(scale(u, q[0]), scale(v, q[1])));
    let mut planes = vec![(n, dot(n, p0)), (neg(n), -dot(n, p0))];
    let (mut area2, mut c) = (0.0, [0.0; 2]);
    for (i, &a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        let out = unit(cross(sub(lift(b), lift(a)), n));
        planes.push((out, dot(out, lift(a))));
        let k = a[0] * b[1] - b[0] * a[1];
        area2 += k;
        c = [c[0] + (a[0] + b[0]) * k, c[1] + (a[1] + b[1]) * k];
    }
    Polytope { planes, volume: 0.0, centroid: lift([c[0] / (3.0 * area2), c[1] / (3.0 * area2)]) }
}

/// An incremental 3-D hull started from a non-degenerate tetrahedron (`seed`).
fn solid_polytope(ps: &[Point], seed: [usize; 4], eps: f64) -> Polytope {
    struct Face {
        v: [usize; 3],
        n: Point,
        d: f64,
    }
    let face = |a: usize, b: usize, c: usize| {
        let n = unit(cross(sub(ps[b], ps[a]), sub(ps[c], ps[a])));
        Face { v: [a, b, c], n, d: dot(n, ps[a]) }
    };
    let inner = scale(seed.iter().fold([0.0; 3], |acc, &i| add(acc, ps[i])), 0.25);
    let [i0, i1, i2, i3] = seed;
    let mut faces: Vec<Face> = [(i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)]
        .into_iter()
        .map(|(a, b, c)| {
            let f = face(a, b, c);
            if dot(f.n, inner) > f.d {
                face(a, c, b)
            } else {
                f
            }
        })
        .collect();
    // Farthest points first, so that most later ones fall inside.
    let dist = |i: usize| dot(sub(ps[i], inner), sub(ps[i], inner));
    let mut rest: Vec<usize> = (0..ps.len()).filter(|i| !seed.contains(i)).collect();
    rest.sort_by(|&x, &y| dist(y).total_cmp(&dist(x)));
    for i in rest {
        let seen: Vec<bool> = faces.iter().map(|f| dot(f.n, ps[i]) - f.d > eps).collect();
        if !seen.contains(&true) {
            continue;
        }
        // The horizon: edges of seen faces whose other face is not seen. Each keeps the
        // direction it had in its seen face, so the new face is wound outward too.
        let edges: BTreeSet<(usize, usize)> = faces
            .iter()
            .zip(&seen)
            .filter(|(_, s)| **s)
            .flat_map(|(f, _)| [(f.v[0], f.v[1]), (f.v[1], f.v[2]), (f.v[2], f.v[0])])
            .collect();
        let horizon: Vec<(usize, usize)> = edges.iter().filter(|(a, b)| !edges.contains(&(*b, *a))).copied().collect();
        let mut kept: Vec<Face> = faces.into_iter().zip(seen).filter(|(_, s)| !s).map(|(f, _)| f).collect();
        kept.extend(horizon.into_iter().map(|(a, b)| face(a, b, i)));
        faces = kept;
    }
    let (mut vol6, mut c) = (0.0, [0.0; 3]);
    for f in &faces {
        let [a, b, d] = f.v.map(|k| ps[k]);
        let cone = dot(sub(a, inner), cross(sub(b, inner), sub(d, inner)));
        vol6 += cone;
        c = add(c, scale(add(add(inner, a), add(b, d)), cone / 4.0));
    }
    Polytope { planes: faces.iter().map(|f| (f.n, f.d)).collect(), volume: vol6 / 6.0, centroid: scale(c, 1.0 / vol6) }
}

// ---------------------------------------------------------------------------------------------
// Ellipsoids

/// Eigenvalues and unit eigenvectors (the columns of the matrix) of a symmetric matrix, by
/// cyclic Jacobi rotations.
fn symmetric_eigen(mut a: Matrix) -> (Point, Matrix) {
    let mut v = IDENTITY;
    for _ in 0..64 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        let all = a.iter().flatten().map(|x| x * x).sum::<f64>();
        if off <= 1e-32 * all {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut() {
                let (x, y) = (row[p], row[q]);
                (row[p], row[q]) = (c * x - s * y, s * x + c * y);
            }
            let (rp, rq) = (a[p], a[q]);
            a[p] = [0, 1, 2].map(|k| c * rp[k] - s * rq[k]);
            a[q] = [0, 1, 2].map(|k| s * rp[k] + c * rq[k]);
            for row in v.iter_mut() {
                let (x, y) = (row[p], row[q]);
                (row[p], row[q]) = (c * x - s * y, s * x + c * y);
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// The Moore–Penrose inverse of `m`, and its largest singular value. Singular values below
/// 1e-10 of the largest count as zero.
fn pseudo_inverse(m: &Matrix) -> (Matrix, f64) {
    let (lam, v) = symmetric_eigen(mat_mul(&transpose(m), m));
    let top = lam.iter().copied().fold(0.0, f64::max);
    let mut inv = ZERO;
    for (i, &l) in lam.iter().enumerate() {
        if l > 1e-20 * top {
            // m⁺ = Σ vᵢ (m vᵢ)ᵀ / σᵢ²
            let (vi, mvi) = (column(&v, i), mat_vec(m, column(&v, i)));
            for (r, row) in inv.iter_mut().enumerate() {
                for (k, x) in row.iter_mut().enumerate() {
                    *x += vi[r] * mvi[k] / l;
                }
            }
        }
    }
    (inv, top.sqrt())
}

/// The largest `|w + K·u|` over `|u| ≤ 1`. With `A = KᵀK` and `g = Kᵀw` this is
/// `|w|² + max (uᵀAu + 2gᵀu)`, a trust-region problem whose dual has no gap: the maximum is
/// the least `ψ(μ) = μ + gᵀ(μI − A)⁻¹g` over `μ ≥ λ_max(A)`. `ψ` is convex there, so its
/// minimum is found by bisection on `ψ'`.
fn max_over_unit_ball(w: Point, k: &Matrix) -> f64 {
    let (lam, q) = symmetric_eigen(mat_mul(&transpose(k), k));
    let g = mat_vec(&transpose(k), w);
    let gq = [0, 1, 2].map(|i| dot(column(&q, i), g));
    let top = lam.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let term =
        |mu: f64, i: usize, power: i32| if gq[i] == 0.0 { 0.0 } else { gq[i] * gq[i] / (mu - lam[i]).powi(power) };
    let slope = |mu: f64| 1.0 - (0..3).map(|i| term(mu, i, 2)).sum::<f64>();
    // ψ'(μ) ≥ 0 at μ = λ_max + |g|, since every term there is at most gᵢ²/|g|².
    let (mut lo, mut hi) = (top, top + norm(g));
    if slope(lo) >= 0.0 {
        hi = lo; // The "hard case": the minimum is at λ_max itself.
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if slope(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let psi = hi + (0..3).map(|i| term(hi, i, 1)).sum::<f64>();
    (dot(w, w) + psi).max(0.0).sqrt()
}

/// Whether the ellipsoid `c + M·u` (`|u| ≤ 1`) holds the ellipsoid `c2 + M2·u` (a point when
/// `M2` is zero), within `tol`. `M` may be singular (a flat ellipsoid): then the inner one must
/// also lie in its span.
fn ellipsoid_holds(c: Point, m: &Matrix, c2: Point, m2: &Matrix, tol: f64) -> bool {
    let (inv, sigma) = pseudo_inverse(m);
    let span = mat_mul(m, &inv); // Projection onto the span of M.
    let off = |x: Point| norm(sub(x, mat_vec(&span, x)));
    let dc = sub(c2, c);
    let out_of_span = off(dc) + (0..3).map(|j| off(column(m2, j))).sum::<f64>();
    if out_of_span > tol {
        return false;
    }
    if sigma == 0.0 {
        return true; // A point holding the same point.
    }
    // In the outer ellipsoid's unit coordinates the inner one is w + K·u.
    let w = mat_vec(&inv, dc);
    let k = mat_mul(&inv, m2);
    max_over_unit_ball(w, &k) <= 1.0 + tol / sigma
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(h: f64, at: Point) -> Solid {
        let mut ps = Vec::new();
        for x in [-h, h] {
            for y in [-h, h] {
                for z in [-h, h] {
                    ps.push(add(at, [x, y, z]));
                }
            }
        }
        Solid::hull(ps).unwrap()
    }

    fn ball(r: f64, at: Point) -> Solid {
        Solid::ellipsoid(at, [[r, 0.0, 0.0], [0.0, r, 0.0], [0.0, 0.0, r]]).unwrap()
    }

    fn rotation(axis: Point, angle: f64) -> Matrix {
        let k = unit(axis);
        let (s, c) = angle.sin_cos();
        let mut m = ZERO;
        for (i, row) in m.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                let skew = match (i, j) {
                    (0, 1) => -k[2],
                    (0, 2) => k[1],
                    (1, 0) => k[2],
                    (1, 2) => -k[0],
                    (2, 0) => -k[1],
                    (2, 1) => k[0],
                    _ => 0.0,
                };
                *x = if i == j { c } else { 0.0 } + (1.0 - c) * k[i] * k[j] + s * skew;
            }
        }
        m
    }

    /// A small deterministic generator (SplitMix64), so the randomized checks repeat exactly.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next()
        }
        fn point(&mut self, r: f64) -> Point {
            [self.range(-r, r), self.range(-r, r), self.range(-r, r)]
        }
    }

    #[test]
    fn volumes_and_centroids_of_hulls() {
        let tetra = Solid::hull(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
        assert!((tetra.volume() - 1.0 / 6.0).abs() < 1e-12);
        let c = tetra.centroid();
        assert!(c.iter().all(|x| (x - 0.25).abs() < 1e-12), "{c:?}");

        // Interior and repeated points change nothing; an octahedron of radius 1 has volume 4/3.
        let mut ps = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
        ps.extend([[0.0, 0.0, -1.0], [0.1, 0.2, 0.1], [0.0, 0.0, 1.0], [0.3, -0.3, 0.2]]);
        let octa = Solid::hull(ps).unwrap();
        assert!((octa.volume() - 4.0 / 3.0).abs() < 1e-12);
        assert!(norm(octa.centroid()) < 1e-12);

        // Lower-dimensional hulls: no volume, and a centroid of their area or length.
        let square =
            Solid::hull(vec![[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 2.0, 2.0], [0.0, 2.0, 2.0], [1.0, 1.0, 2.0]]);
        let square = square.unwrap();
        assert_eq!(square.volume(), 0.0);
        assert!(norm(sub(square.centroid(), [1.0, 1.0, 2.0])) < 1e-12);
        let stick = Solid::hull(vec![[0.0; 3], [3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]).unwrap();
        assert!(norm(sub(stick.centroid(), [1.5, 1.5, 1.5])) < 1e-12);

        // A rotated, sheared box keeps |det| of the map times its volume.
        let mut rng = Rng(7);
        for _ in 0..20 {
            let m = mat_mul(
                &rotation(rng.point(1.0), rng.range(0.0, 6.0)),
                &[[2.0, 0.7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],
            );
            let corners = cube(0.5, [0.0; 3]);
            let Kind::Hull(ps) = &corners.0 else { unreachable!() };
            let moved = Solid::hull(ps.iter().map(|&p| mat_vec(&m, p)).collect()).unwrap();
            assert!((moved.volume() - det(&m).abs()).abs() < 1e-9, "{}", moved.volume());
        }
    }

    #[test]
    fn ball_to_box_distance_is_the_closed_form() {
        // Ball-versus-box: |c − clamp_box(c)| − r, for boxes long and thin and turned anyhow.
        let mut rng = Rng(11);
        for _ in 0..500 {
            let half = [rng.range(0.01, 50.0), rng.range(0.01, 2.0), rng.range(0.01, 2.0)];
            let rot = rotation(rng.point(1.0), rng.range(0.0, 6.3));
            let at = rng.point(5.0);
            let mut ps = Vec::new();
            for sx in [-1.0, 1.0] {
                for sy in [-1.0, 1.0] {
                    for sz in [-1.0, 1.0] {
                        ps.push(add(at, mat_vec(&rot, [sx * half[0], sy * half[1], sz * half[2]])));
                    }
                }
            }
            let bx = Solid::hull(ps).unwrap();
            let (r, c) = (rng.range(0.01, 10.0), add(at, rng.point(60.0)));
            let local = mat_vec(&transpose(&rot), sub(c, at));
            let clamped = [0, 1, 2].map(|i| local[i].clamp(-half[i], half[i]));
            let exact = (norm(sub(local, clamped)) - r).max(0.0);
            let b = ball(r, c);
            for d in [bx.distance(&b), b.distance(&bx)] {
                assert!((d - exact).abs() <= 1e-9 * (1.0 + exact), "{d} vs {exact}");
            }
        }
    }

    /// GJK's answer, certified: its closest points are that far apart, and the slab between
    /// them, across the line joining them, separates the two solids.
    fn certify(a: &Solid, b: &Solid, rel: f64) {
        let d = a.distance(b);
        match a.closest_points(b) {
            None => assert_eq!(d, 0.0),
            Some((pa, pb)) => {
                let n = unit(sub(pb, pa));
                assert!((norm(sub(pb, pa)) - d).abs() <= rel * (1.0 + d), "witnesses {pa:?} {pb:?} vs {d}");
                // Lower bound by duality: how far apart the solids are along n.
                let slab = -b.reach(neg(n)) - a.reach(n);
                assert!(slab >= d - rel * (1.0 + d), "slab {slab} below {d}");
                assert!(a.contains(&Solid::hull(vec![pa]).unwrap(), rel * (1.0 + d)));
                assert!(b.contains(&Solid::hull(vec![pb]).unwrap(), rel * (1.0 + d)));
            }
        }
    }

    #[test]
    fn gjk_distances_are_certified() {
        let mut rng = Rng(3);
        for k in 0..400 {
            let cloud = |rng: &mut Rng, n: usize, at: Point| {
                let s = rng.range(0.1, 3.0);
                Solid::hull((0..n).map(|_| add(at, rng.point(s))).collect()).unwrap()
            };
            let a = cloud(&mut rng, 4 + k % 20, [0.0; 3]);
            let at = rng.point(6.0);
            let b = match k % 3 {
                0 => cloud(&mut rng, 4 + k % 13, at),
                1 => ball(rng.range(0.1, 2.0), at),
                _ => {
                    let m = mat_mul(
                        &rotation(rng.point(1.0), rng.range(0.0, 6.0)),
                        &[[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.2]],
                    );
                    Solid::ellipsoid(at, m).unwrap()
                }
            };
            certify(&a, &b, 1e-7);
            certify(&b, &a, 1e-7);
        }
    }

    #[test]
    fn eccentric_ellipsoids_converge() {
        // Needles and pancakes (axis ratios up to 10⁴) against boxes and each other.
        let mut rng = Rng(13);
        for k in 0..300 {
            let shape = |rng: &mut Rng, at: Point| {
                let long = 10f64.powf(rng.range(0.0, 2.0));
                let short = 10f64.powf(rng.range(-2.0, 0.0));
                let axes = mat_mul(
                    &rotation(rng.point(1.0), rng.range(0.0, 6.3)),
                    &[[long, 0.0, 0.0], [0.0, short, 0.0], [0.0, 0.0, if k % 2 == 0 { short } else { long }]],
                );
                Solid::ellipsoid(at, axes).unwrap()
            };
            let a = shape(&mut rng, [0.0; 3]);
            let at = rng.point(30.0);
            let b = if k % 3 == 0 { cube(rng.range(0.1, 5.0), at) } else { shape(&mut rng, at) };
            certify(&a, &b, 1e-6);
            certify(&b, &a, 1e-6);
        }
    }

    #[test]
    fn random_hulls_have_supporting_facets() {
        // Every facet holds all the points and touches at least three of them, and the volume
        // scales with the determinant of a linear map.
        let mut rng = Rng(17);
        for k in 0..300 {
            let n = 4 + k % 40;
            let mut ps: Vec<Point> = (0..n).map(|_| rng.point(2.0)).collect();
            if k % 4 == 0 {
                // Duplicates and points on the facets of a box.
                ps.extend(ps.clone().into_iter().take(3));
                ps.extend((0..10).map(|_| [1.0, rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)]));
            }
            let size = 4.0;
            let hull = polytope(&ps);
            for &(nrm, d) in &hull.planes {
                assert!((norm(nrm) - 1.0).abs() < 1e-12);
                let reach = ps.iter().map(|&p| dot(nrm, p)).fold(f64::NEG_INFINITY, f64::max);
                assert!((reach - d).abs() <= 1e-9 * size, "a facet that does not support: {reach} vs {d}");
                let touching = ps.iter().filter(|&&p| (dot(nrm, p) - d).abs() <= 1e-9 * size).count();
                assert!(touching >= 3, "a facet touching {touching} points");
            }
            let m = mat_mul(
                &rotation(rng.point(1.0), rng.range(0.0, 6.0)),
                &[[1.5, 0.3, 0.0], [0.0, 0.7, -0.2], [0.1, 0.0, 2.0]],
            );
            let moved = polytope(&ps.iter().map(|&p| add(mat_vec(&m, p), [3.0, -1.0, 2.0])).collect::<Vec<_>>());
            assert!(
                (moved.volume - hull.volume * det(&m).abs()).abs() <= 1e-9 * moved.volume,
                "{} vs {}",
                moved.volume,
                hull.volume
            );
            let shifted = add(mat_vec(&m, hull.centroid), [3.0, -1.0, 2.0]);
            assert!(norm(sub(moved.centroid, shifted)) <= 1e-9 * size, "the centroid moves with the map");
        }
    }

    #[test]
    fn nearly_parallel_faces_converge() {
        // Two slabs a hair apart and a hair off parallel: alternating projection crawls here.
        for angle in [1e-2, 1e-4, 1e-6] {
            let slab = |at: Point, m: Matrix| {
                let mut ps = Vec::new();
                for x in [-50.0, 50.0] {
                    for y in [-50.0, 50.0] {
                        for z in [-0.5, 0.5] {
                            ps.push(add(at, mat_vec(&m, [x, y, z])));
                        }
                    }
                }
                Solid::hull(ps).unwrap()
            };
            let a = slab([0.0; 3], IDENTITY);
            let b = slab([0.0, 0.0, 1.0 + 0.01 + 50.0 * angle], rotation([1.0, 0.0, 0.0], angle));
            certify(&a, &b, 1e-9);
            let expected = 0.01 + 50.0 * angle - 50.0 * angle.sin() * 1.0 - 0.5 * (angle.cos() - 1.0);
            assert!((a.distance(&b) - expected).abs() < 1e-9, "{angle}: {} vs {expected}", a.distance(&b));
        }
    }

    #[test]
    fn containment_is_exact() {
        let tetra = Solid::hull(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).unwrap();
        assert!(tetra.contains(&cube(0.05, [0.1, 0.1, 0.1]), 1e-9));
        assert!(!tetra.contains(&cube(0.05, [0.7, 0.7, 0.7]), 1e-9), "inside its bounding box only");
        assert!(tetra.contains(&ball(0.1, [0.2, 0.2, 0.2]), 1e-9));
        // The inscribed sphere of this tetrahedron has radius 1/(3+√3) at (r, r, r).
        let r = 1.0 / (3.0 + 3f64.sqrt());
        assert!(tetra.contains(&ball(r, [r, r, r]), 1e-9));
        assert!(!tetra.contains(&ball(r * 1.001, [r, r, r]), 1e-9));

        // A ball holds a cube only if it holds its corners: |(1,1,1)|·h ≤ R.
        let big = ball(1.0, [0.0; 3]);
        assert!(big.contains(&cube(0.57, [0.0; 3]), 1e-9));
        assert!(!big.contains(&cube(0.58, [0.0; 3]), 1e-9));

        // Ellipsoid in ellipsoid, against the closed form for nested balls and an inscribed
        // ball touching an ellipsoid at the ends of its short axis.
        assert!(big.contains(&ball(0.4, [0.59, 0.0, 0.0]), 1e-9));
        assert!(!big.contains(&ball(0.4, [0.61, 0.0, 0.0]), 1e-9));
        let rot = rotation([1.0, 2.0, 3.0], 0.7);
        let egg =
            Solid::ellipsoid([1.0, 2.0, 3.0], mat_mul(&rot, &[[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]));
        let egg = egg.unwrap();
        assert!(egg.contains(&ball(0.999, [1.0, 2.0, 3.0]), 1e-9));
        assert!(!egg.contains(&ball(1.001, [1.0, 2.0, 3.0]), 1e-9));
        // Small turned ellipsoids in and around it, against dense samples of their surfaces:
        // when one fits, every sample is inside; when it does not, some sample is (nearly) out.
        let mut rng = Rng(5);
        for _ in 0..200 {
            let c =
                add([1.0, 2.0, 3.0], mat_vec(&rot, [rng.range(-3.0, 3.0), rng.range(-1.0, 1.0), rng.range(-0.5, 0.5)]));
            let small = mat_mul(
                &rotation(rng.point(1.0), rng.range(0.0, 6.0)),
                &[[0.6, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.2]],
            );
            let inner = Solid::ellipsoid(c, small).unwrap();
            let fits = egg.contains(&inner, 1e-9);
            // Sample the inner surface densely; every point must be inside when it fits.
            let mut worst: f64 = 0.0;
            let (inv, _) = pseudo_inverse(&mat_mul(&rot, &[[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]));
            for i in 0..60 {
                for j in 0..30 {
                    let (t, p) =
                        (i as f64 / 60.0 * std::f64::consts::TAU, (j as f64 + 0.5) / 30.0 * std::f64::consts::PI);
                    let u = [p.sin() * t.cos(), p.sin() * t.sin(), p.cos()];
                    let x = add(c, mat_vec(&small, u));
                    worst = worst.max(norm(mat_vec(&inv, sub(x, [1.0, 2.0, 3.0]))));
                }
            }
            if fits {
                assert!(worst <= 1.0 + 1e-9, "said it fits, but a point reaches {worst}");
            } else {
                assert!(worst > 1.0 - 2e-3, "said it does not fit, but sampling reaches only {worst}");
            }
        }

        // A flat (singular) ellipsoid holds only what lies in its plane.
        let disk = Solid::ellipsoid([0.0; 3], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]).unwrap();
        assert!(disk.contains(&Solid::hull(vec![[0.5, 0.5, 0.0]]).unwrap(), 1e-9));
        assert!(!disk.contains(&Solid::hull(vec![[0.5, 0.5, 0.01]]).unwrap(), 1e-9));
        assert!(!disk.contains(&ball(0.1, [0.0; 3]), 1e-9));
        let small_disk = Solid::ellipsoid([0.2, 0.0, 0.0], [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]]);
        assert!(disk.contains(&small_disk.unwrap(), 1e-9));
    }

    #[test]
    fn flat_hulls_have_two_sided_facets() {
        let square = Solid::hull(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]).unwrap();
        assert!(square.contains(&Solid::hull(vec![[0.5, 0.5, 0.0], [0.2, 0.9, 0.0]]).unwrap(), 1e-9));
        assert!(!square.contains(&Solid::hull(vec![[0.5, 0.5, 1e-3]]).unwrap(), 1e-9));
        assert!(!square.contains(&Solid::hull(vec![[1.5, 0.5, 0.0]]).unwrap(), 1e-9));
        assert!(!square.contains(&ball(0.1, [0.5, 0.5, 0.0]), 1e-9));
        let point = Solid::hull(vec![[1.0, 2.0, 3.0]]).unwrap();
        assert!(point.contains(&point, 0.0));
        assert!((point.distance(&square) - 10f64.sqrt()).abs() < 1e-12, "to the corner (1, 1, 0)");
    }
}
