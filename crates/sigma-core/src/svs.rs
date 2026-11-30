//! A spatial scene and its relations, in the manner of Soar's Spatial Visual System (SVS).
//!
//! Soar's SVS keeps a *scene graph* beside working memory: objects with a position, rotation,
//! scale and convex shape, nested in groups. Its *filters* compute spatial relations and
//! measures over the scene (intersection, containment, distance, closest, volume, …), and the
//! agent can imagine a changed scene and look at it before acting. This module does the same:
//!
//! * [`Scene`] is the graph. It is built in code or from SVS's scene-graph edit language
//!   ([`Scene::apply_sgel`]): `a NAME PARENT [v x y z …] [b R] [p x y z] [r x y z] [s x y z]`
//!   adds a node (vertices of a convex shape, or a ball of radius R; position, rotation in
//!   radians about x, y and z, and scale), `c NAME …` changes one, `d NAME` deletes one, and
//!   `t NAME TAG VALUE` tags one.
//! * The filters are methods: [`Scene::intersect`] (separating-axis test on oriented boxes and
//!   exact spheres), [`Scene::contain`], [`Scene::distance`] (between centroids or between hulls),
//!   [`Scene::closest`] / [`Scene::farthest`], [`Scene::axis_distance`], [`Scene::volume`],
//!   [`Scene::larger`] / [`Scene::largest`] / [`Scene::smallest`], and the qualitative relations
//!   `on_top`, `above`, `below`, `left_of`, `right_of`, `in_front_of` and `behind` that Rosie's
//!   language of space uses. A convex shape is bounded by the oriented box of its vertices, so
//!   hull distances and intersections are exact for boxes and balls and conservative otherwise.
//! * Imagery: a scene is a value. [`Scene::moved`] gives an imagined copy with a node moved, and
//!   [`Scene::collisions`] what a node would then intersect, as SVS's imagined scenes do.
//! * Working memory: [`Scene::program`] declares the relations as predicates over the scene's
//!   objects (`OnTop(cup,table)`, `Intersect(a,b)`, `Near(a,b)`, …), so skills can condition on
//!   them, and [`SigmaEngine::perceive_scene`] puts the relations that hold into working memory
//!   (and the ones that do not as false).

use crate::program::{PredicateDef, Program, Skill, TypeDef};
use crate::{NodeIdentity, PredicateRole, SigmaEngine};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type Vec3 = [f32; 3];

/// Tolerance for touching (`on_top`) and for axis relations, as a fraction of the smaller size.
pub const TOUCH: f32 = 0.05;
/// Hull distance under which two objects are `Near`.
pub const NEAR: f32 = 0.5;
/// Name of the scene graph's root node.
pub const WORLD: &str = "world";

/// The shape of a node, in its own coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Shape {
    /// A group or a point: no extent.
    Group,
    /// A convex hull given by its vertices.
    Convex(Vec<Vec3>),
    /// A ball.
    Ball(f32),
}

/// One node of the scene graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub parent: Option<String>,
    pub position: Vec3,
    /// Rotation about x, then y, then z (radians).
    pub rotation: Vec3,
    pub scale: Vec3,
    pub shape: Shape,
    pub tags: BTreeMap<String, String>,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            parent: None,
            position: [0.0; 3],
            rotation: [0.0; 3],
            scale: [1.0; 3],
            shape: Shape::Group,
            tags: BTreeMap::new(),
        }
    }
}

/// How distances between objects are measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistanceType {
    Centroid,
    Hull,
}

/// A scene graph (see the module docs).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub nodes: BTreeMap<String, Node>,
}

type Mat3 = [[f32; 3]; 3];

fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

fn mat_vec(a: &Mat3, v: Vec3) -> Vec3 {
    [0, 1, 2].map(|i| (0..3).map(|k| a[i][k] * v[k]).sum())
}

fn rotation(r: Vec3) -> Mat3 {
    let (sx, cx) = r[0].sin_cos();
    let (sy, cy) = r[1].sin_cos();
    let (sz, cz) = r[2].sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    mat_mul(&rz, &mat_mul(&ry, &rx))
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

/// A node placed in the world: an oriented box (or a ball).
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    pub center: Vec3,
    /// Unit axes of the box (columns of the world rotation).
    pub axes: [Vec3; 3],
    /// Half extents along `axes` (zero for a group or point).
    pub half: Vec3,
    /// A ball's world radius.
    pub radius: Option<f32>,
}

impl Placed {
    /// The axis-aligned bounds `(min, max)`.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        if let Some(r) = self.radius {
            return (self.center.map(|c| c - r), self.center.map(|c| c + r));
        }
        let ext: Vec3 = [0, 1, 2].map(|i| (0..3).map(|k| (self.axes[k][i] * self.half[k]).abs()).sum());
        ([0, 1, 2].map(|i| self.center[i] - ext[i]), [0, 1, 2].map(|i| self.center[i] + ext[i]))
    }

    pub fn volume(&self) -> f32 {
        match self.radius {
            Some(r) => 4.0 / 3.0 * std::f32::consts::PI * r * r * r,
            None => 8.0 * self.half[0] * self.half[1] * self.half[2],
        }
    }

    /// The point of the shape closest to `p`.
    fn closest_point(&self, p: Vec3) -> Vec3 {
        if let Some(r) = self.radius {
            let d = sub(p, self.center);
            let n = norm(d);
            if n <= r {
                return p;
            }
            return [0, 1, 2].map(|i| self.center[i] + d[i] / n * r);
        }
        let d = sub(p, self.center);
        let mut q = self.center;
        for k in 0..3 {
            let t = dot(d, self.axes[k]).clamp(-self.half[k], self.half[k]);
            for (i, qi) in q.iter_mut().enumerate() {
                *qi += t * self.axes[k][i];
            }
        }
        q
    }

    /// Radius of the box's projection on `axis`.
    fn projection(&self, axis: Vec3) -> f32 {
        match self.radius {
            Some(r) => r * norm(axis),
            None => (0..3).map(|k| self.half[k] * dot(self.axes[k], axis).abs()).sum(),
        }
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces a node (its parent must exist; `None` or [`WORLD`] is the root).
    pub fn add(&mut self, name: &str, node: Node) -> Result<(), String> {
        if name == WORLD || name.is_empty() || name.contains(['(', ')', ',']) {
            return Err(format!("invalid node name `{name}`"));
        }
        if let Some(p) = node.parent.as_deref().filter(|p| *p != WORLD) {
            if !self.nodes.contains_key(p) {
                return Err(format!("unknown parent `{p}`"));
            }
            if p == name || self.ancestors(p).iter().any(|a| a == name) {
                return Err("a node cannot be its own ancestor".into());
            }
        }
        self.nodes.insert(name.into(), node);
        Ok(())
    }

    /// Deletes a node and everything under it.
    pub fn delete(&mut self, name: &str) -> bool {
        let under: Vec<String> =
            self.nodes.keys().filter(|n| self.ancestors(n).iter().any(|a| a == name)).cloned().collect();
        for n in under {
            self.nodes.remove(&n);
        }
        self.nodes.remove(name).is_some()
    }

    fn ancestors(&self, name: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = self.nodes.get(name).and_then(|n| n.parent.clone());
        while let Some(p) = cur.filter(|p| p != WORLD) {
            if out.contains(&p) {
                break;
            }
            cur = self.nodes.get(&p).and_then(|n| n.parent.clone());
            out.push(p);
        }
        out
    }

    /// The objects: nodes with a shape (not groups), in name order.
    pub fn objects(&self) -> Vec<&str> {
        self.nodes.iter().filter(|(_, n)| n.shape != Shape::Group).map(|(k, _)| k.as_str()).collect()
    }

    /// World rotation, per-axis scale and translation of a node.
    fn world(&self, name: &str) -> Option<(Mat3, Vec3, Vec3)> {
        let n = self.nodes.get(name)?;
        let local = rotation(n.rotation);
        let parent = n.parent.as_deref().filter(|p| *p != WORLD);
        let (pr, ps, pt) = match parent {
            Some(p) => self.world(p)?,
            None => ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [1.0; 3], [0.0; 3]),
        };
        let scaled = [0, 1, 2].map(|i| n.position[i] * ps[i]);
        let t = mat_vec(&pr, scaled);
        Some((mat_mul(&pr, &local), [0, 1, 2].map(|i| ps[i] * n.scale[i]), [0, 1, 2].map(|i| pt[i] + t[i])))
    }

    /// A node placed in the world (SVS's `node_position`, `node_rotation`, `node_scale` and
    /// `node_bbox` read from it). A group is placed over the bounds of everything under it.
    pub fn placed(&self, name: &str) -> Option<Placed> {
        let n = self.nodes.get(name)?;
        let (r, s, t) = self.world(name)?;
        let axes = [0, 1, 2].map(|k| [r[0][k], r[1][k], r[2][k]]);
        match &n.shape {
            Shape::Ball(radius) => Some(Placed {
                center: t,
                axes,
                half: [*radius; 3],
                radius: Some(radius * s.iter().fold(0.0f32, |m, x| m.max(x.abs()))),
            }),
            Shape::Convex(vs) if !vs.is_empty() => {
                let lo = [0, 1, 2].map(|i| vs.iter().map(|v| v[i]).fold(f32::INFINITY, f32::min));
                let hi = [0, 1, 2].map(|i| vs.iter().map(|v| v[i]).fold(f32::NEG_INFINITY, f32::max));
                let mid = [0, 1, 2].map(|i| (lo[i] + hi[i]) / 2.0 * s[i]);
                let off = mat_vec(&r, mid);
                Some(Placed {
                    center: [0, 1, 2].map(|i| t[i] + off[i]),
                    axes,
                    half: [0, 1, 2].map(|i| ((hi[i] - lo[i]) / 2.0 * s[i]).abs()),
                    radius: None,
                })
            }
            _ => {
                // A group: the bounds of its descendants, or a point.
                let kids: Vec<Placed> = self
                    .nodes
                    .keys()
                    .filter(|k| self.ancestors(k).iter().any(|a| a == name))
                    .filter(|k| self.nodes[*k].shape != Shape::Group)
                    .filter_map(|k| self.placed(k))
                    .collect();
                if kids.is_empty() {
                    return Some(Placed {
                        center: t,
                        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        half: [0.0; 3],
                        radius: None,
                    });
                }
                let (lo, hi) = kids
                    .iter()
                    .map(Placed::bounds)
                    .fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), (a, b)| {
                        ([0, 1, 2].map(|i| lo[i].min(a[i])), [0, 1, 2].map(|i| hi[i].max(b[i])))
                    });
                Some(Placed {
                    center: [0, 1, 2].map(|i| (lo[i] + hi[i]) / 2.0),
                    axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    half: [0, 1, 2].map(|i| (hi[i] - lo[i]) / 2.0),
                    radius: None,
                })
            }
        }
    }

    /// World position of a node.
    pub fn position(&self, name: &str) -> Option<Vec3> {
        self.world(name).map(|w| w.2)
    }

    /// Axis-aligned world bounds `(min, max)` of a node (SVS's `node_bbox`).
    pub fn bbox(&self, name: &str) -> Option<(Vec3, Vec3)> {
        self.placed(name).map(|p| p.bounds())
    }

    pub fn volume(&self, name: &str) -> Option<f32> {
        self.placed(name).map(|p| p.volume())
    }

    /// Whether two objects overlap (separating-axis test; exact for boxes and balls).
    pub fn intersect(&self, a: &str, b: &str) -> Option<bool> {
        let (pa, pb) = (self.placed(a)?, self.placed(b)?);
        if pa.radius.is_some() || pb.radius.is_some() {
            return Some(self.hull_distance(&pa, &pb) <= 1e-5);
        }
        let d = sub(pb.center, pa.center);
        let mut axes: Vec<Vec3> = pa.axes.to_vec();
        axes.extend(pb.axes);
        for i in 0..3 {
            for j in 0..3 {
                let c = cross(pa.axes[i], pb.axes[j]);
                if norm(c) > 1e-6 {
                    axes.push(c);
                }
            }
        }
        Some(axes.into_iter().all(|ax| dot(d, ax).abs() <= pa.projection(ax) + pb.projection(ax) + 1e-6))
    }

    /// Whether `a` contains `b` (b's bounds inside a's).
    pub fn contain(&self, a: &str, b: &str) -> Option<bool> {
        let ((alo, ahi), (blo, bhi)) = (self.bbox(a)?, self.bbox(b)?);
        Some((0..3).all(|i| alo[i] <= blo[i] + 1e-6 && bhi[i] <= ahi[i] + 1e-6))
    }

    fn hull_distance(&self, a: &Placed, b: &Placed) -> f32 {
        // Alternating closest points between two convex shapes converge to their distance.
        let mut p = a.center;
        let mut q = b.closest_point(p);
        for _ in 0..32 {
            let p2 = a.closest_point(q);
            let q2 = b.closest_point(p2);
            let done = norm(sub(p2, p)) < 1e-6 && norm(sub(q2, q)) < 1e-6;
            (p, q) = (p2, q2);
            if done {
                break;
            }
        }
        norm(sub(q, p))
    }

    /// Distance between two objects: between centroids, or between their hulls (0 when they
    /// touch or overlap).
    pub fn distance(&self, a: &str, b: &str, kind: DistanceType) -> Option<f32> {
        let (pa, pb) = (self.placed(a)?, self.placed(b)?);
        Some(match kind {
            DistanceType::Centroid => norm(sub(pa.center, pb.center)),
            DistanceType::Hull => {
                if self.intersect(a, b)? {
                    0.0
                } else {
                    self.hull_distance(&pa, &pb)
                }
            }
        })
    }

    /// Signed gap between two objects' bounds along one axis (0 x, 1 y, 2 z): positive when
    /// they are apart, 0 when their projections overlap.
    pub fn axis_distance(&self, a: &str, b: &str, axis: usize) -> Option<f32> {
        let ((alo, ahi), (blo, bhi)) = (self.bbox(a)?, self.bbox(b)?);
        let i = axis.min(2);
        Some((blo[i] - ahi[i]).max(alo[i] - bhi[i]).max(0.0))
    }

    /// The object among `others` closest to `a`.
    pub fn closest<'s>(&self, a: &str, others: &[&'s str], kind: DistanceType) -> Option<&'s str> {
        others
            .iter()
            .filter(|o| **o != a)
            .filter_map(|o| Some((*o, self.distance(a, o, kind)?)))
            .min_by(|x, y| x.1.total_cmp(&y.1))
            .map(|x| x.0)
    }

    /// The object among `others` farthest from `a`.
    pub fn farthest<'s>(&self, a: &str, others: &[&'s str], kind: DistanceType) -> Option<&'s str> {
        others
            .iter()
            .filter(|o| **o != a)
            .filter_map(|o| Some((*o, self.distance(a, o, kind)?)))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .map(|x| x.0)
    }

    pub fn larger(&self, a: &str, b: &str) -> Option<bool> {
        Some(self.volume(a)? > self.volume(b)?)
    }

    pub fn largest<'s>(&self, among: &[&'s str]) -> Option<&'s str> {
        among.iter().filter_map(|o| Some((*o, self.volume(o)?))).max_by(|x, y| x.1.total_cmp(&y.1)).map(|x| x.0)
    }

    pub fn smallest<'s>(&self, among: &[&'s str]) -> Option<&'s str> {
        among.iter().filter_map(|o| Some((*o, self.volume(o)?))).min_by(|x, y| x.1.total_cmp(&y.1)).map(|x| x.0)
    }

    fn tolerance(&self, a: &str, b: &str) -> Option<f32> {
        let size = |n: &str| {
            let (lo, hi) = self.bbox(n)?;
            Some((0..3).map(|i| hi[i] - lo[i]).fold(f32::INFINITY, f32::min))
        };
        Some((TOUCH * size(a)?.min(size(b)?)).max(1e-3))
    }

    /// Whether `a` rests on `b`: its bottom at b's top, and overlapping it from above.
    pub fn on_top(&self, a: &str, b: &str) -> Option<bool> {
        let ((alo, ahi), (blo, bhi)) = (self.bbox(a)?, self.bbox(b)?);
        let tol = self.tolerance(a, b)?;
        let overlap = (0..2).all(|i| alo[i] < bhi[i] - 1e-6 && blo[i] < ahi[i] - 1e-6);
        Some(overlap && (alo[2] - bhi[2]).abs() <= tol)
    }

    /// `a` is entirely beyond `b` along `axis`, in direction `sign`.
    fn beyond(&self, a: &str, b: &str, axis: usize, sign: f32) -> Option<bool> {
        let ((alo, ahi), (blo, bhi)) = (self.bbox(a)?, self.bbox(b)?);
        let tol = self.tolerance(a, b)?;
        Some(if sign > 0.0 { alo[axis] >= bhi[axis] - tol } else { ahi[axis] <= blo[axis] + tol })
    }

    pub fn above(&self, a: &str, b: &str) -> Option<bool> {
        self.beyond(a, b, 2, 1.0)
    }
    pub fn below(&self, a: &str, b: &str) -> Option<bool> {
        self.beyond(a, b, 2, -1.0)
    }
    /// Smaller x.
    pub fn left_of(&self, a: &str, b: &str) -> Option<bool> {
        self.beyond(a, b, 0, -1.0)
    }
    pub fn right_of(&self, a: &str, b: &str) -> Option<bool> {
        self.beyond(a, b, 0, 1.0)
    }
    /// Smaller y (toward the viewer).
    pub fn in_front_of(&self, a: &str, b: &str) -> Option<bool> {
        self.beyond(a, b, 1, -1.0)
    }
    pub fn behind(&self, a: &str, b: &str) -> Option<bool> {
        self.beyond(a, b, 1, 1.0)
    }

    /// An imagined copy with `name` moved by `delta` (SVS imagery).
    pub fn moved(&self, name: &str, delta: Vec3) -> Option<Scene> {
        let mut s = self.clone();
        let n = s.nodes.get_mut(name)?;
        for (p, d) in n.position.iter_mut().zip(delta) {
            *p += d;
        }
        Some(s)
    }

    /// The objects `name` intersects (not counting its own parts).
    pub fn collisions(&self, name: &str) -> Vec<String> {
        let own: Vec<String> =
            self.nodes.keys().filter(|k| self.ancestors(k).iter().any(|a| a == name)).cloned().collect();
        self.objects()
            .into_iter()
            .filter(|o| *o != name && !own.iter().any(|x| x == o) && !self.ancestors(name).iter().any(|a| a == o))
            .filter(|o| self.intersect(name, o) == Some(true))
            .map(String::from)
            .collect()
    }

    /// Applies SVS scene-graph edit commands, one per line (see the module docs).
    pub fn apply_sgel(&mut self, text: &str) -> Result<(), String> {
        for (k, line) in text.lines().enumerate() {
            let words: Vec<&str> = line.split_whitespace().collect();
            let Some((&cmd, rest)) = words.split_first() else { continue };
            let at = |e: String| format!("line {}: {e}", k + 1);
            match cmd {
                "a" => {
                    let [name, parent, props @ ..] = rest else { return Err(at("usage: a NAME PARENT …".into())) };
                    let mut node = Node { parent: Some(parent.to_string()), ..Node::default() };
                    apply_props(&mut node, props).map_err(at)?;
                    self.add(name, node).map_err(at)?;
                }
                "c" => {
                    let [name, props @ ..] = rest else { return Err(at("usage: c NAME …".into())) };
                    let mut node =
                        self.nodes.get(*name).cloned().ok_or_else(|| at(format!("unknown node `{name}`")))?;
                    apply_props(&mut node, props).map_err(at)?;
                    self.nodes.insert(name.to_string(), node);
                }
                "d" => {
                    let [name] = rest else { return Err(at("usage: d NAME".into())) };
                    if !self.delete(name) {
                        return Err(at(format!("unknown node `{name}`")));
                    }
                }
                "t" => {
                    let [name, tag, value] = rest else { return Err(at("usage: t NAME TAG VALUE".into())) };
                    let node = self.nodes.get_mut(*name).ok_or_else(|| at(format!("unknown node `{name}`")))?;
                    node.tags.insert(tag.to_string(), value.to_string());
                }
                other => return Err(at(format!("unknown command `{other}`"))),
            }
        }
        Ok(())
    }

    /// The scene's relations, as `(relation, a, b, holds)` over every ordered pair of objects.
    pub fn relations(&self) -> Vec<(&'static str, String, String, bool)> {
        let objects = self.objects();
        let mut out = Vec::new();
        for a in &objects {
            for b in objects.iter().filter(|b| *b != a) {
                for &(rel, f) in RELATIONS {
                    if let Some(holds) = f(self, a, b) {
                        out.push((rel, a.to_string(), b.to_string(), holds));
                    }
                }
            }
        }
        out
    }

    /// The relations as predicates over the scene's objects, for skills to condition on. The
    /// object type is `type_name`; the scene must hold at least two objects.
    pub fn program(&self, type_name: &str) -> Program {
        let objects = self.objects();
        Program {
            types: vec![TypeDef::symbolic(type_name, &objects)],
            predicates: RELATIONS
                .iter()
                .map(|(rel, _)| PredicateDef {
                    name: rel.to_string(),
                    role: PredicateRole::Context,
                    args: vec![type_name.into(), type_name.into()],
                    value_type: None,
                })
                .collect(),
            conditionals: Vec::new(),
        }
    }
}

type Relation = fn(&Scene, &str, &str) -> Option<bool>;

/// The relations put into working memory, by predicate name.
pub const RELATIONS: &[(&str, Relation)] = &[
    ("Intersect", Scene::intersect),
    ("Contain", Scene::contain),
    ("OnTop", Scene::on_top),
    ("Above", Scene::above),
    ("Below", Scene::below),
    ("LeftOf", Scene::left_of),
    ("RightOf", Scene::right_of),
    ("InFrontOf", Scene::in_front_of),
    ("Behind", Scene::behind),
    ("Near", |s, a, b| s.distance(a, b, DistanceType::Hull).map(|d| d <= NEAR)),
    ("Larger", Scene::larger),
];

fn numbers(props: &[&str], i: usize, n: usize) -> Result<Vec<f32>, String> {
    props
        .get(i + 1..i + 1 + n)
        .ok_or("missing numbers")?
        .iter()
        .map(|x| {
            x.parse::<f32>().map_err(|_| format!("not a number: `{x}`")).and_then(|v| {
                if v.is_finite() {
                    Ok(v)
                } else {
                    Err("not finite".into())
                }
            })
        })
        .collect()
}

fn apply_props(node: &mut Node, props: &[&str]) -> Result<(), String> {
    let mut i = 0;
    while i < props.len() {
        match props[i] {
            "p" | "r" | "s" => {
                let v = numbers(props, i, 3)?;
                let v = [v[0], v[1], v[2]];
                match props[i] {
                    "p" => node.position = v,
                    "r" => node.rotation = v,
                    _ => node.scale = v,
                }
                i += 4;
            }
            "b" => {
                let r = numbers(props, i, 1)?[0];
                if r <= 0.0 {
                    return Err("a ball's radius must be positive".into());
                }
                node.shape = Shape::Ball(r);
                i += 2;
            }
            "v" => {
                let mut vs = Vec::new();
                i += 1;
                while i < props.len() && props[i].parse::<f32>().is_ok() {
                    let v = numbers(props, i - 1, 3)?;
                    vs.push([v[0], v[1], v[2]]);
                    i += 3;
                }
                if vs.is_empty() {
                    return Err("no vertices".into());
                }
                node.shape = Shape::Convex(vs);
            }
            other => return Err(format!("unknown property `{other}`")),
        }
    }
    Ok(())
}

/// A box of size `x × y × z` centred at its origin, as SVS vertices.
pub fn cuboid(x: f32, y: f32, z: f32) -> Shape {
    let (a, b, c) = (x / 2.0, y / 2.0, z / 2.0);
    let mut vs = Vec::new();
    for sx in [-a, a] {
        for sy in [-b, b] {
            for sz in [-c, c] {
                vs.push([sx, sy, sz]);
            }
        }
    }
    Shape::Convex(vs)
}

impl SigmaEngine {
    /// Compiles the scene's relation predicates (see [`Scene::program`]) as the skill
    /// `svs:<type_name>`, signed by `author`, and perceives the scene. Call it again when objects
    /// are added (new atoms are declared); for moves, [`Self::perceive_scene`] is enough.
    pub fn install_scene(&mut self, scene: &Scene, type_name: &str, author: &NodeIdentity) -> Result<(), &'static str> {
        if scene.objects().len() < 2 {
            return Err("a scene needs two objects for relations");
        }
        let version = self.export_skill(&format!("svs:{type_name}")).map_or(1, |s| s.version + 1);
        let mut skill = Skill::program(&format!("svs:{type_name}"), version, scene.program(type_name));
        author.sign(&mut skill);
        self.compile_skill(skill)?;
        self.perceive_scene(scene);
        Ok(())
    }

    /// Puts the scene's relations into working memory: each declared relation atom between two
    /// of its objects is set to 1 where it holds and 0 where it does not. Atoms that name objects
    /// no longer in the scene are cleared. Returns how many atoms were set.
    pub fn perceive_scene(&mut self, scene: &Scene) -> usize {
        let objects = scene.objects();
        let mut set = 0;
        for (rel, a, b, holds) in scene.relations() {
            let atom = crate::program::atom_name(rel, &[&a, &b]);
            if self.set_evidence(&atom, usize::from(holds)).is_ok() {
                set += 1;
            }
        }
        // Stale relations about objects that left the scene.
        let stale: Vec<String> = self
            .vars
            .iter()
            .map(|n| n.schema.name.clone())
            .filter(|name| {
                RELATIONS.iter().any(|(rel, _)| {
                    name.strip_prefix(rel)
                        .and_then(|r| r.strip_prefix('('))
                        .and_then(|r| r.strip_suffix(')'))
                        .is_some_and(|args| args.split(',').any(|x| !objects.contains(&x)))
                })
            })
            .collect();
        for name in stale {
            self.clear_evidence(&name);
        }
        set
    }
}
