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
//! * Geometry is exact. A node scales, then rotates, then translates inside its parent's frame,
//!   and these maps compose down the tree as full matrices, so a parent stretched along its x
//!   stretches a turned child along that same x (shearing it). A convex node is the hull of its
//!   vertices under its map, and a ball is an ellipsoid (a ball again under a uniform scale):
//!   see [`Solid`]. A group stands for the union of the objects under it, as in SVS.
//! * The filters are methods: [`Scene::intersect`] and [`Scene::distance`] (GJK between the true
//!   shapes; finite and exact for hulls and for balls, whose distance is that of their centre
//!   less the radius), [`Scene::contain`] (exact: the contained shape against each facet of the
//!   container), [`Scene::closest`] / [`Scene::farthest`], [`Scene::axis_distance`],
//!   [`Scene::volume`] (of the hull or ellipsoid itself), [`Scene::larger`] /
//!   [`Scene::largest`] / [`Scene::smallest`], and the qualitative relations `on_top`, `above`,
//!   `below`, `left_of`, `right_of`, `in_front_of` and `behind` that Rosie's language of space
//!   uses. Those compare the shapes' axis-aligned bounds, and opposite ones never hold together:
//!   `above(a, b)` is `below(b, a)`, and rules out `below(a, b)`.
//! * Imagery: a scene is a value. [`Scene::moved`] gives an imagined copy with a node moved, and
//!   [`Scene::collisions`] what a node would then intersect, as SVS's imagined scenes do.
//! * Working memory: [`Scene::program`] declares the relations as predicates over the scene's
//!   objects (`OnTop(cup,table)`, `Intersect(a,b)`, `Near(a,b)`, …), so skills can condition on
//!   them, and [`SigmaEngine::perceive_scene`] puts the relations that hold into working memory
//!   (and the ones that do not as false).
//!
//! A node whose parent is missing, or whose parents loop, has no place in the world: filters
//! on it answer `None`. Such a scene is refused when it is deserialized ([`Scene::validate`]).

mod convex;

use crate::program::{PredicateDef, Program, Skill, TypeDef};
use crate::{NodeIdentity, PredicateRole, SigmaEngine};
use convex::{add, mat_mul, mat_vec, norm, sub, IDENTITY};
pub use convex::{Matrix, Point, Solid};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub type Vec3 = [f32; 3];

/// Tolerance for touching (`on_top`) and for axis relations, as a fraction of the smaller size.
pub const TOUCH: f32 = 0.05;
/// Hull distance under which two objects are `Near`.
pub const NEAR: f32 = 0.5;
/// Name of the scene graph's root node.
pub const WORLD: &str = "world";
/// Contact tolerance, as a fraction of how far the shapes lie from the origin (counted as at
/// least 1): shapes this close touch, and a contained shape may stick out this much. It
/// covers the rounding of `f32` coordinates, not a modelling slack.
pub const PRECISION: f64 = 1e-6;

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
#[serde(try_from = "SceneData")]
pub struct Scene {
    pub nodes: BTreeMap<String, Node>,
}

/// A scene as it arrives, before [`Scene::validate`] lets it in.
#[derive(Deserialize)]
struct SceneData {
    nodes: BTreeMap<String, Node>,
}

impl TryFrom<SceneData> for Scene {
    type Error = String;

    fn try_from(data: SceneData) -> Result<Self, String> {
        let scene = Scene { nodes: data.nodes };
        scene.validate()?;
        Ok(scene)
    }
}

fn f64s(v: Vec3) -> Point {
    v.map(f64::from)
}

fn f32s(p: Point) -> Vec3 {
    p.map(|x| x as f32)
}

/// Rotation about x, then y, then z.
fn rotation(r: Vec3) -> Matrix {
    let [(sx, cx), (sy, cy), (sz, cz)] = f64s(r).map(f64::sin_cos);
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    mat_mul(&rz, &mat_mul(&ry, &rx))
}

fn bounds_of(parts: &[Solid]) -> (Point, Point) {
    parts.iter().map(Solid::bounds).fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), (a, b)| {
        ([0, 1, 2].map(|i| lo[i].min(a[i])), [0, 1, 2].map(|i| hi[i].max(b[i])))
    })
}

/// The contact tolerance between two sets of solids (see [`PRECISION`]).
fn contact(a: &[Solid], b: &[Solid]) -> f64 {
    let (alo, ahi) = bounds_of(a);
    let (blo, bhi) = bounds_of(b);
    PRECISION * [alo, ahi, blo, bhi].iter().flatten().fold(1.0f64, |m, x| m.max(x.abs()))
}

/// What [`Scene::add`] asks of one node, apart from its parent.
fn check_node(name: &str, node: &Node) -> Result<(), String> {
    if name == WORLD || name.is_empty() || name.contains(['(', ')', ',']) {
        return Err(format!("invalid node name `{name}`"));
    }
    let (vertices, radius): (&[Vec3], &[f32]) = match &node.shape {
        Shape::Convex(vs) => (vs, &[]),
        Shape::Ball(r) => (&[], std::slice::from_ref(r)),
        Shape::Group => (&[], &[]),
    };
    let mut numbers =
        node.position.iter().chain(&node.rotation).chain(&node.scale).chain(vertices.iter().flatten()).chain(radius);
    if !numbers.all(|x| x.is_finite()) {
        return Err(format!("node `{name}` has a number that is not finite"));
    }
    if radius.iter().any(|&r| r <= 0.0) {
        return Err("a ball's radius must be positive".into());
    }
    Ok(())
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces a node (its parent must exist; `None` or [`WORLD`] is the root). Its
    /// name must not hold `(`, `)` or `,`, its numbers must be finite and a ball's radius
    /// positive.
    pub fn add(&mut self, name: &str, node: Node) -> Result<(), String> {
        check_node(name, &node)?;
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

    /// Checks the whole graph as [`Scene::add`] checks a node: valid names and numbers, and
    /// parents that exist and never loop. Deserializing a scene runs it. It takes O(n log n)
    /// time however deep the tree, and no recursion.
    pub fn validate(&self) -> Result<(), String> {
        let mut settled: BTreeSet<&str> = BTreeSet::new();
        for (name, node) in &self.nodes {
            check_node(name, node)?;
            // Walk up until the root or a node already known to reach it.
            let mut path: BTreeSet<&str> = BTreeSet::new();
            let mut cur = name.as_str();
            while !settled.contains(cur) {
                if !path.insert(cur) {
                    return Err(format!("node `{cur}` is its own ancestor"));
                }
                match self.nodes[cur].parent.as_deref().filter(|p| *p != WORLD) {
                    None => break,
                    Some(p) if self.nodes.contains_key(p) => cur = p,
                    Some(p) => return Err(format!("node `{cur}` has unknown parent `{p}`")),
                }
            }
            settled.extend(path);
        }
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

    /// The parents of a node, nearest first. A loop ends the walk after one pass round it.
    fn ancestors(&self, name: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = self.nodes.get(name).and_then(|n| n.parent.clone());
        while let Some(p) = cur.filter(|p| p != WORLD && out.len() < self.nodes.len()) {
            cur = self.nodes.get(&p).and_then(|n| n.parent.clone());
            out.push(p);
        }
        out
    }

    /// The objects: nodes with a shape (not groups), in name order.
    pub fn objects(&self) -> Vec<&str> {
        self.nodes.iter().filter(|(_, n)| n.shape != Shape::Group).map(|(k, _)| k.as_str()).collect()
    }

    /// The affine map from a node's own coordinates to the world, `x ↦ m·x + t`. Each node
    /// scales, then rotates, then translates inside its parent's frame (as in SVS), and the maps
    /// compose as full matrices: a parent's scale acts along the parent's axes, whatever the
    /// child's rotation. `None` for an unknown node, or one whose parents are missing or loop;
    /// the walk up the tree is a loop, not a recursion.
    fn world(&self, name: &str) -> Option<(Matrix, Point)> {
        let mut chain = Vec::new();
        let mut node = self.nodes.get(name)?;
        loop {
            if chain.len() == self.nodes.len() {
                return None; // More steps than nodes: the parents loop.
            }
            chain.push(node);
            match node.parent.as_deref().filter(|p| *p != WORLD) {
                Some(p) => node = self.nodes.get(p)?,
                None => break,
            }
        }
        let (mut m, mut t) = (IDENTITY, [0.0; 3]);
        for n in chain.iter().rev() {
            t = add(t, mat_vec(&m, f64s(n.position)));
            let [sx, sy, sz] = f64s(n.scale);
            m = mat_mul(&m, &mat_mul(&rotation(n.rotation), &[[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, sz]]));
        }
        Some((m, t))
    }

    /// A node's shape in the world, as the convex solids it is made of: an object's hull (its
    /// vertices under its world map) or ellipsoid (its ball under that map); for a group, the
    /// objects under it, or its own position (a point) when there are none. `None` for an
    /// unknown node or one with no place in the world (see the module docs).
    pub fn solids(&self, name: &str) -> Option<Vec<Solid>> {
        let node = self.nodes.get(name)?;
        let (m, t) = self.world(name)?;
        match &node.shape {
            Shape::Ball(r) => Some(vec![Solid::ellipsoid(t, m.map(|row| row.map(|x| x * f64::from(*r))))?]),
            Shape::Convex(vs) if !vs.is_empty() => {
                Some(vec![Solid::hull(vs.iter().map(|&v| add(mat_vec(&m, f64s(v)), t)).collect())?])
            }
            Shape::Convex(_) => Some(vec![Solid::hull(vec![t])?]),
            Shape::Group => {
                let parts: Vec<Solid> = self
                    .nodes
                    .iter()
                    .filter(|(k, n)| n.shape != Shape::Group && self.ancestors(k).iter().any(|a| a == name))
                    .filter_map(|(k, _)| self.solids(k))
                    .flatten()
                    .collect();
                if parts.is_empty() {
                    Some(vec![Solid::hull(vec![t])?])
                } else {
                    Some(parts)
                }
            }
        }
    }

    /// World position of a node.
    pub fn position(&self, name: &str) -> Option<Vec3> {
        self.world(name).map(|(_, t)| f32s(t))
    }

    /// Axis-aligned world bounds `(min, max)` of a node (SVS's `node_bbox`): those of its true
    /// shape, not of a box around its vertices.
    pub fn bbox(&self, name: &str) -> Option<(Vec3, Vec3)> {
        let (lo, hi) = bounds_of(&self.solids(name)?);
        Some((f32s(lo), f32s(hi)))
    }

    fn centre(&self, name: &str) -> Option<Point> {
        let parts = self.solids(name)?;
        Some(match (&self.nodes[name].shape, &parts[..]) {
            (Shape::Ball(_) | Shape::Convex(_), [one]) => one.centroid(),
            _ => {
                let (lo, hi) = bounds_of(&parts);
                [0, 1, 2].map(|i| (lo[i] + hi[i]) / 2.0)
            }
        })
    }

    /// An object's centroid (the centre of mass of its hull or ellipsoid), or the centre of a
    /// group's bounds.
    pub fn centroid(&self, name: &str) -> Option<Vec3> {
        self.centre(name).map(f32s)
    }

    /// The volume of an object's hull or ellipsoid; for a group, the sum over the objects
    /// under it (exact when they do not overlap).
    pub fn volume(&self, name: &str) -> Option<f32> {
        Some(self.solids(name)?.iter().map(Solid::volume).sum::<f64>() as f32)
    }

    /// Whether two nodes overlap or touch (within the contact tolerance, see [`PRECISION`]).
    /// Exact for any hulls, balls and ellipsoids; a group overlaps what one of its objects does.
    pub fn intersect(&self, a: &str, b: &str) -> Option<bool> {
        let (sa, sb) = (self.solids(a)?, self.solids(b)?);
        let tol = contact(&sa, &sb);
        Some(sa.iter().any(|x| sb.iter().any(|y| x.intersects(y, tol))))
    }

    /// Whether `a` holds `b`: all of `b` lies inside `a`, sticking out by no more than the
    /// contact tolerance. Exact for objects. When `a` is a group, each part of `b` must lie
    /// inside one object of `a` (a part that straddles two of them does not count).
    pub fn contain(&self, a: &str, b: &str) -> Option<bool> {
        let (sa, sb) = (self.solids(a)?, self.solids(b)?);
        let tol = contact(&sa, &sb);
        Some(sb.iter().all(|y| sa.iter().any(|x| x.contains(y, tol))))
    }

    /// Distance between two objects: between centroids, or between their shapes (0 when they
    /// touch or overlap).
    pub fn distance(&self, a: &str, b: &str, kind: DistanceType) -> Option<f32> {
        Some(match kind {
            DistanceType::Centroid => norm(sub(self.centre(a)?, self.centre(b)?)) as f32,
            DistanceType::Hull => {
                let (sa, sb) = (self.solids(a)?, self.solids(b)?);
                let d = sa.iter().flat_map(|x| sb.iter().map(|y| x.distance(y))).fold(f64::INFINITY, f64::min);
                if d <= contact(&sa, &sb) {
                    0.0
                } else {
                    d as f32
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

    /// Both nodes' bounds, and the tolerance for touching and for the axis relations between
    /// them: [`TOUCH`] times the smaller object's least extent, and no less than the contact
    /// tolerance. It has no absolute floor, so it stays below the size of tiny objects instead
    /// of swallowing them.
    fn bounds_and_tolerance(&self, a: &str, b: &str) -> Option<([Vec3; 2], [Vec3; 2], f32)> {
        let (sa, sb) = (self.solids(a)?, self.solids(b)?);
        let (ba, bb) = (bounds_of(&sa), bounds_of(&sb));
        let least = |(lo, hi): (Point, Point)| (0..3).map(|i| hi[i] - lo[i]).fold(f64::INFINITY, f64::min);
        let tol = (f64::from(TOUCH) * least(ba).min(least(bb))).max(contact(&sa, &sb));
        Some(([f32s(ba.0), f32s(ba.1)], [f32s(bb.0), f32s(bb.1)], tol as f32))
    }

    /// Whether `a` rests on `b`: its bottom at b's top, overlapping it from above, and its
    /// middle higher than b's (so that two things are never on top of each other both ways).
    pub fn on_top(&self, a: &str, b: &str) -> Option<bool> {
        let ([alo, ahi], [blo, bhi], tol) = self.bounds_and_tolerance(a, b)?;
        let overlap = (0..2).all(|i| alo[i] < bhi[i] - 1e-6 && blo[i] < ahi[i] - 1e-6);
        Some(overlap && (alo[2] - bhi[2]).abs() <= tol && alo[2] + ahi[2] > blo[2] + bhi[2])
    }

    /// `a` is entirely beyond `b` along `axis`, in direction `sign`: past b's far side (within
    /// the tolerance) and with its middle strictly further. The second condition makes the
    /// relation and its opposite exclusive, even for objects smaller than the tolerance.
    fn beyond(&self, a: &str, b: &str, axis: usize, sign: f32) -> Option<bool> {
        let ([alo, ahi], [blo, bhi], tol) = self.bounds_and_tolerance(a, b)?;
        let (ma, mb) = (alo[axis] + ahi[axis], blo[axis] + bhi[axis]);
        Some(if sign > 0.0 { alo[axis] >= bhi[axis] - tol && ma > mb } else { ahi[axis] <= blo[axis] + tol && ma < mb })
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
