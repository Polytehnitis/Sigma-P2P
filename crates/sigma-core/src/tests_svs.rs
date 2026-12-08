//! The spatial scene graph (SVS-style filters, relations and imagery).

use super::svs::*;
use super::*;

fn table_scene() -> Scene {
    let mut s = Scene::new();
    s.apply_sgel(
        "a table world v -1 -1 -0.5 1 -1 -0.5 -1 1 -0.5 1 1 -0.5 -1 -1 0.5 1 -1 0.5 -1 1 0.5 1 1 0.5 p 0 0 0.5\n\
         a cup world b 0.25 p 0 0 1.26\n\
         a lamp world b 0.25 p 3 0 1.26\n",
    )
    .unwrap();
    s
}

fn evidence(engine: &SigmaEngine, atom: &str) -> Option<usize> {
    engine.index.get(atom).and_then(|&v| engine.vars[v].evidence)
}

#[test]
fn sgel_builds_changes_tags_and_deletes() {
    let mut s = table_scene();
    assert_eq!(s.objects(), ["cup", "lamp", "table"]);
    s.apply_sgel("c lamp p 4 0 1.26\nt lamp color red").unwrap();
    assert_eq!(s.position("lamp"), Some([4.0, 0.0, 1.26]));
    assert_eq!(s.nodes["lamp"].tags["color"], "red");
    assert!(s.apply_sgel("d lamp").is_ok());
    assert_eq!(s.objects(), ["cup", "table"]);

    let err = s.apply_sgel("c ghost p 0 0 0").unwrap_err();
    assert!(err.starts_with("line 1"), "{err}");
    assert!(s.apply_sgel("x cup").is_err());
    assert!(s.apply_sgel("a ball world b -1").is_err());
}

#[test]
fn groups_carry_children() {
    let mut s = Scene::new();
    s.apply_sgel("a tray world p 10 0 0\na block tray v -1 -1 -1 1 1 1 -1 1 -1 1 -1 1 p 1 0 0").unwrap();
    assert_eq!(s.objects(), ["block"], "a group has no extent");
    let (lo, hi) = s.bbox("block").unwrap();
    assert!((lo[0] - 10.0).abs() < 1e-4 && (hi[0] - 12.0).abs() < 1e-4, "{lo:?} {hi:?}");
}

#[test]
fn filters_measure_the_scene() {
    let s = table_scene();
    assert_eq!(s.intersect("cup", "table"), Some(false));
    assert_eq!(s.on_top("cup", "table"), Some(true));
    assert_eq!(s.on_top("table", "cup"), Some(false));
    assert_eq!(s.above("cup", "table"), Some(true));
    assert_eq!(s.left_of("cup", "lamp"), Some(true));
    assert_eq!(s.right_of("cup", "lamp"), Some(false));

    let centroid = s.distance("cup", "lamp", DistanceType::Centroid).unwrap();
    assert!((centroid - 3.0).abs() < 1e-4);
    let hull = s.distance("cup", "lamp", DistanceType::Hull).unwrap();
    assert!((hull - 2.5).abs() < 1e-3, "{hull}");
    assert_eq!(s.closest("cup", &["lamp", "table"], DistanceType::Hull), Some("table"));
    assert_eq!(s.farthest("cup", &["lamp", "table"], DistanceType::Centroid), Some("lamp"));
    assert_eq!(s.largest(&["cup", "lamp", "table"]), Some("table"));
    assert_eq!(s.larger("cup", "table"), Some(false));
    assert_eq!(s.intersect("cup", "ghost"), None);
}

#[test]
fn rotation_and_containment() {
    let mut s = Scene::new();
    s.nodes.insert("box".into(), Node { shape: cuboid(4.0, 4.0, 4.0), ..Node::default() });
    s.nodes
        .insert("pebble".into(), Node { shape: cuboid(0.5, 0.5, 0.5), position: [1.0, 0.0, 0.0], ..Node::default() });
    assert_eq!(s.contain("box", "pebble"), Some(true));
    assert_eq!(s.contain("pebble", "box"), Some(false));
    assert_eq!(s.intersect("box", "pebble"), Some(true));

    // A long bar, turned 45 degrees, reaches a corner it would miss unturned.
    s.nodes.insert("bar".into(), Node { shape: cuboid(6.0, 0.2, 0.2), position: [6.0, 0.0, 0.0], ..Node::default() });
    s.nodes.insert("post".into(), Node { shape: cuboid(0.4, 0.4, 0.4), position: [7.5, 1.5, 0.0], ..Node::default() });
    assert_eq!(s.intersect("bar", "post"), Some(false));
    s.nodes.get_mut("bar").unwrap().rotation = [0.0, 0.0, std::f32::consts::FRAC_PI_4];
    assert_eq!(s.intersect("bar", "post"), Some(true));
}

#[test]
fn imagery_predicts_collisions_without_changing_the_scene() {
    let s = table_scene();
    assert!(s.collisions("cup").is_empty());
    let imagined = s.moved("cup", [3.0, 0.0, 0.0]).unwrap();
    assert_eq!(imagined.collisions("cup"), ["lamp"]);
    assert_eq!(s.position("cup"), Some([0.0, 0.0, 1.26]), "the real scene is unchanged");
    assert!(s.moved("ghost", [1.0, 0.0, 0.0]).is_none());
}

#[test]
fn engine_perceives_scene_relations() {
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    let mut s = table_scene();
    engine.install_scene(&s, "object", &id).unwrap();
    assert!(engine.export_skill("svs:object").is_some());
    assert_eq!(evidence(&engine, "OnTop(cup,table)"), Some(1));
    assert_eq!(evidence(&engine, "OnTop(lamp,table)"), Some(0));
    assert_eq!(evidence(&engine, "LeftOf(cup,lamp)"), Some(1));

    // Move the lamp onto the table: perceiving again updates the atoms.
    s.apply_sgel("c lamp p 0.6 0 1.26").unwrap();
    assert!(engine.perceive_scene(&s) > 0);
    assert_eq!(evidence(&engine, "OnTop(lamp,table)"), Some(1));

    // A removed object's relations are cleared, not left stale.
    s.apply_sgel("d lamp").unwrap();
    engine.perceive_scene(&s);
    assert_eq!(evidence(&engine, "OnTop(lamp,table)"), None);
    assert_eq!(evidence(&engine, "OnTop(cup,table)"), Some(1));

    // Reinstalling bumps the skill version.
    s.apply_sgel("a saucer world b 0.3 p 0 0 1.26").unwrap();
    engine.install_scene(&s, "object", &id).unwrap();
    assert_eq!(engine.export_skill("svs:object").unwrap().version, 2);
    assert!(engine.install_scene(&Scene::new(), "empty", &id).is_err());
}

fn ball_at(radius: f32, at: Vec3) -> Node {
    Node { shape: Shape::Ball(radius), position: at, ..Node::default() }
}

fn box_at(size: Vec3, at: Vec3, rotation: Vec3) -> Node {
    Node { shape: cuboid(size[0], size[1], size[2]), position: at, rotation, ..Node::default() }
}

fn close(x: Option<f32>, want: f32, tol: f32) -> bool {
    x.is_some_and(|x| (x - want).abs() <= tol)
}

#[test]
fn convex_shapes_are_their_hulls_not_their_boxes() {
    // A corner tetrahedron fills a sixth of its bounding box.
    let mut s = Scene::new();
    s.apply_sgel("a wedge world v 0 0 0 1 0 0 0 1 0 0 0 1\na pebble world b 0.05 p 0.7 0.7 0.7").unwrap();
    s.add("crumb", box_at([0.1; 3], [0.1; 3], [0.0; 3])).unwrap();
    assert_eq!(s.bbox("wedge"), Some(([0.0; 3], [1.0; 3])));
    assert!(close(s.volume("wedge"), 1.0 / 6.0, 1e-6), "{:?}", s.volume("wedge"));
    // The pebble is in the box's empty corner, (2.1 − 1)/√3 from the slanted face.
    assert_eq!(s.intersect("wedge", "pebble"), Some(false));
    assert_eq!(s.intersect("pebble", "wedge"), Some(false));
    let gap = 1.1 / 3f32.sqrt() - 0.05;
    assert!(close(s.distance("wedge", "pebble", DistanceType::Hull), gap, 1e-5));
    assert_eq!(s.contain("wedge", "pebble"), Some(false));
    assert_eq!(s.contain("wedge", "crumb"), Some(true));
    // Its centroid is the mean of its corners, not the middle of its box.
    let centroid = s.distance("wedge", "crumb", DistanceType::Centroid).unwrap();
    assert!((centroid - (3.0f32 * 0.15 * 0.15).sqrt()).abs() < 1e-5, "{centroid}");
}

#[test]
fn containment_is_exact_not_by_bounding_boxes() {
    let mut s = Scene::new();
    // A ball does not hold a die whose corner sticks out of it, though its box would.
    s.add("globe", ball_at(1.0, [0.0; 3])).unwrap();
    s.add("die", box_at([0.1; 3], [0.75, 0.75, 0.0], [0.0; 3])).unwrap();
    assert_eq!(s.contain("globe", "die"), Some(false));
    assert_eq!(s.intersect("globe", "die"), Some(true));
    s.add("seed", box_at([0.1; 3], [0.5, 0.5, 0.0], [0.0; 3])).unwrap();
    assert_eq!(s.contain("globe", "seed"), Some(true));

    // A box turned 45 degrees does not hold what sits in the corners of its bounding box.
    s.add("diamond", box_at([2.0, 2.0, 2.0], [10.0, 0.0, 0.0], [0.0, 0.0, std::f32::consts::FRAC_PI_4])).unwrap();
    s.add("chip", box_at([0.1; 3], [11.25, 1.25, 0.0], [0.0; 3])).unwrap();
    s.add("flake", box_at([0.1; 3], [11.2, 0.0, 0.0], [0.0; 3])).unwrap();
    assert_eq!(s.contain("diamond", "chip"), Some(false));
    assert_eq!(s.contain("diamond", "flake"), Some(true));

    // A ball inscribed in a cube is held by it; one a little larger is not.
    s.add("crate", box_at([2.0; 3], [0.0, 10.0, 0.0], [0.0; 3])).unwrap();
    s.add("fits", ball_at(0.999, [0.0, 10.0, 0.0])).unwrap();
    s.add("bulges", ball_at(1.01, [0.0, 10.0, 0.0])).unwrap();
    assert_eq!(s.contain("crate", "fits"), Some(true));
    assert_eq!(s.contain("crate", "bulges"), Some(false));
}

#[test]
fn parent_scale_applies_along_parent_axes() {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};
    let mut s = Scene::new();
    // A plank turned a quarter turn inside a frame stretched along x: the stretch acts on the
    // frame's x (the plank's width), not on the plank's own length.
    s.add("frame", Node { scale: [2.0, 1.0, 1.0], ..Node::default() }).unwrap();
    s.add("plank", Node { parent: Some("frame".into()), ..box_at([2.0, 0.5, 0.5], [0.0; 3], [0.0, 0.0, FRAC_PI_2]) })
        .unwrap();
    let (lo, hi) = s.bbox("plank").unwrap();
    let want = [0.5, 1.0, 0.25];
    assert!((0..3).all(|i| (hi[i] - want[i]).abs() < 1e-5 && (lo[i] + want[i]).abs() < 1e-5), "{lo:?} {hi:?}");

    // Turned 45 degrees it is sheared into a parallelogram; a point on the axis the box would
    // have had lies outside it.
    s.add("skew", Node { parent: Some("frame".into()), ..box_at([2.0, 0.5, 0.5], [0.0; 3], [0.0, 0.0, FRAC_PI_4]) })
        .unwrap();
    s.add("probe", ball_at(0.05, [1.3, 1.3, 0.0])).unwrap();
    assert_eq!(s.intersect("skew", "probe"), Some(false));
    assert!(close(s.volume("skew"), 1.0, 1e-5), "the stretch doubles the volume");

    // A ball inside a stretched frame is an ellipsoid with semi-axes 3, 1, 1.
    s.add("stretch", Node { scale: [3.0, 1.0, 1.0], position: [0.0, 10.0, 0.0], ..Node::default() }).unwrap();
    s.add("egg", Node { parent: Some("stretch".into()), rotation: [0.3, 0.2, 0.1], ..ball_at(1.0, [0.0; 3]) }).unwrap();
    let (lo, hi) = s.bbox("egg").unwrap();
    let want = [3.0, 1.0, 1.0];
    assert!((0..3).all(|i| (hi[i] - [0.0, 10.0, 0.0][i] - want[i]).abs() < 1e-5), "{lo:?} {hi:?}");
    assert!(close(s.volume("egg"), 4.0 * std::f32::consts::PI, 1e-4));
    s.add("grain", ball_at(0.1, [0.0, 11.5, 0.0])).unwrap();
    s.add("tip", ball_at(0.1, [2.95, 10.0, 0.0])).unwrap();
    assert_eq!(s.intersect("egg", "grain"), Some(false));
    assert_eq!(s.intersect("egg", "tip"), Some(true));
    assert!(close(s.distance("egg", "grain", DistanceType::Hull), 0.4, 1e-5));

    // Turned a quarter turn about z above the stretch, the egg's long axis is along y.
    s.add("turn", Node { rotation: [0.0, 0.0, FRAC_PI_2], position: [0.0, 20.0, 0.0], ..Node::default() }).unwrap();
    s.add("inner", Node { parent: Some("turn".into()), scale: [3.0, 1.0, 1.0], ..Node::default() }).unwrap();
    s.add("long", Node { parent: Some("inner".into()), ..ball_at(1.0, [0.0; 3]) }).unwrap();
    let (lo, hi) = s.bbox("long").unwrap();
    assert!((hi[0] - 1.0).abs() < 1e-5 && (hi[1] - 23.0).abs() < 1e-5 && (lo[1] - 17.0).abs() < 1e-5, "{lo:?} {hi:?}");
}

#[test]
fn nearly_parallel_edges_do_not_widen_the_contact_tolerance() {
    // Two long beams cross with their edges a hair off parallel, 5 mm apart along the common
    // perpendicular of those edges: that cross product is the only axis that separates them.
    let mut s = Scene::new();
    s.add("beam", box_at([1000.0, 1.0, 1.0], [0.0; 3], [0.0; 3])).unwrap();
    s.add(
        "rafter",
        box_at([1000.0, 1.0, 1.0], [0.0, 0.685_512_7, 1.187_342_8], [std::f32::consts::FRAC_PI_6, 5e-5, 8.66e-5]),
    )
    .unwrap();
    assert_eq!(s.intersect("beam", "rafter"), Some(false));
    assert_eq!(s.intersect("rafter", "beam"), Some(false));
    assert!(
        close(s.distance("beam", "rafter", DistanceType::Hull), 0.005, 1e-4),
        "{:?}",
        s.distance("beam", "rafter", DistanceType::Hull)
    );
}

#[test]
fn ball_against_a_long_box_is_exact_in_either_order() {
    // A big ball dips 1 cm into the far end of a long plank, and then hangs 1 cm above it.
    let mut s = Scene::new();
    s.add("plank", box_at([20.0, 2.0, 2.0], [0.0; 3], [0.0; 3])).unwrap();
    s.add("ball", ball_at(5.0, [9.0, 0.0, 5.99])).unwrap();
    assert_eq!(s.intersect("plank", "ball"), Some(true));
    assert_eq!(s.intersect("ball", "plank"), Some(true));
    assert_eq!(s.distance("plank", "ball", DistanceType::Hull), Some(0.0));
    s.apply_sgel("c ball p 9 0 6.01").unwrap();
    assert_eq!(s.intersect("plank", "ball"), Some(false));
    for (a, b) in [("plank", "ball"), ("ball", "plank")] {
        assert!(
            close(s.distance(a, b, DistanceType::Hull), 0.01, 1e-5),
            "{a}-{b}: {:?}",
            s.distance(a, b, DistanceType::Hull)
        );
    }
    // Turned and off to the side, against the closed form |c − clamp(c)| − r.
    s.apply_sgel("c plank r 0.3 -0.7 1.1\nc ball p 12 9 5").unwrap();
    let rot = {
        let (sx, cx) = 0.3f64.sin_cos();
        let (sy, cy) = (-0.7f64).sin_cos();
        let (sz, cz) = 1.1f64.sin_cos();
        // Rz·Ry·Rx, transposed to take the ball's centre into the plank's frame.
        [
            [cz * cy, sz * cy, -sy],
            [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx],
            [cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx],
        ]
    };
    let c = [12.0f64, 9.0, 5.0];
    let local: Vec<f64> = rot.iter().map(|row| row.iter().zip(c).map(|(r, x)| r * x).sum()).collect();
    let half = [10.0, 1.0, 1.0];
    let out: f64 = (0..3).map(|i| (local[i] - local[i].clamp(-half[i], half[i])).powi(2)).sum::<f64>().sqrt();
    let want = (out - 5.0).max(0.0) as f32;
    assert!(want > 0.1);
    for (a, b) in [("plank", "ball"), ("ball", "plank")] {
        assert!(
            close(s.distance(a, b, DistanceType::Hull), want, 1e-4),
            "{a}-{b}: {:?} vs {want}",
            s.distance(a, b, DistanceType::Hull)
        );
    }
}

#[test]
fn directional_relations_never_contradict() {
    // Tiny objects, at one spot and a little apart: no pair is both above and below (or left
    // and right, in front and behind, on top of each other both ways).
    let mut s = Scene::new();
    s.add("mote", ball_at(1e-4, [0.0; 3])).unwrap();
    s.add("speck", ball_at(1e-4, [0.0; 3])).unwrap();
    s.add("dust", box_at([2e-4; 3], [0.0, 0.0, 1e-3], [0.0; 3])).unwrap();
    s.add(
        "sheet",
        Node { shape: Shape::Convex(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), ..Node::default() },
    )
    .unwrap();
    s.add(
        "leaf",
        Node { shape: Shape::Convex(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), ..Node::default() },
    )
    .unwrap();
    let objects = s.objects();
    for a in &objects {
        for b in objects.iter().filter(|b| *b != a) {
            let r = |f: fn(&Scene, &str, &str) -> Option<bool>, x: &str, y: &str| f(&s, x, y).unwrap();
            assert!(!(r(Scene::above, a, b) && r(Scene::below, a, b)), "{a} above and below {b}");
            assert!(!(r(Scene::left_of, a, b) && r(Scene::right_of, a, b)), "{a} left and right of {b}");
            assert!(!(r(Scene::in_front_of, a, b) && r(Scene::behind, a, b)), "{a} in front of and behind {b}");
            assert!(!(r(Scene::on_top, a, b) && r(Scene::on_top, b, a)), "{a} and {b} on top of each other");
            assert_eq!(r(Scene::above, a, b), r(Scene::below, b, a), "{a} above {b} but {b} not below {a}");
            assert_eq!(r(Scene::left_of, a, b), r(Scene::right_of, b, a));
            assert_eq!(r(Scene::in_front_of, a, b), r(Scene::behind, b, a));
        }
    }
    // Small things that are apart are still told apart.
    assert_eq!(s.above("dust", "mote"), Some(true));
    assert_eq!(s.below("mote", "dust"), Some(true));
    assert_eq!(s.above("mote", "speck"), Some(false));
}

#[test]
fn parent_loops_are_refused_not_overflowed() {
    // A loop put straight into the map (or arriving in a serialized scene) must not recurse.
    let mut s = Scene::new();
    s.nodes.insert("a".into(), Node { parent: Some("b".into()), ..ball_at(1.0, [0.0; 3]) });
    s.nodes.insert("b".into(), Node { parent: Some("a".into()), ..ball_at(1.0, [1.0, 0.0, 0.0]) });
    s.nodes.insert("c".into(), ball_at(1.0, [5.0, 0.0, 0.0]));
    assert_eq!(s.position("a"), None);
    assert_eq!(s.bbox("b"), None);
    assert_eq!(s.intersect("a", "c"), None);
    assert!(s.relations().is_empty(), "only c has a place, and relations need two");
    assert!(s.collisions("c").is_empty());

    let bytes = postcard::to_allocvec(&s).unwrap();
    assert!(postcard::from_bytes::<Scene>(&bytes).is_err(), "a scene with a parent loop is refused");
    s.nodes.remove("a");
    let bytes = postcard::to_allocvec(&s).unwrap();
    assert!(postcard::from_bytes::<Scene>(&bytes).is_err(), "and one whose parent is missing");
    s.nodes.remove("b");
    let bytes = postcard::to_allocvec(&s).unwrap();
    assert_eq!(postcard::from_bytes::<Scene>(&bytes).unwrap(), s);

    // A very deep (but well-founded) chain needs no recursion either, to place or to check.
    let mut deep = Scene::new();
    let depth = 200_000;
    for i in 0..depth {
        let parent = (i > 0).then(|| format!("g{}", i - 1));
        deep.nodes.insert(format!("g{i}"), Node { parent, position: [1.0, 0.0, 0.0], ..Node::default() });
    }
    deep.nodes.insert("leaf".into(), Node { parent: Some(format!("g{}", depth - 1)), ..ball_at(0.5, [0.0; 3]) });
    assert_eq!(deep.position("leaf"), Some([depth as f32, 0.0, 0.0]));
    let bytes = postcard::to_allocvec(&deep).unwrap();
    assert!(postcard::from_bytes::<Scene>(&bytes).is_ok());
}

#[test]
fn nodes_with_bad_numbers_are_refused() {
    let mut s = Scene::new();
    assert!(s.add("ghost", Node { position: [f32::NAN, 0.0, 0.0], ..Node::default() }).is_err());
    assert!(s.add("flat", ball_at(0.0, [0.0; 3])).is_err());
    assert!(s.add("spiky", Node { shape: Shape::Convex(vec![[f32::INFINITY, 0.0, 0.0]]), ..Node::default() }).is_err());
    assert!(s.add("a,b", Node::default()).is_err());
    assert!(s.nodes.is_empty());
    // The same checks guard deserialization.
    s.nodes.insert("ghost".into(), Node { scale: [1.0, f32::NAN, 1.0], ..Node::default() });
    let bytes = postcard::to_allocvec(&s).unwrap();
    assert!(postcard::from_bytes::<Scene>(&bytes).is_err());
}
