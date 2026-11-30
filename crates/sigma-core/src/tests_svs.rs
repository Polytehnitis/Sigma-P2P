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
