//! Common-sense knowledge from ConceptNet: importing the dump, the store, and answering.

use super::*;
use crate::commonsense::*;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sigma-commonsense-{name}-{}.redb", rand::random::<u64>()))
}

/// A line of ConceptNet's assertions CSV.
fn line(rel: &str, a: &str, b: &str, w: f32) -> String {
    format!(
        "/a/[/r/{rel}/,{a}/,{b}/]\t/r/{rel}\t{a}\t{b}\t{{\"dataset\": \"/d/conceptnet/4/en\", \"license\": \"cc:by/4.0\", \"weight\": {w}}}\n"
    )
}

/// A small dump in ConceptNet's format, gzipped, with other languages and relations mixed in.
fn dump() -> Vec<u8> {
    let lines = [
        line("IsA", "/c/en/poodle/n", "/c/en/dog", 2.0),
        line("IsA", "/c/en/dog", "/c/en/mammal", 5.3),
        line("IsA", "/c/en/dog", "/c/en/pet", 6.0),
        line("IsA", "/c/en/mammal", "/c/en/animal", 3.0),
        line("IsA", "/c/en/zorb", "/c/en/gadget", 2.0),
        line("IsA", "/c/en/whale", "/c/en/fish", 1.0),
        line("CapableOf", "/c/en/dog", "/c/en/bark", 4.0),
        line("CapableOf", "/c/en/dog/n/wn/animal", "/c/en/bark/v", 1.0),
        line("NotCapableOf", "/c/en/dog", "/c/en/fly", 1.0),
        line("UsedFor", "/c/en/knife", "/c/en/cutting", 3.0),
        line("UsedFor", "/c/en/knife", "/c/en/spread_butter", 1.0),
        line("UsedFor", "/c/en/scissors", "/c/en/cut_paper", 2.0),
        line("AtLocation", "/c/en/fork", "/c/en/kitchen", 2.0),
        line("AtLocation", "/c/en/fork", "/c/en/drawer", 1.0),
        line("HasProperty", "/c/en/ice", "/c/en/cold", 3.0),
        line("Antonym", "/c/en/hot", "/c/en/cold", 2.0),
        line("Desires", "/c/en/cat", "/c/en/milk", 2.0),
        line("HasPrerequisite", "/c/en/bake_cake", "/c/en/preheat_oven", 2.0),
        line("HasPrerequisite", "/c/en/bake_cake", "/c/en/flour", 1.0),
        line("Causes", "/c/en/rain", "/c/en/wet_ground", 2.0),
        line("MadeOf", "/c/en/bread", "/c/en/flour", 2.0),
        // Left out: weak, vague, word forms, other languages, a self-loop.
        line("IsA", "/c/en/dog", "/c/en/thing", 0.5),
        line("RelatedTo", "/c/en/dog", "/c/en/cat", 3.0),
        line("FormOf", "/c/en/dogs", "/c/en/dog", 1.0),
        line("IsA", "/c/fr/chien", "/c/fr/animal", 2.0),
        line("IsA", "/c/en/dog", "/c/fr/chien", 2.0),
        line("Synonym", "/c/en/dog", "/c/en/dog/n", 2.0),
    ];
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(lines.concat().as_bytes()).unwrap();
    gz.finish().unwrap()
}

fn store() -> (Arc<Store>, PathBuf) {
    let path = temp("store");
    let bytes = dump();
    let report = import_conceptnet(&bytes[..], true, &path, &Limits::default(), None, &mut |_| true).unwrap();
    assert_eq!(report.source_bytes, bytes.len() as u64);
    (Arc::new(Store::open(&path, 1 << 20).unwrap()), path)
}

fn engine() -> (SigmaEngine, PathBuf) {
    let (store, path) = store();
    let mut e = SigmaEngine::new();
    e.set_commonsense(Some(store));
    (e, path)
}

#[test]
fn concept_names_and_weights_are_read_from_conceptnet_uris() {
    assert_eq!(concept_name("/c/en/ice_cream/n/wn/food").as_deref(), Some("ice cream"));
    assert_eq!(concept_name("/c/en/dog").as_deref(), Some("dog"));
    assert_eq!(concept_name("/c/fr/chien"), None);
    assert_eq!(Rel::from_uri("/r/UsedFor"), Some(Rel::UsedFor));
    assert_eq!(Rel::from_uri("/r/InstanceOf"), Some(Rel::IsA));
    assert_eq!(Rel::from_uri("/r/RelatedTo"), None);
    for r in Rel::ALL {
        assert_eq!(Rel::from_u8(*r as u8), Some(*r));
    }
}

#[test]
fn import_keeps_english_assertions_of_known_relations_and_merges_senses() {
    let (s, path) = store();
    assert_eq!(s.source(), "ConceptNet 5.7");
    // 21 kept lines, the two dog/bark senses merged into one.
    assert_eq!(s.edges(), 20);
    assert_eq!(s.weight("dog", Rel::CapableOf, "bark"), Some(4.0));
    assert_eq!(s.weight("dog", Rel::IsA, "thing"), None, "below the minimum weight");
    assert!(!s.has("chien"));
    assert!(s.outgoing("dog", Rel::Synonym).is_empty(), "self-loops are dropped");
    // Strongest first, both ways.
    assert_eq!(s.outgoing("dog", Rel::IsA)[0].0, "pet");
    assert_eq!(s.incoming("cutting", Rel::UsedFor)[0].0, "knife");
    drop(s);
    std::fs::remove_file(path).ok();
}

#[test]
fn import_refuses_a_source_that_does_not_match_its_digest() {
    let path = temp("digest");
    std::fs::write(&path, b"old").unwrap();
    let bytes = dump();
    let err =
        import_conceptnet(&bytes[..], true, &path, &Limits::default(), Some((bytes.len() as u64, "00")), &mut |_| true)
            .unwrap_err();
    assert!(err.contains("does not match"), "{err}");
    assert_eq!(std::fs::read(&path).unwrap(), b"old", "the old store is kept");
    // The right digest is accepted.
    let digest = blake3::hash(&bytes).to_hex().to_string();
    import_conceptnet(&bytes[..], true, &path, &Limits::default(), Some((bytes.len() as u64, &digest)), &mut |_| true)
        .unwrap();
    assert!(Store::open(&path, 1 << 20).is_ok());
    std::fs::remove_file(path).ok();
}

#[test]
fn import_can_be_cancelled_and_bounded() {
    let path = temp("bounded");
    let many: String =
        (0..250_000).map(|i| line("IsA", &format!("/c/en/thing{i}"), "/c/en/thing", 1.0 + (i % 7) as f32)).collect();
    let err = import_conceptnet(many.as_bytes(), false, &path, &Limits::default(), None, &mut |_| false).unwrap_err();
    assert_eq!(err, "cancelled");
    assert!(!path.exists());
    let limits = Limits { max_edges: 1000, ..Limits::default() };
    let r = import_conceptnet(many.as_bytes(), false, &path, &limits, None, &mut |_| true).unwrap();
    assert_eq!(r.edges, 1000);
    let s = Store::open(&path, 1 << 20).unwrap();
    // The strongest are kept.
    assert!(s.incoming("thing", Rel::IsA).iter().all(|(_, w)| *w == 7.0));
    drop(s);
    std::fs::remove_file(path).ok();
}

#[test]
fn properties_are_inherited_along_trusted_is_a_links() {
    let (s, path) = store();
    assert_eq!(s.is_a("poodle", "animal"), Some(vec!["poodle".into(), "dog".into(), "mammal".into(), "animal".into()]));
    assert_eq!(s.inherited("poodle", Rel::CapableOf, "bark"), Some(vec!["poodle".into(), "dog".into()]));
    assert_eq!(s.inherited("dog", Rel::CapableOf, "bark"), Some(vec!["dog".into()]));
    // A weak direct link still answers, but is not followed further.
    assert!(s.is_a("whale", "fish").is_some());
    assert_eq!(s.ancestors("whale"), vec![]);
    drop(s);
    std::fs::remove_file(path).ok();
}

#[test]
fn the_most_specific_fact_wins_over_an_inherited_one() {
    let path = temp("specific");
    store_from_triples(
        &path,
        &[
            ("penguin", Rel::IsA, "bird", 2.0),
            ("bird", Rel::CapableOf, "fly", 2.0),
            ("penguin", Rel::NotCapableOf, "fly", 2.0),
            ("bat", Rel::IsA, "mammal", 2.0),
            ("mammal", Rel::NotCapableOf, "fly", 1.0),
            ("bat", Rel::CapableOf, "fly", 2.0),
            ("emperor penguin", Rel::IsA, "penguin", 2.0),
            ("lemon", Rel::IsA, "fruit", 2.0),
            ("fruit", Rel::HasProperty, "sweet", 2.0),
            ("lemon", Rel::NotHasProperty, "sweet", 2.0),
            ("ripe lemon", Rel::IsA, "lemon", 2.0),
            ("ripe lemon", Rel::HasProperty, "sweet", 1.0),
        ],
    )
    .unwrap();
    let s = Arc::new(Store::open(&path, 1 << 20).unwrap());
    // An exception below the default overrides it, and is inherited in turn.
    assert_eq!(
        s.inherited_either("penguin", Rel::CapableOf, Rel::NotCapableOf, "fly"),
        Some((false, vec!["penguin".into()]))
    );
    assert_eq!(
        s.inherited_either("emperor penguin", Rel::CapableOf, Rel::NotCapableOf, "fly"),
        Some((false, vec!["emperor penguin".into(), "penguin".into()]))
    );
    // A fact about the thing itself overrides a "cannot" further up.
    assert_eq!(s.inherited_either("bat", Rel::CapableOf, Rel::NotCapableOf, "fly"), Some((true, vec!["bat".into()])));
    assert_eq!(s.inherited_either("bird", Rel::CapableOf, Rel::NotCapableOf, "swim"), None);
    let mut e = SigmaEngine::new();
    e.set_commonsense(Some(s));
    let a = |q: &str| e.answer_commonsense(q).unwrap_or_else(|| format!("(none for {q})"));
    assert_eq!(a("can a bat fly?"), "Yes, a bat can. (from ConceptNet)");
    assert_eq!(a("can a penguin fly?"), "No. A penguin cannot fly. (from ConceptNet)");
    assert_eq!(
        a("can an emperor penguin fly?"),
        "No. An emperor penguin is a penguin, and a penguin cannot fly. (from ConceptNet)"
    );
    assert_eq!(a("is a lemon sweet?"), "No. A lemon is not sweet. (from ConceptNet)");
    assert_eq!(a("is a ripe lemon sweet?"), "Yes, a ripe lemon is sweet. (from ConceptNet)");
    drop(e);
    std::fs::remove_file(path).ok();
}

#[test]
fn phrases_resolve_to_concepts_through_their_base_forms() {
    let (s, path) = store();
    assert_eq!(s.resolve("dogs").as_deref(), Some("dog"));
    assert_eq!(s.resolve("the knives").as_deref(), Some("knife"));
    assert_eq!(s.resolve("bake a cake").as_deref(), Some("bake cake"));
    assert_eq!(s.resolve("cut").as_deref(), Some("cutting"));
    assert_eq!(s.resolve("hammer"), None);
    drop(s);
    std::fs::remove_file(path).ok();
}

#[test]
fn everyday_questions_are_answered() {
    let (e, path) = engine();
    let a = |q: &str| e.answer_commonsense(q).unwrap_or_else(|| format!("(none for {q})"));
    assert_eq!(a("What is a knife used for?"), "A knife is used for cutting and spread butter. (from ConceptNet)");
    assert_eq!(a("what can I use to cut paper?"), "To cut paper, you can use scissors or a knife. (from ConceptNet)");
    assert_eq!(
        a("Where would I find a fork?"),
        "A fork is usually found in a kitchen or in a drawer. (from ConceptNet)"
    );
    assert_eq!(a("can a poodle bark?"), "Yes. A poodle is a dog, and a dog can bark. (from ConceptNet)");
    assert_eq!(a("Can dogs bark?"), "Yes, dogs can. (from ConceptNet)");
    assert_eq!(a("can a dog fly?"), "No. A dog cannot fly. (from ConceptNet)");
    assert_eq!(
        a("is a poodle an animal?"),
        "Yes. A poodle is a dog, which is a mammal, which is an animal. (from ConceptNet)"
    );
    assert_eq!(a("is ice cold?"), "Yes, ice is cold. (from ConceptNet)");
    assert_eq!(a("is ice hot?"), "No, ice is cold. (from ConceptNet)");
    assert_eq!(a("do cats like milk?"), "Yes, cats do. (from ConceptNet)");
    assert_eq!(a("what is the opposite of hot?"), "The opposite of hot is cold. (from ConceptNet)");
    assert_eq!(
        a("what do you need to bake a cake?"),
        "To bake a cake, you need: preheat oven and flour. (from ConceptNet)"
    );
    assert_eq!(a("what does rain cause?"), "Rain can lead to wet ground. (from ConceptNet)");
    assert_eq!(a("what is bread made of?"), "Bread is made of flour. (from ConceptNet)");
    // Not about things in general, or not known: no answer.
    assert_eq!(e.answer_commonsense("is the door open?"), None);
    assert_eq!(e.answer_commonsense("where are my keys?"), None);
    assert_eq!(e.answer_commonsense("can a cat fly?"), None);
    assert_eq!(e.answer_commonsense("turn on the light"), None);
    drop(e);
    std::fs::remove_file(path).ok();
}

#[test]
fn common_sense_reasons_about_what_the_user_told() {
    let (mut e, path) = engine();
    e.tell("Rex is a dog.").unwrap();
    assert_eq!(
        e.answer_text("Can Rex bark?").as_deref(),
        Some("Yes. Rex is a dog, and a dog can bark. (from ConceptNet)")
    );
    assert_eq!(
        e.answer_text("Can Rex fly?").as_deref(),
        Some("No. Rex is a dog, and a dog cannot fly. (from ConceptNet)")
    );
    // A told rule matches a told thing through a ConceptNet `IsA` link WordNet does not have.
    e.tell("Zib is a zorb.").unwrap();
    e.tell("Every gadget needs power.").unwrap();
    assert!(e.answer_text("Does Zib need power?").unwrap().starts_with("Yes."));
    e.set_commonsense(None);
    assert!(!e.answer_text("Does Zib need power?").unwrap_or_default().starts_with("Yes."));
    assert_eq!(e.answer_commonsense("Can Rex bark?"), None);
    std::fs::remove_file(path).ok();
}

#[test]
fn common_sense_comes_after_built_in_knowledge() {
    let (store, path) = store();
    let mut e = SigmaEngine::new();
    e.install_starting_knowledge(&NodeIdentity::generate()).unwrap();
    e.set_commonsense(Some(store));
    // OpenCyc answers what it knows; common sense answers the rest.
    let dog = e.answer_text("is a dog a mammal?").unwrap();
    assert!(!dog.contains("ConceptNet"), "{dog}");
    assert_eq!(
        e.answer_text("Can a poodle bark?").as_deref(),
        Some("Yes. A poodle is a dog, and a dog can bark. (from ConceptNet)")
    );
    let cake = e.answer_text("what do you need to bake a cake?").unwrap();
    assert!(cake.contains("ConceptNet"), "{cake}");
    drop(e);
    std::fs::remove_file(path).ok();
}

/// A store of `lines` (ConceptNet's CSV, not gzipped).
fn store_of(name: &str, lines: &[String]) -> (Arc<Store>, PathBuf) {
    let path = temp(name);
    let bytes = lines.concat();
    import_conceptnet(bytes.as_bytes(), false, &path, &Limits::default(), None, &mut |_| true).unwrap();
    (Arc::new(Store::open(&path, 1 << 20).unwrap()), path)
}

/// One word in two WordNet senses is one concept, but a chain of "is a" links stays in one
/// sense: a riverbank is the river's bank, so it is not a financial institution and does not
/// lend money, though a bank (in the other sense) is and does.
#[test]
fn inheritance_keeps_to_one_sense_of_a_word() {
    assert_eq!(concept_sense("/c/en/bank/n/wn/group"), Some("group"));
    assert_eq!(concept_sense("/c/en/bank/n"), None);
    assert_eq!(concept_sense("/c/en/bank"), None);
    let (s, path) = store_of(
        "senses",
        &[
            line("IsA", "/c/en/riverbank/n/wn/object", "/c/en/bank/n/wn/object", 2.0),
            line("IsA", "/c/en/bank/n/wn/object", "/c/en/slope/n/wn/object", 2.0),
            line("IsA", "/c/en/bank/n/wn/group", "/c/en/financial_institution/n/wn/group", 2.0),
            line("CapableOf", "/c/en/bank/n/wn/group", "/c/en/lend_money", 2.0),
            line("IsA", "/c/en/slope/n/wn/object", "/c/en/land/n/wn/object", 2.0),
            // No senses at all: followed whatever sense the chain is in.
            line("IsA", "/c/en/land", "/c/en/place", 2.0),
        ],
    );
    assert_eq!(s.senses("bank", Rel::IsA, "slope"), (Some("object".into()), Some("object".into())));
    assert_eq!(s.is_a("riverbank", "slope"), Some(vec!["riverbank".into(), "bank".into(), "slope".into()]));
    assert_eq!(s.is_a("riverbank", "financial institution"), None, "the money bank's parent");
    assert_eq!(s.inherited("riverbank", Rel::CapableOf, "lend money"), None, "what the money bank does");
    assert!(s.is_a("riverbank", "land").is_some());
    // Asked about the word itself, every sense counts.
    assert!(s.is_a("bank", "financial institution").is_some());
    assert!(s.is_a("bank", "slope").is_some());
    assert_eq!(s.inherited("bank", Rel::CapableOf, "lend money"), Some(vec!["bank".into()]));
    drop(s);
    std::fs::remove_file(path).ok();
}

/// When the longest subject a question could have says nothing, a shorter one is tried: "can
/// a cat walk on a fence?" is about a cat, not a catwalk.
#[test]
fn a_shorter_subject_is_tried_when_the_longest_says_nothing() {
    let (s, path) = store_of(
        "subjects",
        &[
            line("IsA", "/c/en/cat_walk", "/c/en/walkway", 2.0),
            line("CapableOf", "/c/en/cat", "/c/en/walk_on_a_fence", 2.0),
            line("IsA", "/c/en/ice_cream", "/c/en/dessert", 2.0),
            line("HasProperty", "/c/en/ice", "/c/en/cold", 2.0),
            line("IsA", "/c/en/cold", "/c/en/temperature", 2.0),
        ],
    );
    let mut e = SigmaEngine::new();
    e.set_commonsense(Some(s));
    let a = |q: &str| e.answer_commonsense(q).unwrap_or_else(|| format!("(none for {q})"));
    assert_eq!(a("can a cat walk on a fence?"), "Yes, a cat can. (from ConceptNet)");
    assert_eq!(a("is a cat walk a walkway?"), "Yes, a cat walk is a walkway. (from ConceptNet)");
    drop(e);
    std::fs::remove_file(path).ok();
}
