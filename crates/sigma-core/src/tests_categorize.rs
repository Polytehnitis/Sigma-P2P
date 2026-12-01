//! Naming a thing from its description: reading it, scoring by typicality, checking with OpenCyc.

use super::*;
use crate::categorize::*;
use crate::opencyc::bundled_is_a;

fn engine() -> SigmaEngine {
    let mut engine = SigmaEngine::new();
    engine.install_starting_knowledge(&NodeIdentity::generate()).unwrap();
    engine
}

#[test]
fn the_bundled_knowledge_is_read() {
    let k = knowledge();
    assert!(k.concepts.len() >= 50);
    let tiger = k.concepts.iter().find(|c| c.name == "white tiger").unwrap();
    assert_eq!(tiger.exemplar_of.as_deref(), Some("tiger"));
    assert!(tiger.parts.contains(&Part { name: "stripe".into(), count: None, color: Some("black".into()) }));
    // Every concept is checked against a concept OpenCyc has.
    let cyc = crate::opencyc::opencyc_knowledge();
    for c in &k.concepts {
        assert!(cyc.graph.contains_key(&c.cyc), "{} is checked against unknown {}", c.name, c.cyc);
    }
    assert!(Knowledge::parse("x\t\tdog\t1\tmauve\t\t\t\t\t\n", "", "", "").is_err(), "unknown color");
    assert!(Knowledge::parse("x\tnobody\tdog\t1\t\t\t\t\t\t\n", "", "", "").is_err(), "unknown prototype");
}

#[test]
fn descriptions_are_read_into_cues() {
    let k = knowledge();
    let d = read_description("a big carnivore with orange fur and black stripes", k);
    assert_eq!(
        d.cues,
        vec![
            Cue::Size(250.0),
            Cue::Diet("carnivore".into()),
            Cue::Part(Part { name: "fur".into(), count: None, color: Some("orange".into()) }),
            Cue::Part(Part { name: "stripe".into(), count: None, color: Some("black".into()) }),
        ]
    );
    let d = read_description("a big animal that lives in the desert and has two humps", k);
    assert_eq!(d.kinds, ["animal"]);
    assert!(d.cues.contains(&Cue::Habitat("desert".into())));
    assert!(d.cues.contains(&Cue::Part(Part { name: "hump".into(), count: Some(2), color: None })));
    let d = read_description("a bird that cannot fly and lives in the antarctica", k);
    assert!(d.cues.contains(&Cue::CannotMove("fly".into())) && d.kinds == ["bird"]);
    let d = read_description("a fish that eats plankton", k);
    assert!(d.cues.contains(&Cue::Diet("carnivore".into())) && d.cues.contains(&Cue::Trait("plankton".into())));
    assert_eq!(d.kinds, ["fish"]);
}

#[test]
fn similarity_is_graded() {
    let k = knowledge();
    let tiger = k.concepts.iter().find(|c| c.name == "tiger").unwrap();
    // Close colors fit better than far ones; close sizes better than far ones.
    let orange = fit(k, tiger, &Cue::Color("orange".into()));
    let dark_orange = fit(k, tiger, &Cue::Color("dark orange".into()));
    let blue = fit(k, tiger, &Cue::Color("blue".into()));
    assert!(orange > dark_orange && dark_orange > blue, "{orange} {dark_orange} {blue}");
    assert!(fit(k, tiger, &Cue::Size(250.0)) > fit(k, tiger, &Cue::Size(25.0)));
    // A desert is nearer a savanna than the arctic is.
    let lion = k.concepts.iter().find(|c| c.name == "lion").unwrap();
    assert!(fit(k, lion, &Cue::Habitat("desert".into())) > fit(k, lion, &Cue::Habitat("arctic".into())));
}

#[test]
fn exemplars_answer_unusual_descriptions() {
    let k = knowledge();
    let best = |q: &str| rank(k, &read_description(q, k), &|_, _| 0.5)[0].concept.name.clone();
    assert_eq!(best("a big carnivore with orange fur and black stripes"), "tiger");
    assert_eq!(best("a big carnivore with white fur and black stripes"), "white tiger");
    assert_eq!(best("a big white bear that lives on the ice"), "polar bear");
    assert_eq!(best("a black bird with a long neck that swims in the lake"), "black swan");
}

#[test]
fn descriptions_are_named_in_english() {
    let e = engine();
    let ask = |q: &str| e.answer_text(q).unwrap_or_else(|| panic!("no answer to {q:?}"));
    let a = ask("What is a big carnivore with orange fur and black stripes?");
    assert!(a.starts_with("It sounds like a tiger: it fits big, carnivore, orange fur and black stripes."), "{a}");
    let a = ask("What is a big animal that lives in the desert and has two humps?");
    assert!(a.starts_with("It sounds like a camel"), "{a}");
    let a = ask("what animal has a trunk and two tusks?");
    assert!(a.starts_with("It sounds like an elephant"), "{a}");
    let a = ask("Which animal is white, big and lives in the arctic?");
    assert!(a.starts_with("It sounds like a polar bear, an unusual kind of bear"), "{a}");
    let a = ask("what is a bird that cannot fly and lives in the antarctica?");
    assert!(a.starts_with("It sounds like a penguin"), "{a}");
    // Naming a concept is not describing one.
    assert!(!ask("What is a dog?").starts_with("It sounds like"));
    assert_eq!(e.answer_categorize("what is a big dog?"), None);
    assert_eq!(e.answer_categorize("turn on the big light"), None);
}

#[test]
fn the_ontology_rules_out_impossible_guesses() {
    let e = engine();
    let k = knowledge();
    // A very big sea creature that eats plankton is typically a whale (DUAL-PECCS's own
    // example). Said to be a fish, the whale is ruled out, as mammals are not fish.
    let d = read_description("a very big fish that eats plankton", k);
    let (g, dropped) = e.name_described(k, &d).unwrap();
    assert_eq!(g.concept.name, "shark");
    assert_eq!(dropped[0], Dropped { name: "whale".into(), reason: "nothing is both a mammal and a fish".into() });
    let a = e.answer_categorize("what is a very big fish that eats plankton?").unwrap();
    assert!(
        a.starts_with("It sounds like a shark") && a.contains("Not a whale: nothing is both a mammal and a fish."),
        "{a}"
    );
    // Said to be an animal, nothing is ruled out, and the whale is the answer.
    let a = e.answer_categorize("what is a very big animal that eats plankton?").unwrap();
    assert!(a.starts_with("It sounds like a whale"), "{a}");
    // A kind the ontology confirms counts for a guess.
    let d = read_description("a black and white bird that swims", k);
    assert_eq!(
        rank(k, &d, &|c, kind| if bundled_is_a(&c.cyc, kind).is_some() { 1.0 } else { 0.5 })[0].concept.name,
        "penguin"
    );
}

#[test]
fn everyday_descriptions_are_named() {
    // Descriptions in the style of DUAL-PECCS's test set, written anew, with the answer each
    // should get.
    let e = engine();
    let cases = [
        ("what is a big reptile with a long mouth and sharp teeth that lives in rivers?", "a crocodile"),
        ("what is a bird with large yellow eyes that hunts small animals at night?", "an owl"),
        ("what is a black bird with a yellow beak?", "a blackbird"),
        ("what is a big animal with four legs used to ride?", "a horse"),
        ("what is a big black wild feline?", "a black panther"),
        ("what is a big fish with very sharp teeth?", "a shark"),
        ("what is a big strong wild animal with thick fur?", "a bear"),
        ("what is a small animal with long ears that jumps?", "a rabbit"),
        ("what animal has black and white stripes and lives in the savanna?", "a zebra"),
        ("what is a tall animal with a long neck and spots?", "a giraffe"),
        ("what is a small insect that makes honey?", "a bee"),
        ("what is an animal with eight legs that makes a web?", "a spider"),
        ("what animal gives milk and lives on the farm?", "a cow"),
        ("what is a green animal that jumps and lives in the pond?", "a frog"),
        ("what is a slow animal with a shell?", "a snail"),
        ("what is a bird that cannot fly and runs fast?", "an ostrich"),
        ("what is a small red animal with a bushy tail?", "a fox"),
        ("what is a mammal that flies at night?", "a bat"),
    ];
    for (q, want) in cases {
        let a = e.answer_categorize(q).unwrap_or_else(|| panic!("no answer to {q:?}"));
        assert!(a.starts_with(&format!("It sounds like {want}")), "{q:?} -> {a}");
    }
}
