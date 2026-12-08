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

#[test]
fn a_size_that_is_not_positive_never_ranks_first() {
    // A size of zero or less has no logarithm. It must not turn into a NaN score that sorts
    // above every real one and passes for a fit.
    let e = engine();
    let k = knowledge();
    let stripes = read_description("a carnivore with orange fur and black stripes", k);
    for bad in [0.0, -0.0, -250.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut d = stripes.clone();
        d.cues.insert(0, Cue::Size(bad));
        d.said.insert(0, "odd".into());
        let ranked = rank(k, &d, &|_, _| 0.5);
        assert!(ranked.iter().all(|g| g.score.is_finite()), "size {bad}: {:?}", ranked[0]);
        assert_eq!(ranked[0].concept.name, "tiger", "size {bad}");
        let (g, _) = e.name_described(k, &d).unwrap();
        assert_eq!(g.concept.name, "tiger", "size {bad}");
        assert!(!g.matched.contains(&0), "a size that says nothing matches nothing");
        for c in &k.concepts {
            let f = fit(k, c, &Cue::Size(bad));
            assert!((0.0..=1.0).contains(&f), "{} fits size {bad} by {f}", c.name);
        }
    }
    // Sizes, colors and habitats that are not finite (or sizes that are not positive) are
    // refused when the knowledge is read.
    for size in ["0", "-3", "NaN", "inf"] {
        let concepts = format!("x\t\tdog\t{size}\t\t\t\t\t\t\n");
        assert!(Knowledge::parse(&concepts, "", "", "").is_err(), "size {size}");
    }
    assert!(Knowledge::parse("", "red\tNaN\t0\t0\n", "", "").is_err());
    assert!(Knowledge::parse("", "", "lake\t1\tinf\t0\t0\n", "").is_err());
    for size in ["0", "-1", "huge"] {
        assert!(Knowledge::parse("", "", "", &format!("big\tsize\t{size}\n")).is_err(), "lexicon size {size}");
    }
    // A kind fit that is not a number counts as no fit.
    let d = read_description("a bird that cannot fly and lives in the antarctica", k);
    let ranked = rank(k, &d, &|c, _| if c.name == "camel" { f32::NAN } else { 0.5 });
    assert!(ranked.iter().all(|g| g.score.is_finite()));
    assert_eq!(ranked[0].concept.name, "penguin");
}

/// A dog that is white, with an exemplar, a grey dog, whose color is `grey` in CIELAB.
fn dogs(grey: [f32; 3]) -> Knowledge {
    let colors = format!("white\t100\t0\t0\nblack\t0\t0\t0\ngrey\t{}\t{}\t{}\n", grey[0], grey[1], grey[2]);
    let concepts = "dog\t\tdog\t60\twhite\t\t\t\t\tloyal\ngrey dog\tdog\tdog\t60\tgrey\t\t\t\t\tloyal\n";
    Knowledge::parse(concepts, &colors, "", "").unwrap()
}

#[test]
fn an_exemplar_wins_only_a_true_tie() {
    let white = Description { cues: vec![Cue::Color("white".into())], said: vec!["white".into()], kinds: vec![] };
    // The grey is almost white: the exemplar fits a little worse (0.99), and must not
    // overtake the prototype by its edge.
    let k = dogs([99.7, 0.0, 0.0]);
    let ranked = rank(&k, &white, &|_, _| 0.5);
    assert_eq!(ranked[0].concept.name, "dog", "{ranked:?}");
    assert!(ranked[0].score > ranked[1].score);
    assert_eq!(ranked[0].score, 1.0, "the score is the mean fit, with nothing added");
    // When both fit exactly as well, the exemplar answers first, as in DUAL-PECCS, whatever
    // order the cues were given in.
    let loyal = Description { cues: vec![Cue::Trait("loyal".into())], said: vec!["loyal".into()], kinds: vec![] };
    let ranked = rank(&k, &loyal, &|_, _| 0.5);
    assert_eq!(ranked[0].concept.name, "grey dog");
    assert_eq!(ranked[0].score, ranked[1].score);
    let both = |cues: Vec<Cue>| Description { said: vec![String::new(); cues.len()], cues, kinds: vec![] };
    let k = dogs([0.0, 0.0, 0.0]);
    // dog fits white 1 and black ~0.04; grey dog (black here) the other way round.
    for cues in [
        vec![Cue::Color("white".into()), Cue::Color("black".into()), Cue::Trait("loyal".into())],
        vec![Cue::Trait("loyal".into()), Cue::Color("black".into()), Cue::Color("white".into())],
    ] {
        let ranked = rank(&k, &both(cues), &|_, _| 0.5);
        assert_eq!(ranked[0].score, ranked[1].score);
        assert_eq!(ranked[0].concept.name, "grey dog");
    }
}

#[test]
fn an_exemplar_below_the_lowest_fit_is_no_answer() {
    // The grey fits white at 0.495, under the lowest fit an answer may have (0.5): the edge
    // an exemplar has in a tie must not lift it over.
    let e = engine();
    let mut k = dogs([100.0 - 30.0 * 0.495f32.ln().abs(), 0.0, 0.0]);
    k.concepts.iter_mut().find(|c| c.name == "dog").unwrap().colors = vec!["black".into()];
    let grey = k.concepts.iter().find(|c| c.name == "grey dog").unwrap();
    let f = fit(&k, grey, &Cue::Color("white".into()));
    assert!((0.49..0.5).contains(&f), "{f}");
    let white = Description { cues: vec![Cue::Color("white".into())], said: vec!["white".into()], kinds: vec![] };
    assert!(rank(&k, &white, &|_, _| 0.5)[0].score < 0.5);
    assert!(e.name_described(&k, &white).is_none());
}
