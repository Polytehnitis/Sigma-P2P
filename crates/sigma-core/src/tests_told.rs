//! Told knowledge: facts and rules in plain English, deduction, and questions about them.

use super::*;
use crate::told::{Clause, Reply, ToldKb};

fn kb(sentences: &[&str]) -> ToldKb {
    let mut kb = ToldKb::default();
    for s in sentences {
        kb.tell(s).unwrap_or_else(|e| panic!("{s}: {e}"));
    }
    kb
}

fn ask(kb: &ToldKb, q: &str) -> String {
    match kb.answer(q) {
        Some(Reply::Answer(a)) => a,
        Some(r) => r.text(),
        None => "-".into(),
    }
}

/// AD-CASPAR's "Colonel West" knowledge base (kbs/west25.txt), from the AIMA crime example.
const WEST: &[&str] = &[
    "Colonel West is American.",
    "Cuba is a hostile nation.",
    "missiles are weapons.",
    "Colonel West sells missiles to Cuba.",
    "When an American sells weapons to a hostile nation, that American is a criminal.",
];

#[test]
fn facts_become_atoms() {
    let k = kb(&["Colonel West sells missiles to Cuba."]);
    let Clause::Fact { atoms, negative } = &k.entries()[0].clause else { panic!() };
    assert!(!negative);
    let text: Vec<String> = atoms.iter().map(|a| a.to_string()).collect();
    assert!(text.contains(&"agent(#0.1, colonel west)".to_string()), "{text:?}");
    assert!(text.iter().any(|a| a.starts_with("missile(")), "{text:?}");
    assert!(text.iter().any(|a| a.starts_with("to(") && a.ends_with("cuba)")), "{text:?}");
    let kb2 = kb(&["Cuba is a hostile nation."]);
    let facts: Vec<String> = kb2.facts().map(|a| a.to_string()).collect();
    assert_eq!(facts, ["nation(cuba)", "hostile(cuba)"]);
}

#[test]
fn rules_from_english() {
    let kb = kb(WEST);
    assert!(matches!(kb.entries()[2].clause, Clause::Rule { .. }), "generic plural");
    assert!(matches!(kb.entries()[4].clause, Clause::Rule { .. }), "when … , …");
    assert!(kb.facts().any(|a| a.to_string() == "criminal(colonel west)"), "{:?}", kb.facts().collect::<Vec<_>>());
}

#[test]
fn polar_questions() {
    let kb = kb(WEST);
    let a = ask(&kb, "Is Colonel West a criminal?");
    assert!(a.starts_with("Yes"), "{a}");
    assert!(a.contains("When an American sells weapons"), "{a}");
    assert_eq!(ask(&kb, "Is Cuba hostile?"), "Yes.");
    assert_eq!(ask(&kb, "Does Colonel West sell missiles to Cuba?"), "Yes.");
    assert!(ask(&kb, "Does Colonel West sell weapons?").starts_with("Yes"));
    assert!(ask(&kb, "Is Cuba a criminal?").starts_with("I don't know"));
}

#[test]
fn wh_questions() {
    let kb = kb(WEST);
    assert_eq!(ask(&kb, "Who is a criminal?"), "Colonel West.");
    assert_eq!(ask(&kb, "Who sells missiles?"), "Colonel West.");
    assert_eq!(ask(&kb, "What does Colonel West sell?"), "Missiles.");
    assert_eq!(ask(&kb, "Who does Colonel West sell missiles to?"), "Cuba.");
    assert_eq!(ask(&kb, "To whom does Colonel West sell missiles?"), "Cuba.");
    assert_eq!(ask(&kb, "Which nation does Colonel West sell weapons to?"), "Cuba.");
    assert_eq!(ask(&kb, "What is Cuba?"), "Cuba is a hostile nation.");
}

#[test]
fn where_and_when() {
    let kb = kb(&[
        "Barack Obama became the president of the United States in 2009.",
        "The keys are in the kitchen.",
        "Brenna was born in Chicago.",
    ]);
    assert_eq!(ask(&kb, "When did Barack Obama become president?"), "In 2009.");
    assert_eq!(ask(&kb, "Did Barack Obama become the president of the United States?"), "Yes.");
    assert_eq!(ask(&kb, "Where are the keys?"), "In the kitchen.");
    assert_eq!(ask(&kb, "Where was Brenna born?"), "In Chicago.");
}

#[test]
fn wordnet_kinds_and_synonyms_count() {
    // No rule says a missile is a weapon: WordNet does.
    let kb = kb(&["Colonel West sells missiles to Cuba.", "Nono bought a car."]);
    assert_eq!(ask(&kb, "Does Colonel West sell weapons?"), "Yes.");
    assert_eq!(ask(&kb, "Who purchased an automobile?"), "Nono.");
}

#[test]
fn negative_facts_and_closest() {
    let kb = kb(&["Rex is a dog.", "Rex does not bark.", "Cats chase mice."]);
    assert_eq!(ask(&kb, "Does Rex bark?"), "No.");
    let a = ask(&kb, "Do cats chase dogs?");
    assert!(a.starts_with("I don't know. The closest thing you told me is \"Cats chase mice\""), "{a}");
    assert!(kb.answer("What is the capital of France?").is_some_and(|r| matches!(r, Reply::Unknown { .. })));
}

#[test]
fn pronouns_refer_back() {
    let kb = kb(&["Rex is a dog.", "He chases cats.", "When a dog chases a cat, it is happy."]);
    assert_eq!(ask(&kb, "Who chases cats?"), "Rex.");
    assert_eq!(ask(&kb, "Is Rex happy?").split('.').next(), Some("Yes"));
}

#[test]
fn generic_and_relative_rules() {
    let kb =
        kb(&["All dogs are animals.", "An animal that eats meat is a carnivore.", "Rex is a dog.", "Rex eats meat."]);
    assert!(ask(&kb, "Is Rex a carnivore?").starts_with("Yes"));
    assert!(ask(&kb, "Is Rex an animal?").starts_with("Yes"));
}

#[test]
fn not_statements() {
    let mut kb = ToldKb::default();
    for s in ["What is a dog?", "I want to back up my files.", "back up my files", ""] {
        assert!(kb.tell(s).is_err(), "{s}");
    }
}

#[test]
fn forget_and_load() {
    let mut kb = kb(WEST);
    assert!(kb.forget("Colonel West sells missiles to Cuba"));
    assert!(!kb.forget("Colonel West sells missiles to Cuba"));
    assert!(ask(&kb, "Is Colonel West a criminal?").starts_with("I don't know"));
    let failed = kb.load(&WEST.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert!(failed.is_empty());
    assert!(ask(&kb, "Is Colonel West a criminal?").starts_with("Yes"));
    assert!(ask(&kb, "What do you know about Cuba?").contains("Cuba is a hostile nation."));
}

#[test]
fn engine_answers_told_before_builtin() {
    let mut e = SigmaEngine::new();
    e.install_starting_knowledge(&NodeIdentity::generate()).unwrap();
    for s in WEST {
        e.tell(s).unwrap();
    }
    assert!(e.answer_text("Is Colonel West a criminal?").unwrap().starts_with("Yes"));
    // Built-in knowledge still answers what was not told.
    assert_eq!(e.answer_text("what is 47 plus 38?").as_deref(), Some("47 plus 38 is 85."));
}

#[test]
fn adcaspar_sentences() {
    // Sentences in the style of AD-CASPAR's test knowledge bases, and its README's questions.
    let kb = kb(&[
        "Barack Obama is an African man",
        "Barack Obama was the president of United States",
        "Barack Obama became president of United States in 2009",
        "Donald Trump is an evil man",
        "Donald Duck walked along the road",
        "Michelle Pfitzer tried to conquer the last island of America",
        "The Lord of the Rings is a best seller on the field of fantasy literature",
        "Tolkien is a fantasy author",
        "Hamlet was written by Shakespeare",
        "Barack Obama hates slowly the evil Donald Trump",
        "If Donald Trump is an evil man, Donald Trump rules the world",
    ]);
    assert_eq!(ask(&kb, "Who is Donald Trump?"), "Donald Trump is an evil man.");
    assert_eq!(ask(&kb, "Who was the president of United States?"), "Barack Obama.");
    assert_eq!(ask(&kb, "Barack Obama became president of United States in 2009?"), "Yes.");
    assert_eq!(ask(&kb, "When did Barack Obama become president?"), "In 2009.");
    assert_eq!(ask(&kb, "Who is a fantasy author?"), "Tolkien.");
    assert_eq!(ask(&kb, "Where did Donald Duck walk?"), "Along the road.");
    assert_eq!(ask(&kb, "Who wrote Hamlet?"), "Shakespeare.");
    assert_eq!(ask(&kb, "What does Barack Obama hate?"), "The evil Donald Trump.");
    assert_eq!(ask(&kb, "Who tried to conquer the island?"), "Michelle Pfitzer.");
    assert!(ask(&kb, "Does Donald Trump rule the world?").starts_with("Yes. That follows from \"If Donald Trump"));
}

#[test]
fn told_sentences_are_stored_in_order_and_synced() {
    let dir = std::env::temp_dir().join(format!("sigma-told-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = FactorStore::open(dir.join("a.redb")).unwrap();
    let b = FactorStore::open(dir.join("b.redb")).unwrap();
    for s in WEST {
        a.save_told(s).unwrap();
    }
    let told = a.load_told().unwrap();
    assert_eq!(told.len(), WEST.len());
    assert_eq!(told[0], WEST[0]);
    assert_eq!(told[4], WEST[4]);
    // A paired device gets them, and its running engine reasons with them.
    let mut other = SigmaEngine::new();
    let from = a.load_or_create_identity().unwrap().author_pubkey();
    let report = b.merge_sync_state(from, a.export_sync_state().unwrap()).unwrap();
    b.refresh_engine(&mut other, &report).unwrap();
    assert!(other.answer_text("Is Colonel West a criminal?").unwrap().starts_with("Yes"));
    // Forgetting one there forgets it here.
    assert!(b.delete_told("colonel west sells missiles to cuba").unwrap());
    assert!(!b.delete_told("Colonel West sells missiles to Cuba.").unwrap());
    let mut engine = SigmaEngine::new();
    engine.load_told(&a.load_told().unwrap());
    let report = a.merge_sync_state(from, b.export_sync_state().unwrap()).unwrap();
    a.refresh_engine(&mut engine, &report).unwrap();
    assert_eq!(engine.told().entries().len(), WEST.len() - 1);
    assert!(engine.answer_text("Is Colonel West a criminal?").unwrap().starts_with("I don't know"));
    assert!(a.save_told(&"x".repeat(crate::told::MAX_SENTENCE + 1)).is_err());
}

#[test]
fn sentences_from_a_file_and_a_spreadsheet_back() {
    use crate::told::split_sentences;
    let text = "# AD-CASPAR's west25\nColonel West is American. Cuba is a hostile nation.\n\nmissiles are weapons\nMr. West sells missiles to Cuba; the end\n";
    assert_eq!(
        split_sentences(text),
        [
            "Colonel West is American.",
            "Cuba is a hostile nation.",
            "missiles are weapons",
            "Mr. West sells missiles to Cuba; the end"
        ]
    );
    let kb = kb(WEST);
    let csv = kb.to_csv();
    let rows: Vec<&str> = csv.trim_end().split("\r\n").collect();
    assert!(rows[0].ends_with("kind,sentence,logic"));
    assert_eq!(rows.len(), 1 + WEST.len() + 2, "two derived facts: {csv}");
    assert!(rows[2].starts_with("fact,Cuba is a hostile nation,nation(cuba) ∧ hostile(cuba)"));
    assert!(rows[5].starts_with(
        "rule,\"When an American sells weapons to a hostile nation, that American is a criminal\",\"american(?1)"
    ));
    assert!(
        rows.iter().any(|r| r.starts_with("derived,\"from: When an American") && r.ends_with("criminal(colonel west)")),
        "{csv}"
    );
}

/// A command is not a fact: "Turn off the lights" was once read as a "turn" that "offs" the
/// lights, and remembered instead of done.
#[test]
fn commands_are_not_remembered_as_facts() {
    let mut kb = ToldKb::default();
    for s in [
        "Turn off the lights.",
        "Back up my files",
        "Back up my files now.",
        "Go back up my files",
        "Please turn on the heater",
    ] {
        assert!(kb.tell(s).is_err(), "{s} was remembered");
    }
    // Facts whose subject could also be a verb still are.
    kb.tell("Rain falls.").unwrap();
    kb.tell("Water boiled at 100 degrees.").unwrap();
    kb.tell("Water is wet.").unwrap();
    kb.tell("Dogs bark.").unwrap();
}
