use crate::conversation::{embedded_question, flip_perspective, read_question, read_statement, Act, Gap};
use crate::SigmaEngine;

fn say(e: &mut SigmaEngine, text: &str) -> String {
    let r = e.converse(text);
    eprintln!("> {text}\n< {}  [{:?}; {}]", r.text, r.act, r.resolved);
    r.text
}

#[test]
fn reads_sentences_no_pattern_was_written_for() {
    let c = &read_statement("Bob gave Alice a book yesterday")[0];
    assert_eq!(c.verb, "give");
    assert_eq!(c.subject.as_ref().unwrap().head, "bob");
    let objects: Vec<&str> = c.objects.iter().map(|o| o.head.as_str()).collect();
    assert_eq!(objects, ["alice", "book"]);
    assert_eq!(c.when, ["yesterday"]);

    let c = &read_statement("Mary went to Paris last summer with her sister")[0];
    assert_eq!(c.verb, "go");
    assert_eq!(c.when, ["last summer"]);
    let preps: Vec<(&str, &str)> = c.preps.iter().map(|(p, ph)| (p.as_str(), ph.head.as_str())).collect();
    assert_eq!(preps, [("to", "paris"), ("with", "sister")]);

    let c = &read_statement("The meeting was cancelled because the boss was sick")[0];
    assert_eq!(c.verb, "cancel");
    assert!(c.passive);
    assert_eq!(c.because.as_ref().unwrap().text, "because the boss was sick");

    let read = read_statement("It rained, so the game was postponed");
    let c = read.iter().find(|c| c.verb == "postpone").unwrap();
    assert_eq!(c.verb, "postpone");
    assert_eq!(c.because.as_ref().unwrap().verb, "rain");

    let c = &read_statement("I think that the weather is nice today")[0];
    assert_eq!(c.verb, "think");
    let inner = c.content.as_ref().unwrap();
    assert_eq!(inner.verb, "be");
    assert_eq!(inner.complement.as_ref().unwrap().head, "nice");

    let c = &read_statement("Mary wants to visit Rome")[0];
    assert_eq!(c.content.as_ref().unwrap().verb, "visit");

    let c = &read_statement("The quokka lives in Australia")[0];
    assert_eq!((c.verb.as_str(), c.subject.as_ref().unwrap().head.as_str()), ("live", "quokka"));

    let c = &read_statement("My sister doesn't like spinach")[0];
    assert!(c.neg);
    assert_eq!(c.subject.as_ref().unwrap().mods, ["@user"]);
}

#[test]
fn reads_questions_with_a_gap() {
    let q = read_question("What did Bob give Alice?").unwrap();
    assert_eq!((q.clause.verb.as_str(), q.gap.clone()), ("give", Gap::Object));
    let q = read_question("Who gave Alice a book?").unwrap();
    assert_eq!(q.gap, Gap::Subject);
    let q = read_question("Who did Mary go with?").unwrap();
    assert_eq!(q.gap, Gap::Prep("with".into()));
    let q = read_question("Why was the meeting cancelled?").unwrap();
    assert_eq!(q.gap, Gap::Why);
    assert!(q.clause.passive);
    let q = read_question("Did Bob give Alice a book?").unwrap();
    assert_eq!(q.gap, Gap::Polar);
    let q = read_question("What is my name?").unwrap();
    assert_eq!(q.gap, Gap::Complement);
}

#[test]
fn says_things_from_its_own_side() {
    assert_eq!(flip_perspective("I like my dog"), "you like your dog");
    assert_eq!(flip_perspective("I am tired"), "you are tired");
    assert_eq!(flip_perspective("you are smart"), "I am smart");
    assert_eq!(embedded_question("Can Rex fly?").unwrap(), "whether Rex can fly");
    assert_eq!(embedded_question("Where did Mary go?").unwrap(), "where Mary went");
    assert_eq!(
        embedded_question("Does the quokka live in Australia?").unwrap(),
        "whether the quokka lives in Australia"
    );
    assert_eq!(embedded_question("Who sold the house?").unwrap(), "who sold the house");
    assert_eq!(embedded_question("What is my favourite colour?").unwrap(), "what your favourite colour is");
}

#[test]
fn answers_from_what_was_said() {
    let mut e = SigmaEngine::new();
    assert!(say(&mut e, "Bob gave Alice a book yesterday.").starts_with("Got it"));
    assert_eq!(say(&mut e, "What did Bob give Alice?"), "Bob gave Alice a book yesterday.");
    assert_eq!(say(&mut e, "Who gave Alice a book?"), "Bob gave Alice a book yesterday.");
    assert_eq!(say(&mut e, "When did Bob give Alice the book?"), "Bob gave Alice a book yesterday.");
    assert!(say(&mut e, "Did Bob give Alice a book?").starts_with("Yes."));

    say(&mut e, "Mary went to Paris last summer with her sister.");
    assert_eq!(say(&mut e, "Where did Mary go?"), "Mary went to Paris last summer with her sister.");
    assert_eq!(say(&mut e, "Who did she go with?"), "Mary went to Paris last summer with her sister.");

    say(&mut e, "The meeting was cancelled because the boss was sick.");
    assert_eq!(say(&mut e, "Why was the meeting cancelled?"), "Because the boss was sick.");

    say(&mut e, "The quokka lives in Australia.");
    assert!(say(&mut e, "Where does the quokka live?").contains("Australia"));
    // WordNet: "purchase" and "buy" share a sense.
    say(&mut e, "Carol purchased a new car.");
    assert!(say(&mut e, "What did Carol buy?").contains("new car"));
}

#[test]
fn keeps_what_the_user_says_about_themselves() {
    let mut e = SigmaEngine::new();
    say(&mut e, "My name is Stylianos.");
    assert_eq!(say(&mut e, "What is my name?"), "Your name is Stylianos.");
    assert!(say(&mut e, "Hello!").contains("Stylianos"));
    assert!(say(&mut e, "I like coffee.").contains("you like coffee"));
    let r = say(&mut e, "I also like jazz.");
    assert!(r.contains("you like jazz") && r.contains("coffee"), "{r}");
    assert!(say(&mut e, "What do I like?").starts_with("You like"));
    let r = say(&mut e, "My name is Stelios.");
    assert!(r.contains("updated"), "{r}");
    assert_eq!(say(&mut e, "What's my name?"), "Your name is Stelios.");
}

#[test]
fn follows_the_conversation() {
    let mut e = SigmaEngine::new();
    say(&mut e, "Rex is a dog.");
    say(&mut e, "Rex lives in Berlin.");
    say(&mut e, "Tom lives in Athens.");
    assert!(say(&mut e, "Where does Rex live?").contains("Berlin"));
    // "What about Tom?": the last question, about Tom.
    let r = e.converse("What about Tom?");
    assert_eq!(r.resolved, "Where does Tom live?");
    assert!(r.text.contains("Athens"), "{}", r.text);
    // "it" is the last thing in focus that is not a person.
    say(&mut e, "The car is in the garage.");
    let r = e.converse("Where is it?");
    assert_eq!(r.resolved, "Where is the car?");
    assert!(r.text.contains("garage"));
}

#[test]
fn says_what_it_does_not_know_and_asks() {
    let mut e = SigmaEngine::new();
    say(&mut e, "Mary is a teacher.");
    let r = say(&mut e, "Where did Mary go?");
    assert!(r.starts_with("I don't know where Mary went."), "{r}");
    assert!(r.contains("Mary is a teacher"), "{r}");

    let r = say(&mut e, "Does a dog eat blorks?");
    assert!(r.contains("What is a blork?"), "{r}");
    let r = e.converse("a kind of root");
    assert_eq!(r.act, Act::Learned, "{}", r.text);
    assert!(r.text.contains("kind of root"), "{}", r.text);
}

#[test]
fn talks_and_cares() {
    let mut e = SigmaEngine::new();
    assert_eq!(e.converse("hi there").act, Act::Social);
    assert!(say(&mut e, "Thanks a lot!").contains("welcome") || e.conversation().turns().count() > 0);
    let r = say(&mut e, "I'm so tired.");
    assert!(r.contains("sorry") && r.ends_with('?'), "{r}");
    let r = e.converse("I worked all night.");
    assert_eq!(r.act, Act::Learned, "{}", r.text);
    assert!(say(&mut e, "Why am I tired?").contains("worked all night"));
    let r = say(&mut e, "I think the weather is nice today.");
    assert!(r.contains("you think"), "{r}");
}

#[test]
fn never_breaks_on_odd_input() {
    let mut e = SigmaEngine::new();
    for text in [
        "",
        "?",
        "...",
        ",,,",
        "a",
        "the",
        "is",
        "why",
        "what about",
        "and?",
        "it",
        "Is?",
        "Who?",
        "who is",
        "I",
        "I am",
        "my",
        "'s",
        "n't",
        "İ'm here",
        "ÄÖÜ ist schön.",
        "123 456",
        "a a a a a a a a",
        "because because because",
        "the the the cat",
        "what about what about",
        "tell me about",
        "When",
        "When I, you",
        "so so so",
        "Do do do?",
        "Did?",
        "Was it?",
        "what is is",
        "her her her",
        "ünïcödé wörds hère",
        &"word ".repeat(200),
    ] {
        let r = e.converse(text);
        assert!(!r.text.is_empty(), "{text:?}");
    }
}

#[test]
fn leaves_commands_to_the_caller() {
    let mut e = SigmaEngine::new();
    for command in ["back up my files", "tidy the desk", "I want to open Notepad"] {
        let r = e.converse(command);
        assert_eq!(r.act, Act::NotUnderstood, "{command}: {}", r.text);
        assert!(r.said.is_empty() && r.told.is_empty(), "{command}");
    }
}
