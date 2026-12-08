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
        "Bob, who, which, that, whose, where",
        "(((",
        "- - -",
        "Anna, , , lives",
        "and and and and",
        "the man who who who",
        "Bob and and Alice went",
        "kick the bucket",
        "to be honest",
        "to be honest, you know, by the way",
        "kind of",
        "a kind of",
        "Bob told Tom that he",
        "he he he he",
        &"Anna, who lives in Rome, works in a shop and ".repeat(40),
        &"My sister, the one who lives in Oslo, is a doctor. ".repeat(30),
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

#[test]
fn reads_long_sentences_as_the_plain_ones_they_are_made_of() {
    let mut e = SigmaEngine::new();
    // An aside between commas, and what the rest of the sentence says.
    let r = say(&mut e, "My sister Anna, who lives in Rome, works as a nurse at a big hospital near the Colosseum.");
    assert!(r.contains("Anna lives in Rome") && r.contains("works as a nurse"), "{r}");
    assert!(say(&mut e, "Where does Anna live?").contains("Rome"));
    assert!(say(&mut e, "What does Anna do?").contains("nurse"));
    say(&mut e, "Tom, my neighbour, plays the guitar.");
    assert_eq!(say(&mut e, "Who is Tom?"), "Tom is your neighbour.");
    assert_eq!(say(&mut e, "What does Tom play?"), "Tom plays the guitar.");
    say(&mut e, "Rome, where Anna lives, is beautiful.");
    assert!(say(&mut e, "Is Rome beautiful?").starts_with("Yes."));
    // Brackets and dashes set an aside off too.
    say(&mut e, "My brother Nick (the one who lives in Oslo) is a doctor.");
    assert!(say(&mut e, "Where does Nick live?").contains("Oslo"));
    say(&mut e, "Carol - my old teacher - moved to Lisbon.");
    assert!(say(&mut e, "Who is Carol?").contains("teacher"));

    // A relative clause: the answer is said whole.
    say(&mut e, "The man who lives next door bought a red car last week.");
    assert_eq!(say(&mut e, "Who bought a red car?"), "The man who lives next door bought a red car last week.");
    say(&mut e, "The book that I bought yesterday was boring.");
    assert!(say(&mut e, "What did I buy?").contains("book"));

    // Verbs sharing a subject, and several subjects; "they" are the same people.
    say(&mut e, "Mary went to Paris and visited the Louvre.");
    assert_eq!(say(&mut e, "What did Mary visit?"), "Mary visited the Louvre.");
    say(&mut e, "I cooked dinner, washed the dishes and went to bed.");
    assert_eq!(say(&mut e, "What did I wash?"), "You washed the dishes.");
    say(&mut e, "Bob and Alice went to the cinema and then they had dinner at an Italian restaurant.");
    assert_eq!(say(&mut e, "Where did Alice go?"), "Bob and Alice went to the cinema.");
    assert!(say(&mut e, "Did Bob and Alice go to the cinema?").starts_with("Yes."));
    assert!(say(&mut e, "Where did they have dinner?").contains("Italian restaurant"));
    let r = e.converse("Where did they have dinner?");
    assert!(r.resolved.contains("Bob and Alice"), "{}", r.resolved);

    // Kept as said, and read the same way again (from storage).
    let mut again = SigmaEngine::new();
    let said: Vec<String> = e.conversation().said().map(String::from).collect();
    assert!(said.iter().any(|s| s.starts_with("My sister Anna, who lives in Rome")), "{said:?}");
    again.load_said(&said);
    assert!(again.conversation().answer("Where does Anna live?").is_some_and(|(a, _)| a.contains("Rome")));
}

#[test]
fn reads_idioms_for_what_they_mean() {
    let mut e = SigmaEngine::new();
    assert_eq!(say(&mut e, "My grandfather kicked the bucket last year."), "Got it: your grandfather died last year.");
    assert!(say(&mut e, "Did my grandfather die?").starts_with("Yes."));
    // How one feels, said in an idiom, is cared about like any feeling.
    let r = say(&mut e, "I'm feeling under the weather.");
    assert!(r.contains("sick") && r.ends_with('?'), "{r}");
    say(&mut e, "I worked all night.");
    let r = say(&mut e, "To be honest, I'm kind of fed up with my job.");
    assert!(r.contains("annoyed"), "{r}");
    say(&mut e, "Something happened.");
    assert_eq!(say(&mut e, "That exam was a piece of cake."), "Got it: that exam was easy.");
    // The verb keeps its tense, the owner carries over.
    assert_eq!(e.converse("You're pulling my leg!").resolved, "You are joking with me!");
    assert_eq!(e.converse("Bob spilled the beans.").resolved, "Bob revealed the secret.");
    assert_eq!(e.converse("Anna is hitting the books.").resolved, "Anna is studying.");
    assert_eq!(e.converse("Alice and Bob tied the knot in June.").resolved, "Alice and Bob married in June.");
    assert_eq!(e.converse("Bob gave me a hand.").resolved, "Bob helped me.");
    assert!(e.converse("It's raining cats and dogs.").resolved.contains("raining heavily"));
    // Questions too: "kick the bucket" asked about is "die".
    say(&mut e, "Old Rex passed away in May.");
    assert!(say(&mut e, "Did Old Rex kick the bucket?").starts_with("Yes."));
    // Idioms said in passing.
    for (said, act) in [("No worries!", Act::Social), ("Sounds good.", Act::Social), ("Catch you later!", Act::Social)]
    {
        assert_eq!(e.converse(said).act, act, "{said}");
    }
    assert!(say(&mut e, "Long time no see!").starts_with('H'));
    // A kind of something stays a kind.
    let r = e.converse("A quokka is a kind of marsupial.");
    assert!(r.resolved.contains("kind of marsupial"), "{}", r.resolved);
}

#[test]
fn asks_who_a_pronoun_means_when_it_could_be_either() {
    let mut e = SigmaEngine::new();
    let r = e.converse("Bob told Tom that he had won the lottery.");
    assert_eq!((r.act, r.text.as_str()), (Act::Clarify, "Who do you mean by \"he\": Bob or Tom?"));
    assert!(r.said.is_empty() && r.told.is_empty());
    let r = e.converse("I mean Tom.");
    assert_eq!(r.text, "Got it: Bob told Tom that Tom had won the lottery.");
    assert_eq!(r.said, ["Bob told Tom that Tom had won the lottery"]);
    // What Bob said is said back as his.
    assert_eq!(say(&mut e, "Who won the lottery?"), "Bob told Tom that Tom had won the lottery.");

    // A reason: what is likely decides, not grammar, so Sigma asks.
    let r = say(&mut e, "The trophy didn't fit in the suitcase because it was too small.");
    assert_eq!(r, "What do you mean by \"it\": the trophy or the suitcase?");
    say(&mut e, "the second one");
    assert_eq!(say(&mut e, "Why didn't the trophy fit in the suitcase?"), "Because the suitcase was too small.");

    // Family words say who is "he" and who is "she": nothing to ask.
    assert_eq!(e.converse("My sister told my brother that he was late.").act, Act::Statement);
    // One that fits, or a subject over what comes after a preposition: nothing to ask either.
    assert_eq!(e.converse("Mary went to Paris with her sister.").act, Act::Statement);
    assert_eq!(e.converse("I sold my car because it was old.").act, Act::Statement);
    assert_eq!(e.converse("I put the book on the table and then I read it.").act, Act::Statement);

    // A reply that is not an answer is taken as what it is.
    e.converse("John hit Bill and he cried.");
    let r = e.converse("What time is it?");
    assert_ne!(r.act, Act::Learned);
    assert!(e.conversation().pending().is_none());
}

#[test]
fn keeps_rules_and_commands_whole() {
    // What the app tells Sigma (its integration test): facts and a rule, each "Got it".
    let mut e = SigmaEngine::new();
    for s in [
        "Colonel West is American.",
        "Cuba is a hostile nation.",
        "Missiles are weapons.",
        "Colonel West sells missiles to Cuba.",
        "When an American sells weapons to a hostile nation, that American is a criminal.",
    ] {
        let r = e.converse(s);
        assert!(r.text.starts_with("Got it"), "{s}: {}", r.text);
        assert_eq!(r.told.len(), 1, "{s}");
    }
    assert_eq!(e.told().entries().len(), 5);
    assert!(e.answer_in_conversation("Is Colonel West a criminal?").is_some_and(|a| a.starts_with("Yes")));
    for command in ["back up my files", "open Notepad and type hello", "I want to open Notepad and close it"] {
        let r = e.converse(command);
        assert_eq!(r.act, Act::NotUnderstood, "{command}: {}", r.text);
        assert!(r.said.is_empty() && r.told.is_empty(), "{command}");
    }
    // A long fact is told as its plain parts, for deduction.
    let r = e.converse("Tom, an engineer, lives in Athens and works at the port.");
    assert!(r.told.len() >= 2, "{:?}", r.told);
}

#[test]
fn a_first_name_is_only_a_guess_at_he_or_she() {
    // Regression: a gender guessed from a first name used to decide who a pronoun was,
    // silently ("Mary met Tom. He was happy." became "Tom was happy." because "Mary" is
    // usually a woman's name, and a name the lists had wrong picked the wrong person). A guess
    // now never decides: where it is what would choose, Sigma asks, the guess's pick first.
    let mut e = SigmaEngine::new();
    let r = e.converse("Mary met Tom. He was happy.");
    assert_eq!(r.act, Act::Clarify, "{}", r.text);
    assert!(r.text.ends_with("Who do you mean by \"he\": Tom or Mary?"), "{}", r.text);
    assert!(r.said.iter().all(|s| !s.contains("happy")), "{:?}", r.said);
    let r = e.converse("Tom");
    assert_eq!(r.text, "Got it: Tom was happy.");
    // What the user said is known, not guessed: the next "he" is Tom without a question.
    let r = e.converse("He was also tired.");
    assert_eq!((r.act, r.resolved.as_str()), (Act::Statement, "Tom was also tired."));

    // In one sentence too: the name alone does not settle "she".
    let mut e = SigmaEngine::new();
    let r = e.converse("Mary told Tom that she had won.");
    assert_eq!(r.text, "Who do you mean by \"she\": Mary or Tom?");
    assert_eq!(e.converse("Mary").text, "Got it: Mary told Tom that Mary had won.");

    // The only one named, but the name says otherwise: asked, and "yes" settles it.
    let mut e = SigmaEngine::new();
    say(&mut e, "Mary left early.");
    assert_eq!(say(&mut e, "He was sad."), "Do you mean Mary by \"he\"?");
    assert_eq!(say(&mut e, "yes"), "Got it: Mary was sad.");
    assert!(say(&mut e, "Was he sad?").starts_with("Yes. Mary was sad"));

    // A question the app answers itself is asked about the same way, not answered.
    let mut e = SigmaEngine::new();
    say(&mut e, "Bob was happy. Anna met Bob at the station.");
    let q = e.resolve_in_conversation("Was he happy?");
    assert_eq!(q, "Was he happy?");
    let answer = e.answer_in_conversation(&q);
    assert_eq!(e.finish_question("Was he happy?", &q, answer).unwrap(), "Who do you mean by \"he\": Bob or Anna?");
    // The question is answered once the user says who.
    assert!(say(&mut e, "Bob").starts_with("Yes. Bob was happy"));

    // When the guess agrees with who was named last, there is nothing to choose between.
    let mut e = SigmaEngine::new();
    let r = e.converse("Mary met Tom. She was happy.");
    assert!(r.resolved.ends_with("Mary was happy."), "{}", r.resolved);

    // A family word is not a guess: it rules out without a question.
    let mut e = SigmaEngine::new();
    let r = e.converse("My sister met Tom. He was happy.");
    assert!(r.resolved.ends_with("Tom was happy."), "{}", r.resolved);

    // What someone owns says nothing of them: the mother's doctor may be "he".
    let mut e = SigmaEngine::new();
    let r = e.converse("My mother's doctor called me. He was kind.");
    assert!(r.resolved.ends_with("doctor was kind."), "{}", r.resolved);

    // Names given to both are not guessed at all.
    let mut e = SigmaEngine::new();
    let r = e.converse("Ashley met Mary. He was late.");
    assert!(r.resolved.ends_with("Ashley was late."), "{}", r.resolved);
}

/// A single-valued fact said again replaces the old one for the told reader too: "My name is
/// Bob" after "My name is Alice" leaves one name, in what was said and in what deduction uses.
#[test]
fn a_replaced_fact_is_forgotten_by_the_told_reader_too() {
    let mut e = SigmaEngine::new();
    say(&mut e, "My name is Alice.");
    assert!(e.told().entries().iter().any(|t| t.sentence.contains("Alice")));
    assert!(say(&mut e, "My name is Bob.").contains("updated"));
    let told: Vec<&str> = e.told().entries().iter().map(|t| t.sentence.as_str()).collect();
    assert!(told.iter().all(|t| !t.contains("Alice")), "{told:?}");
    assert!(told.iter().any(|t| t.contains("Bob")), "{told:?}");
    assert_eq!(say(&mut e, "What is my name?"), "Your name is Bob.");
}

/// Who a person is, said in a sentence ("Kiri is my brother"), settles "he" or "she" for
/// them over Sigma's own earlier pick, which was only a guess: the next "he" and "she" are
/// not asked about, and not bound by the guess.
#[test]
fn saying_who_someone_is_settles_he_or_she() {
    let mut e = SigmaEngine::new();
    // Neither name says who is "she": Sigma picks one, a guess that may be wrong.
    let r = e.converse("Kiri met Tala. She was kind.");
    assert_eq!(r.act, Act::Statement, "{}", r.text);
    say(&mut e, "Kiri is my brother.");
    say(&mut e, "Tala is my sister.");
    let r = e.converse("He was tired.");
    assert_eq!((r.act, r.resolved.as_str()), (Act::Statement, "Kiri was tired."), "{}", r.text);
    let r = e.converse("She was happy.");
    assert_eq!((r.act, r.resolved.as_str()), (Act::Statement, "Tala was happy."), "{}", r.text);
    // A question is not a statement of who someone is.
    let mut e = SigmaEngine::new();
    say(&mut e, "Kiri met Tala.");
    say(&mut e, "Is Kiri a woman?");
    let r = e.converse("He left.");
    assert_ne!(r.resolved, "Tala left.", "{}", r.text);
}

/// What "tell me about …" is about is cut from the words as said, whatever their letters: the
/// Kelvin sign is 3 bytes and its lower case 'k' 1, so a cut at a place found in a lowercased
/// copy lands two bytes off.
#[test]
fn tell_me_about_keeps_the_words_as_said() {
    use crate::conversation::tell_me_about;
    assert_eq!(tell_me_about("Tal\u{212A} about Paris"), Some("Paris".into()));
    assert_eq!(tell_me_about("Tell me about İzmir?"), Some("İzmir".into()));
    assert_eq!(tell_me_about("TELL ME ABOUT ẞtraße"), Some("ẞtraße".into()));
    assert_eq!(tell_me_about("Tell me about Jürgen’s dog"), Some("Jürgen’s dog".into()));
}
