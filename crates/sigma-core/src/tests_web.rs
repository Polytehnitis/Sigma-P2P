//! Looking answers up on the web: requests, reading responses, and learning what was found.

use super::*;
use crate::web::*;

const DDG_ABSTRACT: &str = r#"{"Abstract":"","AbstractText":"Albert Einstein was a German-born theoretical physicist who is best known for developing the theory of relativity. Einstein also made important contributions to quantum mechanics. He received the 1921 Nobel Prize in Physics.","AbstractSource":"Wikipedia","AbstractURL":"https://en.wikipedia.org/wiki/Albert_Einstein","Answer":"","Definition":"","Heading":"Albert Einstein","RelatedTopics":[],"Type":"A"}"#;
const DDG_EMPTY: &str = r#"{"Abstract":"","AbstractText":"","AbstractSource":"","AbstractURL":"","Answer":"","Definition":"","Heading":"","RelatedTopics":[],"Type":""}"#;
const DDG_ANSWER_OBJECT: &str =
    r#"{"AbstractText":"","Answer":{"from":"calculator","result":"4"},"Definition":"","Type":"E"}"#;
const WIKI: &str = r#"{"batchcomplete":true,"query":{"pages":[
 {"pageid":2,"ns":0,"title":"France","index":2,"extract":"France is a country in Western Europe.","fullurl":"https://en.wikipedia.org/wiki/France"},
 {"pageid":1,"ns":0,"title":"Paris","index":1,"extract":"Paris (French pronunciation: [paʁi]) is the capital and largest city of France, with an estimated population of 2,048,472 in January 2025. It is located on the Seine. It is a centre of finance.","fullurl":"https://en.wikipedia.org/wiki/Paris"}]}}"#;
const WIKI_DISAMBIGUATION: &str = r#"{"query":{"pages":[{"title":"Mercury","index":1,"extract":"Mercury may refer to:","fullurl":"x"},{"title":"Mercury (planet)","index":2,"extract":"Mercury is the first planet from the Sun and the smallest in the Solar System.","fullurl":"https://en.wikipedia.org/wiki/Mercury_(planet)"}]}}"#;

#[test]
fn explicit_requests_name_what_to_search_for() {
    assert_eq!(lookup_request("Google the speed of light").as_deref(), Some("the speed of light"));
    assert_eq!(lookup_request("Sigma, search Google for Marie Curie.").as_deref(), Some("Marie Curie"));
    assert_eq!(lookup_request("search the web for black holes").as_deref(), Some("black holes"));
    assert_eq!(lookup_request("look up Ada Lovelace").as_deref(), Some("Ada Lovelace"));
    assert_eq!(lookup_request("look Ada Lovelace up").as_deref(), Some("Ada Lovelace"));
    assert_eq!(lookup_request("google"), None);
    assert_eq!(lookup_request("what is the capital of France?"), None);
    assert_eq!(lookup_request("look at the screen"), None);
}

#[test]
fn only_factual_questions_about_the_world_are_searched() {
    assert!(worth_searching("What is the capital of France?"));
    assert!(worth_searching("who was Ada Lovelace"));
    assert!(worth_searching("Hey Sigma, how far is the Moon?"));
    // About Sigma's own world or the user: never sent to the web.
    assert!(!worth_searching("Is the door open?"));
    assert!(!worth_searching("Where are my keys?"));
    assert!(!worth_searching("What is your name?"));
    assert!(!worth_searching("what next?"));
    assert!(!worth_searching("what is it?"));
    assert!(is_unknown(None));
    assert!(is_unknown(Some("I don't know.")));
    assert!(!is_unknown(Some("I don't know. The closest thing you told me is \"x\" (75% of your question's words).")));
    // Questions about what the user told stay with what they told.
    let mut e = SigmaEngine::new();
    assert!(e.should_search_web("Who is a criminal?"));
    e.tell("When an American sells weapons to a hostile nation, that American is a criminal.").unwrap();
    assert!(!e.should_search_web("Who is a criminal?"));
    assert!(e.should_search_web("Who was Ada Lovelace?"));
    assert!(!is_unknown(Some("Paris.")));
}

#[test]
fn requests_are_built_from_the_question() {
    assert_eq!(search_terms("What is the capital of France?"), "capital of France");
    assert_eq!(search_terms("Who was Ada Lovelace?"), "Ada Lovelace");
    assert_eq!(search_terms("tell me about black holes"), "black holes");
    assert!(duckduckgo_url("capital of France").contains("q=capital+of+France&format=json"));
    assert!(wikipedia_url("C++ & Rust").contains("gsrsearch=C%2B%2B+%26+Rust&"));
    assert_eq!(google_url("speed of light?"), "https://www.google.com/search?q=speed+of+light%3F");
}

#[test]
fn duckduckgo_answers_are_read() {
    let f = read_duckduckgo(DDG_ABSTRACT, "Who was Albert Einstein?").unwrap();
    assert_eq!(f.source, "Wikipedia");
    assert_eq!(f.url, "https://en.wikipedia.org/wiki/Albert_Einstein");
    assert!(f.text.starts_with("Albert Einstein was a German-born theoretical physicist"));
    assert!(f.text.ends_with("quantum mechanics."), "two sentences: {}", f.text);
    assert!(f.say().ends_with("(from Wikipedia)"));
    assert_eq!(read_duckduckgo(DDG_EMPTY, "who is x"), None);
    assert_eq!(read_duckduckgo(DDG_ANSWER_OBJECT, "2+2"), None);
    assert_eq!(read_duckduckgo("not json", "x"), None);
    // An abstract about something else is not an answer.
    assert_eq!(read_duckduckgo(DDG_ABSTRACT, "What is the capital of Peru?"), None);
}

#[test]
fn wikipedias_best_match_is_read() {
    let f = read_wikipedia(WIKI, "What is the capital of France?").unwrap();
    assert_eq!(f.url, "https://en.wikipedia.org/wiki/Paris");
    assert!(f.text.starts_with("Paris (French pronunciation: [paʁi]) is the capital and largest city of France"));
    assert!(f.text.ends_with("on the Seine."), "{}", f.text);
    let f = read_wikipedia(WIKI_DISAMBIGUATION, "what is mercury").unwrap();
    assert!(f.text.starts_with("Mercury is the first planet"));
    assert_eq!(read_wikipedia(r#"{"batchcomplete":true}"#, "x"), None);
    // A list article's preamble is skipped (seen live for "capital of France").
    let list = r#"{"query":{"pages":[{"title":"List of capitals of France","index":1,"extract":"This is a chronological list of capitals of France. The capital of France has been Paris since its liberation in 1944.","fullurl":"u"}]}}"#;
    let f = read_wikipedia(list, "What is the capital of France?").unwrap();
    assert_eq!(f.text, "The capital of France has been Paris since its liberation in 1944.");
    let this = Found { text: "This is a list of things.".into(), source: "x".into(), url: String::new() };
    assert!(sentences_to_learn(&this).is_empty());
}

#[test]
fn sentences_end_where_they_end() {
    assert_eq!(
        first_sentences("St. Louis is a city. It is in Missouri. More.", 2),
        "St. Louis is a city. It is in Missouri."
    );
    assert_eq!(first_sentences("It weighs 3.5 kg. Then.", 1), "It weighs 3.5 kg.");
    assert_eq!(first_sentences("No stop at all", 1), "No stop at all");
    assert!(first_sentences(&"word ".repeat(400), 1).chars().count() <= MAX_ANSWER);
}

#[test]
fn what_is_found_becomes_a_fact_sigma_can_reason_with() {
    let f = read_wikipedia(WIKI, "What is the capital of France?").unwrap();
    let learn = sentences_to_learn(&f);
    assert_eq!(
        learn,
        [
            "Paris is the capital and largest city of France.",
            "Paris is the capital of France.",
            "Paris is the largest city of France."
        ]
    );
    // The reader takes the plain ones, and then answers from them.
    let mut e = SigmaEngine::new();
    let told: Vec<_> = learn.iter().filter(|s| e.tell(s).is_ok()).collect();
    assert!(told.len() >= 2, "{told:?}");
    assert_eq!(e.answer_text("What is the capital of France?").as_deref(), Some("Paris."));
    let f = read_wikipedia(WIKI_DISAMBIGUATION, "what is mercury").unwrap();
    assert_eq!(
        sentences_to_learn(&f),
        [
            "Mercury is the first planet from the Sun and the smallest in the Solar System.",
            "Mercury is the first planet from the Sun.",
            "Mercury is the smallest in the Solar System."
        ]
    );
    let none = Found { text: "Born 1815.".into(), source: "x".into(), url: String::new() };
    assert!(sentences_to_learn(&none).is_empty());
}

#[test]
fn learned_answers_are_kept_synced_and_asked_again_offline() {
    let mut e = SigmaEngine::new();
    assert!(e.answer_text("What is the speed of light?").is_none());
    assert!(e.learn_answer("google the speed of light", "The speed of light is 299,792,458 m/s. (from Wikipedia)"));
    assert!(e.answer_text("What is the speed of light?").unwrap().starts_with("The speed of light is 299,792,458"));
    assert_eq!(key("Google the speed of light"), key("what's the speed of light?"));

    let dir = std::env::temp_dir().join(format!("sigma-web-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = FactorStore::open(dir.join("a.redb")).unwrap();
    let b = FactorStore::open(dir.join("b.redb")).unwrap();
    a.save_learned("Who was Ada Lovelace?", "Ada Lovelace was an English mathematician.").unwrap();
    assert_eq!(a.load_learned().unwrap().len(), 1);
    assert!(a.save_learned("Who?", &"x".repeat(MAX_ANSWER + 100)).is_err());
    let from = a.load_or_create_identity().unwrap().author_pubkey();
    let report = b.merge_sync_state(from, a.export_sync_state().unwrap()).unwrap();
    let mut other = SigmaEngine::new();
    b.refresh_engine(&mut other, &report).unwrap();
    assert_eq!(
        other.answer_text("who was ada lovelace").as_deref(),
        Some("Ada Lovelace was an English mathematician.")
    );
    assert!(b.delete_learned("Who was Ada Lovelace?").unwrap());
    assert!(b.load_learned().unwrap().is_empty());
}

/// Lowercasing can lengthen a string ("İ" is 2 bytes, "i̇" 3): a request is read in the text
/// itself, so letters like these neither cut a character in two nor shift what is searched.
#[test]
fn lookup_requests_with_any_letters_are_read_whole() {
    assert_eq!(lookup_request("Google İstanbul").as_deref(), Some("İstanbul"));
    assert_eq!(lookup_request("Sigma, google İİİİİİİİİİ").as_deref(), Some("İİİİİİİİİİ"));
    assert_eq!(lookup_request("LOOK UP İzmir").as_deref(), Some("İzmir"));
    assert_eq!(lookup_request("look İzmir up").as_deref(), Some("İzmir"));
    assert_eq!(lookup_request("İ google x"), None);
    for text in ["İ", "google İ", "look İ up", "look up", "Σ", "ǅ look ǅ up", "sigma,İ", "look \u{130}\u{130} up"]
    {
        let _ = lookup_request(text);
        let _ = key(text);
    }
}

/// "Who is Paris?" asks for a person and "where is Paris?" for a place: an answer learned for
/// one is never given for the other. A bare lookup asks what something is.
#[test]
fn who_and_where_questions_keep_their_answers_apart() {
    assert_ne!(key("Who is Paris?"), key("Where is Paris?"));
    assert_ne!(key("When was Hamlet written?"), key("Why was Hamlet written?"));
    assert_eq!(key("Who's Paris?"), key("who is paris"));
    assert_eq!(key("What is Paris?"), key("google Paris"));
    assert_eq!(key("look up who wrote Hamlet"), key("Who wrote Hamlet?"));
    assert_eq!(key("Sigma, where is Paris?"), key("where is paris"));
    let mut e = SigmaEngine::new();
    assert!(e.learn_answer("Where is Paris?", "Paris is in France."));
    assert_eq!(e.learned().answer("Who is Paris?"), None);
    assert_eq!(e.learned().answer("what is paris"), None);
    assert_eq!(e.learned().answer("where's paris"), Some("Paris is in France."));
}

/// Answers kept before questions kept their question word in the key are still read, and
/// forgetting one removes it.
#[test]
fn answers_learned_under_the_old_keys_are_still_read_and_forgotten() {
    let dir = std::env::temp_dir().join(format!("sigma-web-legacy-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = FactorStore::open(dir.join("a.redb")).unwrap();
    let question = "Where is Paris?";
    assert_ne!(sync::keys::legacy_learned(question), sync::keys::learned(question));
    let mut old = SyncState::default();
    let value = postcard::to_allocvec(&(question.to_string(), "Paris is in France.".to_string())).unwrap();
    old.registers.insert(
        sync::keys::legacy_learned(question),
        sync::Register { stamp: sync::Stamp { clock: 1, device: [7; 32] }, value: Some(value) },
    );
    store.merge_sync_state([7; 32], old).unwrap();
    let learned = store.load_learned().unwrap();
    assert_eq!(learned, [(question.to_string(), "Paris is in France.".to_string())]);
    let mut e = SigmaEngine::new();
    e.load_learned(&learned);
    assert_eq!(e.learned().answer("where is paris"), Some("Paris is in France."));
    assert!(store.delete_learned(question).unwrap());
    assert!(store.load_learned().unwrap().is_empty());
}
