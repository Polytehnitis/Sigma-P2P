//! WordNet: base forms, senses, synonyms, hypernyms and sense choice, and the language layer
//! matching a predicate said in other words.

use super::*;
use crate::language::{interpret, Intent, PhraseBook};
use crate::wordnet::{wordnet, Pos};

#[test]
fn the_shipped_subset_loads() {
    let wn = wordnet();
    assert!(wn.synsets.len() > 25_000, "{} synsets", wn.synsets.len());
    for (w, p) in [("dog", Pos::Noun), ("sell", Pos::Verb), ("hostile", Pos::Adjective), ("quickly", Pos::Adverb)] {
        assert!(wn.has(w, p), "{w}");
    }
    // Every hypernym points inside the subset.
    assert!(wn.synsets.iter().all(|s| s.hypernyms.iter().all(|&h| h < wn.synsets.len())));
}

#[test]
fn morphy_finds_base_forms() {
    let wn = wordnet();
    assert_eq!(wn.lemma("sold", Pos::Verb).as_deref(), Some("sell"));
    assert_eq!(wn.lemma("sells", Pos::Verb).as_deref(), Some("sell"));
    assert_eq!(wn.lemma("became", Pos::Verb).as_deref(), Some("become"));
    assert_eq!(wn.lemma("missiles", Pos::Noun).as_deref(), Some("missile"));
    assert_eq!(wn.lemma("churches", Pos::Noun).as_deref(), Some("church"));
    assert_eq!(wn.lemma("women", Pos::Noun).as_deref(), Some("woman"));
    assert_eq!(wn.lemma("mice", Pos::Noun).as_deref(), Some("mouse"));
    assert!(wn.base_forms("hostilest", Pos::Adjective).contains(&"hostile".to_string()));
    assert_eq!(wn.lemma("turned on", Pos::Verb).as_deref(), Some("turn on"));
    assert_eq!(wn.lemma("xqzzy", Pos::Noun), None);
    assert!(wn.parts_of_speech("walk").contains(&Pos::Verb));
    assert!(wn.is_name("Cuba"));
    assert!(!wn.is_name("dog"));
    assert!(wn.parts_of_speech("walk").contains(&Pos::Noun));
}

#[test]
fn synonyms_share_a_common_sense() {
    let wn = wordnet();
    assert!(wn.same_meaning("turn on", "switch on", Pos::Verb) > 0.7);
    assert!(wn.same_meaning("buy", "purchase", Pos::Verb) > 0.7);
    assert!(wn.same_meaning("car", "automobile", Pos::Noun) > 0.7);
    assert_eq!(wn.same_meaning("sold", "sell", Pos::Verb), 1.0);
    assert_eq!(wn.same_meaning("car", "banana", Pos::Noun), 0.0);
    assert!(wn.synonyms("purchase", Pos::Verb).contains(&"buy".to_string()));
}

#[test]
fn hypernyms_make_kinds() {
    let wn = wordnet();
    assert!(wn.is_a("dog", "animal"));
    assert!(wn.is_a("dogs", "mammal"));
    assert!(wn.is_a("missile", "weapon"));
    assert!(!wn.is_a("animal", "dog"));
    assert!(!wn.is_a("dog", "dog"));
    assert!(wn.kinds_of("dog").iter().any(|k| k == "canine"));
}

#[test]
fn context_picks_the_sense() {
    let wn = wordnet();
    let words = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
    let river = wn.disambiguate("bank", Pos::Noun, &words("the river water slope")).unwrap();
    let money = wn.disambiguate("bank", Pos::Noun, &words("money deposit financial institution")).unwrap();
    assert_ne!(river, money);
    assert!(wn.synsets[money].lemmas.iter().any(|l| l.contains("bank")));
    // No context: the most common sense.
    assert_eq!(wn.disambiguate("bank", Pos::Noun, &[]), wn.senses("bank", Pos::Noun).first().copied());
}

#[test]
fn a_predicate_is_matched_in_other_words() {
    let preds = vec![
        PredicateSchema::binary("GoalBuyMilk", PredicateRole::Goal),
        PredicateSchema::binary("GoalWaterPlants", PredicateRole::Goal),
        PredicateSchema::binary("ActionBuyMilk", PredicateRole::Action),
    ];
    let read = |t: &str| interpret(t, 1.0, &preds, &PhraseBook::default()).intent;
    assert_eq!(read("purchase milk"), Some(Intent::SetGoal("GoalBuyMilk".into())));
    assert_eq!(read("please water the plants"), Some(Intent::SetGoal("GoalWaterPlants".into())));
    // Unrelated words still do not match.
    assert_ne!(read("sell the car"), Some(Intent::SetGoal("GoalBuyMilk".into())));
}
