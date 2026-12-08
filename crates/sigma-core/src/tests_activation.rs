//! Ranked semantic retrieval (base-level and spreading activation) and deliberate storage.

use super::*;
use crate::knowledge::KnowledgeBase;

const PETS: &str = r#"
smem --add {
  (<rex> ^isa dog ^color brown ^owner <ann>)
  (<fido> ^isa dog ^color brown)
  (<tom> ^isa cat ^color grey ^owner <ann>)
  (<ann> ^isa person)
}
"#;

fn engine(id: &NodeIdentity) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    e.install_knowledge(KnowledgeBase::from_smem("pets", "Pet", PETS).unwrap(), id).unwrap();
    e
}

fn cue(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs.iter().map(|(a, v)| (a.to_string(), v.to_string())).collect()
}

#[test]
fn the_most_active_match_is_retrieved() {
    let id = NodeIdentity::generate();
    let mut e = engine(&id);
    let brown_dog = cue(&[("isa", "dog"), ("color", "brown")]);
    // Two identifiers match equally; with no history the first in order wins.
    let r = e.ask("pets", &brown_dog).unwrap();
    assert_eq!((r.node.as_str(), r.matches.len()), ("fido", 2));
    // Retrieving rex deliberately makes it more active, so it wins the same cue.
    e.retrieve("pets", &cue(&[("@node", "rex")])).unwrap();
    assert!(e.activation_of("pets", "rex").unwrap() > e.activation_of("pets", "fido").unwrap());
    assert_eq!(e.ask("pets", &brown_dog).unwrap().node, "rex");
    // Base level decays: many later uses of fido outweigh one old use of rex.
    for _ in 0..3 {
        e.retrieve("pets", &cue(&[("@node", "fido")])).unwrap();
    }
    assert_eq!(e.ask("pets", &brown_dog).unwrap().node, "fido");
    // ask itself changes nothing.
    let before = e.activation.clone();
    e.ask("pets", &brown_dog);
    assert_eq!(e.activation, before);
}

#[test]
fn recent_retrievals_spread_activation_to_what_they_link_to() {
    let id = NodeIdentity::generate();
    let mut e = engine(&id);
    let brown_dog = cue(&[("isa", "dog"), ("color", "brown")]);
    assert_eq!(e.ask("pets", &brown_dog).unwrap().node, "fido");
    // Thinking of ann spreads activation to her pets, rex and tom (half each), so rex now
    // wins the brown-dog cue although neither dog was used.
    e.retrieve("pets", &cue(&[("isa", "person")])).unwrap();
    let kb = e.knowledge_bases()[0].clone();
    assert_eq!(e.activation.spread(&kb, "rex"), 0.5);
    assert_eq!(e.activation.spread(&kb, "fido"), 0.0);
    assert_eq!(e.ask("pets", &brown_dog).unwrap().node, "rex");
    // Once other retrievals push ann out of the recent ones, the spread is gone.
    for _ in 0..crate::activation::SPREAD_SOURCES {
        e.retrieve("pets", &cue(&[("isa", "cat")])).unwrap();
    }
    assert_eq!(e.activation.spread(&kb, "rex"), 0.0);
}

#[test]
fn deliberately_stored_facts_are_retrieved_by_message_passing() {
    let id = NodeIdentity::generate();
    let mut e = engine(&id);
    // A new identifier with a new value of a single-valued attribute: both domains grow.
    assert_eq!(e.store_fact("pets", "bella", "isa", "dog", &id), Ok(true));
    assert_eq!(e.store_fact("pets", "bella", "color", "white", &id), Ok(true));
    assert_eq!(e.store_fact("pets", "bella", "color", "white", &id), Ok(false), "already there");
    let r = e.ask("pets", &cue(&[("color", "white")])).unwrap();
    assert_eq!((r.node.as_str(), r.get("isa")), ("bella", &["dog".to_string()][..]));
    // Storing is an access, so bella is now the most active brown-or-not dog.
    assert_eq!(e.ask("pets", &cue(&[("isa", "dog")])).unwrap().node, "bella");
    // The engine still runs cycles over the recompiled knowledge.
    e.cognitive_cycle();
    assert_eq!(e.remove_fact("pets", "bella", "color", "white", &id), Ok(true));
    assert!(e.ask("pets", &cue(&[("color", "white")])).is_none());
    assert!(e.store_fact("nope", "a", "b", "c", &id).is_err());
}

#[test]
fn stored_facts_are_kept_and_restored() {
    let id = NodeIdentity::generate();
    let dir = std::env::temp_dir().join(format!("sigma-facts-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = FactorStore::open(dir.join("sigma_memory.redb")).unwrap();
    store.save_fact("pets", "bella", "isa", "dog", true).unwrap();
    store.save_fact("pets", "bella", "color", "white", true).unwrap();
    store.save_fact("pets", "rex", "color", "brown", false).unwrap();
    assert_eq!(store.load_facts().unwrap().len(), 2, "a removed fact is a tombstone");
    let mut e = engine(&id);
    assert_eq!(store.restore_facts(&mut e, &id).unwrap(), 2);
    assert_eq!(e.recall("pets", &[("color", "white")], "isa").as_deref(), Some("dog"));
    // Activation is kept on the device too.
    e.retrieve("pets", &cue(&[("@node", "rex")])).unwrap();
    store.save_memories(&e).unwrap();
    let mut again = SigmaEngine::new();
    store.restore_engine(&mut again).unwrap();
    assert_eq!(again.activation, e.activation);
}

#[test]
fn an_access_stamped_after_the_clock_does_not_underflow() {
    // Restored from a damaged store: an access time past the clock. `clock - t` underflowed.
    let mut a = crate::activation::Activation { clock: 1, ..Default::default() };
    a.accesses.insert(("pets".into(), "rex".into()), [5].into());
    assert_eq!(a.base_level("pets", "rex"), 0.0, "counts as an access made now");
}
