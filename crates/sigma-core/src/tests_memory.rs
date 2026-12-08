//! Perception and motor buffers, episodic and semantic memory.

use super::*;
use crate::memory::{EpisodeQuery, EPISODIC_CAPACITY};
use crate::tests::{signed, skill_backup, skill_sync};
use PredicateRole::*;

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

#[test]
fn perception_lasts_one_cycle_and_motor_buffers_actions() {
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    // Umbrella only when it rains: (Rain, ActionUmbrella) plus a goal that wants to stay dry.
    let skill = signed(
        &id,
        "dry",
        vec![bin("GoalDry", Goal), bin("Rain", Context), bin("ActionUmbrella", Action)],
        vec![1.0, 1.0, 1.0, 1.0, 9.0, 1.0, 1.0, 9.0],
    );
    engine.compile_skill(skill).unwrap();
    engine.push_goal("GoalDry");
    assert!(engine.perceive("Rain", &[0.5]).is_err());
    engine.perceive("Rain", &[0.0, 1.0]).unwrap();
    assert_eq!(engine.working_memory(), [("Rain".to_string(), 1)]);
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("ActionUmbrella"));
    assert!(engine.working_memory().is_empty(), "percepts are gone after the cycle");
    let dry = engine.cognitive_cycle();
    assert_eq!(dry.selected_action, None, "no rain percept, no umbrella");
    assert_eq!(engine.take_motor_commands(), ["ActionUmbrella"]);
    assert!(engine.take_motor_commands().is_empty());
}

#[test]
fn episodic_memory_resolves_a_none_impasse() {
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    engine.compile_skill(skill_backup(&id)).unwrap();
    engine.compile_skill(skill_sync(&id)).unwrap();
    engine.push_goal("GoalBackup");
    engine.set_evidence("SubgoalMountNAS", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("ActionSyncFiles"));
    engine.reinforce_factors(1.0);
    assert_eq!(engine.episodic.episodes.back().unwrap().reward, 1.0);

    // The sync skill is lost; in the same situation the episode still suggests what worked.
    engine.evict_skills(|f| f.skill.skill_name == "sync-on-mounted-nas");
    let out = engine.cognitive_cycle();
    let imp = out.decision_impasse.unwrap();
    assert_eq!((imp.kind, imp.resolved), (ImpasseKind::None, true));
    assert_eq!(out.selected_action.as_deref(), Some("ActionSyncFiles"));

    // Unrewarded or punished episodes are never replayed.
    let mut engine = SigmaEngine::new();
    engine.compile_skill(skill_sync(&id)).unwrap();
    engine.push_goal("GoalBackup");
    engine.set_evidence("SubgoalMountNAS", 1).unwrap();
    engine.cognitive_cycle();
    engine.reinforce_factors(-1.0);
    engine.evict_skills(|_| true);
    assert_eq!(engine.cognitive_cycle().selected_action, None);
}

#[test]
fn episodic_recall_prefers_best_match_then_recency() {
    let mut m = EpisodicMemory::default();
    let s = |v: &[(&str, usize)]| v.iter().map(|(n, x)| (n.to_string(), *x)).collect::<Vec<_>>();
    m.record(vec!["G".into()], s(&[("Door", 1), ("Light", 0)]), Some("A".into()));
    m.record(vec!["G".into()], s(&[("Door", 0), ("Light", 0)]), Some("B".into()));
    m.record(vec!["G".into()], s(&[("Door", 1), ("Light", 0)]), Some("C".into()));
    let r = m.recall(&["G".into()], &s(&[("Door", 1)]), |_| true).unwrap();
    assert_eq!(r.episode.action.as_deref(), Some("C"), "most recent of the equal matches");
    assert!(r.confidence > 0.45);
    let r = m.recall(&["G".into()], &s(&[("Door", 0)]), |_| true).unwrap();
    assert_eq!(r.episode.action.as_deref(), Some("B"));
}

#[test]
fn semantic_memory_classifies_and_completes_working_memory() {
    let f = |v: &[(&str, usize)]| v.iter().map(|(n, x)| (n.to_string(), *x)).collect::<Vec<_>>();
    let mut engine = SigmaEngine::new();
    for _ in 0..3 {
        engine.semantic.learn("dog", &f(&[("Barks", 1), ("Purrs", 0), ("Fetches", 1)]));
        engine.semantic.learn("cat", &f(&[("Barks", 0), ("Purrs", 1), ("Fetches", 0)]));
    }
    let r = engine.semantic.recall(&f(&[("Barks", 1)])).unwrap();
    assert_eq!(r.categories[0].0, "dog");
    let fetch = &r.predicted.iter().find(|p| p.0 == "Fetches").unwrap().1;
    assert!(fetch[1] > 0.6);

    // In a cycle, semantic memory fills in the unobserved feature, which drives the choice.
    let id = NodeIdentity::generate();
    let skill = signed(
        &id,
        "play",
        vec![bin("GoalPlay", Goal), bin("Fetches", Context), bin("ActionThrowBall", Action)],
        vec![1.0, 1.0, 1.0, 1.0, 9.0, 1.0, 1.0, 9.0],
    );
    engine.compile_skill(skill).unwrap();
    engine.register_predicate(&bin("Barks", Context)).unwrap();
    engine.push_goal("GoalPlay");
    engine.set_evidence("Barks", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("ActionThrowBall"));
    engine.set_evidence("Barks", 0).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action, None);

    let path = std::env::temp_dir().join(format!("sigma-mem-{}.redb", rand::random::<u64>()));
    let store = FactorStore::open(&path).unwrap();
    store.save_memories(&engine).unwrap();
    let mut restored = SigmaEngine::new();
    store.restore_engine(&mut restored).unwrap();
    assert_eq!(restored.semantic, engine.semantic);
    assert_eq!(restored.episodic, engine.episodic);
}

fn lived(memory: &mut EpisodicMemory, steps: &[(&str, &[(&str, usize)])]) {
    for (action, state) in steps {
        let state = state.iter().map(|(n, x)| (n.to_string(), *x)).collect();
        memory.record(vec!["GoalTidy".into()], state, Some(action.to_string()));
    }
}

#[test]
fn deliberate_episodic_queries_exclude_bound_and_step_through_time() {
    let mut m = EpisodicMemory::default();
    lived(
        &mut m,
        &[
            ("Wake", &[("Kitchen", 1), ("Lights", 0)]),
            ("Backup", &[("Kitchen", 1), ("Lights", 1)]),
            ("Coffee", &[("Kitchen", 1), ("Lights", 1)]),
            ("Read", &[("Kitchen", 0), ("Lights", 1)]),
        ],
    );
    // A plain cue recalls the newest match; excluding a value rules those episodes down.
    let q = EpisodeQuery::cue(&[("Kitchen", 1)]);
    assert_eq!(m.query(&q).unwrap().episode.action.as_deref(), Some("Coffee"));
    let q = q.excluding("Lights", 1);
    assert_eq!(m.query(&q).unwrap().episode.action.as_deref(), Some("Wake"));
    // Time bounds and the action are hard constraints.
    let q = EpisodeQuery::cue(&[("Lights", 1)]).before(3);
    assert_eq!(m.query(&q).unwrap().episode.time, 2);
    assert!(m.query(&EpisodeQuery::cue(&[]).after(4)).is_none());
    // "What did I do after the backup?": find it, then step forward (and back).
    let backup = m.query(&EpisodeQuery::default().with_action("Backup")).unwrap().episode;
    assert_eq!(m.next(backup.time).and_then(|e| e.action.as_deref()), Some("Coffee"));
    assert_eq!(m.previous(backup.time).and_then(|e| e.action.as_deref()), Some("Wake"));
    assert!(m.next(4).is_none() && m.previous(1).is_none());
    assert_eq!(m.at(3).unwrap().action.as_deref(), Some("Coffee"));
    assert_eq!(m.between(2, 3).count(), 2);
    let engine = SigmaEngine { episodic: m, ..SigmaEngine::default() };
    let (done, next) = engine.after_action("Backup").unwrap();
    assert_eq!((done.time, next.and_then(|e| e.action)), (2, Some("Coffee".into())));
}

#[test]
fn episodic_capacity_is_a_device_setting_kept_across_saves_and_syncs() {
    let mut nas = EpisodicMemory::default();
    nas.set_capacity(5000);
    for i in 0..3000 {
        nas.record(vec![], vec![("Step".into(), i % 2)], None);
    }
    assert_eq!(nas.episodes.len(), 3000, "a NAS keeps more than the default");
    let mut phone = EpisodicMemory::default();
    assert!(phone.merge(&nas));
    assert_eq!(phone.episodes.len(), EPISODIC_CAPACITY, "a phone keeps the newest");
    assert_eq!(phone.episodes.back(), nas.episodes.back());

    // The setting survives a save and a restore, so later saves do not truncate the history.
    let path = std::env::temp_dir().join(format!("sigma-epcap-{}.redb", rand::random::<u64>()));
    let store = FactorStore::open(&path).unwrap();
    let mut engine = SigmaEngine::new();
    engine.episodic = nas.clone();
    store.save_memories(&engine).unwrap();
    store.save_memories(&engine).unwrap();
    let mut restored = SigmaEngine::new();
    store.restore_engine(&mut restored).unwrap();
    assert_eq!((restored.episodic.capacity(), restored.episodic.episodes.len()), (5000, 3000));
    drop(store);
    let _ = std::fs::remove_file(path);

    // Lowering the capacity forgets the oldest at once.
    nas.set_capacity(10);
    assert_eq!(nas.episodes.len(), 10);
    assert_eq!(nas.episodes.front().unwrap().time, 2991);
}

#[test]
fn old_episodes_stay_recallable_across_the_whole_capacity() {
    // The recency prior once ran in linear f32: past ~10,400 cycles it was exactly 0, so an
    // old episode could never be recalled, however well it matched.
    let mut memory = EpisodicMemory::default();
    memory.set_capacity(1 << 15);
    memory.record(vec!["GoalFind".into()], vec![("Key".into(), 1)], None);
    for _ in 0..20_000 {
        memory.record(vec![], vec![("Key".into(), 0)], None);
    }
    let cue = [("Key".to_string(), 1)];
    let held_key = |e: &Episode| e.state.contains(&("Key".into(), 1));
    let r = memory.recall(&[], &cue, held_key).expect("the one matching episode, 20,000 cycles old");
    assert_eq!((r.episode.time, r.confidence), (1, 1.0));
    // A deliberate query bounded to long ago still finds the best match among those episodes.
    let r = memory.query(&EpisodeQuery::cue(&[("Key", 1)]).before(100)).expect("an episode before time 100");
    assert_eq!(r.episode.time, 1);
    assert!(r.confidence > 0.0 && r.confidence.is_finite());
    // The newest episode still wins when recency is all that separates them.
    let r = memory.recall(&[], &[("Key".into(), 0)], |_| true).unwrap();
    assert_eq!(r.episode.time, memory.episodes.back().unwrap().time);

    // Many mismatched cue values (0.05^40 is 0 in f32) leave the episode recallable.
    let mut memory = EpisodicMemory::default();
    let state: Vec<(String, usize)> = (0..40).map(|i| (format!("F{i}"), 0)).collect();
    memory.record(vec![], state, None);
    let cue: Vec<(String, usize)> = (0..40).map(|i| (format!("F{i}"), 1)).collect();
    assert_eq!(memory.recall(&[], &cue, |_| true).map(|r| r.episode.time), Some(1));
    let excluded = (0..40).fold(EpisodeQuery::default(), |q, i| q.excluding(&format!("F{i}"), 0));
    assert_eq!(memory.query(&excluded).map(|r| r.episode.time), Some(1));
}
