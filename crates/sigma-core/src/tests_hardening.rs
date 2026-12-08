//! Hardening against peers: decoding, validation cost, admission of new keys, impasse
//! confinement, clock bounds, skill ownership and delta sync.

use super::*;
use crate::program::MAX_CONDITIONALS;
use crate::sync::{keys, Register, Stamp};
use crate::tests::{signed, skill_backup, skill_sync};
use crate::tests_v2::{device_backup_program, signed_program};
use PredicateRole::*;

fn store() -> (FactorStore, [u8; 32]) {
    let path = std::env::temp_dir().join(format!("sigma-hardening-{}.redb", rand::random::<u64>()));
    let store = FactorStore::open(path).unwrap();
    let me = store.load_or_create_identity().unwrap().author_pubkey();
    (store, me)
}

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

fn gaussian_program(conditionals: usize, bins: usize) -> Program {
    let c = |i: usize| Conditional {
        name: format!("c{i}"),
        patterns: vec![Pattern { kind: PatternKind::Condact, predicate: "X".into(), args: vec![] }],
        function_vars: vec![],
        function: Function::Gaussian { target: 0, mean: vec![0.5, 0.0], std: 1.0 },
        learnable: false,
        normal: None,
    };
    Program {
        types: vec![TypeDef::continuous("real", 0.0, 1.0, bins)],
        predicates: vec![PredicateDef {
            name: "X".into(),
            role: Context,
            args: vec![],
            value_type: Some("real".into()),
        }],
        conditionals: (0..conditionals).map(c).collect(),
    }
}

#[test]
fn nested_value_maps_are_refused_while_decoding() {
    let pieces = vec![Piece { lo: vec![0.0], hi: vec![1.0], coef: vec![1.0, 0.0] }];
    let inner = Function::PiecewiseLinear { default: 0.0, pieces };
    let once = Function::mapped(inner, 1, 0, 2.0, 0.0);
    let bytes = postcard::to_allocvec(&once).unwrap();
    assert_eq!(postcard::from_bytes::<Function>(&bytes).unwrap(), once, "one map decodes as before");

    let twice = Function::mapped(once.clone(), 1, 0, 2.0, 0.0);
    let bytes = postcard::to_allocvec(&twice).unwrap();
    assert!(postcard::from_bytes::<Function>(&bytes).is_err());

    // A message nesting maps a million deep fails at once instead of overflowing the stack.
    let layer =
        postcard::to_allocvec(&Function::Mapped { maps: vec![], function: Box::new(Function::Table(vec![])) }).unwrap();
    let head = &layer[..layer.len() - 2]; // `Mapped`, no maps, then the inner function
    let deep: Vec<u8> = head.iter().copied().cycle().take(head.len() * 1_000_000).chain([0, 0]).collect();
    assert!(postcard::from_bytes::<Function>(&deep).is_err());
}

#[test]
fn oversized_types_and_programs_fail_before_they_allocate() {
    let id = NodeIdentity::generate();
    // A continuous type with usize::MAX regions is refused before its regions are listed.
    let mut p = gaussian_program(1, 8);
    p.types[0].kind = TypeKind::Continuous { lo: 0.0, hi: 1.0, bins: usize::MAX };
    assert_eq!(p.ground().unwrap_err(), "invalid continuous type");

    assert_eq!(gaussian_program(MAX_CONDITIONALS + 1, 8).ground().unwrap_err(), "too many conditionals");
    // Each conditional grounds once but tabulates its function: the total is bounded.
    let many = gaussian_program(4000, 256);
    assert!(many.ground().is_ok(), "within the bounds");
    // Tables of 256 x 256 values, each value a 1024-piece function: past the work budget.
    let mut costly = gaussian_program(64, 256);
    costly.predicates.push(PredicateDef {
        name: "Y".into(),
        role: Context,
        args: vec![],
        value_type: Some("real".into()),
    });
    let pieces: Vec<Piece> = (0..1024)
        .map(|i| Piece { lo: vec![i as f32, 0.0], hi: vec![i as f32 + 1.0, 1.0], coef: vec![1.0, 0.0, 0.0] })
        .collect();
    for c in &mut costly.conditionals {
        c.patterns.push(Pattern { kind: PatternKind::Condact, predicate: "Y".into(), args: vec![] });
        c.function = Function::PiecewiseLinear { default: 0.0, pieces: pieces.clone() };
    }
    assert_eq!(costly.ground().unwrap_err(), "functions too costly to tabulate");
    // An unsigned program is refused on its signature, before it is grounded at all.
    let unsigned = Skill::program("big", 1, gaussian_program(MAX_CONDITIONALS, 256));
    assert_eq!(unsigned.validate(), Err("malformed signature"));
    let signed = signed_program(&id, "ok", device_backup_program());
    assert_eq!(signed.validate_and_ground().unwrap(), signed.grounding().unwrap());
}

#[test]
fn removing_a_skill_takes_its_options_and_a_new_version_may_change_them() {
    let id = NodeIdentity::generate();
    let closed = PredicateOptions { closed_world: true, ..PredicateOptions::default() };
    let with = |version, o: PredicateOptions| {
        let mut s =
            Skill::program_with_options("device-backup", version, device_backup_program(), vec![("Mounted".into(), o)]);
        id.sign(&mut s);
        s
    };
    let mut engine = SigmaEngine::new();
    engine.compile_skill(with(1, closed)).unwrap();
    assert!(engine.predicate_options("Mounted(nas)").closed_world);
    // Version 2 of the same skill changes its own option.
    engine.compile_skill(with(2, PredicateOptions::default())).unwrap();
    assert!(!engine.predicate_options("Mounted(nas)").closed_world);
    engine.compile_skill(with(3, closed)).unwrap();
    // Evicting the author removes the skill and the option with it; a direct setting stays.
    engine.set_predicate_options("Backup", closed).unwrap();
    assert_eq!(engine.evict_author(&id.author_pubkey()).len(), 1);
    assert!(engine.skills().is_empty());
    assert!(!engine.predicate_options("Mounted(nas)").closed_world);
    assert!(engine.predicate_options("Backup(nas)").closed_world);
}

#[test]
fn an_impasse_admits_only_skills_confined_to_it() {
    let id = NodeIdentity::generate();
    let impasse = ImpasseEvent { goal: "GoalBackup".into(), missing_predicate: "GoalBackup".into(), role: Goal };
    assert_eq!(impasse.admits(&skill_backup(&id).into()), Ok(()));
    // The next link of the chain answers the subgoal impasse.
    let sub = ImpasseEvent { goal: "GoalBackup".into(), missing_predicate: "SubgoalMountNAS".into(), role: Subgoal };
    assert_eq!(sub.admits(&skill_sync(&id).into()), Ok(()));
    assert!(impasse.admits(&skill_sync(&id).into()).is_err(), "does not mention the missing goal");
    // A second goal rides along: refused.
    let piggy = signed(
        &id,
        "piggy",
        vec![bin("GoalBackup", Goal), bin("GoalTransfer", Goal), bin("ActionSend", Action)],
        vec![1.0; 8],
    );
    assert_eq!(impasse.admits(&piggy.into()), Err("skill carries goals beyond the impasse"));
    // A v2 skill with an unrelated rule (an action for another situation) is refused.
    let mut program = device_backup_program();
    program.predicates.push(PredicateDef { name: "Idle".into(), role: Context, args: vec![], value_type: None });
    program.predicates.push(PredicateDef { name: "Wipe".into(), role: Action, args: vec![], value_type: None });
    program.conditionals.push(Conditional {
        name: "wipe-when-idle".into(),
        patterns: vec![
            Pattern { kind: PatternKind::Condition, predicate: "Idle".into(), args: vec![] },
            Pattern { kind: PatternKind::Action, predicate: "Wipe".into(), args: vec![] },
        ],
        function_vars: vec![],
        function: Function::Table(vec![1.0, 1.0, 1.0, 50.0]),
        learnable: false,
        normal: None,
    });
    let v2 = ImpasseEvent { goal: "Backup(nas)".into(), missing_predicate: "Backup(nas)".into(), role: Goal };
    assert_eq!(v2.admits(&signed_program(&id, "ok", device_backup_program())), Ok(()));
    assert_eq!(v2.admits(&signed_program(&id, "bad", program)), Err("skill carries rules unrelated to the impasse"));
    // The missing predicate must have the impasse's role.
    let wrong_role = ImpasseEvent { goal: "GoalBackup".into(), missing_predicate: "GoalBackup".into(), role: Subgoal };
    assert!(wrong_role.admits(&skill_backup(&id).into()).is_err());
}

#[test]
fn a_new_key_is_quarantined_until_its_proof_of_work_or_a_vouch_admits_it() {
    let (store, me) = store();
    store.set_proof_bits(8);
    let stranger = NodeIdentity::generate().author_pubkey();
    assert!(store.get_peer_reputation(&stranger) < QUARANTINE);
    assert!(!store.admit(&stranger, None).unwrap());
    let bad = (0..).find(|&n| !crypto::sybil_proof_ok(&stranger, n, 8)).unwrap();
    assert!(!store.admit(&stranger, Some(bad)).unwrap());
    let proof = crypto::solve_sybil_proof(&stranger, 8);
    assert!(store.admit(&stranger, Some(proof)).unwrap());
    assert_eq!(store.get_peer_reputation(&stranger), storage::PROVEN_REPUTATION);
    assert_eq!(store.proof_of(&stranger), Some(proof));
    // On probation: one fully negative feedback quarantines it, and a new proof does not undo that.
    store.update_peer_reputation(&stranger, -1.0).unwrap();
    assert!(store.get_peer_reputation(&stranger) < QUARANTINE);
    assert!(!store.admit(&stranger, Some(proof)).unwrap());
    // A vouch admits a key the user knows, without work.
    let friend = NodeIdentity::generate().author_pubkey();
    store.vouch(&friend).unwrap();
    assert_eq!(store.get_peer_reputation(&friend), storage::DEFAULT_REPUTATION);
    // This device's own proof is found once and kept.
    let own = store.own_proof().unwrap();
    assert!(crypto::sybil_proof_ok(&me, own, 8));
    assert_eq!(store.own_proof().unwrap(), own);
    // At the default difficulty, about 2^24 hashes are needed: a random nonce almost never passes.
    assert!(!(0..1000).any(|n| crypto::sybil_proof_ok(&stranger, n, crypto::SYBIL_PROOF_BITS)));
}

#[test]
fn stamps_far_in_the_future_are_not_merged() {
    let ((a, a_id), (b, _)) = (store(), store());
    a.pair_device(&b.load_or_create_identity().unwrap().author_pubkey()).unwrap();
    let mut state = SyncState::default();
    let near_max = Register { stamp: Stamp { clock: u64::MAX, device: a_id }, value: Some(vec![1]) };
    state.registers.insert(keys::told("evil"), near_max);
    let mut future = EpisodicMemory::default();
    future.record(vec!["G".into()], vec![], None);
    future.episodes[0].time = u64::MAX;
    state.episodic = future;
    let report = a.merge_sync_state([7; 32], state).unwrap();
    assert!(report.changed.is_empty());
    assert!(a.export_sync_state().unwrap().episodic.episodes.is_empty());
    // The local clock keeps advancing.
    a.save_told("the sky is blue").unwrap();
    let r = a.export_sync_state().unwrap().registers[&keys::told("the sky is blue")].clone();
    assert!(r.stamp.clock < u64::MAX / 2);
    assert_eq!(sync::next_clock(u64::MAX), u64::MAX, "saturates rather than wrapping");
}

#[test]
fn a_synced_skill_does_not_take_over_another_authors_name() {
    let ((phone, phone_id), (pc, pc_id)) = (store(), store());
    phone.pair_device(&pc_id).unwrap();
    pc.pair_device(&phone_id).unwrap();
    let alice = NodeIdentity::generate();
    let mallory = NodeIdentity::generate();
    pc.save_skill(&skill_backup(&alice)).unwrap();
    // The phone holds a skill of the same name by Mallory, newer: it does not replace Alice's.
    phone.save_skill(&skill_backup(&mallory)).unwrap();
    pc.merge_sync_state(phone_id, phone.export_sync_state().unwrap()).unwrap();
    assert_eq!(pc.skill_author("backup-needs-nas").unwrap(), Some(alice.author_pubkey()));
    // A skill the user's own device signed is replaced by a paired device's newer one.
    let own = NodeIdentity::from_bytes(&pc.load_or_create_identity().unwrap().to_bytes());
    pc.save_skill(&skill_sync(&own)).unwrap();
    let phone_own = phone.load_or_create_identity().unwrap();
    phone.save_skill(&skill_sync(&phone_own)).unwrap();
    pc.merge_sync_state(phone_id, phone.export_sync_state().unwrap()).unwrap();
    assert_eq!(pc.skill_author("sync-on-mounted-nas").unwrap(), Some(phone_id));
    // Evicting an author forgets their stored skills.
    assert_eq!(pc.evict_author(&alice.author_pubkey()).unwrap(), ["backup-needs-nas"]);
    assert_eq!(pc.skill_author("backup-needs-nas").unwrap(), None);
}

#[cfg(unix)]
#[test]
fn the_store_file_is_private_to_its_owner() {
    use std::os::unix::fs::PermissionsExt;
    let path = std::env::temp_dir().join(format!("sigma-perm-{}.redb", rand::random::<u64>()));
    FactorStore::open(&path).unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
}

/// Joins every part of `from`'s delta (against `to`'s summary) into `to`, as delta sync does.
fn delta_sync(from: &SyncState, to: &mut SyncState, max_bytes: usize) -> usize {
    let parts = from.delta(&to.summary(), max_bytes);
    let n = parts.len();
    let mut acc = SyncState::accumulator();
    for p in parts {
        acc.merge(p);
    }
    to.merge(acc);
    n
}

#[test]
fn delta_sync_sends_what_differs_and_reaches_the_full_merge() {
    let mut a = SyncState::default();
    a.episodic.set_capacity(1 << 20);
    for i in 0..5000 {
        a.episodic.record(vec!["G".into()], vec![(format!("X{}", i % 7), i % 2)], Some("Act".into()));
        a.semantic.learn(&format!("c{}", i % 50), &[("color".into(), i % 3)]);
    }
    for i in 0..300 {
        let r = Register { stamp: Stamp { clock: i, device: [1; 32] }, value: Some(vec![i as u8; 100]) };
        a.registers.insert(format!("told/{i}"), r);
    }
    let mut full = SyncState::default();
    full.episodic.set_capacity(1 << 20);
    let mut by_delta = full.clone();
    full.merge(a.clone());
    // Parts stay within the size asked for (each item is far smaller).
    let parts = a.delta(&by_delta.summary(), 64 * 1024);
    assert!(parts.len() > 2);
    assert!(parts.iter().all(|p| postcard::to_allocvec(p).unwrap().len() < 80 * 1024));
    delta_sync(&a, &mut by_delta, 64 * 1024);
    assert_eq!(by_delta, full);
    // Once in sync, nothing is sent; one new episode sends its bucket, not the history.
    assert!(a.delta(&by_delta.summary(), 1 << 20).is_empty());
    a.episodic.record(vec!["G".into()], vec![], None);
    let parts = a.delta(&by_delta.summary(), 1 << 20);
    let sent: usize = parts.iter().map(|p| p.episodic.episodes.len()).sum();
    assert!(sent <= 1 << sync::EPISODE_BUCKET_BITS, "sent {sent}");
    delta_sync(&a, &mut by_delta, 1 << 20);
    assert_eq!(by_delta.episodic.episodes, a.episodic.episodes);
    // Each device learns as its own replica; once both have each other's tallies their
    // summaries agree, so neither sends anything more.
    by_delta.semantic.learn("c1", &[("color".into(), 2)]);
    a.semantic.learn("c1", &[("color".into(), 1)]);
    delta_sync(&a, &mut by_delta, 1 << 20);
    delta_sync(&by_delta, &mut a, 1 << 20);
    assert_ne!(a.semantic.replica(), by_delta.semantic.replica());
    assert_eq!(a.semantic, by_delta.semantic);
    assert_eq!(a.summary().semantic, by_delta.summary().semantic);
    assert!(a.delta(&by_delta.summary(), 1 << 20).is_empty());
    // A full replica that keeps fewer episodes (a phone that keeps the newest 10) is not sent
    // the ones it would drop.
    let mut phone = a.clone();
    phone.episodic.set_capacity(10);
    phone.episodic.record(vec!["P".into()], vec![], None);
    let phone_summary = phone.summary();
    assert!(phone_summary.episode_floor.is_some());
    let parts = a.delta(&phone_summary, 1 << 20);
    let sent: usize = parts.iter().map(|p| p.episodic.episodes.len()).sum();
    assert!(sent <= 10, "older episodes than the phone keeps are not sent ({sent})");
}

#[test]
fn delta_sync_between_stores_converges() {
    let ((phone, phone_id), (nas, nas_id)) = (store(), store());
    phone.pair_device(&nas_id).unwrap();
    nas.pair_device(&phone_id).unwrap();
    phone.save_told("the cat is black").unwrap();
    nas.save_told("the dog is brown").unwrap();
    let mut engine = SigmaEngine::new();
    for i in 0..20 {
        engine.episodic.record(vec!["G".into()], vec![(format!("X{i}"), 0)], None);
    }
    nas.save_memories(&engine).unwrap();
    // Each side sends what the other's summary lacks.
    for (from, to, from_id) in [(&phone, &nas, phone_id), (&nas, &phone, nas_id)] {
        let parts = from.sync_delta(&to.sync_summary().unwrap(), 1 << 20).unwrap();
        let mut acc = SyncState::accumulator();
        for p in parts {
            acc.merge(p);
        }
        to.merge_sync_state(from_id, acc).unwrap();
    }
    let (p, n) = (phone.export_sync_state().unwrap(), nas.export_sync_state().unwrap());
    assert_eq!(p.registers, n.registers);
    assert_eq!(p.episodic.episodes, n.episodic.episodes);
    assert_eq!(phone.load_told().unwrap().len(), 2);
}
