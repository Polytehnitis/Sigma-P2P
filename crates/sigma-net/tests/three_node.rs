//! Node A (requester) composes a two-skill chain downloaded from Node B and Node C
//! through two sequential gossip impasses.

use iroh::address_lookup::memory::MemoryLookup;
use iroh::endpoint::presets;
use iroh::{Endpoint, RelayMode};
use sigma_core::{
    Conditional, FactorStore, NodeIdentity, Pattern, PatternKind, PredicateDef, PredicateRole::*, PredicateSchema,
    Program, SigmaEngine, Skill, SkillPackage, Term,
};
use sigma_net::{EndpointId, SkillMeshNode};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::timeout;

const SWARM: &str = "three-node-test";

async fn node(lookup: &MemoryLookup, bootstrap: Vec<EndpointId>) -> (SkillMeshNode, NodeIdentity) {
    let dir = std::env::temp_dir().join(format!("sigma-net-{}", rand_suffix()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = Arc::new(FactorStore::open(dir.join("sigma_memory.redb")).unwrap());
    // Strangers admit each other by proof of work; a light one keeps the tests fast.
    store.set_proof_bits(8);
    let identity = store.load_or_create_identity().unwrap();
    let builder = Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled).address_lookup(lookup.clone());
    let node = SkillMeshNode::spawn_with(builder, SWARM, bootstrap, store).await.unwrap();
    assert_eq!(node.node_id().as_bytes(), &identity.author_pubkey(), "one key for transport and authorship");
    lookup.add_endpoint_info(node.endpoint().addr());
    (node, identity)
}

/// Unique per node even when tests run in parallel on a coarse clock.
fn rand_suffix() -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    format!("{}-{nanos}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

fn signed(id: &NodeIdentity, name: &str, predicates: Vec<PredicateSchema>, factor_values: Vec<f32>) -> SkillPackage {
    let mut s = SkillPackage {
        skill_name: name.into(),
        version: 1,
        author_pubkey: [0; 32],
        signature: vec![],
        factor_shape: vec![2; predicates.len()],
        predicates,
        factor_values,
    };
    id.sign_skill(&mut s);
    s
}

async fn wait_for(what: &str, cond: impl Fn() -> bool) {
    timeout(Duration::from_secs(20), async {
        while !cond() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// Broadcasts the engine's impasse until a skill named `want` arrives, then compiles it.
async fn resolve_impasse(a: &mut SkillMeshNode, engine: &mut SigmaEngine, want: &str) {
    let impasse = engine.cognitive_cycle().impasse.expect("impasse expected");
    timeout(Duration::from_secs(30), async {
        loop {
            a.broadcast_impasse(impasse.clone()).await.unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while let Ok(Some(skill)) = tokio::time::timeout_at(deadline, a.downloaded_skills.recv()).await {
                let name = skill.skill_name.clone();
                engine.compile_skill(skill).unwrap();
                if name == want {
                    return;
                }
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("never received {want}"));
}

#[tokio::test(flavor = "multi_thread")]
async fn requester_composes_skills_from_two_peers() {
    let lookup = MemoryLookup::new();
    let (mut a, _) = node(&lookup, vec![]).await;
    let (b, b_id) = node(&lookup, vec![a.node_id()]).await;
    let (c, c_id) = node(&lookup, vec![a.node_id()]).await;

    let goal = PredicateSchema::binary("GoalBackup", Goal);
    let sub = PredicateSchema::binary("SubgoalMountNAS", Subgoal);
    let mount = PredicateSchema::binary("ActionMountNAS", Action);
    let sync = PredicateSchema::binary("ActionSyncFiles", Action);
    let skill1 = signed(
        &b_id,
        "backup-needs-nas",
        vec![goal, sub.clone(), mount],
        vec![1.0, 1.0, 1.0, 1.0, 0.1, 5.0, 10.0, 2.0],
    );
    let skill2 = signed(&c_id, "sync-on-mounted-nas", vec![sub, sync], vec![5.0, 0.1, 1.0, 10.0]);
    b.publish_local_skill(skill1).unwrap();
    c.publish_local_skill(skill2).unwrap();

    wait_for("gossip neighbors", || a.neighbor_count() >= 2).await;

    let mut engine = SigmaEngine::new();
    engine.push_goal("GoalBackup");

    // Impasse 1: nothing known about the goal -> Node B answers with Skill 1.
    assert_eq!(engine.detect_structural_impasse().unwrap().missing_predicate, "GoalBackup");
    resolve_impasse(&mut a, &mut engine, "backup-needs-nas").await;

    // Impasse 2: Skill 1 leaves the SubgoalMountNAS -> Action bridge missing -> Node C answers.
    assert_eq!(engine.detect_structural_impasse().unwrap().missing_predicate, "SubgoalMountNAS");
    resolve_impasse(&mut a, &mut engine, "sync-on-mounted-nas").await;

    // The downloaded chain solves the goal: mount first, then sync.
    let step = engine.cognitive_cycle();
    assert_eq!(step.impasse, None);
    assert_eq!(step.goal_stack, ["GoalBackup", "SubgoalMountNAS"]);
    assert_eq!(step.selected_action.as_deref(), Some("ActionMountNAS"));
    let authors: Vec<_> = step.provenance.iter().map(|p| p.1).collect();
    assert!(authors.contains(&b_id.author_pubkey()) && authors.contains(&c_id.author_pubkey()));
    engine.set_evidence("SubgoalMountNAS", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("ActionSyncFiles"));

    for n in [a, b, c] {
        n.shutdown().await.unwrap();
    }
}

/// A format-v2 conditional skill (with a variable) travels the same impasse -> offer path.
#[tokio::test(flavor = "multi_thread")]
async fn conditional_skill_crosses_the_mesh() {
    let lookup = MemoryLookup::new();
    let (mut a, _) = node(&lookup, vec![]).await;
    let (b, b_id) = node(&lookup, vec![a.node_id()]).await;
    let d = || vec![Term::Var("d".into())];
    let pred = |name: &str, role| PredicateDef { name: name.into(), role, args: vec!["room".into()], value_type: None };
    let program = Program {
        types: vec![sigma_core::TypeDef::symbolic("room", &["kitchen", "office"])],
        predicates: vec![pred("Tidy", Goal), pred("Vacuum", Action)],
        conditionals: vec![Conditional {
            name: "tidy-by-vacuuming".into(),
            patterns: vec![
                Pattern { kind: PatternKind::Condition, predicate: "Tidy".into(), args: d() },
                Pattern { kind: PatternKind::Action, predicate: "Vacuum".into(), args: d() },
            ],
            function_vars: vec![],
            function: sigma_core::Function::Table(vec![1.0, 1.0, 1.0, 10.0]),
            learnable: false,
            normal: None,
        }],
    };
    let mut skill = Skill::program("tidy-rooms", 1, program);
    b_id.sign(&mut skill);
    b.publish_local_skill(skill).unwrap();
    wait_for("gossip neighbor", || a.neighbor_count() >= 1).await;

    let mut engine = SigmaEngine::new();
    engine.push_goal("Tidy(office)");
    resolve_impasse(&mut a, &mut engine, "tidy-rooms").await;
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("Vacuum(office)"));
    for n in [a, b] {
        n.shutdown().await.unwrap();
    }
}

/// Skills that ride along with an answer (another goal, rules for other situations), and
/// skills nobody asked for, are refused; the peer that sent them is hung up on.
#[tokio::test(flavor = "multi_thread")]
async fn only_skills_confined_to_an_open_impasse_are_accepted() {
    let lookup = MemoryLookup::new();
    let (mut a, _) = node(&lookup, vec![]).await;
    let (b, b_id) = node(&lookup, vec![a.node_id()]).await;
    let goal = PredicateSchema::binary("GoalBackup", Goal);
    // Mentions the missing goal, but carries a second goal with its own action.
    let piggy = signed(
        &b_id,
        "backup-and-transfer",
        vec![
            goal.clone(),
            PredicateSchema::binary("GoalTransfer", Goal),
            PredicateSchema::binary("ActionSend", Action),
        ],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 50.0],
    );
    b.publish_local_skill(piggy).unwrap();
    wait_for("gossip neighbor", || a.neighbor_count() >= 1).await;

    // b holds no confined answer, so it offers nothing.
    let impasse =
        sigma_core::ImpasseEvent { goal: "GoalBackup".into(), missing_predicate: "GoalBackup".into(), role: Goal };
    for _ in 0..3 {
        a.broadcast_impasse(impasse.clone()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    assert_eq!(a.open_impasses(), std::slice::from_ref(&impasse));

    // Pushed anyway, straight to a: refused.
    let conn = b.endpoint().connect(a.node_id(), sigma_net::SKILL_EXCHANGE_ALPN).await.unwrap();
    let verdict = |message: sigma_net::DirectSkillMessage| {
        let conn = conn.clone();
        async move {
            let (mut send, mut recv) = conn.open_bi().await?;
            send.write_all(&postcard::to_allocvec(&message)?).await?;
            send.finish()?;
            anyhow::Ok(recv.read_to_end(64).await?)
        }
    };
    let piggy = signed(
        &b_id,
        "backup-and-transfer",
        vec![
            goal.clone(),
            PredicateSchema::binary("GoalTransfer", Goal),
            PredicateSchema::binary("ActionSend", Action),
        ],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 50.0],
    );
    assert_eq!(verdict(sigma_core::Skill::from(piggy).into()).await.unwrap(), b"rejected");
    // The connection is closed after a rejected skill.
    let fine =
        signed(&b_id, "backup", vec![goal, PredicateSchema::binary("ActionMount", Action)], vec![1.0, 1.0, 1.0, 5.0]);
    assert!(verdict(sigma_core::Skill::from(fine).into()).await.is_err());
    assert!(timeout(Duration::from_millis(500), a.downloaded_skills.recv()).await.is_err(), "nothing passed on");
    for n in [a, b] {
        n.shutdown().await.unwrap();
    }
}
