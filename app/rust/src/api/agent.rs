//! FFI surface for the Flutter client. One agent per process; all calls are blocking
//! from Rust's side and run on flutter_rust_bridge worker threads.

use anyhow::{anyhow, Context, Result};
use sigma_backup::BackupPlan;
use sigma_core::substate::offered_to_peers;
use sigma_core::{
    code, commonsense, conversation, crypto, desktop, files, folders, language, routines, web, ActionManifest,
    ActionSpec, ConfirmationGate, DesktopAction, Emotion as CoreEmotion, FactorStore, ImpasseKind, NodeIdentity,
    PredicateOptions, PredicateRole, PredicateSchema, SigmaEngine, SkillPackage, QUARANTINE,
};
use sigma_desktop::{ActionReport, DesktopControl, OpenMethod, Outcome, StopSwitch};
use sigma_net::{EndpointId, SkillMeshNode};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use tokio::runtime::Runtime;

pub(crate) struct Agent {
    rt: Runtime,
    pub(crate) store: Arc<FactorStore>,
    identity: NodeIdentity,
    pub(crate) engine: Arc<Mutex<SigmaEngine>>,
    node: Arc<SkillMeshNode>,
    /// Holds the token of the action awaiting the user's confirmation.
    gate: Mutex<ConfirmationGate>,
    /// Phrases the user taught, this device's and synced ones.
    pub(crate) phrases: Arc<Mutex<language::PhraseBook>>,
    /// Keyboard, mouse and screen; created when the user first turns one of them on.
    desktop: Mutex<Option<DesktopControl>>,
    /// Stops desktop control without waiting for `desktop` (which an action may hold).
    desktop_stop: Mutex<Option<StopSwitch>>,
    /// Where the user's backup plan is kept: on this device only, never synced.
    backup_plan_path: PathBuf,
    /// How each app was last opened successfully on this device (it differs per computer).
    open_methods_path: PathBuf,
    /// Destinations of the backups taken since start, newest last, for `files.undo_backup`.
    backups: Mutex<Vec<PathBuf>>,
    /// Goals Sigma marked achieved by its own action (a finished backup). Asking for one
    /// again opens it again.
    achieved: Mutex<HashSet<String>>,
    /// Where this device keeps its files (`sigma_memory.redb`, `commonsense.redb`).
    storage_dir: PathBuf,
    /// Desktop commands the user just said in so many words (read on the language's fast
    /// path), with when: only these run without the Confirm tap (see [`spoken_now`]).
    spoken: Mutex<Vec<(String, std::time::Instant)>>,
}

/// How long a desktop command the user said stays theirs to run without the Confirm tap.
const SPOKEN_FOR: std::time::Duration = std::time::Duration::from_secs(60);

/// Records the desktop commands an interpretation read from the user's own words.
fn note_spoken(a: &Agent, i: &language::Interpretation) {
    if i.route != language::Route::FastPath {
        return;
    }
    let now = std::time::Instant::now();
    let mut spoken = a.spoken.lock().unwrap();
    spoken.retain(|(_, t)| now.duration_since(*t) < SPOKEN_FOR);
    for intent in i.intent.iter().chain(&i.then) {
        if let language::Intent::SetGoal(goal) = intent {
            if desktop::is_desktop_action(goal.trim()) && spoken.len() < 32 {
                spoken.push((goal.trim().to_string(), now));
            }
        }
    }
}

/// Whether the user just said `action` in so many words; if so, that saying is used up.
fn spoken_now(a: &Agent, action: &str) -> bool {
    let mut spoken = a.spoken.lock().unwrap();
    spoken.retain(|(_, t)| t.elapsed() < SPOKEN_FOR);
    match spoken.iter().position(|(s, _)| s == action) {
        Some(k) => {
            spoken.remove(k);
            true
        }
        None => false,
    }
}

static AGENT: OnceLock<Agent> = OnceLock::new();

pub(crate) fn agent() -> Result<&'static Agent> {
    AGENT.get().ok_or_else(|| anyhow!("call init_agent first"))
}

pub(crate) fn err(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow!("{e}")
}

pub enum Role {
    Context,
    Goal,
    Subgoal,
    Action,
}

impl From<Role> for PredicateRole {
    fn from(r: Role) -> Self {
        match r {
            Role::Context => PredicateRole::Context,
            Role::Goal => PredicateRole::Goal,
            Role::Subgoal => PredicateRole::Subgoal,
            Role::Action => PredicateRole::Action,
        }
    }
}

pub struct AgentInfo {
    pub endpoint_id: String,
    pub author_pubkey: String,
    pub restored_skills: u32,
}

pub struct Evidence {
    pub predicate: String,
    pub value: u32,
}

pub struct Belief {
    pub predicate: String,
    pub distribution: Vec<f32>,
}

pub struct SkillProvenance {
    pub skill_name: String,
    pub author_pubkey: String,
    pub reputation: f32,
}

/// How the agent felt about its last cycle; drives the desktop avatar.
pub enum Emotion {
    Neutral,
    Joy,
    Distress,
    Surprise,
    Hope,
    Fear,
}

impl From<CoreEmotion> for Emotion {
    fn from(e: CoreEmotion) -> Self {
        match e {
            CoreEmotion::Neutral => Emotion::Neutral,
            CoreEmotion::Joy => Emotion::Joy,
            CoreEmotion::Distress => Emotion::Distress,
            CoreEmotion::Surprise => Emotion::Surprise,
            CoreEmotion::Hope => Emotion::Hope,
            CoreEmotion::Fear => Emotion::Fear,
        }
    }
}

/// The cycle's appraisal: desirability in [-1, 1], the rest in [0, 1].
pub struct Appraisal {
    pub desirability: f32,
    pub surprise: f32,
    pub control: f32,
    pub familiarity: f32,
    pub emotion: Emotion,
}

pub enum DecisionImpasseKind {
    /// No candidate action for the open (sub)goal.
    NoCandidates,
    /// Several candidates the knowledge does not tell apart.
    Tie,
    /// The same action again while nothing changed.
    NoChange,
    /// The best action is both strongly supported and strongly opposed.
    Conflict,
}

pub struct DecisionImpasse {
    pub kind: DecisionImpasseKind,
    pub goal: String,
    pub candidates: Vec<String>,
    /// Reasoning in a substate (or episodic recall) settled it.
    pub resolved: bool,
    pub cycles: u32,
}

pub struct CognitiveStep {
    pub goal_stack: Vec<String>,
    pub selected_action: Option<String>,
    pub beliefs: Vec<Belief>,
    pub provenance: Vec<SkillProvenance>,
    /// The predicate the agent is missing a skill for (already broadcast to the swarm).
    pub impasse: Option<String>,
    pub decision_impasse: Option<DecisionImpasse>,
    pub appraisal: Appraisal,
    /// Skills that took part in elaboration when attention is limited (empty: all).
    pub attended_skills: Vec<String>,
    /// The selected action is irreversible and waits for the user. Only the UI holds the
    /// token; pass it to `confirm_action` when the user approves.
    pub awaiting_confirmation: Option<ConfirmationRequest>,
    /// Actions released to the actuator during this step (confirmed ones included).
    pub motor_commands: Vec<String>,
    /// Actions `undo_last_action` can reverse, oldest first.
    pub undo_stack: Vec<String>,
    /// What the keyboard, mouse and backups did this step (desktop and file actions among
    /// `motor_commands`).
    pub desktop_events: Vec<DesktopEvent>,
    /// Desktop control after this step (the failsafe may have stopped it).
    pub desktop: DesktopStatus,
    /// Routines ("when X, do Y") that fired on this step's observations, as they were said.
    /// Their goals were pushed.
    pub routines_fired: Vec<String>,
    /// Sigma noticed the user giving the same commands again and again and learned them as
    /// a skill on its own: what to tell the user (see `skills`).
    pub skill_notice: Option<String>,
}

/// One desktop or file action the actuator performed or refused.
pub struct DesktopEvent {
    pub action: String,
    /// Plain words: what was done, or why not.
    pub message: String,
    pub ok: bool,
}

pub struct DesktopStatus {
    /// This platform's keyboard and mouse can be controlled at all.
    pub supported: bool,
    /// Sigma may use the keyboard and mouse.
    pub control: bool,
    /// Sigma looks at the screen before each step.
    pub perception: bool,
    /// The focused app at the last look, while perception is on.
    pub focused_app: Option<String>,
}

pub struct ConfirmationRequest {
    pub action: String,
    pub token: String,
}

/// Safety rule for one action: what reverses it, or that it needs confirmation every time.
pub struct ActionRule {
    pub action: String,
    pub reverse: Option<String>,
    pub irreversible: bool,
}

pub struct UndoResult {
    pub action: String,
    /// The reverse action sent to the actuator, or `None` if the action had not been taken yet.
    pub reverse_action: Option<String>,
    /// What the reverse action did, in words (desktop and file actions).
    pub message: Option<String>,
}

pub struct FeedbackResult {
    pub reputations: Vec<SkillProvenance>,
    pub evicted_skills: Vec<String>,
}

/// One predicate of a demonstration: its role and the value it took.
pub struct PredicateDemo {
    pub name: String,
    pub role: Role,
    pub value: u32,
}

/// Opens `<storage_dir>/sigma_memory.redb`, restores skills and joins the swarm.
pub fn init_agent(storage_dir: String, swarm_passphrase: String, bootstrap_peers: Vec<String>) -> Result<AgentInfo> {
    if let Some(a) = AGENT.get() {
        return Ok(info(a, 0));
    }
    let peers = bootstrap_peers
        .iter()
        .filter(|p| !p.trim().is_empty())
        .map(|p| p.trim().parse::<EndpointId>().with_context(|| format!("bad peer id {p}")))
        .collect::<Result<Vec<_>>>()?;
    std::fs::create_dir_all(&storage_dir)?;
    let store = Arc::new(FactorStore::open(std::path::Path::new(&storage_dir).join("sigma_memory.redb")).map_err(err)?);
    let identity = store.load_or_create_identity().map_err(err)?;
    let mut engine = SigmaEngine::new();
    // Chunking: what reasoning in a substate concludes becomes a rule signed by this node.
    engine.chunk_author = Some(identity.clone());
    let restored = store.restore_engine(&mut engine).map_err(err)?;
    // Built-in knowledge (facts of Soar agents, see sigma_core::knowledge), signed by this node
    // at every start: never stored, synced or offered to peers.
    engine.install_starting_knowledge(&identity).map_err(err)?;
    // OWL ontologies the user imported here or on a paired device; one that no longer
    // installs is skipped rather than stopping the agent.
    let _ = store.install_ontologies(&mut engine).map_err(err)?;
    // What the user told Sigma in plain English, here or on a paired device (sigma_core::told).
    let _ = engine.load_told(&store.load_told().map_err(err)?);
    // What the user said in conversation (sigma_core::conversation).
    let _ = engine.load_said(&store.load_said().map_err(err)?);
    // Answers looked up on the web, here or on a paired device (sigma_core::web), so they
    // answer again offline after a restart.
    engine.load_learned(&store.load_learned().map_err(err)?);
    // Facts added to the installed knowledge bases (sigma_core::activation), signed by this
    // node; the knowledge bases are installed above.
    let _ = store.restore_facts(&mut engine, &identity).map_err(err)?;
    // Sigma's first skill: back up the user's files to reach GoalBackup (see sigma_core::files).
    // Saved like a taught skill, so what it learns persists and follows the user's devices.
    if engine.export_skill(files::BACKUP_SKILL).is_none() {
        let skill = files::backup_skill(&identity);
        engine.compile_skill(skill.clone()).map_err(err)?;
        for p in &skill.predicates {
            store.save_predicate(p).map_err(err)?;
        }
        store.save_skill(&skill).map_err(err)?;
    }
    // Common-sense knowledge (ConceptNet), when the user downloaded it on this device. A store
    // that no longer opens is left alone; downloading again replaces it.
    let commonsense_path = std::path::Path::new(&storage_dir).join(commonsense::FILE_NAME);
    if commonsense_path.exists() {
        match commonsense::Store::open(&commonsense_path, commonsense::Limits::default().cache_bytes) {
            Ok(cs) => engine.set_commonsense(Some(Arc::new(cs))),
            Err(e) => eprintln!("sigma: common-sense knowledge not loaded: {e}"),
        }
    }
    // Programming documentation, when the user built a pack into this folder (see the
    // `docs` example of sigma-core).
    let docs_path = std::path::Path::new(&storage_dir).join(sigma_core::docs::FILE_NAME);
    if docs_path.exists() {
        match sigma_core::docs::Store::open(&docs_path) {
            Ok(d) => engine.set_docs(Some(Arc::new(d))),
            Err(e) => eprintln!("sigma: documentation pack not loaded: {e}"),
        }
    }
    engine.goal_stack = store.load_goal_stack().map_err(err)?;
    engine.preferences = store.load_preferences().map_err(err)?;
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let mut node = rt.block_on(SkillMeshNode::spawn(&swarm_passphrase, peers, store.clone()))?;
    for skill in restored.iter().filter(|s| offered_to_peers(s)) {
        node.publish_local_skill(skill.clone())?;
    }
    let mut downloads = std::mem::replace(&mut node.downloaded_skills, tokio::sync::mpsc::channel(1).1);
    let mut synced = std::mem::replace(&mut node.synced, tokio::sync::mpsc::unbounded_channel().1);
    let (engine, node) = (Arc::new(Mutex::new(engine)), Arc::new(node));
    let (e, n, s) = (engine.clone(), node.clone(), store.clone());
    rt.spawn(async move {
        while let Some(skill) = downloads.recv().await {
            // A skill's name stays with its author (sigma-net checked this too).
            let held = s.skill_author(&skill.skill_name).ok().flatten();
            if held.is_some_and(|a| a != skill.author_pubkey) {
                continue;
            }
            if e.lock().unwrap().compile_skill(skill.clone()).is_ok() && s.save_skill(&skill).is_ok() {
                let _ = n.publish_local_skill(skill);
            }
        }
    });
    // Changes synced from the user's other devices go straight into the live engine.
    let phrases = Arc::new(Mutex::new(store.load_phrases().map_err(err)?));
    // "When X, do Y" routines, read against the predicates the restored skills brought.
    let _ = engine.lock().unwrap().load_routines(&store.load_routines().map_err(err)?, &phrases.lock().unwrap());
    let (e, n, s, p) = (engine.clone(), node.clone(), store.clone(), phrases.clone());
    rt.spawn(async move {
        while let Some(report) = synced.recv().await {
            if report.changed.iter().any(|k| k.starts_with(sigma_core::sync::keys::PHRASE)) {
                if let Ok(book) = s.load_phrases() {
                    *p.lock().unwrap() = book;
                }
            }
            let mut engine = e.lock().unwrap();
            let compiled = s.refresh_engine(&mut engine, &report).unwrap_or_default();
            for skill in compiled.into_iter().filter(offered_to_peers) {
                let _ = n.publish_local_skill(skill);
            }
            // Skills a paired device deleted or quarantined are no longer offered.
            n.retain_offered(|o| {
                engine.skills().iter().any(|k| k.skill_name == o.skill_name && k.author_pubkey == o.author_pubkey)
            });
        }
    });
    let gate = Mutex::new(ConfirmationGate::new());
    // Desktop control and screen perception are off at every start, whatever they were before.
    let (desktop, desktop_stop) = (Mutex::new(None), Mutex::new(None));
    let backup_plan_path = std::path::Path::new(&storage_dir).join("backup_plan.txt");
    let open_methods_path = std::path::Path::new(&storage_dir).join("open_methods.txt");
    let (backups, achieved) = (Mutex::new(Vec::new()), Mutex::new(HashSet::new()));
    let agent = AGENT.get_or_init(|| Agent {
        rt,
        store,
        identity,
        engine,
        node,
        gate,
        phrases,
        desktop,
        desktop_stop,
        backup_plan_path,
        open_methods_path,
        backups,
        achieved,
        storage_dir: PathBuf::from(&storage_dir),
        spoken: Mutex::new(Vec::new()),
    });
    Ok(info(agent, restored.len() as u32))
}

fn info(a: &Agent, restored_skills: u32) -> AgentInfo {
    AgentInfo {
        endpoint_id: a.node.node_id().to_string(),
        author_pubkey: crypto::to_hex(&a.identity.author_pubkey()),
        restored_skills,
    }
}

/// Applies observations, pushes goals and runs one cognitive cycle. An impasse is
/// broadcast to the swarm automatically; downloaded skills appear on later steps.
pub fn run_cognitive_step(evidence: Vec<Evidence>, active_goals: Vec<String>) -> Result<CognitiveStep> {
    let a = agent()?;
    // Screen perception (when the user turned it on): binary evidence for this cycle.
    let mut desktop_events = Vec::new();
    let seen = match a.desktop.lock().unwrap().as_mut().and_then(DesktopControl::observe) {
        Some(Ok(o)) => o.evidence,
        Some(Err(e)) => {
            desktop_events.push(DesktopEvent { action: "look at the screen".into(), message: e, ok: false });
            Vec::new()
        }
        None => Vec::new(),
    };
    let mut routines_fired = Vec::new();
    let out = {
        let mut engine = a.engine.lock().unwrap();
        let mut observed: Vec<(String, usize)> = seen.iter().map(|(p, v)| (p.clone(), *v)).collect();
        observed.extend(evidence.iter().map(|e| (e.predicate.clone(), e.value as usize)));
        apply_seen(a, &mut engine, seen).map_err(err)?;
        for ev in evidence {
            let p = PredicateSchema::binary(&ev.predicate, PredicateRole::Context);
            if engine.register_predicate(&p).is_ok() {
                let _ = a.store.save_predicate(&p);
            }
            engine.set_evidence(&ev.predicate, ev.value as usize).map_err(err)?;
        }
        // Routines whose condition just became true push their goals.
        let fired = engine.fire_routines(&observed);
        routines_fired.extend(fired.iter().map(|r| r.sentence.clone()));
        // A desktop action among the goals is a command: taken once this cycle is over. One the
        // user just said in so many words ("double click", "open notepad") runs without the
        // Confirm tap (the user chose that); any other that needs confirmation (typed into the
        // goal box, a guessed reading, a routine's) waits for the tap like a selected one.
        let (requested, mut active_goals): (Vec<String>, Vec<String>) =
            active_goals.into_iter().partition(|g| desktop::is_desktop_action(g.trim()));
        let user_goals = active_goals.iter().any(|g| !g.trim().is_empty());
        let mut proposed = Vec::new();
        for goal in fired.into_iter().flat_map(|r| r.then) {
            if desktop::is_desktop_action(goal.trim()) {
                proposed.push(goal);
            } else {
                active_goals.push(goal);
            }
        }
        for goal in active_goals.iter().filter(|g| !g.trim().is_empty()) {
            // Asked again for a goal Sigma achieved itself (another backup): it is open again.
            if a.achieved.lock().unwrap().remove(goal.trim()) {
                engine.clear_evidence(goal.trim());
            }
            engine.push_goal(goal.trim());
        }
        let out = engine.cognitive_cycle();
        for action in &proposed {
            engine.propose_action(action.trim());
        }
        // The user asked for a goal just now ("back up my files"): what this cycle chose for
        // it runs at once, without the Confirm tap (the user chose that), if the user's own
        // skills chose it. A click or keystroke a peer's skill chose, an action a routine
        // proposed, or a cycle with no request still asks first.
        if let Some(chosen) = out.awaiting_confirmation.as_ref().filter(|_| user_goals) {
            // This device and the user's paired devices; never a peer, however well rated.
            let mut own = a.store.paired_devices().unwrap_or_default();
            own.push(a.identity.author_pubkey());
            engine.release_chosen_for_request(chosen, |author| own.contains(author));
        }
        for action in requested.iter().map(|r| r.trim()) {
            if spoken_now(a, action) || !engine.needs_confirmation(action) {
                engine.take_requested_action(action).map_err(err)?;
            } else {
                desktop::DesktopAction::parse(action).transpose().map_err(err)?;
                engine.propose_action(action);
            }
        }
        // The user's own commands, so Sigma can notice ones they keep repeating.
        let skill_notice = super::skills::note_user_commands(&requested);
        // A learned chunk is kept and follows the user to their paired devices. A variablized
        // one names none of the user's own things, so it is offered to the swarm too; a ground
        // one describes the user's own situations and is not.
        // Chunks of a plan that reached its goal are kept the same way.
        for chunk in out.chunk.iter().chain(&out.plan_chunks) {
            a.store.save_skill(chunk).map_err(err)?;
            if offered_to_peers(chunk) {
                a.node.publish_local_skill(chunk.clone()).map_err(err)?;
            }
        }
        // Persisted every step so paired devices see the latest memories and goals.
        a.store.save_memories(&engine).map_err(err)?;
        a.store.save_goal_stack(&engine.goal_stack).map_err(err)?;
        let mut gate = a.gate.lock().unwrap();
        // A fresh single-use token per step; the previous step's prompt is superseded.
        gate.revoke();
        let confirmation = gate.issue(&engine).map(|(p, token)| ConfirmationRequest { action: p.action, token });
        (out, confirmation, engine.take_motor_commands(), engine.undo_stack(), skill_notice)
    };
    let (out, awaiting_confirmation, motor_commands, undo_stack, skill_notice) = out;
    // Engine lock released: Stop and other calls stay responsive while the actions run.
    desktop_events.extend(perform_actions(a, &motor_commands));
    if let Some(impasse) = out.impasse.clone() {
        let node = a.node.clone();
        a.rt.spawn(async move { node.broadcast_impasse(impasse).await });
    }
    Ok(CognitiveStep {
        goal_stack: out.goal_stack,
        selected_action: out.selected_action,
        beliefs: out.beliefs.into_iter().map(|(predicate, distribution)| Belief { predicate, distribution }).collect(),
        provenance: out.provenance.into_iter().map(|(name, author)| provenance(a, name, author)).collect(),
        impasse: out.impasse.map(|i| i.missing_predicate),
        decision_impasse: out.decision_impasse.map(|d| DecisionImpasse {
            kind: match d.kind {
                ImpasseKind::None => DecisionImpasseKind::NoCandidates,
                ImpasseKind::Tie => DecisionImpasseKind::Tie,
                ImpasseKind::NoChange => DecisionImpasseKind::NoChange,
                ImpasseKind::Conflict => DecisionImpasseKind::Conflict,
            },
            goal: d.goal,
            candidates: d.candidates,
            resolved: d.resolved,
            cycles: d.cycles,
        }),
        appraisal: Appraisal {
            desirability: out.appraisal.desirability,
            surprise: out.appraisal.surprise,
            control: out.appraisal.control,
            familiarity: out.appraisal.familiarity,
            emotion: out.appraisal.emotion.into(),
        },
        attended_skills: out.attended_skills,
        awaiting_confirmation,
        motor_commands,
        undo_stack,
        desktop_events,
        desktop: status(a),
        routines_fired,
        skill_notice,
    })
}

/// Hands the desktop and file actions among `commands` to the keyboard and mouse or the
/// backup, in order, and checks that each one worked (see `sigma_desktop::check` and
/// `sigma_backup::verify`). Once one fails, the rest are not attempted: they were chosen
/// assuming the earlier ones happened. What came of each is given to the engine to learn from
/// (`SigmaEngine::action_result`), and a failure is reported as one, in plain words.
fn perform_actions(a: &Agent, commands: &[String]) -> Vec<DesktopEvent> {
    let mut events = Vec::new();
    for action in commands.iter().filter(|c| desktop::is_desktop_action(c) || files::is_file_action(c)) {
        let report = if events.iter().any(|e: &DesktopEvent| !e.ok) {
            ActionReport { outcome: Outcome::NotTried, message: "skipped after an earlier failure".into() }
        } else if files::is_file_action(action) {
            perform_file_action(a, action)
        } else {
            let mut desktop = a.desktop.lock().unwrap();
            match desktop.as_mut() {
                Some(d) => {
                    let report = d.perform_checked(action).expect("a desktop action");
                    if report.outcome == Outcome::Worked && action.starts_with("desktop.open") {
                        save_open_methods(a, d);
                    }
                    report
                }
                None => ActionReport { outcome: Outcome::NotTried, message: "desktop control is off".into() },
            }
        };
        // Sigma looks at the screen again right after each action it took, so what it learns
        // the action did, and what it decides next, is what the screen shows now.
        if !files::is_file_action(action) && report.outcome != Outcome::NotTried {
            look_again(a);
        }
        let mut message = report.message;
        match report.outcome {
            Outcome::Worked | Outcome::Failed => {
                let worked = report.outcome == Outcome::Worked;
                let mut engine = a.engine.lock().unwrap();
                engine.action_result(action, worked);
                let (ok, failed) = engine.episodic.outcomes(action);
                if !worked && failed >= 2 {
                    message += &format!(" (this has failed {failed} of the {} times I tried it)", ok + failed);
                }
                let _ = a.store.save_memories(&engine);
            }
            Outcome::NotTried => a.engine.lock().unwrap().action_not_taken(action),
            Outcome::Unchecked => {}
        }
        let ok = matches!(report.outcome, Outcome::Worked | Outcome::Unchecked);
        events.push(DesktopEvent { action: action.clone(), message, ok });
    }
    events
}

/// Gives the engine what screen perception saw: each fact registered the first time it is
/// seen (kept, so it is known after a restart), percepts about a moment (the screen just
/// changed) lasting one cycle.
fn apply_seen(a: &Agent, engine: &mut SigmaEngine, seen: Vec<(String, usize)>) -> Result<(), &'static str> {
    for (predicate, value) in seen {
        let p = PredicateSchema::binary(&predicate, PredicateRole::Context);
        if engine.register_predicate(&p).is_ok() {
            let _ = a.store.save_predicate(&p);
        }
        if sigma_desktop::MOMENTARY.contains(&predicate.as_str()) {
            let options = PredicateOptions { persistent: false, ..Default::default() };
            engine.set_predicate_options(&predicate, options)?;
        }
        engine.set_evidence(&predicate, value)?;
    }
    Ok(())
}

/// Looks at the screen after an action (when the user turned screen perception on) and gives
/// the engine what it shows. A look that fails is left for the next cycle's look to report.
fn look_again(a: &Agent) {
    let seen = match a.desktop.lock().unwrap().as_mut().and_then(DesktopControl::observe) {
        Some(Ok(o)) => o.evidence,
        _ => return,
    };
    let mut engine = a.engine.lock().unwrap();
    let _ = apply_seen(a, &mut engine, seen);
}

/// Keeps how apps were opened, so the way that works on this computer is tried first.
fn save_open_methods(a: &Agent, d: &DesktopControl) {
    let text: String = d.learned_open_methods().into_iter().map(|(n, m)| format!("{n}\t{}\n", m.name())).collect();
    let _ = std::fs::write(&a.open_methods_path, text);
}

fn load_open_methods(a: &Agent, d: &mut DesktopControl) {
    let Ok(text) = std::fs::read_to_string(&a.open_methods_path) else { return };
    d.set_learned_open_methods(text.lines().filter_map(|l| {
        let (name, method) = l.split_once('\t')?;
        Some((name.to_string(), OpenMethod::parse(method)?))
    }));
}

/// A desktop control for this computer, with what it learned before.
fn new_desktop(a: &Agent) -> Result<DesktopControl, String> {
    let mut d = DesktopControl::native()?;
    load_open_methods(a, &mut d);
    *a.desktop_stop.lock().unwrap() = Some(d.stop_switch());
    Ok(d)
}

/// Performs one action released outside a step (confirmed or undone). Returns what was done,
/// in words, for a desktop or file action.
fn perform_released(a: &Agent, action: &str) -> Result<Option<String>> {
    match perform_actions(a, &[action.to_string()]).pop() {
        Some(e) if !e.ok => Err(anyhow!("{}: {}", describe_action(e.action), e.message)),
        e => Ok(e.map(|e| e.message)),
    }
}

/// Runs a backup, or undoes the newest one, and checks the result. Sigma's backups only ever
/// read the folders they back up; see `sigma_backup`.
fn perform_file_action(a: &Agent, action: &str) -> ActionReport {
    let failed = |message: String| ActionReport { outcome: Outcome::Failed, message };
    match action {
        files::BACKUP => {
            let plan = match load_plan(a) {
                Ok(Some(plan)) => plan,
                Ok(None) => {
                    return ActionReport {
                        outcome: Outcome::NotTried,
                        message: "choose the folders to back up and where to, in the Backup section, then ask again"
                            .into(),
                    }
                }
                Err(e) => return failed(e),
            };
            let summary = match sigma_backup::back_up(&plan) {
                Ok(s) => s,
                Err(e) => return failed(e),
            };
            a.backups.lock().unwrap().push(plan.destination.clone());
            // The goal is reached: it leaves the goal stack in the next cycle.
            if a.engine.lock().unwrap().set_evidence(files::BACKUP_GOAL, 1).is_ok() {
                a.achieved.lock().unwrap().insert(files::BACKUP_GOAL.into());
            }
            let missing = sigma_backup::verify(&plan, &summary);
            let mut message = summary.message();
            if let Some((p, why)) = missing.first() {
                message = format!(
                    "{} But when I checked the backup, {} file(s) were not backed up properly, for example {}: {why}.",
                    message,
                    missing.len(),
                    p.display()
                );
            } else if summary.failed.is_empty() {
                message = format!("{} I checked: every file has an up-to-date copy.", message);
            }
            let outcome =
                if missing.is_empty() && summary.failed.is_empty() { Outcome::Worked } else { Outcome::Failed };
            ActionReport { outcome, message }
        }
        files::UNDO_BACKUP => {
            let destination = match a.backups.lock().unwrap().pop() {
                Some(d) => d,
                None => match load_plan(a) {
                    Ok(Some(plan)) => plan.destination,
                    Ok(None) => return failed("there is no backup to undo".into()),
                    Err(e) => return failed(e),
                },
            };
            match sigma_backup::undo_last_backup(&destination) {
                Ok(u) => {
                    let outcome = if u.failed.is_empty() { Outcome::Worked } else { Outcome::Failed };
                    ActionReport { outcome, message: u.message() }
                }
                Err(e) => failed(e),
            }
        }
        _ => ActionReport { outcome: Outcome::NotTried, message: "Sigma does not know this file action".into() },
    }
}

fn load_plan(a: &Agent) -> Result<Option<BackupPlan>, String> {
    BackupPlan::load(&a.backup_plan_path)
}

fn status(a: &Agent) -> DesktopStatus {
    let desktop = a.desktop.lock().unwrap();
    DesktopStatus {
        supported: DesktopControl::supported(),
        control: desktop.as_ref().is_some_and(DesktopControl::control_enabled),
        perception: desktop.as_ref().is_some_and(DesktopControl::perception_enabled),
        focused_app: desktop.as_ref().and_then(DesktopControl::focused_app),
    }
}

/// Whether the user lets Sigma use the keyboard and mouse now.
pub(crate) fn desktop_control_on() -> bool {
    agent().is_ok_and(|a| a.desktop.lock().unwrap().as_ref().is_some_and(DesktopControl::control_enabled))
}

/// Whether this device's keyboard and mouse can be handed to Sigma at all.
#[flutter_rust_bridge::frb(sync)]
pub fn desktop_control_supported() -> bool {
    DesktopControl::supported()
}

/// The action in plain words (desktop and file actions; anything else comes back as it is).
#[flutter_rust_bridge::frb(sync)]
pub fn describe_action(action: String) -> String {
    match action.as_str() {
        files::BACKUP => match AGENT.get().map(load_plan) {
            Some(Ok(Some(plan))) => plan.describe(),
            _ => "back up your files (choose which folders in the Backup section first)".into(),
        },
        files::UNDO_BACKUP => "undo the last backup".into(),
        _ => match DesktopAction::parse(&action) {
            Some(Ok(d)) => d.describe(),
            _ => action,
        },
    }
}

fn with_desktop(a: &Agent, f: impl FnOnce(&mut DesktopControl)) -> Result<DesktopStatus> {
    {
        let mut desktop = a.desktop.lock().unwrap();
        if desktop.is_none() {
            *desktop = Some(new_desktop(a).map_err(err)?);
        }
        f(desktop.as_mut().expect("just created"));
    }
    Ok(status(a))
}

/// Lets Sigma use the keyboard and mouse, or takes them back. Off at every start. Moving
/// the pointer and scrolling then run on their own; every click, key press and typed text
/// still waits for the user's confirmation.
pub fn set_desktop_control(enabled: bool) -> Result<DesktopStatus> {
    let a = agent()?;
    if !enabled {
        return stop_desktop_control();
    }
    with_desktop(a, |d| d.set_control(true))
}

/// Lets Sigma look at the screen before each step (a small grayscale thumbnail and the
/// focused app, never stored or sent), or stops it. Off at every start.
pub fn set_screen_perception(enabled: bool) -> Result<DesktopStatus> {
    let a = agent()?;
    if !enabled && a.desktop.lock().unwrap().is_none() {
        return Ok(status(a));
    }
    with_desktop(a, |d| d.set_perception(enabled))
}

/// Stops desktop control and screen perception at once, and drops a desktop action waiting
/// for confirmation. Works while an action is running: typing stops within a few characters.
pub fn stop_desktop_control() -> Result<DesktopStatus> {
    let a = agent()?;
    // Stop also stops Sigma watching the user for a lesson.
    super::skills::stop_watching();
    if let Some(switch) = a.desktop_stop.lock().unwrap().as_ref() {
        switch.stop();
    }
    {
        let mut engine = a.engine.lock().unwrap();
        if engine.pending_action().is_some_and(|p| desktop::is_desktop_action(&p.action)) {
            a.gate.lock().unwrap().revoke();
            engine.cancel_pending_action();
        }
    }
    if let Some(d) = a.desktop.lock().unwrap().as_mut() {
        d.stop();
    }
    Ok(status(a))
}

pub fn desktop_status() -> Result<DesktopStatus> {
    Ok(status(agent()?))
}

/// What a confirmed action did.
pub struct ConfirmedAction {
    pub action: String,
    /// What was done, in words (desktop and file actions).
    pub message: Option<String>,
    /// Actions `undo_last_action` can reverse now, oldest first.
    pub undo_stack: Vec<String>,
}

/// Releases the action awaiting confirmation. `token` must be the one the last step showed
/// the user; a token works once. Returns the action now sent to the actuator.
pub fn confirm_action(token: String) -> Result<ConfirmedAction> {
    let a = agent()?;
    let mut engine = a.engine.lock().unwrap();
    let action = a.gate.lock().unwrap().confirm(&mut engine, &token).map_err(err)?;
    engine.take_motor_commands();
    drop(engine);
    // A failed action leaves the undo stack as it is checked (nothing happened to undo).
    let message = perform_released(a, &action).map_err(|e| anyhow!("confirmed, but could not {e}"))?;
    let engine = a.engine.lock().unwrap();
    Ok(ConfirmedAction { action, message, undo_stack: engine.undo_stack() })
}

/// Drops the action awaiting confirmation; it is never taken.
pub fn cancel_pending_action() -> Result<Option<String>> {
    let a = agent()?;
    a.gate.lock().unwrap().revoke();
    Ok(a.engine.lock().unwrap().cancel_pending_action().map(|p| p.action))
}

/// Reverses the most recent undoable action: working memory and goals go back to when it
/// was chosen, and its reverse action is sent to the actuator.
pub fn undo_last_action() -> Result<UndoResult> {
    let a = agent()?;
    let mut engine = a.engine.lock().unwrap();
    let undone = engine.undo().map_err(err)?;
    engine.take_motor_commands();
    // An undone backup means "not now": Sigma does not ask to back up again straight away.
    if undone.action == files::BACKUP {
        engine.goal_stack.retain(|g| g != files::BACKUP_GOAL);
    }
    a.store.save_goal_stack(&engine.goal_stack).map_err(err)?;
    drop(engine);
    let message = match &undone.reverse_action {
        Some(reverse) => perform_released(a, reverse).map_err(|e| anyhow!("undone, but could not {e}"))?,
        None => None,
    };
    Ok(UndoResult { action: undone.action, reverse_action: undone.reverse_action, message })
}

/// The user's backup plan on this device: the folders to back up and where to.
pub struct BackupPlanInfo {
    pub sources: Vec<String>,
    /// Empty until the user chooses one.
    pub destination: String,
}

/// This device's backup plan (empty if the user has not made one).
pub fn backup_plan() -> Result<BackupPlanInfo> {
    let plan = load_plan(agent()?).map_err(err)?.unwrap_or_default();
    Ok(BackupPlanInfo {
        sources: plan.sources.iter().map(|s| s.display().to_string()).collect(),
        destination: plan.destination.display().to_string(),
    })
}

/// Saves the folders `files.backup` copies and the folder it copies them to. Stays on this
/// device. Nothing is copied until Sigma chooses to back up and the user taps Confirm.
pub fn set_backup_plan(sources: Vec<String>, destination: String) -> Result<String> {
    let a = agent()?;
    let plan = BackupPlan {
        sources: sources.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).map(PathBuf::from).collect(),
        destination: PathBuf::from(destination.trim()),
    };
    plan.validate().map_err(err)?;
    plan.save(&a.backup_plan_path).map_err(err)?;
    Ok(plan.describe())
}

/// This node's action safety rules.
pub fn action_rules() -> Result<Vec<ActionRule>> {
    let m = agent()?.store.load_action_manifest().map_err(err)?;
    Ok(m.map(|m| m.specs)
        .unwrap_or_default()
        .into_iter()
        .map(|s| ActionRule { action: s.action, reverse: s.reverse, irreversible: s.irreversible })
        .collect())
}

/// Replaces this node's action safety rules (signed by this node and persisted).
pub fn set_action_rules(rules: Vec<ActionRule>) -> Result<()> {
    let a = agent()?;
    let version = a.store.load_action_manifest().map_err(err)?.map_or(1, |m| m.version + 1);
    let specs = rules
        .into_iter()
        .map(|r| ActionSpec {
            action: r.action.trim().into(),
            reverse: r.reverse.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
            irreversible: r.irreversible,
        })
        .collect();
    let manifest = ActionManifest::signed(&a.identity, version, specs);
    a.engine.lock().unwrap().apply_action_manifest(&manifest).map_err(err)?;
    a.store.save_action_manifest(&manifest).map_err(err)
}

fn provenance(a: &Agent, skill_name: String, author: [u8; 32]) -> SkillProvenance {
    SkillProvenance {
        skill_name,
        author_pubkey: crypto::to_hex(&author),
        reputation: a.store.get_peer_reputation(&author),
    }
}

/// Reinforces the last decision's chain (reward in [-1, 1]), updates author reputation
/// and evicts skills whose author or utility fell below the quarantine threshold.
pub fn provide_feedback(reward: f32) -> Result<FeedbackResult> {
    let a = agent()?;
    let me = a.identity.author_pubkey();
    let mut engine = a.engine.lock().unwrap();
    let mut per_author = BTreeMap::new();
    for (author, delta) in engine.reinforce_factors(reward) {
        per_author.insert(author, delta);
    }
    let mut reputations = Vec::new();
    for (author, delta) in per_author {
        if author != me {
            a.store.update_peer_reputation(&author, delta).map_err(err)?;
        }
        reputations.push(provenance(a, String::new(), author));
    }
    for skill in engine.export_all_skills() {
        if let Some(w) = engine.skill_weights(&skill.skill_name) {
            let _ = a.store.save_skill_weights(&skill.skill_name, &w);
        }
    }
    a.store.save_memories(&engine).map_err(err)?;
    let evicted = engine
        .evict_skills(|f| f.utility_score < QUARANTINE || a.store.get_peer_reputation(&f.author_pubkey) < QUARANTINE);
    for skill in &evicted {
        a.store.delete_skill(&skill.skill_name).map_err(err)?;
        // Nor is it offered to the swarm any longer.
        a.node.withdraw_skill(&skill.skill_name);
    }
    Ok(FeedbackResult { reputations, evicted_skills: evicted.into_iter().map(|s| s.skill_name).collect() })
}

/// Turns a demonstration into a skill signed by this node, persists it and offers it to the swarm.
pub fn teach_and_share_skill(skill_name: String, predicates: Vec<PredicateDemo>) -> Result<String> {
    let a = agent()?;
    let demo: Vec<usize> = predicates.iter().map(|p| p.value as usize).collect();
    let schemas: Vec<PredicateSchema> =
        predicates.into_iter().map(|p| PredicateSchema::binary(&p.name, p.role.into())).collect();
    let skill: SkillPackage = a
        .engine
        .lock()
        .unwrap()
        .learn_new_skill_from_experience(&a.identity, &skill_name, schemas.clone(), &demo)
        .map_err(err)?;
    for p in &schemas {
        a.store.save_predicate(p).map_err(err)?;
    }
    a.store.save_skill(&skill).map_err(err)?;
    a.node.publish_local_skill(skill.clone())?;
    Ok(format!("{} v{}", skill.skill_name, skill.version))
}

/// Fully trusts the author key of one of the user's own devices.
pub fn trust_peer_author(hex_pubkey: String) -> Result<()> {
    let key = crypto::pubkey_from_hex(&hex_pubkey).map_err(err)?;
    agent()?.store.set_trusted_peer(&key).map_err(err)
}

/// A single-use code (valid 10 minutes) that another of the user's devices can pair with.
pub fn create_pairing_code() -> Result<String> {
    Ok(agent()?.node.pairing_code())
}

/// Pairs with the device that showed `code` and syncs with it. Returns its author pubkey hex.
/// From then on memories, reputations, learned weights and goals stay in sync, end-to-end
/// encrypted and only between paired devices.
pub fn pair_device(code: String) -> Result<String> {
    let a = agent()?;
    let device = a.rt.block_on(a.node.pair(&code))?;
    Ok(crypto::to_hex(device.as_bytes()))
}

/// Syncs with every reachable paired device now (this also happens every 30 s).
/// Returns how many were reached.
pub fn sync_now() -> Result<u32> {
    let a = agent()?;
    Ok(a.rt.block_on(a.node.sync_now()) as u32)
}

/// Author pubkeys (hex) of the user's other paired devices.
pub fn paired_devices() -> Result<Vec<String>> {
    Ok(agent()?.store.paired_devices().map_err(err)?.iter().map(|d| crypto::to_hex(d)).collect())
}

/// Unpairs a device on all of the user's devices; it stops receiving private state.
pub fn unpair_device(hex_pubkey: String) -> Result<()> {
    let key = crypto::pubkey_from_hex(&hex_pubkey).map_err(err)?;
    agent()?.store.unpair_device(&key).map_err(err)
}

/// What an utterance asks for. Language never confirms an action: `ConfirmRequested` only
/// tells the UI to point at its own Confirm button.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntentKind {
    SetGoal,
    Observe,
    Think,
    Feedback,
    Undo,
    Cancel,
    ConfirmRequested,
    Teach,
    Explain,
}

/// One reading of an utterance. `predicate` is set for `SetGoal` and `Observe`; `value` is the
/// observed value (`Observe`) or 1 for good and 0 for bad (`Feedback`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpokenIntent {
    pub kind: IntentKind,
    pub predicate: Option<String>,
    pub value: u32,
}

pub enum InterpretationRoute {
    /// A phrase the user taught.
    Taught,
    /// Command or predicate words matched directly.
    FastPath,
    /// The naive-Bayes posterior settled it.
    Inference,
    /// Nothing was confident enough; see `alternatives`.
    NoMatch,
}

pub struct Interpretation {
    pub normalized: String,
    pub intent: Option<SpokenIntent>,
    /// In [0, 1], the recognizer's confidence included.
    pub confidence: f32,
    pub route: InterpretationRoute,
    /// Other likely readings, best first, for "did you mean…?".
    pub alternatives: Vec<ScoredIntent>,
    /// More commands said in the same breath ("open Notepad and type hello"), to carry out
    /// after `intent`, in order.
    pub then: Vec<SpokenIntent>,
    /// The command is clear but not what it is about ("open"): the question to ask the user.
    pub question: Option<String>,
    /// With `question`: the words to put before the user's answer ("open"), so that the reply
    /// "Notepad" is read as "open Notepad".
    pub follow_up: Option<String>,
}

pub struct ScoredIntent {
    pub intent: SpokenIntent,
    pub score: f32,
}

pub struct TaughtPhrase {
    pub phrase: String,
    pub intent: SpokenIntent,
}

impl From<language::Intent> for SpokenIntent {
    fn from(i: language::Intent) -> Self {
        use language::Intent as I;
        let (kind, predicate, value) = match i {
            I::SetGoal(g) => (IntentKind::SetGoal, Some(g), 1),
            I::Observe { predicate, value } => (IntentKind::Observe, Some(predicate), value as u32),
            I::Think => (IntentKind::Think, None, 0),
            I::Feedback(good) => (IntentKind::Feedback, None, u32::from(good)),
            I::Undo => (IntentKind::Undo, None, 0),
            I::Cancel => (IntentKind::Cancel, None, 0),
            I::ConfirmRequested => (IntentKind::ConfirmRequested, None, 0),
            I::Teach => (IntentKind::Teach, None, 0),
            I::Explain => (IntentKind::Explain, None, 0),
        };
        SpokenIntent { kind, predicate, value }
    }
}

impl TryFrom<SpokenIntent> for language::Intent {
    type Error = anyhow::Error;

    fn try_from(i: SpokenIntent) -> Result<Self> {
        use language::Intent as I;
        let predicate =
            || i.predicate.clone().filter(|p| !p.trim().is_empty()).ok_or_else(|| anyhow!("predicate missing"));
        Ok(match i.kind {
            IntentKind::SetGoal => I::SetGoal(predicate()?),
            IntentKind::Observe if i.value < 2 => I::Observe { predicate: predicate()?, value: i.value as usize },
            IntentKind::Observe => return Err(anyhow!("observed value must be 0 or 1")),
            IntentKind::Think => I::Think,
            IntentKind::Feedback => I::Feedback(i.value > 0),
            IntentKind::Undo => I::Undo,
            IntentKind::Cancel => I::Cancel,
            IntentKind::ConfirmRequested => I::ConfirmRequested,
            IntentKind::Teach => I::Teach,
            IntentKind::Explain => I::Explain,
        })
    }
}

/// Interprets what the user said (or typed) against the agent's own predicates, on this
/// device. `recognition_confidence` is the speech recognizer's confidence; 1 for typed text.
/// Nothing is applied: the app acts on the returned intent.
pub fn interpret_utterance(text: String, recognition_confidence: f32) -> Result<Interpretation> {
    let a = agent()?;
    let predicates: Vec<PredicateSchema> = a
        .engine
        .lock()
        .unwrap()
        .variables()
        .iter()
        .map(|v| v.schema.clone())
        .filter(|p| !p.name.starts_with('@'))
        .collect();
    let i = language::interpret(&text, recognition_confidence, &predicates, &a.phrases.lock().unwrap());
    note_spoken(a, &i);
    Ok(Interpretation {
        normalized: i.normalized,
        intent: i.intent.map(Into::into),
        confidence: i.confidence,
        route: match i.route {
            language::Route::Taught => InterpretationRoute::Taught,
            language::Route::FastPath => InterpretationRoute::FastPath,
            language::Route::Inference => InterpretationRoute::Inference,
            language::Route::NoMatch => InterpretationRoute::NoMatch,
        },
        alternatives: i
            .alternatives
            .into_iter()
            .map(|(intent, score)| ScoredIntent { intent: intent.into(), score })
            .collect(),
        then: i.then.into_iter().map(Into::into).collect(),
        question: i.clarification.as_ref().map(|c| c.question.clone()),
        follow_up: i.clarification.map(|c| c.prefix),
    })
}

/// Answers a general question from Sigma's built-in knowledge, on this device: sums and
/// differences ("what is 47 plus 38?"), everyday things ("what is a fork?", "can I fill a
/// mug?"), animals and other concepts ("what is a dog?"), the faculty directory ("where
/// is Brenna Argall's office?") and imported OWL ontologies. None when the knowledge has no answer.
pub fn answer_question(text: String) -> Result<Option<String>> {
    // "Read the screen", "what does the screen look like?", "where is the gear icon?": Sigma
    // looks at the screen (its text by the device's own OCR, icons and pictures from the
    // pixels, the names Windows gives things). On the device, kept nowhere.
    if let Some(q) = sigma_vision::Question::parse(&text) {
        // Reading needs an OCR; where there is none, the names on screen still answer.
        let names_only = q == sigma_vision::Question::Read && !with_screen(|d| Ok(d.can_read_text())).unwrap_or(false);
        if !names_only {
            return Ok(Some(with_screen(|d| d.answer(&q)).unwrap_or_else(|e| e)));
        }
    }
    // "What is on the screen?": the names of what the user is looking at (Windows).
    if folders::screen_request(&text) {
        return Ok(Some(match screen_items() {
            Ok(items) => folders::describe_screen(&items, false),
            Err(e) => e,
        }));
    }
    // "What folders are on my desktop?": read from this device's disk, never changed.
    if let Some(req) = folders::folder_request(&text) {
        if req.place == folders::Place::OnScreen {
            // The folders the user is looking at; where the screen cannot be read (or shows
            // none), the desktop's, from disk.
            if let Ok(items) = screen_items() {
                if items.iter().any(|(_, kind)| kind == "item") {
                    return Ok(Some(folders::describe_screen(&items, req.only_folders)));
                }
            }
        }
        return Ok(Some(read_folder(&req)));
    }
    let a = agent()?;
    // "Write a python function that reverses a string", "assess C:\\code\\app.py", "profile
    // bench.c": code written from Sigma's recipes and the documentation pack, checked by the
    // language's own compiler; assessed with its linters and compilers; built, run and timed. On
    // this device, for its own user (see `sigma_core::code`). The engine is not held meanwhile.
    if code::parse_request(&text).is_some() {
        let docs = a.engine.lock().unwrap().docs().cloned();
        return Ok(code::respond(&text, docs.as_deref()));
    }
    // "Google the speed of light", "look up Ada Lovelace": straight to the web.
    if let Some(query) = web::lookup_request(&text) {
        return Ok(Some(look_up(a, &text, &query)));
    }
    // In conversation: "where does she live?" is about whoever "she" was, "what about Bob?"
    // asks the last question again, and what the user said answers first (see
    // sigma_core::conversation).
    let said = text.clone();
    let (text, answer, search) = {
        let mut engine = a.engine.lock().unwrap();
        let text = engine.resolve_in_conversation(&text);
        let answer = engine.answer_in_conversation(&text);
        let search = engine.should_search_web(&text);
        (text, answer, search)
    };
    // Sigma's own knowledge first; a factual question it cannot answer is looked up on the
    // web (no language model, no key), and what is found is learned.
    let answer = if search && web::is_unknown(answer.as_deref()) { Some(look_up(a, &text, &text)) } else { answer };
    // What is still unknown is said exactly ("I don't know where Mary went."), with what is
    // known about it and a question about a word Sigma never met.
    Ok(a.engine.lock().unwrap().finish_question(&said, &text, answer))
}

/// Looks `query` up on the web (DuckDuckGo's instant answers, then Wikipedia; see
/// `sigma_core::web`) and learns what is found: the answer is kept for `question`, on all of
/// the user's paired devices, and its first sentence is told to Sigma as a fact when the
/// English reader takes it. When nothing is found, a Google search for it opens in the
/// browser. Runs at once: looking something up changes nothing, so it needs no Confirm.
fn look_up(a: &Agent, question: &str, query: &str) -> String {
    let terms = web::search_terms(query);
    match a.rt.block_on(search_web(&terms, question)) {
        Ok(Some(found)) => {
            let reply = found.say();
            if a.engine.lock().unwrap().learn_answer(question, &reply) {
                let _ = a.store.save_learned(question, &reply);
            }
            for sentence in web::sentences_to_learn(&found) {
                let _ = tell_one(a, &sentence);
            }
            reply
        }
        Ok(None) => match open_in_browser(&web::google_url(&terms)) {
            Ok(()) => format!("I couldn't find a short answer to that, so I opened a Google search for \"{terms}\"."),
            Err(_) => format!("I couldn't find a short answer to that. Try {}", web::google_url(&terms)),
        },
        // Offline: what was learned before still answers.
        Err(why) => match a.engine.lock().unwrap().learned().answer(question) {
            Some(known) => known.to_string(),
            None => format!("I don't know, and I couldn't reach the web to look it up ({why})."),
        },
    }
}

/// Asks the search services in turn. `Err` when none could be reached.
async fn search_web(terms: &str, question: &str) -> Result<Option<web::Found>, String> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let client = reqwest::Client::builder()
        .user_agent(web::USER_AGENT)
        .timeout(std::time::Duration::from_secs(8))
        .build()
        .map_err(|e| e.to_string())?;
    let get = |url: String| {
        let client = client.clone();
        async move {
            let response =
                client.get(url).send().await.and_then(|r| r.error_for_status()).map_err(|e| e.to_string())?;
            response.text().await.map_err(|e| e.to_string())
        }
    };
    let mut reached = None;
    match get(web::duckduckgo_url(terms)).await {
        Ok(body) => {
            if let Some(found) = web::read_duckduckgo(&body, question) {
                return Ok(Some(found));
            }
            reached = Some(());
        }
        Err(e) => log_web_error("DuckDuckGo", &e),
    }
    match get(web::wikipedia_url(terms)).await {
        Ok(body) => Ok(web::read_wikipedia(&body, question)),
        Err(e) if reached.is_some() => {
            log_web_error("Wikipedia", &e);
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

fn log_web_error(service: &str, why: &str) {
    eprintln!("sigma: web lookup on {service} failed: {why}");
}

/// Opens a web page in the user's default browser (desktop systems).
fn open_in_browser(url: &str) -> std::io::Result<()> {
    use std::process::Command;
    #[cfg(target_os = "windows")]
    let mut command = {
        use std::os::windows::process::CommandExt;
        let mut c = Command::new("rundll32");
        // CREATE_NO_WINDOW: no console flashes up.
        c.arg("url.dll,FileProtocolHandler").arg(url).creation_flags(0x0800_0000);
        c
    };
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(all(unix, not(target_os = "macos"), not(target_os = "android"), not(target_os = "ios")))]
    let mut command = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    #[cfg(any(target_os = "android", target_os = "ios"))]
    return Err(std::io::Error::other(format!("no browser to open {url}")));
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    command.spawn().map(|_| ())
}

/// The named things on screen, `(name, kind)`. Reading changes nothing, so it does not need
/// desktop control switched on: the user asked.
fn screen_items() -> Result<Vec<(String, String)>, String> {
    let items = with_screen(DesktopControl::screen_items)?;
    Ok(items.into_iter().map(|i| (i.name, i.kind)).collect())
}

/// Runs `f` on this device's screen (set up on first use; control stays as it was).
fn with_screen<T>(f: impl FnOnce(&mut DesktopControl) -> Result<T, String>) -> Result<T, String> {
    let a = AGENT.get().ok_or("Sigma is not started yet")?;
    let mut desktop = a.desktop.lock().unwrap();
    if desktop.is_none() {
        *desktop = Some(new_desktop(a)?);
    }
    f(desktop.as_mut().expect("just created"))
}

/// Lists the folder a request names, in words; a folder that cannot be found or opened is
/// said so.
fn read_folder(req: &folders::FolderRequest) -> String {
    use folders::{Known, Place};
    let known = |k: Known| match k {
        Known::Desktop => dirs::desktop_dir(),
        Known::Documents => dirs::document_dir(),
        Known::Downloads => dirs::download_dir(),
        Known::Pictures => dirs::picture_dir(),
        Known::Music => dirs::audio_dir(),
        Known::Videos => dirs::video_dir(),
        Known::Home => dirs::home_dir(),
    };
    let (dir, place) = match &req.place {
        Place::Known(k) => (known(*k), k.words().to_string()),
        Place::OnScreen => (known(Known::Desktop), Known::Desktop.words().to_string()),
        Place::Path(p) => {
            let said = p.display().to_string();
            let p = match p.strip_prefix("~") {
                Ok(rest) => dirs::home_dir().map(|h| h.join(rest)),
                Err(_) => Some(p.clone()),
            };
            (p, said)
        }
        Place::Named(name) => {
            let roots: Vec<PathBuf> =
                [Known::Home, Known::Desktop, Known::Documents].into_iter().filter_map(known).collect();
            (folders::find_named(name, &roots), format!("your {name} folder"))
        }
    };
    let Some(dir) = dir else {
        return format!("I can't find {place} on this device.");
    };
    folders::describe(&dir, &place, req.only_folders).unwrap_or_else(|e| e)
}

/// Reads what the user said as a fact or a rule to remember ("Cuba is a hostile nation.",
/// "When an American sells weapons to a hostile nation, that American is a criminal."), or
/// as a request to forget one ("forget that Cuba is a hostile nation"). Returns Sigma's reply,
/// or None when it is not a statement (a command or a request is left to the caller). What
/// is remembered is kept, and reaches the user's paired devices.
pub fn tell_sigma(text: String) -> Result<Option<String>> {
    let a = agent()?;
    let trimmed = text.trim();
    let forget = trimmed.get(..12).filter(|p| p.eq_ignore_ascii_case("forget that "));
    if forget.is_some() {
        let original = &trimmed[12..];
        let stored = a.store.delete_told(original).map_err(err)?
            | a.store.delete_routine(original).map_err(err)?
            | a.store.delete_said(original).map_err(err)?;
        let known = {
            let mut engine = a.engine.lock().unwrap();
            engine.forget_told(original) | engine.remove_routine(original) | engine.forget_said(original)
        };
        return Ok(Some(if stored || known {
            "OK, I forgot that.".to_string()
        } else {
            "You never told me that.".to_string()
        }));
    }
    // "When the NAS is mounted, back up my files": a routine over the agent's own predicates.
    match parse_routine(a, &text) {
        Ok(r) => return Ok(Some(keep_routine(a, r)?)),
        // Said like a routine, but a part of it is not understood: a rule told in the same
        // words ("When an American sells weapons …, that American is a criminal.") is still
        // kept; otherwise say which part.
        Err(e) if e.starts_with("I don't know") => {
            return Ok(Some(match tell_one(a, &text)? {
                Told::Fact(reply) => reply,
                _ => e,
            }));
        }
        Err(_) => {}
    }
    // Everything else is conversation (sigma_core::conversation): a fact or rule (told, for
    // deduction), anything else the user says about the world or themselves, small talk, the
    // answer to what Sigma asked, with pronouns resolved against what was said.
    let r = a.engine.lock().unwrap().converse(&text);
    for sentence in &r.replaced {
        let _ = a.store.delete_said(sentence);
    }
    for sentence in &r.told {
        if let Err(e) = a.store.save_told(sentence) {
            a.engine.lock().unwrap().forget_told(sentence);
            return Err(err(e));
        }
    }
    for sentence in &r.said {
        if let Err(e) = a.store.save_said(sentence) {
            a.engine.lock().unwrap().forget_said(sentence);
            return Err(err(e));
        }
    }
    Ok(match r.act {
        // Not understood: the caller may still offer "did you mean…?" readings, unless Sigma asked about a word it never met ("What is a blork?").
        conversation::Act::NotUnderstood if a.engine.lock().unwrap().conversation().pending().is_none() => None,
        _ => Some(r.text),
    })
}

/// What telling one sentence (from a file, or found on the web) did.
enum Told {
    Routine,
    /// Told; how Sigma acknowledges it.
    Fact(String),
    /// Not a statement.
    Not,
}

/// "When the NAS is mounted, back up my files": a routine, if its parts are the agent's own
/// predicates and goals (sigma_core::routines).
fn parse_routine(a: &Agent, text: &str) -> std::result::Result<routines::Routine, String> {
    let engine = a.engine.lock().unwrap();
    let predicates: Vec<PredicateSchema> =
        engine.variables().iter().map(|v| v.schema.clone()).filter(|p| !p.name.starts_with('@')).collect();
    routines::parse_routine(text, &predicates, &a.phrases.lock().unwrap())
}

/// Keeps a routine; returns how Sigma acknowledges it.
fn keep_routine(a: &Agent, r: routines::Routine) -> Result<String> {
    a.store.save_routine(&r.sentence).map_err(err)?;
    let reply = routines::describe(&r);
    a.engine.lock().unwrap().add_routine(r).map_err(err)?;
    Ok(reply)
}

fn tell_one(a: &Agent, text: &str) -> Result<Told> {
    // A routine, if its parts are the agent's own predicates and goals; otherwise maybe a
    // rule to remember.
    if let Ok(r) = parse_routine(a, text) {
        keep_routine(a, r)?;
        return Ok(Told::Routine);
    }
    let mut engine = a.engine.lock().unwrap();
    let Ok(reply) = engine.tell(text) else {
        return Ok(Told::Not);
    };
    let sentence = engine.told().entries().last().map(|e| e.sentence.clone()).unwrap_or_default();
    drop(engine);
    if let Err(e) = a.store.save_told(&sentence) {
        a.engine.lock().unwrap().forget_told(&sentence);
        return Err(err(e));
    }
    Ok(Told::Fact(reply))
}

/// What reading a text file of sentences did.
pub struct TellFileReport {
    /// Facts and rules remembered.
    pub told: u32,
    /// Routines kept.
    pub routines: u32,
    /// Sentences not understood.
    pub failed: Vec<String>,
}

/// Reads a text file of facts, rules and routines, one per line or several per line (as
/// AD-CASPAR's `feed()` of `kbs/west25.txt`). Lines starting with "#" are comments.
pub fn tell_file(contents: Vec<u8>) -> Result<TellFileReport> {
    let a = agent()?;
    let text = String::from_utf8_lossy(&contents);
    let mut report = TellFileReport { told: 0, routines: 0, failed: Vec::new() };
    for sentence in sigma_core::told::split_sentences(&text) {
        match tell_one(a, &sentence)? {
            Told::Routine => report.routines += 1,
            Told::Fact(_) => report.told += 1,
            Told::Not => report.failed.push(sentence),
        }
    }
    Ok(report)
}

/// Everything told and what follows from it, as a spreadsheet (CSV): each sentence with its
/// logic, then each derived fact with the rule it came from.
pub fn export_told() -> Result<String> {
    let a = agent()?;
    let engine = a.engine.lock().unwrap();
    Ok(engine.told().to_csv())
}

/// The "when X, do Y" routines, as they were said, oldest first.
pub fn routine_sentences() -> Result<Vec<String>> {
    let a = agent()?;
    let engine = a.engine.lock().unwrap();
    Ok(engine.routines().iter().map(|r| r.sentence.clone()).collect())
}

/// Forgets a routine, on all of the user's paired devices. False if there was none.
pub fn forget_routine(sentence: String) -> Result<bool> {
    let a = agent()?;
    let stored = a.store.delete_routine(&sentence).map_err(err)?;
    let known = a.engine.lock().unwrap().remove_routine(&sentence);
    Ok(stored || known)
}

/// Everything the user told Sigma, oldest first.
pub fn told_sentences() -> Result<Vec<String>> {
    let a = agent()?;
    let engine = a.engine.lock().unwrap();
    Ok(engine.told().entries().iter().map(|e| e.sentence.clone()).collect())
}

/// Forgets a told sentence, on all of the user's paired devices. False if it was not told.
pub fn forget_told(sentence: String) -> Result<bool> {
    let a = agent()?;
    let stored = a.store.delete_told(&sentence).map_err(err)? | a.store.delete_said(&sentence).map_err(err)?;
    let known = {
        let mut engine = a.engine.lock().unwrap();
        engine.forget_told(&sentence) | engine.forget_said(&sentence)
    };
    Ok(stored || known)
}

/// An imported OWL ontology.
pub struct OntologyInfo {
    pub name: String,
    pub iri: Option<String>,
    pub classes: u32,
    pub individuals: u32,
    pub facts: u32,
    /// The serialization it was read from, when it was just imported ("RDF/XML", "Turtle", …).
    pub format: Option<String>,
}

fn ontology_info(o: &sigma_core::owl::Ontology, format: Option<sigma_core::owl::Format>) -> OntologyInfo {
    let s = o.summary();
    OntologyInfo {
        name: s.name,
        iri: s.iri,
        classes: s.classes as u32,
        individuals: s.individuals as u32,
        facts: s.facts as u32,
        format: format.map(|f| f.name().to_string()),
    }
}

/// Imports an OWL 2 ontology (RDF/XML, Turtle, N-Triples, OWL/XML or functional syntax) to
/// expand Sigma's knowledge: its classes and their superclasses, its individuals and their
/// classes, property assertions, labels and comments. `answer_question` then answers about
/// them ("what is a margherita?", "what is the capital of France?"). It is kept, and reaches the
/// user's paired devices; one of the same name is replaced.
pub fn import_ontology(file_name: String, contents: Vec<u8>) -> Result<OntologyInfo> {
    let a = agent()?;
    let source = String::from_utf8_lossy(&contents);
    let (ontology, format) = sigma_core::owl::parse_ontology(&source, &file_name).map_err(err)?;
    a.engine.lock().unwrap().install_ontology(ontology.clone(), &a.identity).map_err(err)?;
    if let Err(e) = a.store.save_ontology(&ontology) {
        a.engine.lock().unwrap().remove_ontology(&ontology.name);
        return Err(err(e));
    }
    Ok(ontology_info(&ontology, Some(format)))
}

/// The imported ontologies, this device's and those synced from paired devices.
pub fn imported_ontologies() -> Result<Vec<OntologyInfo>> {
    let a = agent()?;
    let engine = a.engine.lock().unwrap();
    Ok(engine.ontologies().into_iter().map(|o| ontology_info(&o.ontology, None)).collect())
}

/// Forgets an imported ontology, on all of the user's paired devices. False if there was none
/// of that name.
pub fn forget_ontology(name: String) -> Result<bool> {
    let a = agent()?;
    let stored = a.store.delete_ontology(&name).map_err(err)?;
    let installed = a.engine.lock().unwrap().remove_ontology(&name);
    Ok(stored || installed)
}

/// What the speech recognizer should lean towards (see `language::recognition_hint`). Works
/// before the agent starts too, with the command words only.
#[flutter_rust_bridge::frb(ignore)]
pub fn recognition_hint() -> String {
    let Some(a) = AGENT.get() else {
        return language::recognition_hint(&[], &language::PhraseBook::default());
    };
    let predicates: Vec<PredicateSchema> = a
        .engine
        .lock()
        .unwrap()
        .variables()
        .iter()
        .map(|v| v.schema.clone())
        .filter(|p| !p.name.starts_with('@'))
        .collect();
    language::recognition_hint(&predicates, &a.phrases.lock().unwrap())
}

/// Teaches a phrase so it means `intent` from now on, on all of the user's paired devices.
/// Returns the phrase as it will be matched (normalized).
pub fn teach_phrase(phrase: String, intent: SpokenIntent) -> Result<String> {
    let a = agent()?;
    let intent = language::Intent::try_from(intent)?;
    let key = a.store.save_phrase(&phrase, Some(&intent)).map_err(err)?;
    a.phrases.lock().unwrap().phrases.insert(key.clone(), intent);
    Ok(key)
}

/// Forgets a taught phrase, on all of the user's paired devices.
pub fn forget_phrase(phrase: String) -> Result<()> {
    let a = agent()?;
    a.store.save_phrase(&phrase, None).map_err(err)?;
    a.phrases.lock().unwrap().forget(&phrase);
    Ok(())
}

pub fn taught_phrases() -> Result<Vec<TaughtPhrase>> {
    let book = agent()?.phrases.lock().unwrap().clone();
    Ok(book.phrases.into_iter().map(|(phrase, intent)| TaughtPhrase { phrase, intent: intent.into() }).collect())
}

/// Uncertain evidence for the next cycle only: `predicate` is true with `probability`. Used
/// for what the user said when recognition was unsure, instead of a hard observation.
pub fn perceive(predicate: String, probability: f32) -> Result<()> {
    let a = agent()?;
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(anyhow!("probability must be in [0, 1]"));
    }
    let mut engine = a.engine.lock().unwrap();
    if engine.variables().iter().any(|v| v.schema.name == predicate && v.schema.role == PredicateRole::Action) {
        return Err(anyhow!("actions cannot be perceived"));
    }
    let p = PredicateSchema::binary(&predicate, PredicateRole::Context);
    if engine.register_predicate(&p).is_ok() {
        let _ = a.store.save_predicate(&p);
    }
    engine.perceive(&predicate, &[1.0 - probability, probability]).map_err(err)
}

#[flutter_rust_bridge::frb(init)]
pub fn init_app() {
    // flutter_rust_bridge turns on RUST_BACKTRACE, so every returned `anyhow::Error` would
    // capture a backtrace. On Linux the unwinder resolves to the copy bundled in
    // libflutter_linux_gtk.so, which segfaults walking these frames: any FFI error (a bad
    // pairing code, a malformed pubkey) killed the app. Panics keep their backtraces.
    if std::env::var_os("RUST_LIB_BACKTRACE").is_none() {
        std::env::set_var("RUST_LIB_BACKTRACE", "0");
    }
    flutter_rust_bridge::setup_default_user_utils();
}

// ---------------------------------------------------------------------------------------
// Common-sense knowledge (sigma_core::commonsense)

/// The common-sense knowledge on this device, and any download or import under way.
pub struct CommonSenseStatus {
    /// Whether a store is installed and answering.
    pub installed: bool,
    pub concepts: u32,
    pub assertions: u32,
    /// Size of the store on disk.
    pub bytes_on_disk: u32,
    /// Size of the download, for the consent prompt.
    pub download_bytes: u32,
    /// A download or import is running.
    pub busy: bool,
    /// What it is doing ("Downloading", "Reading", "Writing"), empty when idle.
    pub stage: String,
    /// From 0 to 1.
    pub progress: f64,
    /// Why the last download or import failed, if it did.
    pub error: Option<String>,
    /// Where the knowledge comes from and its license, to show the user.
    pub attribution: String,
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Default)]
struct CommonSenseJob {
    busy: bool,
    stage: String,
    progress: f64,
    error: Option<String>,
}

static COMMONSENSE_JOB: Mutex<CommonSenseJob> =
    Mutex::new(CommonSenseJob { busy: false, stage: String::new(), progress: 0.0, error: None });
static COMMONSENSE_CANCEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How much common-sense knowledge this device has, and how a download is going.
pub fn commonsense_status() -> Result<CommonSenseStatus> {
    let a = agent()?;
    let engine = a.engine.lock().unwrap();
    let cs = engine.commonsense();
    let job = COMMONSENSE_JOB.lock().unwrap();
    Ok(CommonSenseStatus {
        installed: cs.is_some(),
        concepts: cs.map_or(0, |s| s.concepts()) as u32,
        assertions: cs.map_or(0, |s| s.edges()) as u32,
        bytes_on_disk: cs.and_then(|s| std::fs::metadata(s.path()).ok()).map_or(0, |m| m.len()) as u32,
        download_bytes: commonsense::CONCEPTNET_BYTES as u32,
        busy: job.busy,
        stage: job.stage.clone(),
        progress: job.progress,
        error: job.error.clone(),
        attribution: commonsense::ATTRIBUTION.to_string(),
    })
}

/// Downloads ConceptNet 5.7 (about 500 MB, once) and keeps its English common sense on this
/// device (about 65 MB), in the background: `commonsense_status` reports progress. The
/// download is checked against its pinned digest before it replaces what is installed.
pub fn download_commonsense() -> Result<()> {
    start_commonsense_job(None)
}

/// Imports common-sense knowledge from a ConceptNet assertions file already on this device
/// (`conceptnet-assertions-5.7.0.csv.gz`, or the uncompressed `.csv`), in the background.
pub fn import_commonsense_file(path: String) -> Result<()> {
    start_commonsense_job(Some(PathBuf::from(path)))
}

/// Stops a download or import; what was installed stays.
pub fn cancel_commonsense() {
    COMMONSENSE_CANCEL.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Removes the common-sense knowledge from this device. False if there was none.
pub fn forget_commonsense() -> Result<bool> {
    let a = agent()?;
    let had = a.engine.lock().unwrap().commonsense().is_some();
    a.engine.lock().unwrap().set_commonsense(None);
    let path = a.storage_dir.join(commonsense::FILE_NAME);
    let existed = path.exists();
    if existed {
        std::fs::remove_file(&path)?;
    }
    Ok(had || existed)
}

fn set_job(f: impl FnOnce(&mut CommonSenseJob)) {
    f(&mut COMMONSENSE_JOB.lock().unwrap());
}

fn start_commonsense_job(file: Option<PathBuf>) -> Result<()> {
    let a = agent()?;
    {
        let mut job = COMMONSENSE_JOB.lock().unwrap();
        if job.busy {
            return Err(anyhow!("common-sense knowledge is already being installed"));
        }
        *job = CommonSenseJob { busy: true, stage: "Starting".into(), ..Default::default() };
    }
    COMMONSENSE_CANCEL.store(false, std::sync::atomic::Ordering::SeqCst);
    let (dir, engine) = (a.storage_dir.clone(), a.engine.clone());
    let handle = a.rt.handle().clone();
    std::thread::spawn(move || {
        let result = install_commonsense(&dir, &engine, file, &handle);
        set_job(|j| {
            j.busy = false;
            j.stage.clear();
            j.error = result.err();
            if j.error.is_none() {
                j.progress = 1.0;
            }
        });
    });
    Ok(())
}

/// Bytes from the network, as a `Read` for the importer (which runs on this thread).
#[flutter_rust_bridge::frb(ignore)]
struct ChannelReader {
    rx: tokio::sync::mpsc::Receiver<Result<Vec<u8>, String>>,
    buf: Vec<u8>,
    at: usize,
}

impl std::io::Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.at >= self.buf.len() {
            match self.rx.blocking_recv() {
                Some(Ok(chunk)) => (self.buf, self.at) = (chunk, 0),
                Some(Err(e)) => return Err(std::io::Error::other(e)),
                // The sender finished: the end of the download.
                None => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.at);
        out[..n].copy_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

fn install_commonsense(
    dir: &std::path::Path,
    engine: &Arc<Mutex<SigmaEngine>>,
    file: Option<PathBuf>,
    rt: &tokio::runtime::Handle,
) -> Result<(), String> {
    use std::sync::atomic::Ordering;
    // Written beside the installed store, which stays in use until the new one is complete.
    let staged = dir.join(format!("{}.new", commonsense::FILE_NAME));
    let limits = commonsense::Limits::default();
    let (total, downloading) = match &file {
        Some(p) => (std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?.len(), false),
        None => (commonsense::CONCEPTNET_BYTES, true),
    };
    let mut progress = |p: &commonsense::Progress| {
        set_job(|j| {
            if p.writing {
                j.stage = "Writing".into();
                j.progress = 0.97;
            } else {
                j.stage = if downloading { "Downloading".into() } else { "Reading".into() };
                j.progress = (p.bytes as f64 / total.max(1) as f64).min(1.0) * 0.95;
            }
        });
        !COMMONSENSE_CANCEL.load(Ordering::SeqCst)
    };
    let report = match file {
        Some(path) => {
            let f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let gz = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gz"));
            // The official file is checked; another ConceptNet export is taken as it is.
            let official = total == commonsense::CONCEPTNET_BYTES;
            let expect = official.then_some((commonsense::CONCEPTNET_BYTES, commonsense::CONCEPTNET_BLAKE3));
            commonsense::import_conceptnet(f, gz, &staged, &limits, expect, &mut progress)?
        }
        None => {
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, String>>(64);
            rt.spawn(async move {
                let _ = rustls::crypto::ring::default_provider().install_default();
                let client = match reqwest::Client::builder()
                    .user_agent(web::USER_AGENT)
                    .connect_timeout(std::time::Duration::from_secs(20))
                    .build()
                {
                    Ok(c) => c,
                    Err(e) => return drop(tx.send(Err(e.to_string())).await),
                };
                let mut response =
                    match client.get(commonsense::CONCEPTNET_URL).send().await.and_then(|r| r.error_for_status()) {
                        Ok(r) => r,
                        Err(e) => return drop(tx.send(Err(format!("couldn't download ConceptNet: {e}"))).await),
                    };
                loop {
                    match response.chunk().await {
                        Ok(Some(bytes)) => {
                            // The importer stopped (cancelled or failed): stop downloading.
                            if tx.send(Ok(bytes.to_vec())).await.is_err() {
                                return;
                            }
                        }
                        Ok(None) => return,
                        Err(e) => return drop(tx.send(Err(format!("the download broke off: {e}"))).await),
                    }
                }
            });
            let reader = ChannelReader { rx, buf: Vec::new(), at: 0 };
            let expect = Some((commonsense::CONCEPTNET_BYTES, commonsense::CONCEPTNET_BLAKE3));
            commonsense::import_conceptnet(reader, true, &staged, &limits, expect, &mut progress)?
        }
    };
    eprintln!("sigma: common sense installed: {} concepts, {} assertions", report.concepts, report.edges);
    // Swap: close the old store, put the new one in its place, open it.
    let path = dir.join(commonsense::FILE_NAME);
    let mut e = engine.lock().unwrap();
    e.set_commonsense(None);
    if path.exists() {
        std::fs::remove_file(&path).map_err(|x| format!("replacing {}: {x}", path.display()))?;
    }
    std::fs::rename(&staged, &path).map_err(|x| format!("installing {}: {x}", path.display()))?;
    let store = commonsense::Store::open(&path, limits.cache_bytes)?;
    e.set_commonsense(Some(Arc::new(store)));
    Ok(())
}
