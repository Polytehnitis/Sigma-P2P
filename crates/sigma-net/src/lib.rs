//! sigma-net: serverless skill exchange over iroh (QUIC + TLS 1.3) and iroh-gossip.
//!
//! Impasses are broadcast on a gossip topic derived from the swarm passphrase. Any peer
//! holding a skill that mentions the missing predicate dials the requester directly and
//! offers the signed package; the requester verifies it before it ever reaches the engine.
//!
//! The user's own paired devices additionally keep their private state in sync over direct,
//! end-to-end encrypted connections (see [`sync`]); none of it is ever gossiped.

pub mod sync;

use anyhow::{Context, Result};
use iroh::endpoint::{presets, Builder, Connection};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, SecretKey};
use iroh_gossip::{Event, Gossip, GossipSender, TopicId};
use n0_future::StreamExt;
use serde::{Deserialize, Serialize};
use sigma_core::{crypto, FactorStore, ImpasseEvent, Skill, SkillPackage, SyncReport, QUARANTINE};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Semaphore};

pub use iroh::EndpointId;

pub const SKILL_EXCHANGE_ALPN: &[u8] = b"/sigma/skill-exchange/1";
/// Largest skill message accepted from a peer.
pub const MAX_SKILL_BYTES: usize = 4 * 1024 * 1024;
/// How long a broadcast impasse stays open for answers. Skills from the swarm are accepted
/// only while an impasse they answer is open (see [`ImpasseEvent::admits`]).
pub const IMPASSE_TTL: Duration = Duration::from_secs(60);
/// Impasses open at once (the oldest closes first).
pub const MAX_OPEN_IMPASSES: usize = 32;
/// Skills accepted for one open impasse.
pub const MAX_SKILLS_PER_IMPASSE: usize = 16;
/// Peers whose offers are read at once.
pub const MAX_INBOUND_CONNECTIONS: usize = 16;
/// Messages one inbound connection may send before it is closed.
pub const MAX_STREAMS_PER_CONNECTION: usize = 32;
/// Requesters answered at once; further impasses are skipped until one finishes.
pub const MAX_CONCURRENT_OFFERS: usize = 8;
/// An offer to one requester gives up after this long.
pub const OFFER_TIMEOUT: Duration = Duration::from_secs(30);
/// The same impasse from the same requester is answered once within this window.
pub const OFFER_DEDUP: Duration = Duration::from_secs(30);
/// Keys this node has never seen that it admits per hour (each with a proof of work).
pub const MAX_NEW_KEYS_PER_HOUR: usize = 32;
/// Reading one offered message gives up after this long.
const STREAM_TIMEOUT: Duration = Duration::from_secs(20);
/// Proofs of work one connection may show.
const MAX_PROOFS: usize = 64;

/// Broadcast when the local engine reaches an impasse.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GossipImpasseQuery {
    pub requester: EndpointId,
    pub impasse: ImpasseEvent,
    /// Makes repeated queries distinct (gossip deduplicates identical messages).
    pub nonce: u64,
    /// The requester's proof of work (see [`crypto::sybil_proof_ok`]), so peers that do not
    /// know it yet answer. Appended last: older nodes ignore it, and send none.
    pub proof: Option<u64>,
}

/// The query as nodes that predate proofs of work send it.
#[derive(Deserialize)]
struct LegacyImpasseQuery {
    requester: EndpointId,
    impasse: ImpasseEvent,
    nonce: u64,
}

fn decode_query(bytes: &[u8]) -> Option<GossipImpasseQuery> {
    postcard::from_bytes(bytes).ok().or_else(|| {
        let q: LegacyImpasseQuery = postcard::from_bytes(bytes).ok()?;
        Some(GossipImpasseQuery { requester: q.requester, impasse: q.impasse, nonce: q.nonce, proof: None })
    })
}

/// Sent over a direct QUIC stream on `SKILL_EXCHANGE_ALPN`. v1 skills always travel as
/// `OfferSkill`, byte-identical to older nodes. Older nodes reject `OfferSkillV2` and
/// `Proofs` as malformed and carry on.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DirectSkillMessage {
    OfferSkill(SkillPackage),
    OfferSkillV2(Skill),
    /// Proofs of work `(key, nonce)` of the sender and of the authors of the skills it is
    /// about to offer, sent first, so a receiver that does not know them can admit them.
    Proofs(Vec<([u8; 32], u64)>),
}

impl From<Skill> for DirectSkillMessage {
    fn from(skill: Skill) -> Self {
        match skill.as_v1() {
            Some(v1) => Self::OfferSkill(v1),
            None => Self::OfferSkillV2(skill),
        }
    }
}

/// Local skills offered to the swarm, keyed by `Skill::signature_key`.
type SkillIndex = Arc<Mutex<BTreeMap<String, Skill>>>;

/// An impasse this node broadcast, open for answers until `until`.
struct OpenImpasse {
    impasse: ImpasseEvent,
    until: Instant,
    accepted: usize,
}

/// What the gossip listener, the skill exchange and the node share.
struct Shared {
    store: Arc<FactorStore>,
    open: Mutex<Vec<OpenImpasse>>,
    /// Digests of skills accepted lately (a skill offered by several peers is passed on once).
    accepted: Mutex<HashMap<[u8; 32], Instant>>,
    /// When each recently admitted new key was admitted.
    admitted: Mutex<VecDeque<Instant>>,
    /// Impasses answered lately, by requester and impasse.
    answered: Mutex<HashMap<(EndpointId, String), Instant>>,
    /// This node's proof of work, once found.
    proof: OnceLock<u64>,
}

impl Shared {
    fn open_impasse(&self, impasse: ImpasseEvent) {
        let now = Instant::now();
        let mut open = self.open.lock().expect("impasses poisoned");
        open.retain(|o| o.until > now && o.impasse != impasse);
        if open.len() >= MAX_OPEN_IMPASSES {
            open.remove(0);
        }
        open.push(OpenImpasse { impasse, until: now + IMPASSE_TTL, accepted: 0 });
    }

    /// The open impasses `skill` answers (and nothing else), with room for another skill.
    fn answers(&self, skill: &Skill) -> Result<()> {
        let now = Instant::now();
        let mut open = self.open.lock().expect("impasses poisoned");
        open.retain(|o| o.until > now);
        anyhow::ensure!(!open.is_empty(), "no impasse is open");
        let mut reason = "skill answers no open impasse";
        // A skill is accepted only when `ImpasseEvent::admits` passes: it answers the impasse
        // and carries no other goal and no rule unconnected to it. Whether the skill mentions
        // the missing predicate only picks which refusal to report.
        for o in open.iter() {
            match o.impasse.admits(skill) {
                Ok(()) if o.accepted < MAX_SKILLS_PER_IMPASSE => return Ok(()),
                Ok(()) => reason = "enough skills for this impasse",
                Err(e) if skill.mentions(&o.impasse.missing_predicate) => reason = e,
                Err(_) => {}
            }
        }
        anyhow::bail!(reason)
    }

    /// Counts an accepted skill against the first open impasse it answers.
    fn count(&self, skill: &Skill) {
        let mut open = self.open.lock().expect("impasses poisoned");
        if let Some(o) = open.iter_mut().find(|o| o.impasse.admits(skill).is_ok()) {
            o.accepted += 1;
        }
    }

    /// Whether `key` may take part: known and not quarantined, or unknown with a valid proof
    /// of work while this hour's budget of new keys lasts. Nothing is recorded.
    fn admissible(&self, key: &[u8; 32], proof: Option<u64>) -> bool {
        match self.store.stored_reputation(key) {
            Ok(Some(r)) => r >= QUARANTINE,
            Ok(None) => {
                let valid = proof.is_some_and(|n| crypto::sybil_proof_ok(key, n, self.store.proof_bits()));
                valid && self.new_keys_left()
            }
            Err(_) => false,
        }
    }

    fn new_keys_left(&self) -> bool {
        let mut admitted = self.admitted.lock().expect("admissions poisoned");
        while admitted.front().is_some_and(|t| t.elapsed() > Duration::from_secs(3600)) {
            admitted.pop_front();
        }
        admitted.len() < MAX_NEW_KEYS_PER_HOUR
    }

    /// Records the admission of `key` (a no-op for a key with a reputation).
    fn admit(&self, key: &[u8; 32], proof: Option<u64>) -> Result<()> {
        if self.store.stored_reputation(key).map_err(|e| anyhow::anyhow!(e))?.is_some() {
            return Ok(());
        }
        anyhow::ensure!(self.store.admit(key, proof).map_err(|e| anyhow::anyhow!(e))?, "key not admitted");
        self.admitted.lock().expect("admissions poisoned").push_back(Instant::now());
        Ok(())
    }

    /// Checks one message from `peer`: decoding, the open impasse it answers, admission of the
    /// peer and the author, then (only then) full validation. Runs off the async runtime.
    fn check(&self, peer: &EndpointId, bytes: &[u8], proofs: &HashMap<[u8; 32], u64>) -> Result<Checked> {
        let skill = match postcard::from_bytes(bytes).context("malformed skill message")? {
            DirectSkillMessage::Proofs(list) => return Ok(Checked::Proofs(list)),
            DirectSkillMessage::OfferSkill(v1) => Skill::from(v1),
            DirectSkillMessage::OfferSkillV2(v2) => v2,
        };
        self.answers(&skill)?;
        let digest = *crypto::any_skill_digest(&skill).as_bytes();
        {
            let mut accepted = self.accepted.lock().expect("accepted poisoned");
            accepted.retain(|_, t| t.elapsed() < IMPASSE_TTL);
            if accepted.contains_key(&digest) {
                return Ok(Checked::Duplicate);
            }
        }
        let keys = [*peer.as_bytes(), skill.author_pubkey];
        for key in &keys {
            anyhow::ensure!(self.admissible(key, proofs.get(key).copied()), "quarantined or unadmitted key");
        }
        skill.validate().map_err(anyhow::Error::msg)?;
        // A skill's name stays with its author.
        let held = self.store.skill_author(&skill.skill_name).map_err(|e| anyhow::anyhow!(e))?;
        anyhow::ensure!(held.is_none_or(|a| a == skill.author_pubkey), "skill name held by another author");
        for key in &keys {
            self.admit(key, proofs.get(key).copied())?;
        }
        self.count(&skill);
        self.accepted.lock().expect("accepted poisoned").insert(digest, Instant::now());
        Ok(Checked::Skill(Box::new(skill)))
    }

    /// Whether to answer `query`: from a requester that is known and not quarantined, or that
    /// shows a proof of work, and not answered within [`OFFER_DEDUP`].
    fn should_answer(&self, query: &GossipImpasseQuery) -> bool {
        let key = query.requester.as_bytes();
        let ok = match self.store.stored_reputation(key) {
            Ok(Some(r)) => r >= QUARANTINE,
            Ok(None) => query.proof.is_some_and(|n| crypto::sybil_proof_ok(key, n, self.store.proof_bits())),
            Err(_) => false,
        };
        if !ok {
            return false;
        }
        let mut answered = self.answered.lock().expect("answers poisoned");
        answered.retain(|_, t| t.elapsed() < OFFER_DEDUP);
        let id = (query.requester, format!("{:?}", query.impasse));
        if answered.len() >= 4096 || answered.contains_key(&id) {
            return false;
        }
        answered.insert(id, Instant::now());
        true
    }

    /// The proofs of work to show with `skills`: this node's and their authors'.
    fn proofs_for(&self, me: &EndpointId, skills: &[Skill]) -> Vec<([u8; 32], u64)> {
        let mut out: BTreeMap<[u8; 32], u64> = BTreeMap::new();
        if let Some(&p) = self.proof.get() {
            out.insert(*me.as_bytes(), p);
        }
        for s in skills {
            if let Some(p) = self.store.proof_of(&s.author_pubkey) {
                out.insert(s.author_pubkey, p);
            }
        }
        out.into_iter().take(MAX_PROOFS).collect()
    }
}

/// What one inbound message turned out to be.
enum Checked {
    Proofs(Vec<([u8; 32], u64)>),
    Skill(Box<Skill>),
    Duplicate,
}

pub struct SkillMeshNode {
    endpoint: Endpoint,
    router: Router,
    sender: GossipSender,
    local_skills: SkillIndex,
    neighbors: Arc<AtomicUsize>,
    listener: tokio::task::JoinHandle<()>,
    device_sync: sync::DeviceSync,
    sync_loop: tokio::task::JoinHandle<()>,
    shared: Arc<Shared>,
    /// Verified skills peers sent in answer to this node's open impasses.
    pub downloaded_skills: mpsc::Receiver<Skill>,
    /// What each sync with a paired device changed in the store (apply with
    /// `FactorStore::refresh_engine`).
    pub synced: mpsc::UnboundedReceiver<SyncReport>,
}

impl SkillMeshNode {
    /// Joins the swarm over n0's public relays and DNS discovery (`presets::N0`).
    pub async fn spawn(
        swarm_passphrase: &str,
        bootstrap_peers: Vec<EndpointId>,
        store: Arc<FactorStore>,
    ) -> Result<Self> {
        Self::spawn_with(Endpoint::builder(presets::N0), swarm_passphrase, bootstrap_peers, store).await
    }

    /// Like [`spawn`](Self::spawn) with a caller-configured endpoint builder (e.g. LAN-only or tests).
    /// The node's identity key from `store` always becomes the endpoint's secret key.
    pub async fn spawn_with(
        builder: Builder,
        swarm_passphrase: &str,
        bootstrap_peers: Vec<EndpointId>,
        store: Arc<FactorStore>,
    ) -> Result<Self> {
        let identity = store.load_or_create_identity().map_err(|e| anyhow::anyhow!(e))?;
        let endpoint = builder.secret_key(SecretKey::from_bytes(&identity.to_bytes())).bind().await?;
        let gossip = Gossip::builder().spawn(endpoint.clone());
        let (tx, downloaded_skills) = mpsc::channel(64);
        let (device_sync, synced) = sync::DeviceSync::new(endpoint.id(), store.clone());
        let shared = Arc::new(Shared {
            store: store.clone(),
            open: Mutex::default(),
            accepted: Mutex::default(),
            admitted: Mutex::default(),
            answered: Mutex::default(),
            proof: OnceLock::new(),
        });
        // This node's proof of work: found once (a few seconds of hashing) and kept.
        let s = shared.clone();
        tokio::task::spawn_blocking(move || {
            if let Ok(p) = s.store.own_proof() {
                let _ = s.proof.set(p);
            }
        });
        let exchange =
            SkillExchange { shared: shared.clone(), tx, slots: Arc::new(Semaphore::new(MAX_INBOUND_CONNECTIONS)) };
        let router = Router::builder(endpoint.clone())
            .accept(iroh_gossip::ALPN, gossip.clone())
            .accept(SKILL_EXCHANGE_ALPN, exchange)
            .accept(sync::DEVICE_SYNC_V2_ALPN, sync::DeltaSync(device_sync.clone()))
            .accept(sync::DEVICE_SYNC_ALPN, device_sync.clone())
            .accept(sync::PAIRING_ALPN, sync::Pairing(device_sync.clone()))
            .spawn();
        let (ds, ep) = (device_sync.clone(), endpoint.clone());
        let sync_loop = tokio::spawn(async move {
            loop {
                tokio::time::sleep(sync::SYNC_INTERVAL).await;
                ds.sync_all(&ep).await;
            }
        });

        let topic = TopicId::from_bytes(*blake3::hash(format!("sigma-swarm/{swarm_passphrase}").as_bytes()).as_bytes());
        let (sender, mut receiver) = gossip.subscribe(topic, bootstrap_peers).await?.split();
        let local_skills = SkillIndex::default();
        let neighbors = Arc::new(AtomicUsize::new(0));
        let (ep, skills, count, s) = (endpoint.clone(), local_skills.clone(), neighbors.clone(), shared.clone());
        let offer_slots = Arc::new(Semaphore::new(MAX_CONCURRENT_OFFERS));
        let listener = tokio::spawn(async move {
            while let Some(Ok(event)) = receiver.next().await {
                // The receiver keeps the set of neighbors. Counting up and down here instead
                // wrapped below zero when a `Lagged` event had swallowed a `NeighborUp`.
                count.store(receiver.neighbors().count(), Ordering::Relaxed);
                if let Event::Received(msg) = event {
                    let Some(query) = decode_query(&msg.content) else { continue };
                    if query.requester == ep.id() || !s.should_answer(&query) {
                        continue;
                    }
                    let offers = matching_skills(&skills, &query.impasse);
                    if offers.is_empty() {
                        continue;
                    }
                    // A bounded number of offers at a time, each bounded in time.
                    let Ok(permit) = offer_slots.clone().try_acquire_owned() else { continue };
                    let proofs = s.proofs_for(&ep.id(), &offers);
                    let (ep, to) = (ep.clone(), query.requester);
                    tokio::spawn(async move {
                        let offer = offer_skills(ep, to, proofs, offers);
                        if tokio::time::timeout(OFFER_TIMEOUT, offer).await.is_err() {
                            eprintln!("sigma-net: offering skills to {} timed out", to.fmt_short());
                        }
                        drop(permit);
                    });
                }
            }
        });
        Ok(Self {
            endpoint,
            router,
            sender,
            local_skills,
            neighbors,
            listener,
            device_sync,
            sync_loop,
            shared,
            downloaded_skills,
            synced,
        })
    }

    pub fn node_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Number of current gossip neighbors.
    pub fn neighbor_count(&self) -> usize {
        self.neighbors.load(Ordering::Relaxed)
    }

    /// Offers a (validated) skill to peers that hit a matching impasse.
    pub fn publish_local_skill(&self, skill: impl Into<Skill>) -> Result<()> {
        let skill = skill.into();
        skill.validate().map_err(anyhow::Error::msg)?;
        let mut skills = self.local_skills.lock().expect("skill index poisoned");
        let key = skill.signature_key();
        if skills.get(&key).is_none_or(|old| old.version <= skill.version) {
            skills.insert(key, skill);
        }
        Ok(())
    }

    /// Stops offering the skill named `name` (it was evicted or deleted).
    pub fn withdraw_skill(&self, name: &str) {
        self.local_skills.lock().expect("skill index poisoned").retain(|_, s| s.skill_name != name);
    }

    /// Stops offering the skills `keep` turns down, e.g. those the engine no longer holds
    /// after a sync.
    pub fn retain_offered(&self, keep: impl Fn(&Skill) -> bool) {
        self.local_skills.lock().expect("skill index poisoned").retain(|_, s| keep(s));
    }

    /// Stops offering every skill `author` signed (an author in quarantine).
    pub fn withdraw_author(&self, author: &[u8; 32]) {
        self.local_skills.lock().expect("skill index poisoned").retain(|_, s| s.author_pubkey != *author);
    }

    /// Asks the swarm for a skill that answers `impasse`. The impasse stays open for answers
    /// for [`IMPASSE_TTL`]; only skills confined to an open impasse are accepted.
    pub async fn broadcast_impasse(&self, impasse: ImpasseEvent) -> Result<()> {
        self.shared.open_impasse(impasse.clone());
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos() as u64;
        let proof = self.shared.proof.get().copied();
        let query = GossipImpasseQuery { requester: self.node_id(), impasse, nonce, proof };
        self.sender.broadcast(postcard::to_allocvec(&query)?.into()).await?;
        Ok(())
    }

    /// The impasses open for answers now.
    pub fn open_impasses(&self) -> Vec<ImpasseEvent> {
        let open = self.shared.open.lock().expect("impasses poisoned");
        open.iter().filter(|o| o.until > Instant::now()).map(|o| o.impasse.clone()).collect()
    }

    /// A single-use code (valid for [`sync::PAIRING_TTL`]) another of the user's devices can
    /// pass to [`pair`](Self::pair) to join this one.
    pub fn pairing_code(&self) -> String {
        self.device_sync.pairing_code()
    }

    /// Pairs with the device that issued `code` and runs a first sync. Returns its id.
    pub async fn pair(&self, code: &str) -> Result<EndpointId> {
        self.device_sync.pair(&self.endpoint, code).await
    }

    /// Syncs private state with one paired device now.
    pub async fn sync_with(&self, device: EndpointId) -> Result<()> {
        self.device_sync.sync_with(&self.endpoint, device).await
    }

    /// Syncs with every reachable paired device now (this also runs every
    /// [`sync::SYNC_INTERVAL`]). Returns how many were reached.
    pub async fn sync_now(&self) -> usize {
        self.device_sync.sync_all(&self.endpoint).await
    }

    pub async fn shutdown(self) -> Result<()> {
        self.listener.abort();
        self.sync_loop.abort();
        self.router.shutdown().await?;
        Ok(())
    }
}

/// The local skills that answer `impasse` and nothing else (what the requester accepts).
fn matching_skills(skills: &SkillIndex, impasse: &ImpasseEvent) -> Vec<Skill> {
    let skills = skills.lock().expect("skill index poisoned");
    skills.values().filter(|s| impasse.admits(s).is_ok()).take(MAX_SKILLS_PER_IMPASSE).cloned().collect()
}

/// Dials the requester over QUIC: shows the proofs of work first, then pushes each skill on
/// its own stream.
async fn offer_skills(endpoint: Endpoint, to: EndpointId, proofs: Vec<([u8; 32], u64)>, skills: Vec<Skill>) {
    let push = async {
        let conn = endpoint.connect(to, SKILL_EXCHANGE_ALPN).await?;
        let messages = (!proofs.is_empty()).then_some(DirectSkillMessage::Proofs(proofs));
        for message in messages.into_iter().chain(skills.into_iter().map(DirectSkillMessage::from)) {
            let (mut send, mut recv) = conn.open_bi().await?;
            send.write_all(&postcard::to_allocvec(&message)?).await?;
            send.finish()?;
            // The receiver's verdict; after a rejected skill it hangs up.
            let verdict = recv.read_to_end(64).await?;
            if verdict == b"rejected" && !matches!(message, DirectSkillMessage::Proofs(_)) {
                break;
            }
        }
        conn.close(0u32.into(), b"done");
        anyhow::Ok(())
    };
    if let Err(e) = push.await {
        eprintln!("sigma-net: offering skills to {} failed: {e:#}", to.fmt_short());
    }
}

/// Inbound side of `SKILL_EXCHANGE_ALPN`: bounded connections and streams, bounded reads, the
/// open-impasse and admission gates, and full validation off the async runtime. A peer whose
/// skill is rejected is hung up on.
struct SkillExchange {
    shared: Arc<Shared>,
    tx: mpsc::Sender<Skill>,
    slots: Arc<Semaphore>,
}

impl std::fmt::Debug for SkillExchange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SkillExchange")
    }
}

impl SkillExchange {
    async fn serve(&self, conn: &Connection) -> Result<()> {
        let Ok(_slot) = self.slots.clone().try_acquire_owned() else {
            conn.close(2u32.into(), b"busy");
            return Ok(());
        };
        let peer = conn.remote_id();
        let mut proofs: HashMap<[u8; 32], u64> = HashMap::new();
        for _ in 0..MAX_STREAMS_PER_CONNECTION {
            let Ok((mut send, mut recv)) = conn.accept_bi().await else { return Ok(()) };
            let bytes = tokio::time::timeout(STREAM_TIMEOUT, recv.read_to_end(MAX_SKILL_BYTES))
                .await
                .context("offer timed out")??;
            let (shared, known) = (self.shared.clone(), proofs.clone());
            let checked = tokio::task::spawn_blocking(move || shared.check(&peer, &bytes, &known)).await?;
            let verdict: &[u8] = match checked {
                Ok(Checked::Proofs(list)) => {
                    let room = MAX_PROOFS.saturating_sub(proofs.len());
                    proofs.extend(list.into_iter().take(room));
                    b"noted"
                }
                Ok(Checked::Skill(skill)) => {
                    self.tx.send(*skill).await?;
                    b"accepted"
                }
                Ok(Checked::Duplicate) => b"accepted",
                Err(e) => {
                    eprintln!("sigma-net: rejected skill from {}: {e:#}", peer.fmt_short());
                    send.write_all(b"rejected").await?;
                    send.finish()?;
                    let _ = tokio::time::timeout(Duration::from_secs(2), send.stopped()).await;
                    conn.close(3u32.into(), b"rejected skill");
                    return Ok(());
                }
            };
            send.write_all(verdict).await?;
            send.finish()?;
        }
        conn.close(4u32.into(), b"too many messages");
        Ok(())
    }
}

impl ProtocolHandler for SkillExchange {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        self.serve(&conn).await.map_err(|e| AcceptError::from_boxed(e.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sigma_core::{NodeIdentity, PredicateRole, PredicateSchema, Program, Skill};

    /// The message type of nodes that predate format v2.
    #[derive(Serialize, Deserialize)]
    enum V1Message {
        OfferSkill(SkillPackage),
    }

    #[test]
    fn v1_skills_stay_byte_identical_and_old_nodes_reject_v2_cleanly() {
        let id = NodeIdentity::generate();
        let mut v1 = SkillPackage {
            skill_name: "tidy".into(),
            version: 1,
            author_pubkey: [0; 32],
            signature: vec![],
            predicates: vec![PredicateSchema::binary("GoalTidy", PredicateRole::Goal)],
            factor_shape: vec![2],
            factor_values: vec![1.0, 2.0],
        };
        id.sign_skill(&mut v1);
        let new = postcard::to_allocvec(&DirectSkillMessage::from(Skill::from(v1.clone()))).unwrap();
        assert_eq!(new, postcard::to_allocvec(&V1Message::OfferSkill(v1)).unwrap());

        let mut v2 = Skill::program("empty", 1, Program::default());
        id.sign(&mut v2);
        let bytes = postcard::to_allocvec(&DirectSkillMessage::from(v2.clone())).unwrap();
        assert!(postcard::from_bytes::<V1Message>(&bytes).is_err());
        let DirectSkillMessage::OfferSkillV2(back) = postcard::from_bytes(&bytes).unwrap() else { panic!() };
        assert_eq!(back, v2);
    }
}
