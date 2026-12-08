//! Private replication between a user's own paired devices (phone, PC, NAS).
//!
//! Everything a device learns is one state-based CRDT, [`SyncState`]: the two long-term
//! memories (each with its own join, see [`EpisodicMemory::merge`] and
//! [`SemanticMemory::merge`]) plus a map of last-writer-wins registers for everything else
//! (reputations, skills with their learned weights, predicates, the goal stack, taught phrases,
//! imported ontologies, told sentences, routines, the world model's laws and processes and the
//! set of paired devices). Merging is commutative, associative and idempotent, so devices that were
//! offline converge as soon as any of them meet again, in any order. The transport (paired
//! devices only, end-to-end encrypted) lives in `sigma-net`.

use crate::{crypto, Episode, EpisodicMemory, SemanticMemory};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// Registers are compared in this many buckets (by the first byte of their key's BLAKE3 hash).
pub const REGISTER_BUCKETS: usize = 256;
/// Episodes are compared in buckets of `2^EPISODE_BUCKET_BITS` consecutive Lamport times.
pub const EPISODE_BUCKET_BITS: u32 = 10;
/// The semantic memory is compared in this many parts (see [`SemanticMemory::parts`]).
pub const SEMANTIC_PARTS: usize = 64;

/// A 16-byte digest of one bucket of state.
pub type Digest = [u8; 16];

/// What a device holds, as digests of the buckets of its [`SyncState`]: the first message of
/// delta sync. The other device answers with only the buckets that differ (see
/// [`SyncState::delta`]), so a sync costs what changed, not what is stored.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SyncSummary {
    /// One digest per register bucket ([`REGISTER_BUCKETS`] of them).
    pub registers: Vec<Digest>,
    /// Digest of each non-empty episode bucket, by bucket number.
    pub episodes: BTreeMap<u64, Digest>,
    /// When the replica holds as many episodes as it keeps: the time of its oldest one. Older
    /// episodes would be dropped as soon as they arrived, so they are not sent.
    pub episode_floor: Option<u64>,
    /// One digest per semantic part ([`SEMANTIC_PARTS`] of them).
    pub semantic: Vec<Digest>,
}

fn digest(bytes: &[u8]) -> Digest {
    blake3::Hasher::new_derive_key("sigma-sync-bucket v1").update(bytes).finalize().as_bytes()[..16]
        .try_into()
        .expect("16 bytes")
}

fn register_bucket(key: &str) -> usize {
    blake3::hash(key.as_bytes()).as_bytes()[0] as usize % REGISTER_BUCKETS
}

fn episode_bucket(e: &Episode) -> u64 {
    e.time >> EPISODE_BUCKET_BITS
}

/// Episodes grouped by bucket, each bucket in a canonical order (time, then content).
fn episode_buckets(m: &EpisodicMemory) -> BTreeMap<u64, Vec<&Episode>> {
    let mut buckets: BTreeMap<u64, Vec<&Episode>> = BTreeMap::new();
    for e in &m.episodes {
        buckets.entry(episode_bucket(e)).or_default().push(e);
    }
    for b in buckets.values_mut() {
        b.sort_by_cached_key(|e| (e.time, postcard::to_allocvec(e).expect("in-memory encoding")));
    }
    buckets
}

fn encoded_len<T: Serialize>(x: &T) -> usize {
    postcard::to_allocvec(x).map_or(0, |b| b.len())
}

/// Collects delta items into parts of about `max_bytes` each.
struct Parts {
    max_bytes: usize,
    clock: u64,
    done: Vec<SyncState>,
    current: SyncState,
    episodes: VecDeque<Episode>,
    bytes: usize,
}

impl Parts {
    fn new(max_bytes: usize, clock: u64) -> Self {
        Self { max_bytes, clock, done: Vec::new(), current: SyncState::default(), episodes: VecDeque::new(), bytes: 0 }
    }

    /// Makes room for an item of `len` bytes, closing the current part if it would overflow.
    fn room(&mut self, len: usize) {
        if self.bytes > 0 && self.bytes + len > self.max_bytes {
            self.close();
        }
        self.bytes += len;
    }

    fn close(&mut self) {
        let mut part = std::mem::take(&mut self.current);
        part.episodic = EpisodicMemory::part(std::mem::take(&mut self.episodes), self.clock);
        self.done.push(part);
        self.bytes = 0;
    }

    fn finish(mut self) -> Vec<SyncState> {
        if self.bytes > 0 {
            self.close();
        }
        self.done
    }
}

/// A hybrid logical clock reading plus the writing device: a total order on writes.
/// `clock` holds wall-clock milliseconds in its high 48 bits and a counter in the low 16, and
/// never runs behind any stamp the device has seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Stamp {
    pub clock: u64,
    pub device: [u8; 32],
}

/// A last-writer-wins register. `None` is a tombstone (deleted skill, unpaired device).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Register {
    pub stamp: Stamp,
    pub value: Option<Vec<u8>>,
}

/// Everything one device replicates to the user's other devices.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SyncState {
    pub episodic: EpisodicMemory,
    pub semantic: SemanticMemory,
    /// Keys are built by the functions in [`keys`].
    pub registers: BTreeMap<String, Register>,
}

/// What a merge changed locally.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SyncReport {
    /// The device the changes came from.
    pub from: [u8; 32],
    /// Register keys whose value changed.
    pub changed: Vec<String>,
    pub memories_changed: bool,
}

impl SyncReport {
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty() && !self.memories_changed
    }
}

impl SyncState {
    /// CRDT join: memories merge by their own rules; each register keeps the larger
    /// `(stamp, value)`. Returns the register keys that changed and whether memories changed.
    pub fn merge(&mut self, other: SyncState) -> (Vec<String>, bool) {
        let memories = self.episodic.merge(&other.episodic) | self.semantic.merge(&other.semantic);
        let mut changed = Vec::new();
        for (key, theirs) in other.registers {
            if self.registers.get(&key).is_none_or(|mine| *mine < theirs) {
                self.registers.insert(key.clone(), theirs);
                changed.push(key);
            }
        }
        (changed, memories)
    }

    /// An empty state to join delta parts into: its episodic memory has room for every episode
    /// (the device's own capacity applies when the result is merged into its store).
    pub fn accumulator() -> Self {
        SyncState { episodic: EpisodicMemory::part(VecDeque::new(), 0), ..SyncState::default() }
    }

    /// Digests of this state's buckets, sent to a device to learn what it lacks.
    pub fn summary(&self) -> SyncSummary {
        let mut registers = vec![blake3::Hasher::new_derive_key("sigma-sync-bucket v1"); REGISTER_BUCKETS];
        for (key, r) in &self.registers {
            let bytes = postcard::to_allocvec(&(key, r)).expect("in-memory encoding");
            registers[register_bucket(key)].update(&(bytes.len() as u64).to_le_bytes()).update(&bytes);
        }
        let registers = registers.iter().map(|h| h.finalize().as_bytes()[..16].try_into().expect("16 bytes")).collect();
        let episodes = episode_buckets(&self.episodic)
            .into_iter()
            .map(|(b, es)| (b, digest(&postcard::to_allocvec(&es).expect("in-memory encoding"))))
            .collect();
        let full = self.episodic.episodes.len() >= self.episodic.capacity();
        let episode_floor = full.then(|| self.episodic.episodes.iter().map(|e| e.time).min()).flatten();
        let semantic = self
            .semantic
            .parts(SEMANTIC_PARTS)
            .iter()
            .map(|p| digest(&postcard::to_allocvec(p).expect("in-memory encoding")))
            .collect();
        SyncSummary { registers, episodes, episode_floor, semantic }
    }

    /// What of this state a device that sent `theirs` lacks or holds differently: every
    /// register, episode and semantic part in a bucket whose digest differs, in parts of
    /// about `max_bytes` encoded each (one item larger than that is a part on its own).
    /// Merging every part into the other device's state equals merging this whole state.
    pub fn delta(&self, theirs: &SyncSummary, max_bytes: usize) -> Vec<SyncState> {
        let mine = self.summary();
        let mut parts = Parts::new(max_bytes.max(1), self.episodic.clock());
        let differs = |b: usize| theirs.registers.get(b) != mine.registers.get(b);
        for (key, r) in self.registers.iter().filter(|(k, _)| differs(register_bucket(k))) {
            parts.room(encoded_len(&(key, r)));
            parts.current.registers.insert(key.clone(), r.clone());
        }
        let floor = theirs.episode_floor.unwrap_or(0);
        for (b, es) in episode_buckets(&self.episodic) {
            if theirs.episodes.get(&b) == mine.episodes.get(&b) {
                continue;
            }
            for e in es.into_iter().filter(|e| e.time >= floor) {
                parts.room(encoded_len(e));
                parts.episodes.push_back(e.clone());
            }
        }
        for (i, part) in self.semantic.parts(SEMANTIC_PARTS).into_iter().enumerate() {
            if theirs.semantic.get(i) != mine.semantic.get(i) && !part.concepts().is_empty() {
                parts.room(encoded_len(&part));
                parts.current.semantic.merge(&part);
            }
        }
        parts.finish()
    }

    /// The newest clock reading among the registers.
    pub fn max_clock(&self) -> u64 {
        self.registers.values().map(|r| r.stamp.clock).max().unwrap_or(0)
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// Next reading of a hybrid logical clock after `last` (it saturates rather than wrapping).
pub fn next_clock(last: u64) -> u64 {
    (now_ms() << 16).max(last.saturating_add(1))
}

/// The latest clock reading a stamp may carry: `skew_ms` past this device's wall clock.
pub fn clock_horizon(skew_ms: u64) -> u64 {
    (now_ms().saturating_add(skew_ms) << 16) | 0xFFFF
}

/// Register keys. The prefix decides how a synced value is applied.
pub mod keys {
    use super::crypto;

    pub const REPUTATION: &str = "rep/";
    pub const SKILL: &str = "skill/";
    pub const PREDICATE: &str = "pred/";
    pub const DEVICE: &str = "dev/";
    pub const GOALS: &str = "state/goals";
    /// Operator preferences (see [`crate::decision`]).
    pub const PREFERENCES: &str = "state/preferences";
    /// Phrases the user taught the language layer (normalized phrase -> intent).
    pub const PHRASE: &str = "phrase/";
    /// What an action was learned to do (its reward and effect models), per action.
    pub const MODEL: &str = "model/";

    pub fn reputation(pubkey: &[u8; 32]) -> String {
        format!("{REPUTATION}{}", crypto::to_hex(pubkey))
    }

    pub fn skill(name: &str) -> String {
        format!("{SKILL}{name}")
    }

    pub fn predicate(name: &str) -> String {
        format!("{PREDICATE}{name}")
    }

    pub fn phrase(normalized: &str) -> String {
        format!("{PHRASE}{normalized}")
    }

    pub fn model(action: &str) -> String {
        format!("{MODEL}{action}")
    }

    /// A fact stored deliberately in a knowledge base (see [`crate::activation`]), keyed by a
    /// digest of `(kb, node, attribute, value)`.
    pub const FACT: &str = "fact/";

    pub fn fact(kb: &str, node: &str, attribute: &str, value: &str) -> String {
        let digest = blake3::hash(&postcard::to_allocvec(&(kb, node, attribute, value)).expect("in-memory encoding"));
        format!("{FACT}{}", crypto::to_hex(&digest.as_bytes()[..16]))
    }

    /// A perception model `P(observation | state)`.
    pub const PERCEPTION: &str = "perception/";

    pub fn perception(observation: &str, state: &str) -> String {
        format!("{PERCEPTION}{observation}|{state}")
    }

    /// The `(observation, state)` of a perception key's suffix.
    pub fn perception_pair(suffix: &str) -> Option<(String, String)> {
        let (o, s) = suffix.split_once('|')?;
        (!o.is_empty() && !s.is_empty() && !s.contains('|')).then(|| (o.to_string(), s.to_string()))
    }

    /// A learned Gaussian or neural function, per `(skill, weight offset)`.
    pub const FUNCTION: &str = "function/";

    pub fn function(skill: &str, offset: usize) -> String {
        format!("{FUNCTION}{skill}#{offset}")
    }

    /// The `(skill, offset)` of a function key's suffix.
    pub fn function_slot(suffix: &str) -> Option<(String, usize)> {
        let (skill, offset) = suffix.rsplit_once('#')?;
        (!skill.is_empty()).then_some(())?;
        Some((skill.to_string(), offset.parse().ok()?))
    }

    /// An ontology the user imported (see [`crate::owl`]), by name.
    pub const ONTOLOGY: &str = "ontology/";

    pub fn ontology(name: &str) -> String {
        format!("{ONTOLOGY}{name}")
    }

    /// A sentence the user told Sigma (see [`crate::told`]), by its normalized text.
    pub const TOLD: &str = "told/";

    pub fn told(sentence: &str) -> String {
        format!("{TOLD}{}", crate::language::normalize(sentence))
    }

    /// A statement the user said in conversation (see [`crate::conversation`]), by its
    /// normalized text.
    pub const SAID: &str = "said/";

    pub fn said(sentence: &str) -> String {
        format!("{SAID}{}", crate::language::normalize(sentence))
    }

    /// An answer Sigma looked up on the web (see [`crate::web`]), by its question's key.
    pub const LEARNED: &str = "learned/";

    pub fn learned(question: &str) -> String {
        format!("{LEARNED}{}", crate::web::key(question))
    }

    /// Where an answer was kept before questions kept their question word in the key.
    pub fn legacy_learned(question: &str) -> String {
        format!("{LEARNED}{}", crate::web::legacy_key(question))
    }

    /// A "when X, do Y" routine (see [`crate::routines`]), by its normalized sentence.
    pub const ROUTINE: &str = "routine/";

    pub fn routine(sentence: &str) -> String {
        format!("{ROUTINE}{}", crate::language::normalize(sentence))
    }

    /// A skill Sigma learned (see [`crate::procedures`]), by its normalized name.
    pub const PROCEDURE: &str = "procedure/";

    pub fn procedure(name: &str) -> String {
        format!("{PROCEDURE}{}", crate::procedures::key(name))
    }

    /// A law the host declared to the world model (see [`crate::world`]), keyed by a digest of
    /// its text; the value is the text. Laws are only ever added.
    pub const WORLD_LAW: &str = "world/law/";

    pub fn world_law(law: &str) -> String {
        format!("{WORLD_LAW}{}", crypto::to_hex(&blake3::hash(law.as_bytes()).as_bytes()[..16]))
    }

    /// What the world model has seen of one process, keyed by its effect (`boiled(?1)=1`).
    pub const WORLD_PROCESS: &str = "world/process/";

    pub fn world_process(effect: &(String, usize)) -> String {
        format!("{WORLD_PROCESS}{}={}", effect.0, effect.1)
    }

    /// The effect of a process key's suffix.
    pub fn world_process_effect(suffix: &str) -> Option<(String, usize)> {
        let (atom, value) = suffix.rsplit_once('=')?;
        (!atom.is_empty()).then_some(())?;
        Some((atom.to_string(), value.parse().ok()?))
    }

    pub fn device(pubkey: &[u8; 32]) -> String {
        format!("{DEVICE}{}", crypto::to_hex(pubkey))
    }

    /// The proof of work that admitted an author (see `FactorStore::admit`).
    pub const PROOF: &str = "proof/";

    pub fn proof(pubkey: &[u8; 32]) -> String {
        format!("{PROOF}{}", crypto::to_hex(pubkey))
    }
}
