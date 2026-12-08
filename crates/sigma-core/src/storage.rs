//! ACID local persistence (`sigma_memory.redb`): identity, peer reputation, predicates, skills.
//!
//! Every local write of replicated state also stamps a register in the `sync` table, so the
//! store can hand its whole [`SyncState`] to the user's other devices and merge theirs back.

use crate::graph_memory::{self, ActionModel, LearnedModels};
use crate::parametric;
use crate::sync::{keys, next_clock, Register, Stamp, SyncReport, SyncState};
use crate::{
    crypto, language, ActionManifest, EpisodicMemory, NodeIdentity, PredicateSchema, SemanticMemory, SigmaEngine,
    Skill, QUARANTINE,
};
use redb::{Database, ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};
use std::path::Path;

const IDENTITY: TableDefinition<&str, &[u8]> = TableDefinition::new("identity");
const REPUTATION: TableDefinition<&[u8], f32> = TableDefinition::new("reputation");
const PREDICATES: TableDefinition<&str, &[u8]> = TableDefinition::new("predicates");
/// skill_name -> postcard((SkillPackage as signed, live learned weights))
const SKILLS: TableDefinition<&str, &[u8]> = TableDefinition::new("skills");
/// skill_name -> postcard((Skill, live learned weights)) for format v2 skills.
const SKILLS_V2: TableDefinition<&str, &[u8]> = TableDefinition::new("skills_v2");
/// "episodic" / "semantic-v2" -> postcard of that long-term memory ("semantic" holds a semantic
/// memory stored before per-replica tallies, read by [`read_semantic`]).
const MEMORIES: TableDefinition<&str, &[u8]> = TableDefinition::new("memories");
/// register key (see [`keys`]) -> postcard(Register): stamps of replicated state, plus the
/// values that live nowhere else (goal stack, paired devices, tombstones).
const SYNC: TableDefinition<&str, &[u8]> = TableDefinition::new("sync");
/// "local" -> postcard(ActionManifest): this node's action safety specs (undo, confirmations).
const ACTIONS: TableDefinition<&str, &[u8]> = TableDefinition::new("actions");
/// author pubkey -> proof-of-work nonce (see [`crypto::sybil_proof_ok`]), so this device can
/// show the proof of an author whose skills it passes on.
const PROOFS: TableDefinition<&[u8], u64> = TableDefinition::new("proofs");
const CLOCK_KEY: &str = "sync_clock";
/// Set once the authors of skills stored before keys needed admission were admitted.
const ADMITTED_KEY: &str = "authors_admitted";

/// Reputation of an author vouched for by the user (or by one of the user's devices), and of
/// authors whose skills were kept before new keys needed admission.
pub const DEFAULT_REPUTATION: f32 = 0.5;
/// Reputation of a key never seen before: below [`QUARANTINE`], so a fresh key is not trusted
/// until it is admitted (see [`FactorStore::admit`]). Minting keys therefore does not escape a
/// quarantine.
pub const NEW_KEY_REPUTATION: f32 = 0.2;
/// Reputation a key starts at once it is admitted by its proof of work: on probation, one
/// fully negative feedback from quarantine.
pub const PROVEN_REPUTATION: f32 = QUARANTINE + REPUTATION_STEP * 0.66;
/// Reputation change per unit of reward.
pub const REPUTATION_STEP: f32 = 0.15;
/// How far ahead of this device's wall clock a synced stamp may be. A register stamped
/// further ahead (a paired device with a wrong clock, or one near `u64::MAX`) is ignored: it
/// would win every later write and stop this device's clock from advancing.
pub const MAX_CLOCK_SKEW_MS: u64 = 24 * 60 * 60 * 1000;

pub type StoreResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub struct FactorStore {
    db: Database,
    /// Leading zero bits a key's proof of work needs to be admitted (see [`Self::admit`]).
    proof_bits: std::sync::atomic::AtomicU32,
}

impl FactorStore {
    pub fn open(path: impl AsRef<Path>) -> StoreResult<Self> {
        let path = path.as_ref();
        let store = Self {
            db: Database::create(path)?,
            proof_bits: std::sync::atomic::AtomicU32::new(crypto::SYBIL_PROOF_BITS),
        };
        // The file holds this device's secret key and the user's private memories.
        restrict_to_owner(path)?;
        store.write(|tx| {
            tx.open_table(IDENTITY)?;
            tx.open_table(REPUTATION)?;
            tx.open_table(PREDICATES)?;
            tx.open_table(SKILLS)?;
            tx.open_table(SKILLS_V2)?;
            tx.open_table(MEMORIES)?;
            tx.open_table(SYNC)?;
            tx.open_table(ACTIONS)?;
            tx.open_table(PROOFS)?;
            admit_stored_authors(tx)
        })?;
        Ok(store)
    }

    fn write<R>(&self, f: impl FnOnce(&WriteTransaction) -> StoreResult<R>) -> StoreResult<R> {
        let tx = self.db.begin_write()?;
        let out = f(&tx)?;
        tx.commit()?;
        Ok(out)
    }

    /// A read-only transaction: readers never wait for (or block) a writer.
    fn read(&self) -> StoreResult<ReadTransaction> {
        Ok(self.db.begin_read()?)
    }

    /// One replicated register, read without the write lock.
    fn register(&self, key: &str) -> StoreResult<Option<Register>> {
        let tx = self.read()?;
        let row = tx.open_table(SYNC)?.get(key)?.map(|g| g.value().to_vec());
        Ok(row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?)
    }

    /// Every register whose key starts with `prefix`, in key order, read without the write
    /// lock (and without decoding the memories, as [`Self::export_sync_state`] would).
    fn registers(&self, prefix: &str) -> StoreResult<Vec<(String, Register)>> {
        let tx = self.read()?;
        let table = tx.open_table(SYNC)?;
        let mut out = Vec::new();
        for row in table.range(prefix..)? {
            let (k, v) = row?;
            let key = k.value();
            if !key.starts_with(prefix) {
                break;
            }
            out.push((key.to_string(), postcard::from_bytes(v.value())?));
        }
        Ok(out)
    }

    /// This device's public key, read without the write lock once it exists.
    fn own_key(&self) -> StoreResult<[u8; 32]> {
        let tx = self.read()?;
        let row = tx.open_table(IDENTITY)?.get("signing_key")?.map(|g| g.value().to_vec());
        drop(tx);
        match row {
            Some(bytes) => Ok(NodeIdentity::from_bytes(bytes.as_slice().try_into()?).author_pubkey()),
            None => self.write(device_key),
        }
    }

    /// Loads this node's Ed25519 key, creating and persisting one on first boot.
    /// The node always trusts itself (reputation 1.0).
    pub fn load_or_create_identity(&self) -> StoreResult<NodeIdentity> {
        let id = self.write(identity)?;
        self.set_trusted_peer(&id.author_pubkey())?;
        Ok(id)
    }

    /// Reputation in `[0, 1]`. A key with no reputation yet gets [`NEW_KEY_REPUTATION`], which
    /// is quarantined: it must be admitted first ([`Self::admit`], [`Self::vouch`]). Fails
    /// closed (0.0) on storage errors.
    pub fn get_peer_reputation(&self, pubkey: &[u8; 32]) -> f32 {
        self.stored_reputation(pubkey).map_or(0.0, |v| v.unwrap_or(NEW_KEY_REPUTATION))
    }

    /// The reputation recorded for `pubkey`, if it was ever admitted or scored.
    pub fn stored_reputation(&self, pubkey: &[u8; 32]) -> StoreResult<Option<f32>> {
        let tx = self.read()?;
        let t = tx.open_table(REPUTATION)?;
        let v = t.get(pubkey.as_slice())?.map(|g| g.value());
        Ok(v)
    }

    /// Leading zero bits a proof of work needs here (default [`crypto::SYBIL_PROOF_BITS`]).
    pub fn proof_bits(&self) -> u32 {
        self.proof_bits.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Changes how much work admission asks of a new key (tests and private swarms).
    pub fn set_proof_bits(&self, bits: u32) {
        self.proof_bits.store(bits.min(64), std::sync::atomic::Ordering::Relaxed);
    }

    /// Admits a key this device has no reputation for, if `proof` is a valid proof of work for
    /// it: it then starts on probation at [`PROVEN_REPUTATION`] (replicated to the user's
    /// devices, with the proof). A key that already has a reputation keeps it. Returns whether
    /// the key is now above quarantine.
    pub fn admit(&self, pubkey: &[u8; 32], proof: Option<u64>) -> StoreResult<bool> {
        if let Some(r) = self.stored_reputation(pubkey)? {
            return Ok(r >= QUARANTINE);
        }
        let Some(nonce) = proof.filter(|&n| crypto::sybil_proof_ok(pubkey, n, self.proof_bits())) else {
            return Ok(false);
        };
        self.write(|tx| {
            if tx.open_table(REPUTATION)?.get(pubkey.as_slice())?.is_none() {
                set_reputation(tx, pubkey, PROVEN_REPUTATION)?;
            }
            tx.open_table(PROOFS)?.insert(pubkey.as_slice(), nonce)?;
            stamp(tx, &keys::proof(pubkey), Some(postcard::to_allocvec(&nonce)?))
        })?;
        Ok(PROVEN_REPUTATION >= QUARANTINE)
    }

    /// Vouches for a key the user knows (a friend's device, say): with no reputation yet, it
    /// starts at [`DEFAULT_REPUTATION`] without a proof of work. A key with a reputation keeps it.
    pub fn vouch(&self, pubkey: &[u8; 32]) -> StoreResult<()> {
        self.write(|tx| {
            if tx.open_table(REPUTATION)?.get(pubkey.as_slice())?.is_none() {
                set_reputation(tx, pubkey, DEFAULT_REPUTATION)?;
            }
            Ok(())
        })
    }

    /// The proof of work recorded for `pubkey` (this device's own once
    /// [`Self::own_proof`] has run), to show peers along with the skills it signed.
    pub fn proof_of(&self, pubkey: &[u8; 32]) -> Option<u64> {
        let read = || -> StoreResult<Option<u64>> {
            let tx = self.read()?;
            let v = tx.open_table(PROOFS)?.get(pubkey.as_slice())?.map(|g| g.value());
            Ok(v)
        };
        read().ok().flatten().filter(|&n| crypto::sybil_proof_ok(pubkey, n, self.proof_bits()))
    }

    /// This device's own proof of work, found (once: a few seconds of hashing) and kept.
    pub fn own_proof(&self) -> StoreResult<u64> {
        let me = self.own_key()?;
        if let Some(n) = self.proof_of(&me) {
            return Ok(n);
        }
        let nonce = crypto::solve_sybil_proof(&me, self.proof_bits());
        self.write(|tx| {
            tx.open_table(PROOFS)?.insert(me.as_slice(), nonce)?;
            Ok(())
        })?;
        Ok(nonce)
    }

    /// Moves a peer's reputation by `REPUTATION_STEP * reward` and returns the new score.
    pub fn update_peer_reputation(&self, pubkey: &[u8; 32], reward: f32) -> StoreResult<f32> {
        self.write(|tx| {
            let mut t = tx.open_table(REPUTATION)?;
            let old = t.get(pubkey.as_slice())?.map_or(NEW_KEY_REPUTATION, |g| g.value());
            let new = (old + REPUTATION_STEP * reward.clamp(-1.0, 1.0)).clamp(0.0, 1.0);
            t.insert(pubkey.as_slice(), new)?;
            stamp(tx, &keys::reputation(pubkey), Some(postcard::to_allocvec(&new)?))?;
            Ok(new)
        })
    }

    /// Fully trusts an author (reputation 1.0). Use [`pair_device`](Self::pair_device) for
    /// the user's own devices: that also syncs private state with them.
    pub fn set_trusted_peer(&self, pubkey: &[u8; 32]) -> StoreResult<()> {
        self.write(|tx| set_reputation(tx, pubkey, 1.0))
    }

    /// Makes `pubkey` one of the user's own devices: fully trusted, and allowed to sync
    /// memories, reputations, skills and working state with this one. Propagates to the
    /// other paired devices on their next sync.
    pub fn pair_device(&self, pubkey: &[u8; 32]) -> StoreResult<()> {
        self.write(|tx| {
            stamp(tx, &keys::device(pubkey), Some(Vec::new()))?;
            set_reputation(tx, pubkey, 1.0)
        })
    }

    /// Revokes a paired device (it falls back to an unknown author's reputation).
    pub fn unpair_device(&self, pubkey: &[u8; 32]) -> StoreResult<()> {
        self.write(|tx| {
            anyhow_if(device_key(tx)? == *pubkey, "cannot unpair this device")?;
            stamp(tx, &keys::device(pubkey), None)?;
            set_reputation(tx, pubkey, DEFAULT_REPUTATION)
        })
    }

    /// The user's other devices this one syncs with.
    pub fn paired_devices(&self) -> StoreResult<Vec<[u8; 32]>> {
        let me = self.own_key()?;
        let devices = self.registers(keys::DEVICE)?.into_iter().filter(|(_, r)| r.value.is_some());
        let keys =
            devices.filter_map(|(k, _)| k.strip_prefix(keys::DEVICE).and_then(|h| crypto::pubkey_from_hex(h).ok()));
        Ok(keys.filter(|d| *d != me).collect())
    }

    pub fn is_paired(&self, pubkey: &[u8; 32]) -> bool {
        let read = || -> StoreResult<bool> {
            let tx = self.db.begin_read()?;
            let row = tx.open_table(SYNC)?.get(keys::device(pubkey).as_str())?.map(|g| g.value().to_vec());
            Ok(row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?.is_some_and(|r| r.value.is_some()))
        };
        read().unwrap_or(false)
    }

    /// Stores a skill of either format with its initial weights.
    pub fn save_skill(&self, skill: &(impl Clone + Into<Skill>)) -> StoreResult<()> {
        let skill: Skill = skill.clone().into();
        self.put_skill(&skill, &skill.weights())
    }

    /// Persists learned weights for an already stored skill.
    pub fn save_skill_weights(&self, skill_name: &str, weights: &[f32]) -> StoreResult<()> {
        match self.load_skill(skill_name)? {
            Some((skill, _)) => self.put_skill(&skill, weights),
            None => Err("unknown skill".into()),
        }
    }

    pub fn delete_skill(&self, skill_name: &str) -> StoreResult<bool> {
        self.write(|tx| {
            let gone = remove_skill(tx, skill_name)?;
            if gone {
                stamp(tx, &keys::skill(skill_name), None)?;
            }
            Ok(gone)
        })
    }

    /// Forgets every stored skill `author` signed (an author that fell into quarantine), on
    /// all the user's paired devices. Returns their names.
    pub fn evict_author(&self, author: &[u8; 32]) -> StoreResult<Vec<String>> {
        let mut names = Vec::new();
        {
            let tx = self.read()?;
            for (table, format) in [(SKILLS, 1), (SKILLS_V2, 2)] {
                for row in tx.open_table(table)?.iter()? {
                    let (skill, _) = decode_skill(row?.1.value(), format)?;
                    if skill.author_pubkey == *author {
                        names.push(skill.skill_name);
                    }
                }
            }
        }
        for name in &names {
            self.delete_skill(name)?;
        }
        Ok(names)
    }

    /// The author of the stored skill `name`, if there is one.
    pub fn skill_author(&self, name: &str) -> StoreResult<Option<[u8; 32]>> {
        Ok(self.load_skill(name)?.map(|(s, _)| s.author_pubkey))
    }

    pub fn save_predicate(&self, p: &PredicateSchema) -> StoreResult<()> {
        let bytes = postcard::to_allocvec(p)?;
        self.write(|tx| {
            tx.open_table(PREDICATES)?.insert(p.name.as_str(), bytes.as_slice())?;
            stamp(tx, &keys::predicate(&p.name), Some(bytes))
        })
    }

    /// Persists the engine's episodic and semantic memories, merged into what is stored (which
    /// may already hold memories synced from the user's other devices), and its learned action
    /// and reward models. Each action's models are a register, so they reach the user's paired
    /// devices (and no one else); the newest write of an action's models wins.
    pub fn save_memories(&self, engine: &SigmaEngine) -> StoreResult<()> {
        let models = postcard::to_allocvec(&engine.models)?;
        self.write(|tx| {
            let (mut episodic, mut semantic) = read_memories(tx)?;
            // The engine's capacity is this device's setting; it is stored with the memories,
            // so syncs that merge into them keep it.
            episodic.set_capacity(engine.episodic.capacity());
            episodic.merge(&engine.episodic);
            semantic.merge(&engine.semantic);
            write_memories(tx, &episodic, &semantic)?;
            tx.open_table(MEMORIES)?.insert("models", models.as_slice())?;
            // Activation of knowledge identifiers stays on this device.
            tx.open_table(MEMORIES)?.insert("activation", postcard::to_allocvec(&engine.activation)?.as_slice())?;
            // So do the action schemas planning learned (see [`crate::planner`]).
            tx.open_table(MEMORIES)?.insert("schemas", postcard::to_allocvec(&engine.schemas)?.as_slice())?;
            // With what learning them has counted, so a restart carries on from it.
            tx.open_table(MEMORIES)?.insert("schema_learning", engine.schemas.learning_bytes().as_slice())?;
            // And the skills learned from solved plans (see [`crate::hierarchy`]).
            let hierarchy = postcard::to_allocvec(engine.learned_skills())?;
            tx.open_table(MEMORIES)?.insert("hierarchy", hierarchy.as_slice())?;
            // And the actions building blocks are found on (see [`crate::blocks`]).
            tx.open_table(MEMORIES)?.insert("trace", postcard::to_allocvec(engine.action_trace())?.as_slice())?;
            // And explanation patterns and learned precursors (see [`crate::autonomy`]).
            tx.open_table(MEMORIES)?.insert("autonomy", postcard::to_allocvec(&engine.autonomy)?.as_slice())?;
            for action in engine.models.actions() {
                let bytes = postcard::to_allocvec(&engine.models.action_model(&action))?;
                stamp(tx, &keys::model(&action), Some(bytes))?;
            }
            for ((obs, state), table) in &engine.models.perceptions {
                stamp(tx, &keys::perception(obs, state), Some(postcard::to_allocvec(table)?))?;
            }
            for ((skill, offset), function) in &engine.models.functions {
                stamp(tx, &keys::function(skill, *offset), Some(postcard::to_allocvec(function)?))?;
            }
            // And what the world model learned (see [`crate::world`]): kept here, and each law
            // and process is a register, so it reaches the user's paired devices.
            // What paired devices sent and the engine has not taken in yet stays stored.
            let mine = engine.world.memory();
            let mut world = read_world(&tx.open_table(MEMORIES)?)?.unwrap_or_default();
            for law in &mine.laws {
                if !world.laws.contains(law) {
                    world.laws.push(law.clone());
                }
            }
            world.processes.extend(mine.processes.iter().map(|(e, l)| (e.clone(), l.clone())));
            let world = if world.is_valid() { world } else { mine.clone() };
            tx.open_table(MEMORIES)?.insert(WORLD_KEY, postcard::to_allocvec(&world)?.as_slice())?;
            for law in &mine.laws {
                stamp(tx, &keys::world_law(law), Some(law.as_bytes().to_vec()))?;
            }
            for (effect, learning) in &mine.processes {
                stamp(tx, &keys::world_process(effect), Some(postcard::to_allocvec(learning)?))?;
            }
            Ok(())
        })
    }

    /// Persists the goal stack, the agent's working state that follows the user across devices.
    pub fn save_goal_stack(&self, goals: &[String]) -> StoreResult<()> {
        self.write(|tx| stamp(tx, keys::GOALS, Some(postcard::to_allocvec(goals)?)))
    }

    /// Persists the operator preferences, which follow the user across devices (newest wins).
    pub fn save_preferences(&self, preferences: &[crate::Preference]) -> StoreResult<()> {
        self.write(|tx| stamp(tx, keys::PREFERENCES, Some(postcard::to_allocvec(preferences)?)))
    }

    /// The stored operator preferences (bounded; an unreadable value reads as none).
    pub fn load_preferences(&self) -> StoreResult<Vec<crate::Preference>> {
        let value = self.register(keys::PREFERENCES)?.and_then(|r| r.value);
        let mut prefs: Vec<crate::Preference> = value.and_then(|v| postcard::from_bytes(&v).ok()).unwrap_or_default();
        prefs.truncate(crate::decision::MAX_PREFERENCES);
        Ok(prefs)
    }

    pub fn load_goal_stack(&self) -> StoreResult<Vec<String>> {
        let value = self.register(keys::GOALS)?.and_then(|r| r.value);
        Ok(value.map(|v| postcard::from_bytes(&v)).transpose()?.unwrap_or_default())
    }

    /// Teaches the language layer a phrase (`Some`) or forgets it (`None`). Phrases are
    /// registers, so they reach the user's paired devices and nowhere else.
    pub fn save_phrase(&self, phrase: &str, intent: Option<&language::Intent>) -> StoreResult<String> {
        let mut book = self.load_phrases()?;
        if intent.is_some_and(|i| !language::teachable(i)) {
            return Err("a phrase cannot stand for a desktop or file action: say the command itself".into());
        }
        let key = match intent {
            Some(i) => book.teach(phrase, i.clone()).ok_or("phrase is empty, too long, or too many are taught")?,
            None => language::normalize(phrase),
        };
        let value = intent.map(postcard::to_allocvec).transpose()?;
        self.write(|tx| stamp(tx, &keys::phrase(&key), value))?;
        Ok(key)
    }

    /// Keeps a fact stored in (`present`) or removed from knowledge base `kb` with
    /// [`SigmaEngine::store_fact`] / [`SigmaEngine::remove_fact`]. Facts are registers, so they
    /// reach the user's paired devices and no one else.
    pub fn save_fact(&self, kb: &str, node: &str, attribute: &str, value: &str, present: bool) -> StoreResult<()> {
        let bytes = postcard::to_allocvec(&(kb, node, attribute, value))?;
        self.write(|tx| stamp(tx, &keys::fact(kb, node, attribute, value), present.then_some(bytes)))
    }

    /// Every stored fact (this device's and those synced from paired devices), as
    /// `(kb, node, attribute, value)`. Malformed entries are skipped.
    pub fn load_facts(&self) -> StoreResult<Vec<(String, String, String, String)>> {
        let mut out = Vec::new();
        for (_, register) in self.registers(keys::FACT)? {
            let Some(fact) = register.value.as_deref().and_then(|v| postcard::from_bytes(v).ok()) else { continue };
            out.push(fact);
        }
        Ok(out)
    }

    /// Adds every stored fact to its installed knowledge base (signed by `author`). Facts for a
    /// knowledge base that is not installed are kept for later. Returns how many were added.
    pub fn restore_facts(&self, engine: &mut SigmaEngine, author: &crate::NodeIdentity) -> StoreResult<usize> {
        let mut added = 0;
        for (kb, node, attribute, value) in self.load_facts()? {
            if engine.store_fact(&kb, &node, &attribute, &value, author).unwrap_or(false) {
                added += 1;
            }
        }
        Ok(added)
    }

    /// Every taught phrase, this device's and those synced from paired devices. Malformed or
    /// oversized entries are skipped.
    pub fn load_phrases(&self) -> StoreResult<language::PhraseBook> {
        let mut book = language::PhraseBook::default();
        for (key, register) in self.registers(keys::PHRASE)? {
            let Some(phrase) = key.strip_prefix(keys::PHRASE) else { break };
            let intent = register.value.as_deref().and_then(|v| postcard::from_bytes(v).ok());
            if let Some(intent) = intent {
                if language::normalize(phrase) == phrase {
                    book.teach(phrase, intent);
                }
            }
        }
        Ok(book)
    }

    /// Keeps a sentence the user told Sigma (see [`crate::told`]). It is a register, so it
    /// reaches the user's paired devices and nowhere else.
    pub fn save_told(&self, sentence: &str) -> StoreResult<()> {
        self.save_sentence(&keys::told(sentence), sentence, crate::told::MAX_SENTENCE)
    }

    /// Forgets a told sentence, on all of the user's paired devices. Returns whether it was
    /// kept.
    pub fn delete_told(&self, sentence: &str) -> StoreResult<bool> {
        self.delete_sentence(&keys::told(sentence))
    }

    /// Every told sentence, this device's and those synced from paired devices, in the order
    /// they were told. Malformed or oversized ones are skipped.
    pub fn load_told(&self) -> StoreResult<Vec<String>> {
        self.load_sentences(keys::TOLD, crate::told::MAX_SENTENCE, crate::told::MAX_TOLD)
    }

    /// Keeps a statement the user said in conversation (see [`crate::conversation`]). It is a
    /// register, so it reaches the user's paired devices and nowhere else.
    pub fn save_said(&self, sentence: &str) -> StoreResult<()> {
        self.save_sentence(&keys::said(sentence), sentence, crate::conversation::MAX_UTTERANCE)
    }

    /// Forgets a said statement, on all of the user's paired devices. Returns whether it was
    /// kept.
    pub fn delete_said(&self, sentence: &str) -> StoreResult<bool> {
        self.delete_sentence(&keys::said(sentence))
    }

    /// Every statement said in conversation, this device's and those synced, oldest first.
    pub fn load_said(&self) -> StoreResult<Vec<String>> {
        self.load_sentences(keys::SAID, crate::conversation::MAX_UTTERANCE, crate::conversation::MAX_SAID)
    }

    /// Keeps a "when X, do Y" routine (see [`crate::routines`]), as its sentence. It is a
    /// register, so it reaches the user's paired devices and nowhere else.
    pub fn save_routine(&self, sentence: &str) -> StoreResult<()> {
        self.save_sentence(&keys::routine(sentence), sentence, crate::routines::MAX_ROUTINE)
    }

    /// Forgets a routine, on all of the user's paired devices. Returns whether it was kept.
    pub fn delete_routine(&self, sentence: &str) -> StoreResult<bool> {
        self.delete_sentence(&keys::routine(sentence))
    }

    /// Every routine sentence, this device's and those synced from paired devices, oldest
    /// first.
    pub fn load_routines(&self) -> StoreResult<Vec<String>> {
        self.load_sentences(keys::ROUTINE, crate::routines::MAX_ROUTINE, crate::routines::MAX_ROUTINES)
    }

    /// Keeps an answer Sigma looked up on the web (see [`crate::web`]). It is a register, so
    /// it reaches the user's paired devices and nowhere else.
    pub fn save_learned(&self, question: &str, answer: &str) -> StoreResult<()> {
        let (question, answer) = (question.trim(), answer.trim());
        if crate::web::key(question).is_empty()
            || answer.is_empty()
            || answer.chars().count() > crate::web::MAX_ANSWER + 40
        {
            return Err("question or answer is empty or too long".into());
        }
        let value = postcard::to_allocvec(&(question.to_string(), answer.to_string()))?;
        self.write(|tx| stamp(tx, &keys::learned(question), Some(value)))
    }

    /// Forgets a learned answer, on all of the user's paired devices. Returns whether it was
    /// kept.
    pub fn delete_learned(&self, question: &str) -> StoreResult<bool> {
        let deleted = self.delete_sentence(&keys::learned(question))?;
        // Kept under its old key, before the question word was part of it.
        let legacy = keys::legacy_learned(question);
        let deleted_legacy = legacy != keys::learned(question) && self.delete_sentence(&legacy)?;
        Ok(deleted || deleted_legacy)
    }

    /// Every learned `(question, answer)`, this device's and those synced, oldest first.
    pub fn load_learned(&self) -> StoreResult<Vec<(String, String)>> {
        let mut out: Vec<(u64, (String, String))> = Vec::new();
        for (key, register) in self.registers(keys::LEARNED)? {
            let Some(k) = key.strip_prefix(keys::LEARNED) else { break };
            let pair = register.value.as_deref().and_then(|v| postcard::from_bytes::<(String, String)>(v).ok());
            if let Some((q, a)) = pair {
                let keyed = crate::web::key(&q) == k || crate::web::legacy_key(&q) == k;
                if keyed && a.chars().count() <= crate::web::MAX_ANSWER + 40 {
                    out.push((register.stamp.clock, (q, a)));
                }
            }
        }
        out.sort();
        out.truncate(crate::web::MAX_LEARNED);
        Ok(out.into_iter().map(|(_, p)| p).collect())
    }

    fn save_sentence(&self, key: &str, sentence: &str, max: usize) -> StoreResult<()> {
        let sentence = sentence.trim();
        if sentence.is_empty() || sentence.chars().count() > max {
            return Err("sentence is empty or too long".into());
        }
        let value = postcard::to_allocvec(&sentence.to_string())?;
        self.write(|tx| stamp(tx, key, Some(value)))
    }

    fn delete_sentence(&self, key: &str) -> StoreResult<bool> {
        if self.register(key)?.is_none_or(|r| r.value.is_none()) {
            return Ok(false);
        }
        self.write(|tx| stamp(tx, key, None))?;
        Ok(true)
    }

    /// Sentences kept under `prefix` (keyed by their normalized text), oldest first.
    fn load_sentences(&self, prefix: &str, max_len: usize, max: usize) -> StoreResult<Vec<String>> {
        let mut out: Vec<(u64, String)> = Vec::new();
        for (key, register) in self.registers(prefix)? {
            let Some(normalized) = key.strip_prefix(prefix) else { break };
            let sentence = register.value.as_deref().and_then(|v| postcard::from_bytes::<String>(v).ok());
            if let Some(s) = sentence {
                if s.chars().count() <= max_len && crate::language::normalize(&s) == normalized {
                    out.push((register.stamp.clock, s));
                }
            }
        }
        out.sort();
        out.truncate(max);
        Ok(out.into_iter().map(|(_, s)| s).collect())
    }

    /// Keeps a skill Sigma learned (see [`crate::procedures`]), replacing one of the same
    /// name. It is a register, so it reaches the user's paired devices and nowhere else.
    pub fn save_procedure(&self, procedure: &crate::procedures::Procedure) -> StoreResult<()> {
        procedure.validate()?;
        let value = postcard::to_allocvec(procedure)?;
        self.write(|tx| stamp(tx, &keys::procedure(&procedure.name), Some(value)))
    }

    /// Forgets a learned skill, on all of the user's paired devices. Returns whether it was kept.
    pub fn delete_procedure(&self, name: &str) -> StoreResult<bool> {
        self.delete_sentence(&keys::procedure(name))
    }

    /// Every learned skill, this device's and those synced from paired devices, oldest first.
    /// Skills that do not validate (or are kept under another name's key) are left out.
    pub fn load_procedures(&self) -> StoreResult<Vec<crate::procedures::Procedure>> {
        use crate::procedures::{Procedure, MAX_PROCEDURES};
        let mut out: Vec<(u64, Procedure)> = Vec::new();
        for (key, register) in self.registers(keys::PROCEDURE)? {
            let Some(name) = key.strip_prefix(keys::PROCEDURE) else { break };
            let p = register.value.as_deref().and_then(|v| postcard::from_bytes::<Procedure>(v).ok());
            if let Some(p) = p.filter(|p| p.validate().is_ok() && p.key() == name) {
                out.push((register.stamp.clock, p));
            }
        }
        out.sort_by_key(|(clock, _)| *clock);
        out.truncate(MAX_PROCEDURES);
        Ok(out.into_iter().map(|(_, p)| p).collect())
    }

    /// Keeps an imported ontology (see [`crate::owl`]), replacing one of the same name. It is a
    /// register, so it reaches the user's paired devices and nowhere else.
    pub fn save_ontology(&self, ontology: &crate::owl::Ontology) -> StoreResult<()> {
        ontology.validate()?;
        let value = postcard::to_allocvec(ontology)?;
        self.write(|tx| stamp(tx, &keys::ontology(&ontology.name), Some(value)))
    }

    /// Forgets an imported ontology, on all of the user's paired devices. Returns whether it
    /// was stored.
    pub fn delete_ontology(&self, name: &str) -> StoreResult<bool> {
        if self.load_ontology(name)?.is_none() {
            return Ok(false);
        }
        self.write(|tx| stamp(tx, &keys::ontology(name), None))?;
        Ok(true)
    }

    /// One stored ontology, if it is there and valid.
    pub fn load_ontology(&self, name: &str) -> StoreResult<Option<crate::owl::Ontology>> {
        let tx = self.db.begin_read()?;
        let row = tx.open_table(SYNC)?.get(keys::ontology(name).as_str())?.map(|g| g.value().to_vec());
        let register = row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?;
        Ok(register.and_then(|r| r.value).and_then(|v| decode_ontology(name, &v)))
    }

    /// Every stored ontology, this device's and those synced from paired devices, by name.
    /// Malformed or oversized ones are skipped.
    pub fn load_ontologies(&self) -> StoreResult<Vec<crate::owl::Ontology>> {
        let tx = self.db.begin_read()?;
        let table = tx.open_table(SYNC)?;
        let mut out = Vec::new();
        for row in table.range(keys::ONTOLOGY..)? {
            let (k, v) = row?;
            let Some(name) = k.value().strip_prefix(keys::ONTOLOGY).map(String::from) else { break };
            let register: Register = postcard::from_bytes(v.value())?;
            out.extend(register.value.and_then(|v| decode_ontology(&name, &v)));
        }
        Ok(out)
    }

    /// Installs every stored ontology into `engine`, signed by this device. Returns the names
    /// of those that could not be installed, with the reason.
    pub fn install_ontologies(&self, engine: &mut SigmaEngine) -> StoreResult<Vec<(String, String)>> {
        let identity = self.load_or_create_identity()?;
        let mut failed = Vec::new();
        for o in self.load_ontologies()? {
            let name = o.name.clone();
            if let Err(e) = engine.install_ontology(o, &identity) {
                failed.push((name, e));
            }
        }
        Ok(failed)
    }

    /// Stores this node's action manifest after validating it. Only manifests authored by
    /// this device or one of its paired devices are accepted, and never an older version
    /// than the one stored.
    pub fn save_action_manifest(&self, manifest: &ActionManifest) -> StoreResult<()> {
        manifest.validate()?;
        let paired = self.is_paired(&manifest.author_pubkey);
        self.write(|tx| {
            anyhow_if(!paired && device_key(tx)? != manifest.author_pubkey, "untrusted action manifest author")?;
            let mut t = tx.open_table(ACTIONS)?;
            let old = t.get("local")?.map(|g| postcard::from_bytes::<ActionManifest>(g.value())).transpose()?;
            anyhow_if(old.is_some_and(|o| o.version > manifest.version), "stale action manifest version")?;
            t.insert("local", postcard::to_allocvec(manifest)?.as_slice())?;
            Ok(())
        })
    }

    pub fn load_action_manifest(&self) -> StoreResult<Option<ActionManifest>> {
        let tx = self.db.begin_read()?;
        let row = tx.open_table(ACTIONS)?.get("local")?.map(|g| g.value().to_vec());
        Ok(row.map(|b| postcard::from_bytes(&b)).transpose()?)
    }

    /// Everything this device replicates to the user's other devices.
    pub fn export_sync_state(&self) -> StoreResult<SyncState> {
        let tx = self.read()?;
        let (episodic, semantic) = memories_in(&tx.open_table(MEMORIES)?)?;
        let registers = registers_in(&tx.open_table(SYNC)?)?;
        Ok(SyncState { episodic, semantic, registers })
    }

    /// Digests of what this device replicates, the first message of delta sync (see
    /// [`SyncState::summary`]).
    pub fn sync_summary(&self) -> StoreResult<crate::sync::SyncSummary> {
        Ok(self.export_sync_state()?.summary())
    }

    /// What of this device's replicated state a device that sent `theirs` lacks, in parts of
    /// about `max_bytes` (see [`SyncState::delta`]). Join the parts with
    /// [`SyncState::accumulator`] and merge them with [`Self::merge_sync_state`].
    pub fn sync_delta(&self, theirs: &crate::sync::SyncSummary, max_bytes: usize) -> StoreResult<Vec<SyncState>> {
        Ok(self.export_sync_state()?.delta(theirs, max_bytes))
    }

    /// Merges a paired device's state into this store in one transaction and applies the
    /// registers it won to the skill, predicate and reputation tables. Call
    /// [`refresh_engine`](Self::refresh_engine) with the report to update a running engine.
    pub fn merge_sync_state(&self, from: [u8; 32], mut remote: SyncState) -> StoreResult<SyncReport> {
        // A stamp from far ahead of this device's clock would win every later write (and one
        // near u64::MAX would stop the clock): such registers, and such episode times, are left out.
        let horizon = crate::sync::clock_horizon(MAX_CLOCK_SKEW_MS);
        remote.registers.retain(|_, r| r.stamp.clock <= horizon);
        remote.episodic.limit_times(crate::memory::MAX_EPISODE_TIME);
        self.write(|tx| {
            let mut state = read_sync_state(tx)?;
            let remote_clock = remote.max_clock();
            let (changed, memories_changed) = state.merge(remote);
            let mut clock = tx.open_table(IDENTITY)?;
            let last = read_clock(&clock)?;
            clock.insert(CLOCK_KEY, last.max(remote_clock).to_le_bytes().as_slice())?;
            drop(clock);
            if memories_changed {
                write_memories(tx, &state.episodic, &state.semantic)?;
            }
            let me = device_key(tx)?;
            let own: Vec<[u8; 32]> = paired(&state).chain([me]).collect();
            for key in &changed {
                let register = &state.registers[key];
                tx.open_table(SYNC)?.insert(key.as_str(), postcard::to_allocvec(register)?.as_slice())?;
                apply_register(tx, key, register.value.as_deref(), &own)?;
            }
            Ok(SyncReport { from, changed, memories_changed })
        })
    }

    /// Brings a running engine up to date with what a merge changed. Returns the skills it
    /// (re)compiled, e.g. to offer them to the swarm.
    pub fn refresh_engine(&self, engine: &mut SigmaEngine, report: &SyncReport) -> StoreResult<Vec<Skill>> {
        let mut compiled = Vec::new();
        // A paired device told (or forgot) something: everything told is read again, in order.
        let mut told = false;
        let mut said = false;
        let mut learned = false;
        let mut routines = false;
        for key in &report.changed {
            if let Some(name) = key.strip_prefix(keys::SKILL) {
                match self.load_skill(name)? {
                    Some((skill, w)) if self.get_peer_reputation(&skill.author_pubkey) >= QUARANTINE => {
                        if engine.export_skill(name).as_ref() == Some(&skill) {
                            engine.apply_weights(name, &w);
                        } else if engine.compile_skill(skill.clone()).is_ok() {
                            engine.apply_weights(name, &w);
                            compiled.push(skill);
                        }
                    }
                    _ => _ = engine.evict_skills(|f| f.skill.skill_name == name),
                }
            } else if let Some(name) = key.strip_prefix(keys::PREDICATE) {
                let tx = self.db.begin_read()?;
                let row = tx.open_table(PREDICATES)?.get(name)?.map(|g| g.value().to_vec());
                if let Some(bytes) = row {
                    let _ = engine.register_predicate(&postcard::from_bytes(&bytes)?);
                }
            } else if let Some(name) = key.strip_prefix(keys::ONTOLOGY) {
                // A paired device imported (or forgot) an ontology.
                match self.load_ontology(name)? {
                    Some(o) => {
                        let identity = self.load_or_create_identity()?;
                        if engine.install_ontology(o, &identity).is_err() {
                            engine.remove_ontology(name);
                        }
                    }
                    None => _ = engine.remove_ontology(name),
                }
            } else if let Some(hex) = key.strip_prefix(keys::REPUTATION) {
                // A paired device quarantined an author: its skills leave this engine too.
                if let Ok(pk) = crypto::pubkey_from_hex(hex) {
                    if self.get_peer_reputation(&pk) < QUARANTINE {
                        engine.evict_author(&pk);
                    }
                }
            } else if key.starts_with(keys::TOLD) {
                told = true;
            } else if key.starts_with(keys::SAID) {
                said = true;
            } else if key.starts_with(keys::ROUTINE) {
                routines = true;
            } else if key.starts_with(keys::LEARNED) {
                learned = true;
            } else if key == keys::GOALS {
                engine.goal_stack = self.load_goal_stack()?;
            } else if key == keys::PREFERENCES {
                engine.preferences = self.load_preferences()?;
            } else if let Some(action) = key.strip_prefix(keys::MODEL) {
                // The register that won, if it holds a valid model (an invalid one was not applied).
                let tx = self.db.begin_read()?;
                let row = tx.open_table(SYNC)?.get(key.as_str())?.map(|g| g.value().to_vec());
                let register = row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?;
                let model = register.and_then(|r| r.value).and_then(|v| ActionModel::decode(&v));
                if let Some(model) = model {
                    engine.adopt_action_model(action, model);
                }
            } else if let Some((obs, state)) = key.strip_prefix(keys::PERCEPTION).and_then(keys::perception_pair) {
                let tx = self.db.begin_read()?;
                let row = tx.open_table(SYNC)?.get(key.as_str())?.map(|g| g.value().to_vec());
                let register = row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?;
                let table = register.and_then(|r| r.value).and_then(|v| postcard::from_bytes::<Vec<f32>>(&v).ok());
                if let Some(table) = table {
                    engine.adopt_perception_model(&obs, &state, table);
                }
            } else if key.starts_with(keys::WORLD_LAW) {
                if let Some(law) = self.register_value(key)?.and_then(|v| String::from_utf8(v).ok()) {
                    let _ = engine.world.declare_law(&law);
                }
            } else if let Some(effect) = key.strip_prefix(keys::WORLD_PROCESS).and_then(keys::world_process_effect) {
                let learning = self.register_value(key)?.and_then(|v| postcard::from_bytes(&v).ok());
                if let Some(learning) = learning {
                    engine.world.adopt_process(effect, learning);
                }
            } else if let Some((skill, offset)) = key.strip_prefix(keys::FUNCTION).and_then(keys::function_slot) {
                let tx = self.db.begin_read()?;
                let row = tx.open_table(SYNC)?.get(key.as_str())?.map(|g| g.value().to_vec());
                let register = row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?;
                let function = register.and_then(|r| r.value).and_then(|v| postcard::from_bytes(&v).ok());
                if let Some(function) = function {
                    engine.adopt_learned_function(&skill, offset, function);
                }
            }
        }
        if report.memories_changed {
            let (episodic, semantic) = memories_in(&self.read()?.open_table(MEMORIES)?)?;
            engine.episodic.merge(&episodic);
            engine.semantic.merge(&semantic);
        }
        if said {
            engine.load_said(&self.load_said()?);
        }
        if told {
            engine.load_told(&self.load_told()?);
        }
        if learned {
            engine.load_learned(&self.load_learned()?);
        }
        if routines {
            engine.load_routines(&self.load_routines()?, &self.load_phrases()?);
        }
        Ok(compiled)
    }

    /// Hydrates `engine` on boot (memories included). Skips quarantined authors and anything failing
    /// `validate()`; returns the skills that were restored.
    pub fn restore_engine(&self, engine: &mut SigmaEngine) -> StoreResult<Vec<Skill>> {
        let tx = self.db.begin_read()?;
        for row in tx.open_table(PREDICATES)?.iter()? {
            let p: PredicateSchema = postcard::from_bytes(row?.1.value())?;
            let _ = engine.register_predicate(&p);
        }
        let mut restored = Vec::new();
        let memories = tx.open_table(MEMORIES)?;
        if let Some(g) = memories.get("episodic")? {
            let capacity = stored_capacity(&memories)?.unwrap_or(engine.episodic.capacity());
            engine.episodic = postcard::from_bytes(g.value())?;
            engine.episodic.set_capacity(capacity);
        }
        if let Some(semantic) = read_semantic(&memories)? {
            engine.semantic = semantic;
        }
        if let Some(a) = memories.get("activation")?.and_then(|g| postcard::from_bytes(g.value()).ok()) {
            engine.activation = a;
        }
        if let Some(g) = memories.get("schemas")? {
            engine.schemas = crate::planner::ActionSchemas::decode(g.value());
        }
        if let Some(g) = memories.get("schema_learning")? {
            engine.schemas.load_learning(g.value());
        }
        let hierarchy = memories.get("hierarchy")?.map(|g| crate::hierarchy::SkillHierarchy::decode(g.value()));
        if let Some(g) = memories.get("trace")? {
            engine.load_action_trace(crate::blocks::ActionTrace::decode(g.value()));
        }
        if let Some(g) = memories.get("autonomy")? {
            engine.autonomy = crate::autonomy::Autonomy::decode(g.value());
        }
        if let Some(world) = read_world(&memories)? {
            engine.world.restore(&world);
        }
        if let Some(g) = memories.get("models")? {
            engine.models = LearnedModels::decode(g.value())?;
            // Skills compiled before the restore get their learned functions too.
            engine.apply_learned_functions();
        }
        let mut rows = Vec::new();
        for row in tx.open_table(SKILLS)?.iter()? {
            rows.push(decode_skill(row?.1.value(), 1)?);
        }
        for row in tx.open_table(SKILLS_V2)?.iter()? {
            rows.push(decode_skill(row?.1.value(), 2)?);
        }
        for (skill, weights) in rows {
            if self.get_peer_reputation(&skill.author_pubkey) < QUARANTINE
                || engine.compile_skill(skill.clone()).is_err()
            {
                continue;
            }
            engine.apply_weights(&skill.skill_name, &weights);
            restored.push(skill);
        }
        drop(tx);
        // Learned skills go in once the goals they achieve are known.
        if let Some(h) = hierarchy {
            engine.load_learned_skills(h);
        }
        if let Some(m) = self.load_action_manifest()? {
            let me = self.own_key()?;
            if m.author_pubkey == me || self.is_paired(&m.author_pubkey) {
                let _ = engine.apply_action_manifest(&m);
            }
        }
        Ok(restored)
    }

    /// The value of the stored register `key`, if it holds one.
    fn register_value(&self, key: &str) -> StoreResult<Option<Vec<u8>>> {
        let tx = self.db.begin_read()?;
        let row = tx.open_table(SYNC)?.get(key)?.map(|g| g.value().to_vec());
        let register = row.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?;
        Ok(register.and_then(|r| r.value))
    }

    fn load_skill(&self, skill_name: &str) -> StoreResult<Option<(Skill, Vec<f32>)>> {
        let tx = self.db.begin_read()?;
        if let Some(g) = tx.open_table(SKILLS)?.get(skill_name)? {
            return Ok(Some(decode_skill(g.value(), 1)?));
        }
        let row = tx.open_table(SKILLS_V2)?.get(skill_name)?.map(|g| g.value().to_vec());
        row.map(|b| decode_skill(&b, 2)).transpose()
    }

    fn put_skill(&self, skill: &Skill, weights: &[f32]) -> StoreResult<()> {
        self.write(|tx| {
            // Keeping a skill admits its author (if nothing admitted it yet), so it restores.
            if tx.open_table(REPUTATION)?.get(skill.author_pubkey.as_slice())?.is_none() {
                set_reputation(tx, &skill.author_pubkey, DEFAULT_REPUTATION)?;
            }
            write_skill(tx, skill, weights)?;
            stamp(tx, &keys::skill(&skill.skill_name), Some(postcard::to_allocvec(&(skill, weights))?))
        })
    }
}

fn anyhow_if(cond: bool, msg: &'static str) -> StoreResult<()> {
    if cond {
        Err(msg.into())
    } else {
        Ok(())
    }
}

/// Loads this node's signing key, creating and persisting one on first use.
fn identity(tx: &WriteTransaction) -> StoreResult<NodeIdentity> {
    let mut t = tx.open_table(IDENTITY)?;
    let existing = t.get("signing_key")?.map(|g| g.value().to_vec());
    match existing {
        Some(bytes) => Ok(NodeIdentity::from_bytes(bytes.as_slice().try_into()?)),
        None => {
            let id = NodeIdentity::generate();
            t.insert("signing_key", id.to_bytes().as_slice())?;
            Ok(id)
        }
    }
}

fn device_key(tx: &WriteTransaction) -> StoreResult<[u8; 32]> {
    Ok(identity(tx)?.author_pubkey())
}

fn read_clock(t: &impl ReadableTable<&'static str, &'static [u8]>) -> StoreResult<u64> {
    Ok(t.get(CLOCK_KEY)?.map(|g| g.value().try_into().map(u64::from_le_bytes)).transpose()?.unwrap_or(0))
}

/// Records a local write of replicated state (a no-op if the value did not change).
/// A stored ontology, if it decodes, is valid and has the name it is stored under.
fn decode_ontology(name: &str, bytes: &[u8]) -> Option<crate::owl::Ontology> {
    let o: crate::owl::Ontology = postcard::from_bytes(bytes).ok()?;
    (o.name == name && o.validate().is_ok()).then_some(o)
}

fn stamp(tx: &WriteTransaction, key: &str, value: Option<Vec<u8>>) -> StoreResult<()> {
    let mut t = tx.open_table(SYNC)?;
    let old = t.get(key)?.map(|g| g.value().to_vec());
    if old.map(|b| postcard::from_bytes::<Register>(&b)).transpose()?.is_some_and(|r| r.value == value) {
        return Ok(());
    }
    let device = device_key(tx)?;
    let mut ids = tx.open_table(IDENTITY)?;
    let clock = next_clock(read_clock(&ids)?);
    ids.insert(CLOCK_KEY, clock.to_le_bytes().as_slice())?;
    let register = Register { stamp: Stamp { clock, device }, value };
    t.insert(key, postcard::to_allocvec(&register)?.as_slice())?;
    Ok(())
}

fn set_reputation(tx: &WriteTransaction, pubkey: &[u8; 32], score: f32) -> StoreResult<()> {
    tx.open_table(REPUTATION)?.insert(pubkey.as_slice(), score)?;
    stamp(tx, &keys::reputation(pubkey), Some(postcard::to_allocvec(&score)?))
}

/// The devices a sync state lists as paired (this one included, once it is paired).
fn paired(state: &SyncState) -> impl Iterator<Item = [u8; 32]> + '_ {
    state
        .registers
        .iter()
        .filter(|(_, r)| r.value.is_some())
        .filter_map(|(k, _)| k.strip_prefix(keys::DEVICE).and_then(|hex| crypto::pubkey_from_hex(hex).ok()))
}

/// The episodic capacity this device keeps, if one was saved (see [`EpisodicMemory::set_capacity`]).
fn stored_capacity(t: &impl ReadableTable<&'static str, &'static [u8]>) -> StoreResult<Option<usize>> {
    Ok(t.get("episodic-capacity")?.map(|g| postcard::from_bytes::<u64>(g.value())).transpose()?.map(|n| n as usize))
}

fn read_memories(tx: &WriteTransaction) -> StoreResult<(EpisodicMemory, SemanticMemory)> {
    memories_in(&tx.open_table(MEMORIES)?)
}

/// The two long-term memories in the `memories` table, as either kind of transaction opens it.
fn memories_in(t: &impl ReadableTable<&'static str, &'static [u8]>) -> StoreResult<(EpisodicMemory, SemanticMemory)> {
    let mut episodic: EpisodicMemory =
        t.get("episodic")?.map(|g| postcard::from_bytes(g.value())).transpose()?.unwrap_or_default();
    if let Some(n) = stored_capacity(t)? {
        episodic.set_capacity(n);
    }
    let semantic = read_semantic(t)?;
    Ok((episodic, semantic.unwrap_or_default()))
}

/// Every register in the `sync` table, as either kind of transaction opens it.
fn registers_in(
    t: &impl ReadableTable<&'static str, &'static [u8]>,
) -> StoreResult<std::collections::BTreeMap<String, Register>> {
    let mut registers = std::collections::BTreeMap::new();
    for row in t.iter()? {
        let (k, v) = row?;
        registers.insert(k.value().to_string(), postcard::from_bytes(v.value())?);
    }
    Ok(registers)
}

fn write_memories(tx: &WriteTransaction, episodic: &EpisodicMemory, semantic: &SemanticMemory) -> StoreResult<()> {
    let mut t = tx.open_table(MEMORIES)?;
    t.insert("episodic-capacity", postcard::to_allocvec(&(episodic.capacity() as u64))?.as_slice())?;
    t.insert("episodic", postcard::to_allocvec(episodic)?.as_slice())?;
    t.insert(SEMANTIC_KEY, postcard::to_allocvec(semantic)?.as_slice())?;
    t.remove(LEGACY_SEMANTIC_KEY)?;
    Ok(())
}

/// Where the world model's memory is stored (see [`crate::world::WorldMemory`]).
const WORLD_KEY: &str = "world";

/// The stored world model memory, if there is one and it is valid (an invalid one reads as none).
fn read_world(t: &impl ReadableTable<&'static str, &'static [u8]>) -> StoreResult<Option<crate::world::WorldMemory>> {
    let world = t.get(WORLD_KEY)?.and_then(|g| postcard::from_bytes::<crate::world::WorldMemory>(g.value()).ok());
    Ok(world.filter(|w| w.is_valid()))
}

/// Where the semantic memory is stored, with its per-replica tallies.
const SEMANTIC_KEY: &str = "semantic-v2";
/// Where it was stored before (see [`SemanticMemory::decode_legacy`]).
const LEGACY_SEMANTIC_KEY: &str = "semantic";

/// The stored semantic memory, in its current format or the one before per-replica tallies.
fn read_semantic(t: &impl ReadableTable<&'static str, &'static [u8]>) -> StoreResult<Option<SemanticMemory>> {
    if let Some(g) = t.get(SEMANTIC_KEY)? {
        return Ok(Some(postcard::from_bytes(g.value())?));
    }
    let legacy = t.get(LEGACY_SEMANTIC_KEY)?.map(|g| g.value().to_vec());
    match legacy {
        Some(bytes) => Ok(Some(SemanticMemory::decode_legacy(&bytes).ok_or("unreadable stored semantic memory")?)),
        None => Ok(None),
    }
}

fn read_sync_state(tx: &WriteTransaction) -> StoreResult<SyncState> {
    let (episodic, semantic) = read_memories(tx)?;
    let registers = registers_in(&tx.open_table(SYNC)?)?;
    Ok(SyncState { episodic, semantic, registers })
}

/// Writes a register won from a paired device into the table it mirrors. `own` lists the
/// user's devices, whose reputation stays 1.0 whatever a register says.
fn apply_register(tx: &WriteTransaction, key: &str, value: Option<&[u8]>, own: &[[u8; 32]]) -> StoreResult<()> {
    if let Some(hex) = key.strip_prefix(keys::REPUTATION) {
        let (Ok(pk), Some(v)) = (crypto::pubkey_from_hex(hex), value) else { return Ok(()) };
        if !own.contains(&pk) {
            tx.open_table(REPUTATION)?.insert(pk.as_slice(), postcard::from_bytes::<f32>(v)?.clamp(0.0, 1.0))?;
        }
    } else if let Some(name) = key.strip_prefix(keys::SKILL) {
        match value.map(postcard::from_bytes::<(Skill, Vec<f32>)>).transpose()? {
            // Validated again (signature, bounds) before anything compiles it. A skill's name
            // stays with its author: it replaces a stored skill of that name only if the same
            // author signed both, or the stored one was signed by one of the user's devices.
            Some((skill, w)) if skill.skill_name == name && skill.validate().is_ok() => {
                let held = stored_author(tx, name)?;
                if held.is_none_or(|a| a == skill.author_pubkey || own.contains(&a)) {
                    write_skill(tx, &skill, &w)?;
                }
            }
            Some(_) => {}
            None => _ = remove_skill(tx, name)?,
        }
    } else if let Some(hex) = key.strip_prefix(keys::PROOF) {
        // Checked whenever it is read (see `FactorStore::proof_of`).
        let nonce = value.and_then(|v| postcard::from_bytes::<u64>(v).ok());
        if let (Ok(pk), Some(nonce)) = (crypto::pubkey_from_hex(hex), nonce) {
            tx.open_table(PROOFS)?.insert(pk.as_slice(), nonce)?;
        }
    } else if let Some(name) = key.strip_prefix(keys::PREDICATE) {
        if let Some(v) = value {
            let p: PredicateSchema = postcard::from_bytes(v)?;
            if p.name == name {
                tx.open_table(PREDICATES)?.insert(name, v)?;
            }
        }
    } else if let Some(action) = key.strip_prefix(keys::MODEL) {
        // Validated before it reaches the stored models (and, through them, the graph).
        let model = value.and_then(ActionModel::decode);
        if let Some(model) = model.filter(|m| m.is_valid() && !action.is_empty()) {
            let mut t = tx.open_table(MEMORIES)?;
            let stored = t.get("models")?.map(|g| LearnedModels::decode(g.value())).transpose()?;
            let mut models = stored.unwrap_or_default();
            models.set_action_model(action, model);
            t.insert("models", postcard::to_allocvec(&models)?.as_slice())?;
        }
    } else if let Some(pair) = key.strip_prefix(keys::PERCEPTION) {
        let table = value.and_then(|v| postcard::from_bytes::<Vec<f32>>(v).ok());
        if let (Some((obs, state)), Some(table)) = (keys::perception_pair(pair), table) {
            if graph_memory::perception_is_valid(&table) {
                let mut t = tx.open_table(MEMORIES)?;
                let stored = t.get("models")?.map(|g| LearnedModels::decode(g.value())).transpose()?;
                let mut models = stored.unwrap_or_default();
                if models.perceptions.len() < graph_memory::MAX_PERCEPTION_MODELS
                    || models.perceptions.contains_key(&(obs.clone(), state.clone()))
                {
                    models.perceptions.insert((obs, state), table);
                    t.insert("models", postcard::to_allocvec(&models)?.as_slice())?;
                }
            }
        }
    } else if let Some(slot) = key.strip_prefix(keys::FUNCTION) {
        let function = value.and_then(|v| postcard::from_bytes::<crate::Function>(v).ok());
        if let (Some(slot), Some(function)) = (keys::function_slot(slot), function) {
            if parametric::function_is_valid(&function) {
                let mut t = tx.open_table(MEMORIES)?;
                let stored = t.get("models")?.map(|g| LearnedModels::decode(g.value())).transpose()?;
                let mut models = stored.unwrap_or_default();
                if models.functions.len() < parametric::MAX_LEARNED_FUNCTIONS || models.functions.contains_key(&slot) {
                    models.functions.insert(slot, function);
                    t.insert("models", postcard::to_allocvec(&models)?.as_slice())?;
                }
            }
        }
    } else if key.starts_with(keys::WORLD_LAW) {
        // Kept with the world model's memory, if it reads as a law (and is the law its key names).
        let law = value.and_then(|v| std::str::from_utf8(v).ok()).filter(|l| keys::world_law(l) == key);
        if let Some(law) = law {
            let mut t = tx.open_table(MEMORIES)?;
            let mut world = read_world(&t)?.unwrap_or_default();
            if !world.laws.iter().any(|l| l == law) {
                world.laws.push(law.to_string());
                if world.is_valid() {
                    t.insert(WORLD_KEY, postcard::to_allocvec(&world)?.as_slice())?;
                }
            }
        }
    } else if let Some(effect) = key.strip_prefix(keys::WORLD_PROCESS).and_then(keys::world_process_effect) {
        let learning = value.and_then(|v| postcard::from_bytes::<crate::world::ProcessLearning>(v).ok());
        if let Some(learning) = learning {
            let mut t = tx.open_table(MEMORIES)?;
            let mut world = read_world(&t)?.unwrap_or_default();
            world.processes.insert(effect, learning);
            if world.is_valid() {
                t.insert(WORLD_KEY, postcard::to_allocvec(&world)?.as_slice())?;
            }
        }
    } else if let Some(hex) = key.strip_prefix(keys::DEVICE) {
        if let (Ok(pk), Some(_)) = (crypto::pubkey_from_hex(hex), value) {
            tx.open_table(REPUTATION)?.insert(pk.as_slice(), 1.0)?;
        }
    }
    Ok(())
}

/// v1 skills keep their original row encoding; v2 skills live in their own table.
fn write_skill(tx: &WriteTransaction, skill: &Skill, weights: &[f32]) -> StoreResult<()> {
    let (bytes, own, other) = match skill.as_v1() {
        Some(v1) => (postcard::to_allocvec(&(v1, weights))?, SKILLS, SKILLS_V2),
        None => (postcard::to_allocvec(&(skill, weights))?, SKILLS_V2, SKILLS),
    };
    tx.open_table(other)?.remove(skill.skill_name.as_str())?;
    tx.open_table(own)?.insert(skill.skill_name.as_str(), bytes.as_slice())?;
    Ok(())
}

/// The author of the stored skill `name`, if there is one.
fn stored_author(tx: &WriteTransaction, name: &str) -> StoreResult<Option<[u8; 32]>> {
    if let Some(g) = tx.open_table(SKILLS)?.get(name)? {
        return Ok(Some(decode_skill(g.value(), 1)?.0.author_pubkey));
    }
    let row = tx.open_table(SKILLS_V2)?.get(name)?.map(|g| g.value().to_vec());
    Ok(row.map(|b| decode_skill(&b, 2)).transpose()?.map(|(s, _)| s.author_pubkey))
}

/// Restricts the store's file to its owner (Unix): it holds this device's secret key.
fn restrict_to_owner(path: &Path) -> StoreResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Once, when a store from before keys needed admission is first opened: every author of a
/// stored skill (kept because it was trusted then) is admitted at [`DEFAULT_REPUTATION`], so
/// upgrading does not quarantine skills the user already has. Local only: each device does it.
fn admit_stored_authors(tx: &WriteTransaction) -> StoreResult<()> {
    let mut ids = tx.open_table(IDENTITY)?;
    if ids.get(ADMITTED_KEY)?.is_some() {
        return Ok(());
    }
    ids.insert(ADMITTED_KEY, [1u8].as_slice())?;
    drop(ids);
    let mut authors = Vec::new();
    for (table, format) in [(SKILLS, 1), (SKILLS_V2, 2)] {
        for row in tx.open_table(table)?.iter()? {
            if let Ok((skill, _)) = decode_skill(row?.1.value(), format) {
                authors.push(skill.author_pubkey);
            }
        }
    }
    let mut reputation = tx.open_table(REPUTATION)?;
    for a in authors {
        if reputation.get(a.as_slice())?.is_none() {
            reputation.insert(a.as_slice(), DEFAULT_REPUTATION)?;
        }
    }
    Ok(())
}

fn remove_skill(tx: &WriteTransaction, skill_name: &str) -> StoreResult<bool> {
    let v1 = tx.open_table(SKILLS)?.remove(skill_name)?.is_some();
    Ok(tx.open_table(SKILLS_V2)?.remove(skill_name)?.is_some() || v1)
}

fn decode_skill(bytes: &[u8], format: u8) -> StoreResult<(Skill, Vec<f32>)> {
    Ok(if format == 1 {
        let (v1, w): (crate::SkillPackage, Vec<f32>) = postcard::from_bytes(bytes)?;
        (v1.into(), w)
    } else {
        postcard::from_bytes(bytes)?
    })
}
