//! Long-term memories: episodic (what happened, when) and semantic (what kinds of things
//! there are). Both are learned from working memory. These stores are what is persisted and
//! synced; in the decision cycle they are compiled into the factor graph and recalled by
//! message passing (see [`crate::graph_memory`]). The `recall` methods here are the same
//! Bayesian partial matching, run directly on the store.

use serde::{Deserialize, Serialize};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, VecDeque};

/// Episodes kept before the oldest is forgotten.
pub const EPISODIC_CAPACITY: usize = 1024;
/// Chance that a stored value is misremembered (keeps partial matches alive).
pub(crate) const NOISE: f32 = 0.05;
/// Prior weight of a new concept in unsupervised category learning (the rational model's
/// coupling: larger makes new concepts likelier).
pub const NEW_CONCEPT: f32 = 1.0;
/// Per-cycle decay of the recency prior.
pub(crate) const RECENCY: f32 = 0.01;

/// One decision cycle as the agent lived it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Episode {
    pub time: u64,
    pub goals: Vec<String>,
    /// Working-memory values (evidence and perceived values) during the cycle.
    pub state: Vec<(String, usize)>,
    pub action: Option<String>,
    /// Reward given for this cycle's decision (0 until feedback arrives).
    pub reward: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeRecall {
    pub episode: Episode,
    /// Posterior of the best match among all stored episodes.
    pub confidence: f32,
}

/// Episodes are timestamped with a Lamport clock, so replicas of one memory on several of the
/// user's devices can be merged (see [`merge`](Self::merge)) and still order sensibly.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodicMemory {
    pub episodes: VecDeque<Episode>,
    clock: u64,
    /// Identity of the episode this replica recorded last (not persisted), so feedback never
    /// lands on an episode merged in from another device.
    #[serde(skip)]
    last: Option<Vec<u8>>,
    /// Episodes this replica keeps (a device setting, not part of the memory: see
    /// [`set_capacity`](Self::set_capacity)).
    #[serde(skip, default = "default_capacity")]
    capacity: usize,
}

fn default_capacity() -> usize {
    EPISODIC_CAPACITY
}

impl Default for EpisodicMemory {
    fn default() -> Self {
        Self { episodes: VecDeque::new(), clock: 0, last: None, capacity: EPISODIC_CAPACITY }
    }
}

/// Most episodes any replica may keep.
pub const MAX_EPISODIC_CAPACITY: usize = 1 << 20;
/// Latest Lamport time an episode from another replica may carry: far past any real history,
/// far enough from `u64::MAX` that the clock never overflows.
pub const MAX_EPISODE_TIME: u64 = 1 << 48;

/// A deliberate episodic query, as Soar's epmem commands: a cue of values the episode should
/// hold, values it should not (Soar's negative query), the goals it served, and bounds on when
/// it happened (`before` and `after` are exclusive Lamport times).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EpisodeQuery {
    pub goals: Vec<String>,
    pub cue: Vec<(String, usize)>,
    pub exclude: Vec<(String, usize)>,
    /// Only episodes whose action was this one.
    pub action: Option<String>,
    /// Only rewarded (`Some(true)`) or unrewarded (`Some(false)`) episodes.
    pub rewarded: Option<bool>,
    pub before: Option<u64>,
    pub after: Option<u64>,
}

impl EpisodeQuery {
    pub fn cue(cue: &[(&str, usize)]) -> Self {
        Self { cue: cue.iter().map(|(n, x)| (n.to_string(), *x)).collect(), ..Self::default() }
    }

    pub fn excluding(mut self, name: &str, value: usize) -> Self {
        self.exclude.push((name.into(), value));
        self
    }

    pub fn with_goal(mut self, goal: &str) -> Self {
        self.goals.push(goal.into());
        self
    }

    pub fn with_action(mut self, action: &str) -> Self {
        self.action = Some(action.into());
        self
    }

    pub fn before(mut self, time: u64) -> Self {
        self.before = Some(time);
        self
    }

    pub fn after(mut self, time: u64) -> Self {
        self.after = Some(time);
        self
    }

    /// Whether `e` passes the query's hard constraints (time, action, reward).
    pub fn admits(&self, e: &Episode) -> bool {
        self.before.is_none_or(|t| e.time < t)
            && self.after.is_none_or(|t| e.time > t)
            && self.action.as_ref().is_none_or(|a| e.action.as_ref() == Some(a))
            && self.rewarded.is_none_or(|r| (e.reward > 0.0) == r)
    }
}

impl PartialEq for EpisodicMemory {
    fn eq(&self, other: &Self) -> bool {
        self.episodes == other.episodes && self.clock == other.clock
    }
}

/// What makes two episodes the same one: everything but the (later attached) reward.
fn identity(e: &Episode) -> Vec<u8> {
    postcard::to_allocvec(&(e.time, &e.goals, &e.state, &e.action)).expect("in-memory encoding cannot fail")
}

/// Between two copies of one episode, the rewarded one (then the larger reward) wins.
fn preferred(a: Episode, b: Episode) -> Episode {
    let rewarded = |e: &Episode| e.reward != 0.0;
    match rewarded(&a).cmp(&rewarded(&b)).then(a.reward.total_cmp(&b.reward)) {
        std::cmp::Ordering::Less => b,
        _ => a,
    }
}

impl EpisodicMemory {
    /// Episodes this replica keeps before the oldest is forgotten.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Keeps up to `n` episodes (at least 1, at most [`MAX_EPISODIC_CAPACITY`]): an always-on
    /// device such as a NAS can keep the whole history while a phone keeps the newest. It is a
    /// setting of this replica: a merge keeps the newest `capacity` of the union, so replicas
    /// with the same capacity converge. Lowering it forgets the oldest episodes at once.
    pub fn set_capacity(&mut self, n: usize) {
        self.capacity = n.clamp(1, MAX_EPISODIC_CAPACITY);
        while self.episodes.len() > self.capacity {
            self.episodes.pop_front();
        }
    }

    pub fn record(&mut self, goals: Vec<String>, state: Vec<(String, usize)>, action: Option<String>) {
        while self.episodes.len() >= self.capacity.max(1) {
            self.episodes.pop_front();
        }
        // After every episode kept, so the episodes stay in time order (`at` searches them).
        self.clock = self.clock.max(self.episodes.back().map_or(0, |e| e.time)) + 1;
        let episode = Episode { time: self.clock, goals, state, action, reward: 0.0 };
        self.last = Some(identity(&episode));
        self.episodes.push_back(episode);
    }

    /// How often `action` worked and failed, by the rewards its episodes carry: (worked, failed).
    pub fn outcomes(&self, action: &str) -> (usize, usize) {
        let mine = self.episodes.iter().filter(|e| e.action.as_deref() == Some(action));
        mine.fold((0, 0), |(w, f), e| (w + usize::from(e.reward > 0.0), f + usize::from(e.reward < 0.0)))
    }

    /// Attaches feedback to the episode this replica recorded last (after a restart: the newest).
    pub fn reward_last(&mut self, reward: f32) {
        let e = match &self.last {
            Some(id) => self.episodes.iter_mut().rev().find(|e| identity(e) == *id),
            None => self.episodes.back_mut(),
        };
        if let Some(e) = e {
            e.reward = reward;
        }
    }

    /// CRDT join with another replica: the union of both, newest [`capacity`](Self::capacity) kept.
    /// Commutative, associative and idempotent, so devices converge in any sync order.
    /// Returns whether `self` changed.
    pub fn merge(&mut self, other: &EpisodicMemory) -> bool {
        let mut all: BTreeMap<(u64, Vec<u8>), Episode> = BTreeMap::new();
        for e in self.episodes.iter().chain(&other.episodes).cloned() {
            match all.entry((e.time, identity(&e))) {
                Entry::Vacant(v) => _ = v.insert(e),
                Entry::Occupied(mut o) => {
                    let old = o.get().clone();
                    o.insert(preferred(old, e));
                }
            }
        }
        let skip = all.len().saturating_sub(self.capacity.max(1));
        // The Lamport clock never runs behind a time it has seen, the episodes' own included
        // (a replica whose clock lags its episodes would stamp its next one out of order).
        let newest = all.keys().next_back().map_or(0, |k| k.0);
        let episodes: VecDeque<Episode> = all.into_values().skip(skip).collect();
        let clock = self.clock.max(other.clock).max(newest);
        let changed = episodes != self.episodes || clock != self.clock;
        self.episodes = episodes;
        self.clock = clock;
        changed
    }

    /// A part of a replica as delta sync sends it: `episodes` (oldest first) at Lamport time
    /// `clock`, with room for every episode so joining parts never drops one.
    pub fn part(episodes: VecDeque<Episode>, clock: u64) -> Self {
        let newest = episodes.iter().map(|e| e.time).max().unwrap_or(0);
        Self { episodes, clock: clock.max(newest), last: None, capacity: MAX_EPISODIC_CAPACITY }
    }

    /// This replica's Lamport clock.
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// Drops episodes stamped after `max` and keeps the clock at or below it (a replica's
    /// times are checked before they are merged).
    pub fn limit_times(&mut self, max: u64) {
        self.episodes.retain(|e| e.time <= max);
        self.clock = self.clock.min(max);
    }

    /// The episode recorded at Lamport time `time`.
    pub fn at(&self, time: u64) -> Option<&Episode> {
        let i = self.episodes.binary_search_by_key(&time, |e| e.time).ok()?;
        self.episodes.get(i)
    }

    /// The episode right after the one at `time` (Soar's `next`), if it is still kept.
    pub fn next(&self, time: u64) -> Option<&Episode> {
        let i = self.episodes.partition_point(|e| e.time <= time);
        self.episodes.get(i)
    }

    /// The episode right before the one at `time` (Soar's `previous`).
    pub fn previous(&self, time: u64) -> Option<&Episode> {
        let i = self.episodes.partition_point(|e| e.time < time);
        i.checked_sub(1).and_then(|i| self.episodes.get(i))
    }

    /// The episodes from `from` to `to` (inclusive), oldest first.
    pub fn between(&self, from: u64, to: u64) -> impl Iterator<Item = &Episode> {
        self.episodes.iter().filter(move |e| (from..=to).contains(&e.time))
    }

    /// The episode that best answers a deliberate query: the cue's values matched and its
    /// excluded values absent, under its constraints, with recency as the prior. The same
    /// Bayesian partial matching as [`recall`](Self::recall), with each excluded value an
    /// episode holds counting as a mismatch.
    pub fn query(&self, q: &EpisodeQuery) -> Option<EpisodeRecall> {
        let exclusion = |e: &Episode| {
            q.exclude
                .iter()
                .map(|(n, x)| {
                    let held = e.state.iter().any(|(m, y)| m == n && y == x);
                    ln_f64(if held { NOISE } else { 1.0 - NOISE })
                })
                .sum::<f64>()
        };
        self.score(&q.goals, &q.cue, |e| q.admits(e).then(|| exclusion(e)))
    }

    /// The episode that best explains `cue` (goals plus values), with recency as the prior.
    /// `filter` restricts which episodes may be recalled.
    pub fn recall(
        &self,
        goals: &[String],
        cue: &[(String, usize)],
        filter: impl Fn(&Episode) -> bool,
    ) -> Option<EpisodeRecall> {
        self.score(goals, cue, |e| filter(e).then_some(0.0))
    }

    /// Recall with a per-episode log weight (`None` rules an episode out).
    ///
    /// Every episode's posterior is scored in log space, in `f64`: the log of its weight, of
    /// each goal and cue value's match (`1 − NOISE`, `NOISE` or ½) and of the recency prior
    /// `−RECENCY · age`. In linear `f32` the prior alone reached exactly 0 past about 10,400
    /// cycles (and 35 mismatches did too), so older episodes could never be recalled, however
    /// well they matched; in log space every one of [`MAX_EPISODIC_CAPACITY`] episodes keeps a
    /// finite score. The confidence is the best posterior over the sum of all of them
    /// (log-sum-exp), and the most recent episode wins ties.
    fn score(
        &self,
        goals: &[String],
        cue: &[(String, usize)],
        log_weight: impl Fn(&Episode) -> Option<f64>,
    ) -> Option<EpisodeRecall> {
        let (hit, miss, unknown) = (ln_f64(1.0 - NOISE), ln_f64(NOISE), 0.5f64.ln());
        let scores: Vec<f64> = self
            .episodes
            .iter()
            .map(|e| {
                let Some(w) = log_weight(e).filter(|w| !w.is_nan()) else { return f64::NEG_INFINITY };
                let age = self.clock.saturating_sub(e.time) as f64;
                let goal_match: f64 = goals.iter().map(|g| if e.goals.contains(g) { hit } else { miss }).sum();
                let value_match: f64 = cue
                    .iter()
                    .map(|(n, x)| match e.state.iter().find(|(m, _)| m == n) {
                        Some((_, y)) if y == x => hit,
                        Some(_) => miss,
                        None => unknown,
                    })
                    .sum();
                w + goal_match + value_match - RECENCY as f64 * age
            })
            .collect();
        // Oldest first, so `max_by` (which keeps the last of equal maxima) prefers the newest.
        let (i, &best) = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        if !best.is_finite() {
            return None;
        }
        let total: f64 = scores.iter().map(|s| (s - best).exp()).sum();
        Some(EpisodeRecall { episode: self.episodes[i].clone(), confidence: (1.0 / total) as f32 })
    }
}

/// `ln p` in `f64`.
fn ln_f64(p: f32) -> f64 {
    (p as f64).ln()
}

/// A tally of the objects learned as one concept: how many, and how many had each value of
/// each feature. One replica's tally keeps `Σ_v features[f][v] ≤ count` for every feature,
/// because each object adds 1 to the count and at most 1 to each feature.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Concept {
    count: f32,
    /// feature -> count of each value
    features: BTreeMap<String, Vec<f32>>,
}

impl Concept {
    /// Adds `other`'s counts to these.
    fn add(&mut self, other: &Concept) {
        self.count += other.count;
        for (f, counts) in &other.features {
            let own = self.features.entry(f.clone()).or_default();
            if own.len() < counts.len() {
                own.resize(counts.len(), 0.0);
            }
            own.iter_mut().zip(counts).for_each(|(a, b)| *a += b);
        }
    }

    /// A total order on one replica's tallies of a concept: a later state of a replica has
    /// learned more objects, so the larger count is the newer tally; ties (a replica's state
    /// copied to two devices that then learned apart) are broken on the feature counts, so
    /// the join stays commutative.
    fn order(&self, other: &Concept) -> std::cmp::Ordering {
        let flat = |c: &Concept| -> Vec<(String, Vec<f32>)> { c.features.clone().into_iter().collect() };
        self.count.total_cmp(&other.count).then_with(|| {
            let (a, b) = (flat(self), flat(other));
            for ((fa, va), (fb, vb)) in a.iter().zip(&b) {
                let o = fa.cmp(fb).then_with(|| {
                    va.iter()
                        .zip(vb)
                        .map(|(x, y)| x.total_cmp(y))
                        .find(|o| o.is_ne())
                        .unwrap_or_else(|| va.len().cmp(&vb.len()))
                });
                if o.is_ne() {
                    return o;
                }
            }
            a.len().cmp(&b.len())
        })
    }

    /// Whether a tally received from elsewhere is one a replica could have learned: finite,
    /// non-negative counts and no feature counted more often than the concept.
    fn is_consistent(&self) -> bool {
        let ok = |x: f32| x.is_finite() && x >= 0.0;
        ok(self.count)
            && self
                .features
                .values()
                .all(|v| v.iter().all(|&x| ok(x)) && v.iter().sum::<f32>() <= self.count * (1.0 + 1e-6) + 1e-6)
    }
}

/// Identifies one replica of a semantic memory (see [`SemanticMemory::merge`]).
pub type ReplicaId = [u8; 16];

/// Replica under which a memory stored before per-replica tallies existed is kept.
const LEGACY_REPLICA: ReplicaId = [0; 16];

#[derive(Clone, Debug, PartialEq)]
pub struct SemanticRecall {
    /// Posterior over categories, most likely first.
    pub categories: Vec<(String, f32)>,
    /// Feature not in the cue -> predicted distribution over its values.
    pub predicted: Vec<(String, Vec<f32>)>,
}

/// A naive-Bayes concept memory: category -> independent feature distributions.
///
/// It is a state-based CRDT, a grow-only counter per replica: every replica (device) keeps its
/// own tally of each concept, which only grows, and the memory's counts are the sums of the
/// replicas' tallies. A merge keeps, per replica and concept, the larger of the two tallies
/// (the later state of that replica), so it is commutative, associative and idempotent;
/// re-syncing never double-counts, and objects learned on two devices while they were apart
/// are all counted. A concept's count and its feature counts always come from the same tallies,
/// so `Σ_v N(c, f, v) ≤ N(c)` holds after any merge and every feature likelihood sums to at most
/// one. (Taking the larger of each count independently, as this memory once did, let feature
/// counts from one device outgrow a concept count from another.)
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(from = "SemanticRepr", into = "SemanticRepr")]
pub struct SemanticMemory {
    /// Each replica's own tallies: the replicated state.
    tallies: BTreeMap<ReplicaId, BTreeMap<String, Concept>>,
    /// Domain size of every feature seen.
    domains: BTreeMap<String, usize>,
    /// The replica that learns here.
    replica: ReplicaId,
    /// The sum of every replica's tallies, per concept (derived from `tallies`).
    concepts: BTreeMap<String, Concept>,
}

/// What a [`SemanticMemory`] is stored and synced as (the sums are derived again on load).
#[derive(Clone, Serialize, Deserialize)]
struct SemanticRepr {
    tallies: BTreeMap<ReplicaId, BTreeMap<String, Concept>>,
    domains: BTreeMap<String, usize>,
    replica: ReplicaId,
}

impl From<SemanticRepr> for SemanticMemory {
    fn from(r: SemanticRepr) -> Self {
        let mut m = SemanticMemory {
            tallies: BTreeMap::new(),
            domains: r.domains,
            replica: r.replica,
            concepts: BTreeMap::new(),
        };
        // A tally no replica could have learned is left out.
        for (replica, concepts) in r.tallies {
            let kept: BTreeMap<String, Concept> = concepts.into_iter().filter(|(_, c)| c.is_consistent()).collect();
            if !kept.is_empty() {
                m.tallies.insert(replica, kept);
            }
        }
        m.recount();
        m
    }
}

impl From<SemanticMemory> for SemanticRepr {
    fn from(m: SemanticMemory) -> Self {
        SemanticRepr { tallies: m.tallies, domains: m.domains, replica: m.replica }
    }
}

/// A semantic memory as stored before per-replica tallies (see [`SemanticMemory::decode`]).
#[derive(Deserialize)]
struct SemanticV1 {
    concepts: BTreeMap<String, Concept>,
    domains: BTreeMap<String, usize>,
}

impl Default for SemanticMemory {
    /// An empty memory, learning as a new replica.
    fn default() -> Self {
        SemanticMemory {
            tallies: BTreeMap::new(),
            domains: BTreeMap::new(),
            replica: rand::random(),
            concepts: BTreeMap::new(),
        }
    }
}

/// Two memories are equal when they know the same: the same tallies and domains, whichever
/// replica each learns as.
impl PartialEq for SemanticMemory {
    fn eq(&self, other: &Self) -> bool {
        self.tallies == other.tallies && self.domains == other.domains
    }
}

impl SemanticMemory {
    /// A memory stored in the format before per-replica tallies (`{concepts, domains}`),
    /// read as one legacy replica's tallies. A concept whose feature counts outgrew its count
    /// (which the old merge allowed) gets the count of its most counted feature, so every
    /// likelihood sums to at most one.
    pub fn decode_legacy(bytes: &[u8]) -> Option<SemanticMemory> {
        let old: SemanticV1 = postcard::from_bytes(bytes).ok()?;
        let concepts: BTreeMap<String, Concept> = old
            .concepts
            .into_iter()
            .map(|(name, mut c)| {
                let most = c.features.values().map(|v| v.iter().sum::<f32>()).fold(0.0f32, f32::max);
                c.count = c.count.max(most);
                (name, c)
            })
            .filter(|(_, c)| c.is_consistent())
            .collect();
        let mut m = SemanticMemory { domains: old.domains, ..SemanticMemory::default() };
        if !concepts.is_empty() {
            m.tallies.insert(LEGACY_REPLICA, concepts);
        }
        m.recount();
        Some(m)
    }

    /// The replica this memory learns as.
    pub fn replica(&self) -> ReplicaId {
        self.replica
    }

    /// Sums every replica's tallies into the per-concept counts.
    fn recount(&mut self) {
        self.concepts.clear();
        for concepts in self.tallies.values() {
            for (name, c) in concepts {
                self.concepts.entry(name.clone()).or_default().add(c);
            }
        }
    }

    /// Learns one observed object of `category`. A feature listed twice counts once (its
    /// first value), so the object adds at most 1 to each feature.
    pub fn learn(&mut self, category: &str, features: &[(String, usize)]) {
        let mut seen = std::collections::BTreeSet::new();
        let features: Vec<&(String, usize)> = features.iter().filter(|(f, _)| seen.insert(f.as_str())).collect();
        for (f, x) in &features {
            let d = self.domains.entry(f.clone()).or_insert(0);
            *d = (*d).max(x + 1).max(2);
        }
        let mut one = Concept { count: 1.0, features: BTreeMap::new() };
        for (f, x) in features {
            let mut counts = vec![0.0; x + 1];
            counts[*x] = 1.0;
            one.features.insert(f.clone(), counts);
        }
        self.tallies.entry(self.replica).or_default().entry(category.into()).or_default().add(&one);
        self.concepts.entry(category.into()).or_default().add(&one);
    }

    /// Unsupervised category learning, as Sigma's and Anderson's rational model of
    /// categorization: the object joins the existing concept that best explains it (a prior
    /// proportional to each concept's size times the likelihood of its features), or starts a
    /// new concept when that is likelier (prior [`NEW_CONCEPT`], uniform likelihood). A new
    /// concept is named after its first object (`concept-<hash>`), so devices that discover the
    /// same concept from the same object agree on its name. Returns the concept learned.
    pub fn discover(&mut self, features: &[(String, usize)]) -> String {
        let d = |f: &str, x: usize| self.domains.get(f).copied().unwrap_or(2).max(x + 1).max(2) as f32;
        let fresh: f32 = features.iter().fold(NEW_CONCEPT, |p, (f, x)| p / d(f, *x));
        let best = self
            .concepts
            .iter()
            .map(|(name, c)| (name.clone(), features.iter().fold(c.count, |p, (f, x)| p * self.likelihood(c, f, *x))))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        let name = match best {
            Some((name, p)) if p >= fresh => name,
            _ => {
                let mut sorted = features.to_vec();
                sorted.sort();
                let key = postcard::to_allocvec(&sorted).expect("in-memory encoding cannot fail");
                format!("concept-{}", &blake3::hash(&key).to_hex()[..8])
            }
        };
        self.learn(&name, features);
        name
    }

    /// CRDT join with another replica's state (see the type's docs): per replica and concept,
    /// the larger tally; per feature, the larger domain. A tally that no replica could have
    /// learned (negative, non-finite, or with a feature counted more often than its concept)
    /// is ignored. Returns whether `self` changed.
    pub fn merge(&mut self, other: &SemanticMemory) -> bool {
        let mut changed = false;
        for (replica, theirs) in &other.tallies {
            for (name, tally) in theirs.iter().filter(|(_, c)| c.is_consistent()) {
                let mine = self.tallies.entry(*replica).or_default();
                match mine.get(name) {
                    Some(own) if own.order(tally).is_ge() => {}
                    _ => {
                        mine.insert(name.clone(), tally.clone());
                        changed = true;
                    }
                }
            }
        }
        for (f, d) in &other.domains {
            let own = self.domains.entry(f.clone()).or_insert(0);
            if *d > *own {
                *own = *d;
                changed = true;
            }
        }
        if changed {
            self.recount();
        }
        changed
    }

    /// This memory split by concept into `n` parts (every replica's tallies of a concept go to
    /// the part its name's BLAKE3 hash picks), each with every feature domain, so merging every
    /// part equals merging the whole: delta sync compares and sends them separately. A part
    /// learns as no replica of its own (the legacy replica's id), so two devices that know the
    /// same encode equal parts the same, whichever replica each learns as.
    pub fn parts(&self, n: usize) -> Vec<SemanticMemory> {
        let n = n.max(1);
        let empty = SemanticMemory {
            tallies: BTreeMap::new(),
            domains: self.domains.clone(),
            replica: LEGACY_REPLICA,
            concepts: BTreeMap::new(),
        };
        let mut parts = vec![empty; n];
        for (replica, concepts) in &self.tallies {
            for (name, c) in concepts {
                let h = blake3::hash(name.as_bytes());
                let i = (u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes")) % n as u64) as usize;
                parts[i].tallies.entry(*replica).or_default().insert(name.clone(), c.clone());
            }
        }
        for part in &mut parts {
            part.recount();
        }
        parts
    }

    /// Every concept with its count.
    pub fn concepts(&self) -> Vec<(String, f32)> {
        self.concepts.iter().map(|(n, c)| (n.clone(), c.count)).collect()
    }

    /// Every feature seen.
    pub fn features(&self) -> Vec<String> {
        self.domains.keys().cloned().collect()
    }

    /// P(feature = x | concept) over a domain of `d` values, with add-one smoothing.
    pub fn likelihood_of(&self, concept: &str, feature: &str, x: usize, d: usize) -> f32 {
        let Some(c) = self.concepts.get(concept) else { return 1.0 / d as f32 };
        let seen = c.features.get(feature).and_then(|v| v.get(x)).copied().unwrap_or(0.0);
        (seen + 1.0) / (c.count + d as f32)
    }

    /// P(value | category) with add-one smoothing.
    fn likelihood(&self, c: &Concept, feature: &str, x: usize) -> f32 {
        let d = self.domains.get(feature).copied().unwrap_or(2).max(x + 1) as f32;
        let seen = c.features.get(feature).and_then(|v| v.get(x)).copied().unwrap_or(0.0);
        (seen + 1.0) / (c.count + d)
    }

    /// Classifies a partial cue and completes the features it lacks.
    pub fn recall(&self, cue: &[(String, usize)]) -> Option<SemanticRecall> {
        let total: f32 = self.concepts.values().map(|c| c.count).sum();
        if total == 0.0 {
            return None;
        }
        let mut post: Vec<(String, f32)> = self
            .concepts
            .iter()
            .map(|(name, c)| {
                let p = cue.iter().fold(c.count / total, |p, (f, x)| p * self.likelihood(c, f, *x));
                (name.clone(), p)
            })
            .collect();
        let z: f32 = post.iter().map(|p| p.1).sum();
        post.iter_mut().for_each(|p| p.1 /= z.max(f32::MIN_POSITIVE));
        post.sort_by(|a, b| b.1.total_cmp(&a.1));
        let predicted = self
            .domains
            .iter()
            .filter(|(f, _)| !cue.iter().any(|(g, _)| g == *f))
            .map(|(f, &d)| {
                let dist = (0..d)
                    .map(|x| post.iter().map(|(n, p)| p * self.likelihood(&self.concepts[n], f, x)).sum::<f32>())
                    .collect();
                (f.clone(), crate::normalize(dist))
            })
            .collect();
        Some(SemanticRecall { categories: post, predicted })
    }
}

impl crate::SigmaEngine {
    /// The deliberate episodic query `q` over the whole stored history (see
    /// [`EpisodicMemory::query`]).
    pub fn query_episodes(&self, q: &EpisodeQuery) -> Option<EpisodeRecall> {
        self.episodic.query(q)
    }

    /// The newest episode in which `action` was taken, and the one after it: "what did I do
    /// after the backup?".
    pub fn after_action(&self, action: &str) -> Option<(Episode, Option<Episode>)> {
        let done = self.episodic.episodes.iter().rev().find(|e| e.action.as_deref() == Some(action))?.clone();
        let next = self.episodic.next(done.time).cloned();
        Some((done, next))
    }
}
