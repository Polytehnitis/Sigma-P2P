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
        self.clock += 1;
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
        let episodes: VecDeque<Episode> = all.into_values().skip(skip).collect();
        let clock = self.clock.max(other.clock);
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
                .map(|(n, x)| if e.state.iter().any(|(m, y)| m == n && y == x) { NOISE } else { 1.0 - NOISE })
                .product::<f32>()
        };
        self.score(&q.goals, &q.cue, |e| if q.admits(e) { exclusion(e) } else { 0.0 })
    }

    /// The episode that best explains `cue` (goals plus values), with recency as the prior.
    /// `filter` restricts which episodes may be recalled.
    pub fn recall(
        &self,
        goals: &[String],
        cue: &[(String, usize)],
        filter: impl Fn(&Episode) -> bool,
    ) -> Option<EpisodeRecall> {
        self.score(goals, cue, |e| if filter(e) { 1.0 } else { 0.0 })
    }

    /// Recall with a per-episode `weight` (0 rules an episode out).
    fn score(
        &self,
        goals: &[String],
        cue: &[(String, usize)],
        weight: impl Fn(&Episode) -> f32,
    ) -> Option<EpisodeRecall> {
        let scores: Vec<f32> = self
            .episodes
            .iter()
            .map(|e| {
                let w = weight(e);
                if w <= 0.0 {
                    return 0.0;
                }
                let age = (self.clock - e.time) as f32;
                let goal_match = goals.iter().map(|g| if e.goals.contains(g) { 1.0 - NOISE } else { NOISE });
                let value_match = cue.iter().map(|(n, x)| match e.state.iter().find(|(m, _)| m == n) {
                    Some((_, y)) if y == x => 1.0 - NOISE,
                    Some(_) => NOISE,
                    None => 0.5,
                });
                w * goal_match.chain(value_match).product::<f32>() * (-RECENCY * age).exp()
            })
            .collect();
        let total: f32 = scores.iter().sum();
        // Most recent wins ties, so scan newest first.
        let (i, best) = scores.iter().enumerate().rev().max_by(|a, b| a.1.total_cmp(b.1))?;
        (*best > 0.0).then(|| EpisodeRecall { episode: self.episodes[i].clone(), confidence: best / total })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Concept {
    count: f32,
    /// feature -> count of each value
    features: BTreeMap<String, Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SemanticRecall {
    /// Posterior over categories, most likely first.
    pub categories: Vec<(String, f32)>,
    /// Feature not in the cue -> predicted distribution over its values.
    pub predicted: Vec<(String, Vec<f32>)>,
}

/// A naive-Bayes concept memory: category -> independent feature distributions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SemanticMemory {
    concepts: BTreeMap<String, Concept>,
    /// Domain size of every feature seen.
    domains: BTreeMap<String, usize>,
}

impl SemanticMemory {
    /// Learns one observed object of `category`.
    pub fn learn(&mut self, category: &str, features: &[(String, usize)]) {
        let c = self.concepts.entry(category.into()).or_default();
        c.count += 1.0;
        for (f, x) in features {
            let d = self.domains.entry(f.clone()).or_insert(0);
            *d = (*d).max(x + 1).max(2);
            let counts = c.features.entry(f.clone()).or_default();
            if counts.len() <= *x {
                counts.resize(x + 1, 0.0);
            }
            counts[*x] += 1.0;
        }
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

    /// CRDT join with another replica: every count becomes the larger of the two (a max-register
    /// per count). Re-syncing never double-counts; learning of the same concept on two devices
    /// while they are apart keeps the larger tally. Returns whether `self` changed.
    pub fn merge(&mut self, other: &SemanticMemory) -> bool {
        let before = self.clone();
        for (name, theirs) in &other.concepts {
            let mine = self.concepts.entry(name.clone()).or_default();
            mine.count = mine.count.max(theirs.count);
            for (f, counts) in &theirs.features {
                let own = mine.features.entry(f.clone()).or_default();
                if own.len() < counts.len() {
                    own.resize(counts.len(), 0.0);
                }
                own.iter_mut().zip(counts).for_each(|(a, b)| *a = a.max(*b));
            }
        }
        for (f, d) in &other.domains {
            let own = self.domains.entry(f.clone()).or_insert(0);
            *own = (*own).max(*d);
        }
        *self != before
    }

    /// This memory split by concept into `n` parts (a concept goes to the part its name's
    /// BLAKE3 hash picks), each with every feature domain, so merging every part equals
    /// merging the whole: delta sync compares and sends them separately.
    pub fn parts(&self, n: usize) -> Vec<SemanticMemory> {
        let n = n.max(1);
        let mut parts = vec![SemanticMemory { concepts: BTreeMap::new(), domains: self.domains.clone() }; n];
        for (name, c) in &self.concepts {
            let h = blake3::hash(name.as_bytes());
            let i = (u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes")) % n as u64) as usize;
            parts[i].concepts.insert(name.clone(), c.clone());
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
