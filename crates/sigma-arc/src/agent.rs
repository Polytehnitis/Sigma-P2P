//! The player: Sigma exploring a game it has never seen, as a graph of the states it has been in.
//!
//! Nothing tells Sigma what a game is about, what its actions do or what winning looks like. It
//! only sees frames, which actions are open, and when a level is completed or the game is lost.
//! So it plays the way a curious person does:
//!
//! * **A map of where it has been.** Every distinct frame (step counters masked, see
//!   [`Mask`]) is a state; every action taken from it is an edge to what followed. A state's
//!   untried actions are its frontier.
//! * **Try something new; if nothing is new here, go where something is.** In a state with
//!   untried actions, Sigma takes the most promising one. When every action here has been tried,
//!   it walks the shortest known path to the nearest state that still has an untried promising
//!   action. If none can be reached, it starts the level again.
//! * **What is worth trying is learned.** Clicks are aimed at objects (one per segment), never at
//!   pixels. How often clicking an object of a given color and size, or pressing a given key, has
//!   changed anything is counted across the whole game, so a player that learned in level 1 that
//!   gray walls do nothing does not click them in level 5. This is Sigma's action model, learned
//!   from its own experience as its transition models are.
//! * **Losing teaches too.** An action that ended the game is never taken again from that state.

use crate::effects::Effects;
use crate::frame::{Frame, Mask, Segment};
use std::collections::{BTreeMap, HashMap, VecDeque};

/// An action Sigma can send: `RESET`, `ACTION1`–`ACTION5`, `ACTION7`, or a click (`ACTION6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Act {
    Reset,
    Key(u8),
    Click(u8, u8),
}

impl Act {
    /// The game's action number (0 for `RESET`).
    pub fn id(self) -> u8 {
        match self {
            Act::Reset => 0,
            Act::Key(k) => k,
            Act::Click(..) => 6,
        }
    }
}

/// Where an action led.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    To(usize),
    Lost,
}

/// What kind of action this is, for learning what tends to do something.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Kind {
    Key(u8),
    /// A click on an object of this color and size class.
    Click {
        color: u8,
        size: u8,
    },
}

fn size_class(n: usize) -> u8 {
    match n {
        0..=1 => 0,
        2..=4 => 1,
        5..=16 => 2,
        17..=64 => 3,
        65..=256 => 4,
        257..=1024 => 5,
        _ => 6,
    }
}

/// How often actions of a kind changed something.
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    tried: u32,
    changed: u32,
}

impl Tally {
    /// The chance this kind of action changes something, with a prior that leans hopeful.
    fn rate(self) -> f32 {
        (self.changed as f32 + 1.0) / (self.tried as f32 + 1.5)
    }
}

#[derive(Clone, Debug)]
struct Node {
    /// Actions open here, with what they are, untried ones included.
    options: Vec<(Act, Kind, f32)>,
    edges: BTreeMap<Act, Outcome>,
    /// How far the avatar is from the nearest goal-colored object here, once both are known.
    goal_distance: Option<f32>,
}

impl Node {
    fn untried(&self) -> impl Iterator<Item = &(Act, Kind, f32)> {
        self.options.iter().filter(|(a, _, _)| !self.edges.contains_key(a))
    }
}

/// What Sigma is told after each action.
#[derive(Clone, Debug)]
pub struct Observation {
    pub frame: Frame,
    pub state: GameState,
    pub levels_completed: u32,
    pub win_levels: u32,
    /// Open actions by number (`1`–`7`).
    pub available: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameState {
    NotPlayed,
    NotFinished,
    Win,
    GameOver,
}

/// A game in progress, from Sigma's side.
#[derive(Default)]
pub struct Player {
    mask: Mask,
    effects: Effects,
    tallies: HashMap<Kind, Tally>,
    nodes: Vec<Node>,
    index: HashMap<u64, usize>,
    /// The state Sigma is in, and the frame it saw there.
    here: Option<(usize, Frame)>,
    /// The action just sent and the kind it was.
    last: Option<(Act, Option<Kind>)>,
    level: u32,
    /// Actions since the level was last started, and how many of the latest ones are part of a
    /// state. That is none at first; when the map is used up without winning, what is on screen
    /// cannot be all there is, so states are told apart by how they were reached as well.
    history: Vec<Act>,
    memory: usize,
    plan: VecDeque<Act>,
    /// Actions since the level was last started (by a reset or by reaching it).
    since_start: u32,
    /// Where the game was lost: the state, the action and how many steps into the try.
    deaths: Vec<(usize, Act, u32)>,
    /// How many steps a try lasts before the game is lost whatever Sigma does (an energy bar
    /// running out), once two losses at the same step have shown it.
    life: Option<u32>,
    /// Actions sent this level, and in all.
    pub level_actions: u32,
    pub actions: u32,
}

/// The most recent actions a state can be told apart by.
const MAX_MEMORY: usize = 3;

/// Clicks below this learned chance of changing anything are left until all else is tried.
const DULL: f32 = 0.12;

impl Player {
    pub fn new() -> Player {
        Player::default()
    }

    /// The next action, given what the last one led to.
    pub fn act(&mut self, obs: &Observation) -> Act {
        let fresh = self.since_start == 0 && obs.state == GameState::NotFinished;
        let mut act = self.decide(obs);
        if act == Act::Reset && fresh {
            // A reset with nothing done since the last one restarts the whole game, losing every
            // level completed. Do something instead.
            act = self.any_action(obs);
        }
        if act != Act::Reset {
            self.since_start += 1;
            self.history.push(act);
        } else {
            self.history.clear();
        }
        self.actions += 1;
        self.level_actions += 1;
        act
    }

    fn decide(&mut self, obs: &Observation) -> Act {
        if obs.levels_completed > self.level {
            // The step that completed the level shows what the game wanted.
            if let (Some((_, prev)), Some((a, _))) = (&self.here, self.last) {
                let click = match a {
                    Act::Click(x, y) => Some((x as usize, y as usize)),
                    _ => None,
                };
                self.effects.observe_win(prev, a.id(), click);
            }
            // A new level: a new map, but what Sigma learned about actions stays.
            self.level = obs.levels_completed;
            self.level_actions = 0;
            self.forget_map();
            self.since_start = 0;
            self.deaths.clear();
            self.life = None;
            self.memory = 0;
            self.history.clear();
        }
        if matches!(obs.state, GameState::NotPlayed | GameState::GameOver | GameState::Win) {
            if obs.state == GameState::GameOver {
                if let (Some((h, _)), Some((a, _))) = (self.here.clone(), self.last) {
                    self.lost(h, a);
                }
            }
            self.here = None;
            self.since_start = 0;
            self.plan.clear();
            self.last = Some((Act::Reset, None));
            return Act::Reset;
        }

        // Learn from what the last action did.
        if let Some((prev, prev_frame)) = self.here.clone() {
            let changed = obs.frame.diff(&prev_frame);
            if self.mask.observe(&changed) {
                // A counter was found: states seen so far were keyed with it, start the map again.
                self.forget_map();
            }
            let visible = self.mask.visible(&changed);
            if let (Some((Act::Key(k), _)), true) = (self.last, visible > 0) {
                self.effects.observe_key(k, &prev_frame, &obs.frame, &self.mask);
            }
            if let Some((a, kind)) = self.last {
                if let Some(kind) = kind {
                    let t = self.tallies.entry(kind).or_default();
                    t.tried += 1;
                    if visible > 0 {
                        t.changed += 1;
                    }
                }
                if !self.nodes.is_empty() && prev < self.nodes.len() {
                    let to = self.locate(obs);
                    let expected = self.nodes[prev].edges.insert(a, Outcome::To(to));
                    if expected.is_some_and(|e| e != Outcome::To(to)) {
                        self.plan.clear();
                    }
                }
            }
        }
        let here = self.locate(obs);
        self.here = Some((here, obs.frame.clone()));

        // Follow a plan while it holds.
        if let Some(a) = self.plan.pop_front() {
            if self.nodes[here].options.iter().any(|(o, _, _)| *o == a) {
                let kind = self.kind_of(here, a);
                self.last = Some((a, kind));
                return a;
            }
            self.plan.clear();
        }

        // Something promising untried here?
        if let Some((a, kind)) = self.best_untried(here, false) {
            self.last = Some((a, Some(kind)));
            return a;
        }
        // Walk to the nearest state that has, if it can be reached before the try runs out; else
        // try something dull here; else walk to something dull.
        let horizon = self.life.map(|l| l.saturating_sub(self.since_start + 1) as usize);
        if let Some(path) = self.path_to_frontier(here, false, horizon) {
            return self.follow(here, path);
        }
        if let Some((a, kind)) = self.best_untried(here, true) {
            self.last = Some((a, Some(kind)));
            return a;
        }
        if let Some(path) = self.path_to_frontier(here, true, horizon) {
            return self.follow(here, path);
        }
        if horizon.is_some() && self.since_start > 0 {
            // Too far for what is left of this try: start again, nearer the frontier.
            self.here = None;
            self.since_start = 0;
            self.last = Some((Act::Reset, None));
            return Act::Reset;
        }
        if let Some(path) = self.path_to_frontier(here, false, None).or_else(|| self.path_to_frontier(here, true, None))
        {
            return self.follow(here, path);
        }
        if self.since_start == 0 {
            // Back at the start and nothing new reachable. The losses may have come from
            // something Sigma cannot see, so try those actions again; failing that, act anyway.
            let mut cleared = false;
            for node in &mut self.nodes {
                let before = node.edges.len();
                node.edges.retain(|_, o| *o != Outcome::Lost);
                cleared |= node.edges.len() != before;
            }
            self.deaths.clear();
            if cleared {
                if let Some((a, kind)) = self.best_untried(here, true) {
                    self.last = Some((a, Some(kind)));
                    return a;
                }
            }
            if self.memory < MAX_MEMORY {
                self.memory += 1;
                self.forget_map();
                self.since_start = 0;
                self.last = Some((Act::Reset, None));
                return Act::Reset;
            }
            let options = &self.nodes[here].options;
            if !options.is_empty() {
                let (a, kind, _) = options[self.actions as usize % options.len()];
                self.last = Some((a, Some(kind)));
                return a;
            }
        }
        // Nothing left to learn from here: start the level again.
        self.here = None;
        self.since_start = 0;
        self.last = Some((Act::Reset, None));
        Act::Reset
    }

    /// The game was lost after `a` in state `h`. Was it the action, or the try running out?
    fn lost(&mut self, h: usize, a: Act) {
        let at = self.since_start;
        if h >= self.nodes.len() {
            return;
        }
        if self.life.is_some_and(|l| at + 1 >= l) {
            return;
        }
        if self.deaths.iter().any(|&(_, _, s)| s.abs_diff(at) <= 1) {
            // Lost twice at the same step: the try has a fixed length. The actions blamed for
            // those losses did nothing wrong.
            let life =
                self.deaths.iter().map(|&(_, _, s)| s).filter(|s| s.abs_diff(at) <= 1).chain([at]).min().unwrap();
            self.life = Some(life);
            for &(n, b, s) in &self.deaths {
                if s + 1 >= life && n < self.nodes.len() && self.nodes[n].edges.get(&b) == Some(&Outcome::Lost) {
                    self.nodes[n].edges.remove(&b);
                }
            }
            return;
        }
        self.deaths.push((h, a, at));
        self.nodes[h].edges.insert(a, Outcome::Lost);
    }

    /// Some open action, in turn, for when there is nothing better to do.
    fn any_action(&mut self, obs: &Observation) -> Act {
        let here = self.locate(obs);
        self.here = Some((here, obs.frame.clone()));
        let options = &self.nodes[here].options;
        if options.is_empty() {
            return Act::Key(obs.available.first().copied().unwrap_or(1));
        }
        let (a, kind, _) = options[self.actions as usize % options.len()];
        self.last = Some((a, Some(kind)));
        a
    }

    fn follow(&mut self, here: usize, path: Vec<Act>) -> Act {
        self.plan = path.into();
        let a = self.plan.pop_front().expect("a path to elsewhere has a step");
        let kind = self.kind_of(here, a);
        self.last = Some((a, kind));
        a
    }

    fn forget_map(&mut self) {
        self.nodes.clear();
        self.index.clear();
        self.plan.clear();
        self.here = None;
        self.deaths.clear();
    }

    fn kind_of(&self, node: usize, a: Act) -> Option<Kind> {
        self.nodes[node].options.iter().find(|(o, _, _)| *o == a).map(|(_, k, _)| *k)
    }

    /// The state this frame is, added to the map if new.
    fn locate(&mut self, obs: &Observation) -> usize {
        let mut key = obs.frame.key(&self.mask);
        for a in self.history.iter().rev().take(self.memory) {
            let (id, x, y) = match *a {
                Act::Click(x, y) => (6u64, x as u64, y as u64),
                other => (other.id() as u64, 0, 0),
            };
            key = (key ^ (id << 16 | x << 8 | y)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        }
        if let Some(&n) = self.index.get(&key) {
            return n;
        }
        let segments = obs.frame.segments();
        let options = self.options(obs, &segments);
        let goal_distance = self.effects.goal_distance(&obs.frame, &segments);
        self.nodes.push(Node { options, edges: BTreeMap::new(), goal_distance });
        let n = self.nodes.len() - 1;
        self.index.insert(key, n);
        n
    }

    /// Every action open in this frame, with how promising it looks before learning.
    fn options(&self, obs: &Observation, segments: &[Segment]) -> Vec<(Act, Kind, f32)> {
        let mut out = Vec::new();
        let now = self.effects.goal_distance(&obs.frame, segments);
        let avatar = self.effects.avatar();
        for &k in &obs.available {
            match k {
                6 => {}
                // Undo only leads back; it is the last thing worth trying.
                7 => out.push((Act::Key(7), Kind::Key(7), 0.05)),
                _ => {
                    // Toward what won before, first; away from it, later.
                    let mut prior = 1.0;
                    if let (Some(now), Some(color)) = (now, avatar) {
                        if let Some(shift) = self.effects.shift(k, color) {
                            if let Some(after) = self.effects.goal_distance_after(&obs.frame, segments, shift) {
                                prior = if after < now - 0.5 {
                                    1.0
                                } else if after > now + 0.5 {
                                    0.45
                                } else {
                                    0.7
                                };
                            }
                        }
                    }
                    out.push((Act::Key(k), Kind::Key(k), prior))
                }
            }
        }
        if obs.available.contains(&6) {
            let counts = obs.frame.color_counts();
            let total = (obs.frame.width * obs.frame.height) as f32;
            for s in segments.iter().filter(|s| !self.mask.hides(s.click.0, s.click.1)) {
                let kind = Kind::Click { color: s.color, size: size_class(s.size) };
                let mut prior = salience(s, &counts, total);
                if self.effects.is_click_goal(s.color) {
                    prior = (prior * 3.0).min(1.0);
                }
                out.push((Act::Click(s.click.0 as u8, s.click.1 as u8), kind, prior));
            }
        }
        out
    }

    /// The prior salience of an option times what Sigma has learned about its kind.
    fn score(&self, kind: Kind, prior: f32) -> f32 {
        let rate = self.tallies.get(&kind).copied().unwrap_or_default().rate();
        prior * rate
    }

    fn best_untried(&self, node: usize, anything: bool) -> Option<(Act, Kind)> {
        self.nodes[node]
            .untried()
            .map(|&(a, k, p)| (a, k, self.score(k, p)))
            .filter(|&(_, _, s)| anything || s >= DULL)
            .max_by(|x, y| x.2.partial_cmp(&y.2).unwrap().then(y.0.cmp(&x.0)))
            .map(|(a, k, _)| (a, k))
    }

    /// The shortest known path to a state with a promising untried action (or any untried
    /// action, with `anything`), preferring nearer states and better options.
    fn path_to_frontier(&self, from: usize, anything: bool, horizon: Option<usize>) -> Option<Vec<Act>> {
        let mut prev: HashMap<usize, (usize, Act)> = HashMap::new();
        let mut dist: HashMap<usize, usize> = HashMap::from([(from, 0)]);
        let mut queue = VecDeque::from([from]);
        let mut best: Option<(f32, usize)> = None;
        while let Some(n) = queue.pop_front() {
            let d = dist[&n];
            if n != from && horizon.is_none_or(|h| d < h) {
                if let Some((_, k)) = self.best_untried(n, anything) {
                    let prior = self.nodes[n].options.iter().find(|o| o.1 == k).map(|o| o.2).unwrap_or(1.0);
                    let near = self.nodes[n].goal_distance.map_or(1.0, |g| 1.0 / (1.0 + g / 16.0));
                    let value = self.score(k, prior) * near / (1.0 + d as f32 * 0.15);
                    if best.is_none_or(|(b, _)| value > b) {
                        best = Some((value, n));
                    }
                }
            }
            if best.is_some_and(|(b, _)| d as f32 > (1.0 / b.max(1e-3) - 1.0) / 0.15) {
                break;
            }
            for (&a, &o) in &self.nodes[n].edges {
                if let Outcome::To(m) = o {
                    if m != n && !dist.contains_key(&m) {
                        dist.insert(m, d + 1);
                        prev.insert(m, (n, a));
                        queue.push_back(m);
                    }
                }
            }
        }
        let (_, mut target) = best?;
        let mut path = Vec::new();
        while target != from {
            let (p, a) = prev[&target];
            path.push(a);
            target = p;
        }
        path.reverse();
        Some(path)
    }

    /// One line on what Sigma knows: for logs.
    pub fn summary(&self) -> String {
        let edges: usize = self.nodes.iter().map(|n| n.edges.len()).sum();
        let lost = self.nodes.iter().flat_map(|n| n.edges.values()).filter(|o| **o == Outcome::Lost).count();
        let mut kinds: Vec<_> = self.tallies.iter().collect();
        kinds.sort_by_key(|(k, _)| **k);
        let kinds: Vec<String> = kinds.iter().map(|(k, t)| format!("{k:?}={}/{}", t.changed, t.tried)).collect();
        format!(
            "{} | level {} memory {} | {} actions this level | {} states, {} edges, {} lost | masked rows {:?} cols {:?} | {}",
            self.effects.summary(), self.level, self.memory, self.level_actions, self.nodes.len(), edges, lost, self.mask.rows(), self.mask.cols(),
            kinds.join(" ")
        )
    }

    /// States on the map this level.
    pub fn states(&self) -> usize {
        self.nodes.len()
    }
}

/// How likely an object is to be something to click, before any is clicked: small and middling
/// objects in colors that are rare on screen, rather than the background or a wall.
fn salience(s: &Segment, counts: &[u32; 16], total: f32) -> f32 {
    let share = counts[(s.color & 15) as usize] as f32 / total;
    let size = match s.size {
        0..=1 => 0.5,
        2..=64 => 1.0,
        65..=256 => 0.7,
        257..=1024 => 0.35,
        _ => 0.15,
    };
    let rarity = 1.0 - share.min(0.9);
    size * (0.4 + 0.6 * rarity)
}
