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
//!   untried actions worth trying, Sigma's cognitive cycle decides which (see [`crate::sigma`]).
//!   When every action here has been tried, Sigma's planner finds the cheapest known way to a
//!   state that still has a promising untried action, weighing how far it is against how
//!   promising. If none can be reached, it starts the level again.
//! * **What is worth trying is learned.** Clicks are aimed at objects (one per segment), never at
//!   pixels. How often clicking an object of a given color and size, or pressing a given key, has
//!   changed anything is learned across the whole game by Sigma's engine, as the reliability of
//!   that kind of action's schema, so a player that learned in level 1 that gray walls do
//!   nothing does not click them in level 5.
//! * **Losing teaches too.** An action that ended the game is never taken again from that state.

use crate::effects::Effects;
use crate::frame::{Frame, Mask, Segment};
use crate::sigma::Mind;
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

impl Kind {
    /// The name of Sigma's action for this kind.
    fn name(self) -> String {
        match self {
            Kind::Key(k) => format!("key{k}"),
            Kind::Click { color, size } => format!("click.c{color}.s{size}"),
        }
    }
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
    /// Sigma's engine: what kinds of action do, what to try, and the way to the frontier.
    pub mind: Mind,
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
    /// Times a decision cycle selected nothing though something was on offer.
    pub undecided: u32,
    /// Actions sent this level, and in all.
    pub level_actions: u32,
    pub actions: u32,
}

/// The most recent actions a state can be told apart by.
const MAX_MEMORY: usize = 3;

/// Options whose salience times their kind's learned chance of changing anything is below this
/// are left until all else is tried: for a kind never tried (a chance of a half, by Laplace's
/// rule), an object less salient than 0.18.
const DULL: f32 = 0.09;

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
        if obs.levels_completed > self.level || obs.state != GameState::NotFinished {
            // What the last action did is learned before the map moves on.
            let visible = self.here.as_ref().map_or(0, |(_, prev)| self.mask.visible(&obs.frame.diff(prev)));
            self.mind.observe(visible > 0);
        }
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
            // Sigma learns what the action did (see [`crate::sigma`]).
            self.mind.observe(visible > 0);
            if let Some((a, _)) = self.last {
                if !self.nodes.is_empty() && prev < self.nodes.len() {
                    let to = self.locate(obs);
                    let expected = self.nodes[prev].edges.insert(a, Outcome::To(to));
                    if expected.is_some_and(|e| e != Outcome::To(to)) {
                        self.plan.clear();
                    }
                }
            }
        } else {
            // Nothing was done since the level started: nothing to learn.
            self.mind.observe(false);
        }
        let here = self.locate(obs);
        self.here = Some((here, obs.frame.clone()));

        // Follow a plan while it holds.
        if let Some(a) = self.plan.pop_front() {
            if self.nodes[here].options.iter().any(|(o, _, _)| *o == a) {
                let kind = self.kind_of(here, a);
                return self.take(a, kind);
            }
            self.plan.clear();
        }

        // Something promising untried here? Sigma decides what.
        if let Some(a) = self.choose(here, false) {
            return a;
        }
        // Walk to the nearest state that has, if it can be reached before the try runs out; else
        // try something dull here; else walk to something dull.
        let horizon = self.life.map(|l| l.saturating_sub(self.since_start + 1) as usize);
        if let Some(path) = self.path_to_frontier(here, false, horizon) {
            return self.follow(here, path);
        }
        if let Some(a) = self.choose(here, true) {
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
                if let Some(a) = self.choose(here, true) {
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
                return self.take(a, Some(kind));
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
        self.take(a, Some(kind))
    }

    fn follow(&mut self, here: usize, path: Vec<Act>) -> Act {
        self.plan = path.into();
        let a = self.plan.pop_front().expect("a path to elsewhere has a step");
        let kind = self.kind_of(here, a);
        self.take(a, kind)
    }

    /// Takes `a` on the player's own account (a step on the way somewhere, or a last resort):
    /// Sigma learns from it as from what it decided.
    fn take(&mut self, a: Act, kind: Option<Kind>) -> Act {
        if let Some(k) = kind {
            self.mind.took(&k.name());
        }
        self.last = Some((a, kind));
        a
    }

    /// A decision cycle over the kinds of untried action here worth trying (any untried one,
    /// with `anything`): each offered with the salience of its best object here. The untried
    /// action of the kind selected, its best object.
    fn choose(&mut self, node: usize, anything: bool) -> Option<Act> {
        let mut best: BTreeMap<Kind, (f32, Act)> = BTreeMap::new();
        for &(a, k, p) in self.nodes[node].untried() {
            let e = best.entry(k).or_insert((p, a));
            if p > e.0 || (p == e.0 && a < e.1) {
                *e = (p, a);
            }
        }
        best.retain(|&k, &mut (p, _)| anything || self.score(k, p) >= DULL);
        if best.is_empty() {
            return None;
        }
        let offered: Vec<(String, f32)> = best.iter().map(|(k, (p, _))| (k.name(), *p)).collect();
        let chosen = self.mind.decide(&offered);
        let (k, a) = match chosen.and_then(|c| best.iter().find(|(k, _)| k.name() == c)) {
            Some((&k, &(_, a))) => (k, a),
            None => {
                // The cycle selected nothing: the best by the same measure, on the player's
                // own account (counted, so a log shows if it ever happens).
                self.undecided += 1;
                let (a, k) = self.best_untried(node, anything)?;
                return Some(self.take(a, Some(k)));
            }
        };
        self.last = Some((a, Some(k)));
        Some(a)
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
        prior * self.mind.reliability(&kind.name())
    }

    fn best_untried(&self, node: usize, anything: bool) -> Option<(Act, Kind)> {
        self.best_untried_scored(node, anything).map(|(a, k, _)| (a, k))
    }

    /// The untried action here that scores best, with its score (only one worth trying, unless
    /// `anything`).
    fn best_untried_scored(&self, node: usize, anything: bool) -> Option<(Act, Kind, f32)> {
        self.nodes[node]
            .untried()
            .map(|&(a, k, p)| (a, k, self.score(k, p)))
            .filter(|&(_, _, s)| anything || s >= DULL)
            .max_by(|x, y| x.2.partial_cmp(&y.2).unwrap().then(y.0.cmp(&x.0)))
    }

    /// The cheapest known way to a state with a promising untried action (or any untried
    /// action, with `anything`), within `horizon` steps, planned by Sigma's planner over the
    /// map: a step costs 1, and trying something there costs more the less promising it is (an
    /// option of value `v`, by its score and how near a goal-colored object the state is, is
    /// worth `(1/v - 1) / 0.15` steps more than a sure one).
    fn path_to_frontier(&mut self, from: usize, anything: bool, horizon: Option<usize>) -> Option<Vec<Act>> {
        let targets: Vec<(usize, f32)> = (0..self.nodes.len())
            .filter(|&n| n != from)
            .filter_map(|n| {
                let (_, _, score) = self.best_untried_scored(n, anything)?;
                let near = self.nodes[n].goal_distance.map_or(1.0, |g| 1.0 / (1.0 + g / 16.0));
                let value = (score * near).max(1e-3);
                Some((n, ((1.0 / value - 1.0) / 0.15).max(0.0)))
            })
            .collect();
        if targets.is_empty() {
            return None;
        }
        let mut moves = Vec::new();
        let mut acts = Vec::new();
        for (n, node) in self.nodes.iter().enumerate() {
            for (&a, &o) in &node.edges {
                if let Outcome::To(m) = o {
                    if m != n {
                        moves.push((n, m));
                        acts.push(a);
                    }
                }
            }
        }
        // The way there and the try, within what is left of this try of the level.
        let steps = horizon.unwrap_or(self.nodes.len() + 1);
        let route = self.mind.plan_route(from, &moves, &targets, steps)?;
        let path: Vec<Act> = route.into_iter().map(|i| acts[i]).collect();
        (!path.is_empty()).then_some(path)
    }

    /// One line on what Sigma knows: for logs.
    pub fn summary(&self) -> String {
        let edges: usize = self.nodes.iter().map(|n| n.edges.len()).sum();
        let lost = self.nodes.iter().flat_map(|n| n.edges.values()).filter(|o| **o == Outcome::Lost).count();
        format!(
            "{} | level {} memory {} | {} actions this level | {} states, {} edges, {} lost | masked rows {:?} cols {:?} | {} (undecided {})",
            self.effects.summary(), self.level, self.memory, self.level_actions, self.nodes.len(), edges, lost, self.mask.rows(), self.mask.cols(),
            self.mind.summary(), self.undecided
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
