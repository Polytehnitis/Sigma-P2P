//! Tasks Sigma has never seen: how well what it learns from a few demonstrations carries over.
//!
//! Sigma's unit tests check that each mechanism does what it should. This crate measures
//! something else: whether Sigma, shown a handful of tasks, can then solve tasks it was never
//! shown. Nothing here uses a language model, and Sigma is never told how the world works.
//!
//! * **A world.** Each [`Domain`] is a small simulated world of objects (apps and documents,
//!   rooms and things to carry) and the ground actions Sigma has in it (`open(editor)`,
//!   `go(hall,kitchen)`). The world knows what every action really needs and does; Sigma only
//!   sees the facts that hold, before and after.
//! * **Demonstrations.** A teacher solves the domain's training tasks with the world's own
//!   model, one action at a time, and Sigma watches: after each action it learns from what
//!   changed (its action schemas, see [`sigma_core::planner`]). Demonstrations only ever
//!   involve the domain's *seen* objects.
//! * **Tasks.** Then Sigma is given goals, pushed on its goal stack, and runs its own decision
//!   cycle: whatever action it selects, the world carries out (or not, when what it needs does
//!   not hold), and Sigma sees the result. It keeps learning from what it does as it goes. A task
//!   is solved when every goal fact holds within its budget of cycles: twice the teacher's
//!   plan, plus [`SLACK`].
//!
//! Tasks come in three [`Split`]s, so the report says *what* carries over:
//!
//! * [`Split::Seen`]: new starting states and goals, over the objects the demonstrations used.
//! * [`Split::UnseenObjects`]: goals about objects no demonstration touched (a spreadsheet
//!   app, a garage). Solving these takes knowing that an action does to a new object what it
//!   did to the old ones.
//! * [`Split::Longer`]: several goals at once, needing longer chains of actions than any one
//!   demonstration showed.
//!
//! Everything is seeded, so a run is the same every time and the numbers can be compared
//! between versions of Sigma (`cargo run -p sigma-bench --release`).

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sigma_core::planner::{plan_in, ActionSchema, Fact, State};
use sigma_core::world::Dynamics;
use sigma_core::{PredicateRole, PredicateSchema, SigmaEngine};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::{Duration, Instant};

pub mod beyond;
pub mod domains;
pub mod harder;
pub mod ocr;
pub mod screen;

/// Cycles a task gets beyond twice the teacher's plan.
pub const SLACK: usize = 4;

/// Which kind of new task a task is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Split {
    /// New states and goals over the objects the demonstrations used.
    Seen,
    /// Goals about objects no demonstration touched.
    UnseenObjects,
    /// Several goals at once, longer than any demonstration.
    Longer,
    /// Demonstrated pieces put together in an order no demonstration showed, where one must
    /// first undo something (put down what it holds before it can pick up another thing).
    Composed,
    /// New objects of kinds the same action treats differently (a lamp is plugged in, a torch
    /// is charged, before either is switched on).
    ByKind,
    /// What the goal is about is out of view at the start: Sigma only sees the room it is in.
    Hidden,
    /// A fact the plan needs is never shown, only told in plain English.
    Told,
    /// The plan needs an action that was never demonstrated: Sigma has to try it to learn it.
    Untaught,
    /// One goal whose plan repeats a demonstrated routine on things it was never shown on, more
    /// times over than the planner plans in one go: reaching it takes making the routine one
    /// step (see [`sigma_core::blocks`]).
    Routine,
    /// New objects whose kind is never shown: only knowing what such things are like (a
    /// wineglass is fragile) tells what an action needs for them.
    Known,
    /// What the goal is about is packed inside something else, and moves only with it.
    Inside,
    /// The goal takes time as well as actions: something has to heat, or toast, meanwhile.
    Timed,
    /// The world does things on its own while Sigma acts (a pop-up takes the front, an app
    /// crashes or is slow to start), so only looking after each action shows what happened.
    Surprises,
}

impl Split {
    pub const ALL: [Split; 13] = [
        Split::Seen,
        Split::UnseenObjects,
        Split::Longer,
        Split::Composed,
        Split::ByKind,
        Split::Hidden,
        Split::Told,
        Split::Untaught,
        Split::Routine,
        Split::Known,
        Split::Inside,
        Split::Timed,
        Split::Surprises,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Split::Seen => "seen objects",
            Split::UnseenObjects => "unseen objects",
            Split::Longer => "longer tasks",
            Split::Composed => "composed",
            Split::ByKind => "new, by kind",
            Split::Hidden => "out of view",
            Split::Told => "told, not shown",
            Split::Untaught => "never shown",
            Split::Routine => "reused routine",
            Split::Known => "known, not shown",
            Split::Inside => "packed inside",
            Split::Timed => "takes time",
            Split::Surprises => "surprises",
        }
    }
}

/// A starting state and the facts to bring about.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub split: Split,
    /// The fluents that hold at the start (the domain's static facts are added to it).
    pub start: State,
    pub goal: Vec<Fact>,
}

/// Which atoms Sigma sees in a state of the world (see [`Domain::visible`]).
pub type Visibility = fn(&State, &str) -> bool;

/// A small simulated world, its demonstrations and its tasks.
#[derive(Clone, Debug, Default)]
pub struct Domain {
    pub name: &'static str,
    /// Every ground action Sigma has, with what it really needs and does. Sigma is never told
    /// these: the world uses them to carry out actions and the teacher to plan demonstrations.
    pub actions: Vec<ActionSchema>,
    /// Facts that always hold (a door between two rooms, which app a document opens in).
    pub statics: State,
    /// Every fact that can change.
    pub fluents: Vec<String>,
    /// The tasks the teacher demonstrates (their split is [`Split::Seen`]).
    pub demos: Vec<Task>,
    /// The tasks Sigma is then given.
    pub tasks: Vec<Task>,
    /// What Sigma sees: an atom it does not see has no evidence at all (it is neither shown
    /// to hold nor shown not to). `None` shows every atom.
    pub visible: Option<Visibility>,
    /// Static facts that are true in the world but never shown. Sigma is told them in
    /// [`Domain::told`] instead, if at all.
    pub withheld: BTreeSet<String>,
    /// Sentences told to Sigma in plain English after the demonstrations and before the tasks.
    pub told: Vec<String>,
    /// Distractors: after every action, each of these atoms flips (0 to 1 or 1 to 0) with the
    /// given chance, whatever Sigma does. Some are about nothing a task needs (a clock ticks,
    /// a notification pops up); some undo what a plan did (the mail app crashes).
    pub noise: Vec<(String, f64)>,
    /// Cycles each task gets beyond twice the teacher's plan plus [`SLACK`], for worlds where
    /// Sigma has to look for what the teacher already knows.
    pub extra_budget: usize,
    /// How the world itself works beyond what actions do: laws (what holds whenever other
    /// things do: what is inside a box is where the box is) and processes (what happens after
    /// a while: the kettle boils). Sigma is never told these either.
    pub dynamics: Dynamics,
}

/// The world: what holds, and what actions do to it.
struct World<'a> {
    actions: BTreeMap<&'a str, &'a ActionSchema>,
    state: State,
    noise: &'a [(String, f64)],
    dynamics: &'a Dynamics,
    rng: StdRng,
}

fn holds(state: &State, (atom, value): &Fact) -> bool {
    state.get(atom).copied().unwrap_or(0) == *value
}

impl<'a> World<'a> {
    fn new(domain: &'a Domain) -> Self {
        World {
            actions: domain.actions.iter().map(|a| (a.action.as_str(), a)).collect(),
            state: State::new(),
            noise: &domain.noise,
            dynamics: &domain.dynamics,
            rng: StdRng::seed_from_u64(0x5167_D157),
        }
    }

    /// Carries `action` out. False when it is not one of the domain's actions or what it needs
    /// does not hold, and then nothing changes but the distractors.
    fn act(&mut self, action: &str) -> bool {
        let before = self.state.clone();
        let done = self.apply(action);
        // Time passes, whether the action worked or not.
        self.state = self.dynamics.advance(&before, std::mem::take(&mut self.state));
        for (atom, p) in self.noise {
            if self.rng.gen_bool(*p) && self.state.remove(atom).is_none() {
                self.state.insert(atom.clone(), 1);
            }
        }
        done
    }

    fn apply(&mut self, action: &str) -> bool {
        let Some(a) = self.actions.get(action) else { return false };
        if !a.preconditions.iter().all(|f| holds(&self.state, f)) {
            return false;
        }
        for (atom, x) in &a.effects {
            if *x == 0 {
                self.state.remove(atom);
            } else {
                self.state.insert(atom.clone(), *x);
            }
        }
        true
    }
}

/// How one task went.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub split: Split,
    pub goal: Vec<Fact>,
    pub solved: bool,
    /// Actions Sigma took.
    pub steps: usize,
    /// Actions the teacher's plan takes.
    pub optimal: usize,
}

/// How Sigma did in one domain.
#[derive(Clone, Debug)]
pub struct Report {
    pub domain: &'static str,
    /// Actions demonstrated.
    pub demonstrated: usize,
    /// Action schemas Sigma knew after the demonstrations.
    pub schemas_after_demos: usize,
    /// Action schemas Sigma knew at the end.
    pub schemas_at_end: usize,
    /// Building blocks Sigma had invented by the end (see [`sigma_core::blocks`]).
    pub blocks: Vec<String>,
    /// Actions of Sigma's plans that came from building blocks.
    pub block_steps: usize,
    pub outcomes: Vec<Outcome>,
    pub elapsed: Duration,
}

impl Report {
    /// Tasks solved and tasks given, in `split`.
    pub fn solved(&self, split: Split) -> (usize, usize) {
        let of: Vec<&Outcome> = self.outcomes.iter().filter(|o| o.split == split).collect();
        (of.iter().filter(|o| o.solved).count(), of.len())
    }

    /// Fraction of `split`'s tasks solved (0 when it has none).
    pub fn success(&self, split: Split) -> f32 {
        let (solved, of) = self.solved(split);
        if of == 0 {
            0.0
        } else {
            solved as f32 / of as f32
        }
    }

    /// Actions Sigma took over the teacher's, on the tasks of `split` it solved.
    pub fn step_ratio(&self, split: Split) -> Option<f32> {
        let solved: Vec<&Outcome> = self.outcomes.iter().filter(|o| o.split == split && o.solved).collect();
        let optimal: usize = solved.iter().map(|o| o.optimal).sum();
        (optimal > 0).then(|| solved.iter().map(|o| o.steps).sum::<usize>() as f32 / optimal as f32)
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{}: {} actions demonstrated, {} schemas learned from them ({} at the end), {:.1} s",
            self.domain,
            self.demonstrated,
            self.schemas_after_demos,
            self.schemas_at_end,
            self.elapsed.as_secs_f32()
        )?;
        if !self.blocks.is_empty() {
            writeln!(
                f,
                "  {} building blocks invented, {} steps of its plans came from them; first: {}",
                self.blocks.len(),
                self.block_steps,
                self.blocks[0]
            )?;
        }
        for split in Split::ALL {
            let (solved, of) = self.solved(split);
            if of == 0 {
                continue;
            }
            let ratio = self.step_ratio(split).map_or("-".to_string(), |r| format!("{r:.2}x"));
            writeln!(
                f,
                "  {:<16} {:>3}/{:<3} solved ({:>5.1}%), steps vs teacher {}",
                split.label(),
                solved,
                of,
                100.0 * self.success(split),
                ratio
            )?;
        }
        Ok(())
    }
}

/// Sets every atom of the domain Sigma can see as evidence, as the world now has it. The
/// atoms it cannot see are out of view, and withheld facts are never shown.
fn show(e: &mut SigmaEngine, domain: &Domain, world: &World) {
    for atom in domain.fluents.iter().chain(domain.statics.keys()) {
        if domain.withheld.contains(atom) {
            e.clear_evidence(atom);
        } else if domain.visible.is_none_or(|v| v(&world.state, atom)) {
            e.set_evidence(atom, world.state.get(atom).copied().unwrap_or(0)).expect("a registered atom");
        } else {
            e.out_of_view(atom);
        }
    }
}

/// Most states the teacher's own search visits for one goal.
const TEACHER_STATES: usize = 500_000;

/// The teacher's plan: the planner's, over the world's own model; when the goal is beyond the
/// planner's bounds ([`sigma_core::planner::MAX_PLAN_LENGTH`] steps), one goal fact after
/// another, each part a shortest plan (breadth-first) for that fact and every one before it.
pub fn teacher_plan(truth: &[&ActionSchema], state: &State, goal: &[Fact]) -> Option<Vec<String>> {
    teacher_plan_in(truth, &Dynamics::default(), state, goal)
}

/// [`teacher_plan`] in a world with laws and processes.
pub fn teacher_plan_in(
    truth: &[&ActionSchema],
    dynamics: &Dynamics,
    state: &State,
    goal: &[Fact],
) -> Option<Vec<String>> {
    let none = BTreeSet::new();
    let plan = |s: &State, goal: &[Fact]| plan_in(truth, s, goal, &none, dynamics, |_, _| true);
    if let Some(p) = plan(state, goal) {
        return Some(p.steps.into_iter().map(|s| s.action).collect());
    }
    let mut s = state.clone();
    let mut steps = Vec::new();
    for i in 1..=goal.len() {
        let part = match plan(&s, &goal[..i]) {
            Some(p) => p.steps.into_iter().map(|s| s.action).collect(),
            None => shortest(truth, dynamics, &s, &goal[..i])?,
        };
        for action in part {
            let a = truth.iter().find(|a| a.action == action)?;
            s = after(a, dynamics, &s);
            steps.push(action);
        }
    }
    Some(steps)
}

fn after(a: &ActionSchema, dynamics: &Dynamics, state: &State) -> State {
    let mut next = state.clone();
    for (atom, x) in &a.effects {
        if *x == 0 {
            next.remove(atom);
        } else {
            next.insert(atom.clone(), *x);
        }
    }
    dynamics.advance(state, next)
}

/// A shortest plan by breadth-first search, visiting at most [`TEACHER_STATES`] states.
fn shortest(truth: &[&ActionSchema], dynamics: &Dynamics, state: &State, goal: &[Fact]) -> Option<Vec<String>> {
    use std::collections::{HashMap, VecDeque};
    let mut parent: HashMap<State, Option<(State, usize)>> = HashMap::from([(state.clone(), None)]);
    let mut queue = VecDeque::from([state.clone()]);
    while let Some(s) = queue.pop_front() {
        if goal.iter().all(|f| holds(&s, f)) {
            let mut steps = Vec::new();
            let mut at = s;
            while let Some(Some((prev, i))) = parent.get(&at).cloned() {
                steps.push(truth[i].action.clone());
                at = prev;
            }
            steps.reverse();
            return Some(steps);
        }
        for (i, a) in truth.iter().enumerate() {
            if a.preconditions.iter().all(|f| holds(&s, f)) {
                let next = after(a, dynamics, &s);
                if !parent.contains_key(&next) {
                    if parent.len() >= TEACHER_STATES {
                        return None;
                    }
                    parent.insert(next.clone(), Some((s.clone(), i)));
                    queue.push_back(next);
                }
            }
        }
    }
    None
}

/// The world as it is at a task's start.
pub fn start(domain: &Domain, task: &Task) -> State {
    let mut s = task.start.clone();
    s.extend(domain.statics.iter().map(|(a, x)| (a.clone(), *x)));
    domain.dynamics.close(&mut s);
    s
}

/// A fresh engine that knows the domain's atoms and actions, and nothing of what they do.
pub fn engine_for(domain: &Domain) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for atom in domain.fluents.iter().chain(domain.statics.keys()) {
        e.register_predicate(&PredicateSchema::binary(atom, PredicateRole::Context)).expect("an atom");
    }
    for a in &domain.actions {
        e.register_predicate(&PredicateSchema::binary(&a.action, PredicateRole::Action)).expect("an action");
    }
    e
}

/// Shows Sigma the demonstrations, then gives it the tasks.
pub fn run(domain: &Domain) -> Report {
    run_with(domain, false)
}

/// [`run`], with Sigma planning only with each action's own schema when `ground_only` (as it
/// did before general action models, see [`sigma_core::lifted`]), for comparison.
pub fn run_with(domain: &Domain, ground_only: bool) -> Report {
    run_settings(domain, Settings { ground_only, ..Settings::default() })
}

/// [`run_with`], and without the building blocks Sigma invents from what it keeps doing when
/// `no_blocks` (see [`sigma_core::blocks`]), for comparison.
pub fn run_options(domain: &Domain, ground_only: bool, no_blocks: bool) -> Report {
    run_settings(domain, Settings { ground_only, no_blocks, ..Settings::default() })
}

/// What Sigma may use in a run, to compare with what it does without.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Only each action's own schema, no general action models (see [`sigma_core::lifted`]).
    pub ground_only: bool,
    /// Without the building blocks Sigma invents (see [`sigma_core::blocks`]).
    pub no_blocks: bool,
    /// Sigma's world model: what everyday things are like, laws of space and the processes it
    /// learns (see [`sigma_core::world`]).
    pub world_model: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { ground_only: false, no_blocks: false, world_model: true }
    }
}

/// [`run`] with `settings`.
pub fn run_settings(domain: &Domain, settings: Settings) -> Report {
    let t0 = Instant::now();
    let mut e = engine_for(domain);
    e.ground_schemas_only = settings.ground_only;
    e.building_blocks_off = settings.no_blocks;
    e.world.on = settings.world_model;
    let truth: Vec<&ActionSchema> = domain.actions.iter().collect();
    let mut world = World::new(domain);

    // Watching the teacher.
    // The teacher plans again whenever a distractor undoes what it did.
    let mut demonstrated = 0;
    for demo in &domain.demos {
        world.state = start(domain, demo);
        show(&mut e, domain, &world);
        let mut tries = 0;
        while !demo.goal.iter().all(|f| holds(&world.state, f)) {
            tries += 1;
            assert!(tries <= 8, "the teacher reaches every demonstration's goal");
            let p = teacher_plan_in(&truth, &domain.dynamics, &world.state, &demo.goal)
                .expect("the teacher can solve every demonstration");
            for action in &p {
                let before = e.snapshot();
                let done = world.act(action);
                show(&mut e, domain, &world);
                if !done {
                    assert!(!domain.noise.is_empty(), "the teacher's plan works");
                    break;
                }
                e.learn_action(action, &before);
                demonstrated += 1;
            }
        }
    }
    let schemas_after_demos = e.schemas.len();
    for sentence in &domain.told {
        e.tell(sentence).expect("a sentence Sigma can read");
    }

    // On its own.
    let mut outcomes = Vec::new();
    for task in &domain.tasks {
        world.state = start(domain, task);
        show(&mut e, domain, &world);
        let optimal = teacher_plan_in(&truth, &domain.dynamics, &world.state, &task.goal)
            .expect("every task can be solved")
            .len();
        let budget = 2 * optimal + SLACK + domain.extra_budget;
        e.goal_stack.clear();
        for (atom, _) in &task.goal {
            e.push_goal(atom);
        }
        let mut steps = 0;
        let mut solved = task.goal.iter().all(|f| holds(&world.state, f));
        for _ in 0..budget {
            if solved {
                break;
            }
            e.cognitive_cycle();
            for a in e.take_motor_commands() {
                world.act(&a);
                steps += 1;
            }
            show(&mut e, domain, &world);
            solved = task.goal.iter().all(|f| holds(&world.state, f));
        }
        // The last action is learned from at the start of the next cycle: let it be.
        e.goal_stack.clear();
        e.cognitive_cycle();
        e.take_motor_commands();
        outcomes.push(Outcome { split: task.split, goal: task.goal.clone(), solved, steps, optimal });
    }
    Report {
        domain: domain.name,
        demonstrated,
        schemas_after_demos,
        schemas_at_end: e.schemas.len(),
        blocks: if settings.no_blocks {
            Vec::new()
        } else {
            e.building_blocks().iter().map(|b| b.to_string()).collect()
        },
        block_steps: e.block_steps(),
        outcomes,
        elapsed: t0.elapsed(),
    }
}

/// Every domain's report, the first worlds' and the harder ones'.
pub fn run_all() -> Vec<Report> {
    domains::all().iter().chain(&harder::all()).chain(&beyond::all()).map(run).collect()
}
