//! Higher functions on top of the decision cycle: attention, appraisal/emotion and
//! Theory of Mind. Each one reuses the same graph and inference. Modelling several agents at
//! once adds one thing on top: solving the game their decisions make (see
//! [`SigmaEngine::model_agents_jointly`]).

use crate::{PatternKind, PredicateRole, PredicateSchema, SigmaEngine, Skill};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// How the agent appraises its current cycle (each in `[0, 1]`, desirability in `[-1, 1]`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Appraisal {
    /// Progress toward goals plus the latest reward.
    pub desirability: f32,
    /// How unexpected the new observations were, given last cycle's predictions.
    pub surprise: f32,
    /// Coping potential: confidence in the selected action (0 when nothing is selected).
    pub control: f32,
    /// How much of the current situation matches the closest remembered episode.
    pub familiarity: f32,
    /// The most probable value of `@Emotion` in the graph (see [`crate::appraisal`]).
    pub emotion: Emotion,
    /// The probability of each emotion of [`crate::appraisal::EMOTIONS`], in that order: the
    /// posterior of `@Emotion` given the appraisal and what skills say about it.
    #[serde(default)]
    pub emotions: [f32; 6],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Emotion {
    #[default]
    Neutral,
    /// Things went well.
    Joy,
    /// Things went badly.
    Distress,
    /// Something unexpected happened.
    Surprise,
    /// A confident way forward.
    Hope,
    /// Stuck, with no way forward.
    Fear,
}

impl Appraisal {
    /// Affect modulates learning: surprising outcomes are learned faster.
    pub fn learning_rate(&self, base: f32) -> f32 {
        base * (1.0 + self.surprise)
    }
}

/// Another agent as this agent believes it to be.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OtherAgent {
    pub name: String,
    pub goals: Vec<String>,
    /// What we believe the other agent observes.
    pub evidence: Vec<(String, usize)>,
    /// The other's skills; `None` assumes it knows what we know (simulation theory).
    pub skills: Option<Vec<Skill>>,
    /// Agents the other agent itself reasons about (recursive Theory of Mind).
    pub models: Vec<OtherAgent>,
}

/// The predicted decision of a modelled agent.
#[derive(Clone, Debug, PartialEq)]
pub struct MindModel {
    pub agent: String,
    pub predicted_action: Option<String>,
    /// `(action, P(action = true))` for every action the model considered.
    pub action_beliefs: Vec<(String, f32)>,
    pub nested: Vec<MindModel>,
}

/// Most actions of one agent a joint model weighs, besides doing nothing.
pub const MAX_JOINT_OPTIONS: usize = 8;
/// Most joint action profiles a joint model evaluates (one round of message passing each).
pub const MAX_JOINT_PROFILES: usize = 4096;
/// The precision of greedy choices: `1 /` the coldest temperature selection allows (1e-3).
const GREEDY_PRECISION: f32 = 1000.0;
/// Most predictor-corrector steps along the branch of logit equilibria.
const TRACE_STEPS: usize = 4000;
/// Newton iterations allowed to bring one predicted point back onto the branch.
const CORRECTOR_ITERATIONS: usize = 12;
/// A Newton step longer than this rejects the predicted point: it may be closer to another
/// branch than to this one.
const CORRECTOR_REACH: f64 = 0.4;
/// A Newton step longer than this fraction of the one before rejects the predicted point.
const CORRECTOR_CONTRACTION: f64 = 0.6;
/// A Newton step shorter than this puts a point on the branch.
const CORRECTOR_TOLERANCE: f64 = 1e-9;

/// The predicted decisions of several agents, as an equilibrium of the game their goals make
/// of one factor graph ([`SigmaEngine::model_agents_jointly`]).
#[derive(Clone, Debug, PartialEq)]
pub struct JointModel {
    /// One prediction per agent, in the order given. Its `action_beliefs` are its equilibrium
    /// strategy: the probability it takes each of its options.
    pub agents: Vec<MindModel>,
    /// Variables in the joint graph.
    pub variables: usize,
    /// `Does(other,a)` atoms tied to the other agent's action.
    pub links: usize,
    /// Joint profiles of the agents' choices whose outcomes were inferred.
    pub profiles: usize,
    /// The precision `λ` of the agents' choices: each option is chosen with probability
    /// proportional to `exp(λ · its expected payoff)`.
    pub precision: f32,
    /// How far the equilibrium is from a Nash equilibrium: the most any agent's expected score
    /// (the posterior its decision phase reads) would rise by switching to its best option.
    pub regret: f32,
    /// Whether the equilibrium was reached at that precision (its conditions hold to within
    /// 1e-6); if not, the strategies are the last point of the branch reached.
    pub converged: bool,
}

/// An equilibrium of a game in normal form.
struct Equilibrium {
    /// Each player's mixed strategy over its options.
    strategies: Vec<Vec<f32>>,
    /// The Nash gap of the strategies (see [`JointModel::regret`]).
    regret: f32,
    converged: bool,
}

/// Solves `a · x = b` by Gaussian elimination with partial pivoting (`None` when `a` is
/// singular or the solution is not finite).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if !a[p][c].is_normal() {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        let (top, rest) = a.split_at_mut(c + 1);
        let (pivot, bc) = (&top[c], b[c]);
        for (row, br) in rest.iter_mut().zip(&mut b[c + 1..]) {
            let f = row[c] / pivot[c];
            if f != 0.0 {
                row[c..].iter_mut().zip(&pivot[c..]).for_each(|(x, y)| *x -= f * y);
                *br -= f * bc;
            }
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = a[c][c + 1..].iter().zip(&x[c + 1..]).map(|(p, q)| p * q).sum();
        x[c] = (b[c] - s) / a[c][c];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The conditions for a logit equilibrium at `y = (x, λ)`, where `x` holds the log-probability
/// of every player's options, player by player: each player's probabilities sum to 1, and each
/// of its options' log-odds against its first equal `λ` times the difference of their
/// expected payoffs. Returns the conditions' values (all 0 on an equilibrium), their Jacobian
/// in `y` (`λ` the last column) and every option's expected payoff against the others'
/// strategies. `payoffs[p][i]` is player `i`'s payoff in profile `p`, a mixed-radix number
/// whose digit `i` (the first the fastest) is player `i`'s option among `sizes[i]`.
fn logit_conditions(payoffs: &[Vec<f64>], sizes: &[usize], y: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let d = y.len() - 1;
    let lambda = y[d];
    let offset: Vec<usize> = sizes
        .iter()
        .scan(0, |s, &k| {
            *s += k;
            Some(*s - k)
        })
        .collect();
    // eu[a]: option a's expected payoff to its player; g[a][b]: its derivative in x[b], an
    // option of another player.
    let mut eu = vec![0.0; d];
    let mut g = vec![vec![0.0; d]; d];
    // The row in x of each player's option in the current profile.
    let mut at = offset.clone();
    for profile in payoffs {
        let s: f64 = at.iter().map(|&a| y[a]).sum();
        for (i, &u) in profile.iter().enumerate() {
            // u times the probability of the others' choices in the profile.
            let w = u * (s - y[at[i]]).exp();
            eu[at[i]] += w;
            for (_, &b) in at.iter().enumerate().filter(|&(j, _)| j != i) {
                g[at[i]][b] += w;
            }
        }
        for ((a, &o), &k) in at.iter_mut().zip(&offset).zip(sizes) {
            *a += 1;
            if *a < o + k {
                break;
            }
            *a = o;
        }
    }
    let mut h = vec![0.0; d];
    let mut jac = vec![vec![0.0; d + 1]; d];
    for (&o, &k) in offset.iter().zip(sizes) {
        let mine = o..o + k;
        h[o] = y[mine.clone()].iter().map(|v| v.exp()).sum::<f64>() - 1.0;
        jac[o][mine.clone()].iter_mut().zip(&y[mine.clone()]).for_each(|(j, v)| *j = v.exp());
        for a in o + 1..o + k {
            h[a] = y[a] - y[o] - lambda * (eu[a] - eu[o]);
            let row = &mut jac[a];
            for b in (0..d).filter(|b| !mine.contains(b)) {
                row[b] = -lambda * (g[a][b] - g[o][b]);
            }
            row[a] = 1.0;
            row[o] = -1.0;
            row[d] = -(eu[a] - eu[o]);
        }
    }
    (h, jac, eu)
}

/// The logit quantal response equilibrium at precision `precision` (McKelvey & Palfrey 1995):
/// strategies in which every player chooses each option with probability proportional to
/// `exp(λ · its expected payoff)` against the others' strategies, on the principal branch.
///
/// The branch is the curve of logit equilibria that starts at `λ = 0`, where every option is
/// equally likely. It is traced by predictor-corrector continuation in arc length (Allgower &
/// Georg 1990; the method of Turocy 2005): a step along the curve's tangent, then Newton's
/// method back onto the curve, orthogonal to the tangent; a step whose corrections are long or
/// do not shrink is halved, so the trace does not jump to another branch. Arc length, not `λ`,
/// carries the trace, so it follows the branch where `λ` turns back for a while. Where the
/// branch splits (in a game whose equilibria nothing tells apart, by symmetry), it carries
/// straight on: such a game stays even, rather than being settled by rounding. The point at
/// `λ = precision` is then found by Newton's method from between the two points around it.
fn logit_equilibrium(payoffs: &[Vec<f32>], sizes: &[usize], precision: f32) -> Equilibrium {
    let payoffs: Vec<Vec<f64>> = payoffs.iter().map(|p| p.iter().map(|&u| f64::from(u)).collect()).collect();
    let target = f64::from(precision);
    let d: usize = sizes.iter().sum();
    let along = |jac: Vec<Vec<f64>>, t: &[f64]| {
        let mut a = jac;
        a.push(t.to_vec());
        a
    };
    let mut y: Vec<f64> = sizes.iter().flat_map(|&k| std::iter::repeat_n(-(k as f64).ln(), k)).collect();
    y.push(0.0);
    let mut last = y.clone();
    let mut tangent = vec![0.0; d + 1];
    tangent[d] = 1.0;
    let mut unit = vec![0.0; d + 1];
    unit[d] = 1.0;
    let (mut step, mut reached) = (0.03f64, false);
    for _ in 0..TRACE_STEPS {
        let (_, jac, _) = logit_conditions(&payoffs, sizes, &y);
        // The tangent: the Jacobian's null direction, on the side of the last one.
        let Some(t) = solve(along(jac, &tangent), unit.clone()) else { break };
        let t: Vec<f64> = t.iter().map(|v| v / norm(&t)).collect();
        if t[d] > 0.0 && y[d] + step * t[d] > target {
            // Land just past the precision sought, not far beyond it.
            step = 1.01 * (target - y[d]) / t[d];
        }
        let mut z: Vec<f64> = y.iter().zip(&t).map(|(a, b)| a + step * b).collect();
        let (mut on, mut previous) = (false, f64::INFINITY);
        for _ in 0..CORRECTOR_ITERATIONS {
            let (h, jac, _) = logit_conditions(&payoffs, sizes, &z);
            let mut rhs: Vec<f64> = h.iter().map(|v| -v).collect();
            rhs.push(0.0);
            let Some(dz) = solve(along(jac, &t), rhs) else { break };
            let dist = norm(&dz);
            if dist > CORRECTOR_REACH || dist > CORRECTOR_CONTRACTION * previous {
                break;
            }
            z.iter_mut().zip(&dz).for_each(|(a, b)| *a += b);
            if dist < CORRECTOR_TOLERANCE {
                on = true;
                break;
            }
            previous = dist;
        }
        if !on {
            step *= 0.5;
            if step < 1e-9 {
                break;
            }
            continue;
        }
        last = std::mem::replace(&mut y, z);
        tangent = t;
        if y[d] >= target {
            reached = true;
            break;
        }
        step *= 1.5;
    }
    let mut x = y;
    if reached {
        let f = (target - last[d]) / (x[d] - last[d]);
        x = last.iter().zip(&x).map(|(a, b)| a + f * (b - a)).collect();
        x[d] = target;
        for _ in 0..2 * CORRECTOR_ITERATIONS {
            let (h, jac, _) = logit_conditions(&payoffs, sizes, &x);
            let a: Vec<Vec<f64>> = jac.into_iter().map(|row| row[..d].to_vec()).collect();
            let Some(dx) = solve(a, h.iter().map(|v| -v).collect()) else { break };
            x.iter_mut().zip(&dx).for_each(|(a, b)| *a += b);
            if norm(&dx) < CORRECTOR_TOLERANCE {
                break;
            }
        }
    }
    let (h, _, eu) = logit_conditions(&payoffs, sizes, &x);
    let residual = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let (mut strategies, mut regret, mut o) = (Vec::with_capacity(sizes.len()), 0.0f64, 0);
    for &k in sizes {
        let p: Vec<f64> = x[o..o + k].iter().map(|v| v.exp()).collect();
        let z: f64 = p.iter().sum();
        let u = &eu[o..o + k];
        let expected: f64 = p.iter().zip(u).map(|(a, b)| a * b / z).sum();
        regret = regret.max(u.iter().copied().fold(f64::MIN, f64::max) - expected);
        strategies.push(p.iter().map(|v| (v / z) as f32).collect());
        o += k;
    }
    Equilibrium { strategies, regret: regret as f32, converged: reached && residual < 1e-6 }
}

impl SigmaEngine {
    /// Predicts what `other` will do by running a decision cycle from its perspective: its
    /// goals, observations and skills (ours unless given). Agents it models in turn are
    /// predicted first, up to `depth` levels; each nested prediction `a` of agent `n` becomes
    /// evidence `Does(n,a) = 1` from the other's perspective, when that atom exists there.
    pub fn model_agent(&self, other: &OtherAgent, depth: usize) -> Result<MindModel, &'static str> {
        let mut view = match &other.skills {
            None => self.perspective(),
            Some(skills) => {
                let mut e = SigmaEngine::new();
                for s in skills {
                    e.compile_skill(s.clone())?;
                }
                e
            }
        };
        let nested = if depth > 1 {
            other.models.iter().map(|m| view.model_agent(m, depth - 1)).collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        for m in &nested {
            if let Some(a) = &m.predicted_action {
                let _ = view.set_evidence(&format!("Does({},{a})", m.agent), 1);
            }
        }
        for (name, x) in &other.evidence {
            if !view.index.contains_key(name) {
                view.register_predicate(&PredicateSchema::binary(name, PredicateRole::Context))?;
            }
            view.set_evidence(name, *x)?;
        }
        other.goals.iter().for_each(|g| view.push_goal(g));
        let out = view.cognitive_cycle();
        let actions: HashSet<&str> = view
            .vars
            .iter()
            .filter(|v| v.schema.role == PredicateRole::Action)
            .map(|v| v.schema.name.as_str())
            .collect();
        Ok(MindModel {
            agent: other.name.clone(),
            predicted_action: out.selected_action,
            action_beliefs: out
                .beliefs
                .into_iter()
                .filter(|(n, _)| actions.contains(n.as_str()))
                .map(|(n, p)| (n, p.get(1).copied().unwrap_or(0.0)))
                .collect(),
            nested,
        })
    }

    /// Predicts what several agents will do as an **equilibrium** of the game their goals make
    /// of one factor graph, as an option beside [`SigmaEngine::model_agent`] (which runs one
    /// separate graph per agent).
    ///
    /// **The graph.** Every agent's view (our knowledge, or its own skills) is copied into a
    /// joint engine with its variables renamed `agent.name`, so each keeps its own beliefs,
    /// goals and observations. Variables named in `shared` (the world the agents act in) and
    /// internal `@` variables keep their names and are one variable for all. An agent's atom
    /// `Does(other,a)` is tied by a near-hard factor to the other agent's action `a`. Every
    /// agent's observations are evidence, and what any agent observes of a shared variable
    /// holds for all.
    ///
    /// **The game.** Each agent chooses one of its options: an action on a path from one of its
    /// goals in the graph, or nothing. What it makes of an option, given what the others
    /// choose, is what its own decision phase would make of it: the posterior that the option
    /// is taken, by one round of message passing with its goals desired, every other goal not
    /// (as the decision phase treats goals not on its stack), open subgoals not assumed to
    /// hold, and the others' chosen actions taken and their other actions not. Doing nothing
    /// scores 0.5, the line a posterior must cross for its action to be a candidate at all. An
    /// agent's scores depend on what the others choose only through the graph: the `Does` ties
    /// and the shared world. These scores are the game's payoffs; they are computed for every
    /// profile of the others' choices, so the game is solved exactly, not by sampling.
    ///
    /// **The solution** is the logit quantal response equilibrium (McKelvey & Palfrey 1995):
    /// strategies in which each agent chooses each option with probability proportional to
    /// `exp(λ · its expected score)` against the others' strategies, for all agents at once.
    /// That choice rule is Sigma's own Boltzmann selection (`exp(p / temperature)`), with the
    /// others' choices uncertain. The equilibrium is traced from `λ = 0` (every option equally
    /// likely) up to the agents' precision, following the branch that starts there by
    /// predictor-corrector continuation, which selects one equilibrium where there are several
    /// (a coordination game with nothing to tell its equilibria apart stays even: no agent's
    /// prediction is settled by rounding). The precision is that of our own selection
    /// policy, since others are assumed to choose as we do: `1 / temperature` under Boltzmann
    /// selection, and otherwise 1000 (greedy: the coldest temperature selection allows; for
    /// probability matching, which is not a logit rule, too), where the equilibrium is close to
    /// a Nash equilibrium. [`JointModel::regret`] says how close.
    ///
    /// No agent acts for another's goals. The joint inference this replaced desired every
    /// agent's goals at once, so another agent's goal pulled an agent's predicted choice toward
    /// what would serve the other (and each agent's choice was read off that posterior in
    /// isolation, so the predictions need not have been best responses to each other). Here
    /// each agent's strategy answers only to its own payoff, and each is a response to the
    /// others' strategies. Its predicted action is its most probable option (`None` for
    /// nothing, or when its two likeliest options are equally likely), and its `action_beliefs`
    /// are its strategy. Nested [`OtherAgent::models`] are not used: the game takes their place.
    /// At most [`MAX_JOINT_OPTIONS`] actions per agent and [`MAX_JOINT_PROFILES`] profiles are
    /// weighed; beyond that, the actions least likely by joint inference with every agent's
    /// goals desired are left out.
    pub fn model_agents_jointly(&self, others: &[OtherAgent], shared: &[&str]) -> Result<JointModel, &'static str> {
        let names: HashSet<&str> = others.iter().map(|o| o.name.as_str()).collect();
        if names.len() != others.len() || names.iter().any(|n| n.is_empty() || n.contains('.')) {
            return Err("agents need distinct names without dots");
        }
        let mut joint = SigmaEngine::new();
        // Per agent: its own variable names and their indices in the joint engine.
        let mut own: Vec<HashMap<String, usize>> = Vec::with_capacity(others.len());
        let is_shared = |n: &str| shared.contains(&n) || crate::graph_memory::internal(n);
        for other in others {
            let mut view = match &other.skills {
                None => self.perspective(),
                Some(skills) => {
                    let mut e = SigmaEngine::new();
                    for s in skills {
                        e.compile_skill(s.clone())?;
                    }
                    e
                }
            };
            for (name, _) in &other.evidence {
                if !view.index.contains_key(name) {
                    view.register_predicate(&PredicateSchema::binary(name, PredicateRole::Context))?;
                }
            }
            for g in &other.goals {
                view.push_goal(g);
            }
            let mut map = Vec::with_capacity(view.vars.len());
            let mut mine = HashMap::new();
            for v in &view.vars {
                let name = if is_shared(&v.schema.name) {
                    v.schema.name.clone()
                } else {
                    format!("{}.{}", other.name, v.schema.name)
                };
                let schema = PredicateSchema { name: name.clone(), ..v.schema.clone() };
                let j = match joint.index.get(&name) {
                    // A shared variable keeps its first role; only its domain must agree.
                    Some(&j) if joint.vars[j].schema.domain_size != schema.domain_size => {
                        return Err("shared variable domains differ");
                    }
                    Some(&j) => j,
                    None => joint.register_predicate(&schema)?,
                };
                if joint.vars[j].range.is_none() {
                    joint.vars[j].range = v.range;
                }
                mine.insert(v.schema.name.clone(), j);
                map.push(j);
            }
            for f in view.factors.iter().filter(|f| !f.memory) {
                let mut f = f.clone();
                f.vars = f.vars.iter().map(|&v| map[v]).collect();
                joint.factors.push(f);
            }
            for s in &view.skills {
                if !joint.skills.iter().any(|k| k.skill_name == s.skill_name) {
                    joint.skills.push(s.clone());
                }
            }
            for (k, w) in &view.initial {
                joint.initial.entry(k.clone()).or_insert_with(|| w.clone());
            }
            own.push(mine);
        }
        // `Does(other,a)` in one agent's view is the other agent's action `a`.
        let mut links = crate::graph_memory::Builder::new("@joint");
        let c = PatternKind::Condact;
        for (i, mine) in own.iter().enumerate() {
            for (name, &v) in mine {
                let Some((who, action)) =
                    name.strip_prefix("Does(").and_then(|r| r.strip_suffix(')')).and_then(|r| r.split_once(','))
                else {
                    continue;
                };
                let Some(k) = others.iter().position(|o| o.name == who).filter(|&k| k != i) else { continue };
                let Some(&a) = own[k].get(action) else { continue };
                if joint.vars[a].schema.role == PredicateRole::Action && joint.vars[v].schema.domain_size == 2 {
                    links.add(vec![v, a], vec![c, c], &[2, 2], vec![0.999, 0.001, 0.001, 0.999], None);
                }
            }
        }
        let tied = links.factors.len();
        for mut f in links.factors {
            f.memory = false;
            f.learnable = false;
            joint.factors.push(f);
        }
        let n = others.len();
        // Each agent's goals, as joint variables.
        let goals: Vec<Vec<usize>> = others
            .iter()
            .zip(&own)
            .map(|(o, mine)| o.goals.iter().filter_map(|g| mine.get(g).copied()).collect())
            .collect();
        let goal_vars: HashSet<usize> = goals.iter().flatten().copied().collect();
        let mut g = SigmaEngine {
            vars: joint.vars.clone(),
            index: joint.index.clone(),
            factors: joint.factors.clone(),
            skills: joint.skills.clone(),
            initial: joint.initial.clone(),
            ..SigmaEngine::default()
        };
        // Every agent's observations are evidence: of its own variables, and of the shared
        // world, which holds for all.
        for (k, o) in others.iter().enumerate() {
            for (name, x) in &o.evidence {
                g.vars[own[k][name]].evidence = Some(*x);
            }
        }
        // Each agent's options: its own actions on a path from one of its goals (and nothing).
        let mut options: Vec<Vec<usize>> = (0..n)
            .map(|i| {
                let near: HashSet<usize> = goals[i].iter().flat_map(|&v| g.reachable(v).1).collect();
                own[i]
                    .values()
                    .copied()
                    .filter(|&j| g.vars[j].schema.role == PredicateRole::Action && near.contains(&j))
                    .collect()
            })
            .collect();
        for o in &mut options {
            o.sort_by(|&a, &b| g.vars[a].schema.name.cmp(&g.vars[b].schema.name));
        }
        let profiles = |o: &[Vec<usize>]| o.iter().try_fold(1usize, |p, x| p.checked_mul(x.len() + 1));
        if options.iter().any(|o| o.len() > MAX_JOINT_OPTIONS)
            || profiles(&options).is_none_or(|p| p > MAX_JOINT_PROFILES)
        {
            // Too many to weigh: keep the likeliest by joint inference with every goal desired.
            let p = g.infer(|v| goal_vars.contains(&v).then_some(1));
            let likely = |v: usize| p[v].get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
            for o in &mut options {
                o.sort_by(|&a, &b| likely(b).total_cmp(&likely(a)));
                o.truncate(MAX_JOINT_OPTIONS);
            }
            while profiles(&options).is_none_or(|p| p > MAX_JOINT_PROFILES) {
                let widest = (0..n).max_by_key(|&i| options[i].len()).expect("some agent");
                options[widest].pop();
            }
            for o in &mut options {
                o.sort_by(|&a, &b| g.vars[a].schema.name.cmp(&g.vars[b].schema.name));
            }
        }
        // Each agent's score for each of its options against each profile of the others'
        // choices: what its decision phase reads, the posterior that the option is taken, with
        // its own goals desired, every other goal not (as the decision phase treats goals not on
        // its stack: they are not its goals), open subgoals not assumed to hold, and the others'
        // chosen actions taken and their other actions not. Doing nothing scores 0.5, the line
        // an action's posterior must cross to be a candidate at all.
        let sizes: Vec<usize> = options.iter().map(|o| o.len() + 1).collect();
        let total = profiles(&options).expect("bounded");
        let mut payoffs: Vec<Vec<f32>> = vec![vec![0.5; n]; total];
        let owner: HashMap<usize, usize> =
            options.iter().enumerate().flat_map(|(i, o)| o.iter().map(move |&a| (a, i))).collect();
        let mut stride = 1;
        for i in 0..n {
            let mine: HashSet<usize> = goals[i].iter().copied().collect();
            let own_vars: HashSet<usize> = own[i].values().copied().collect();
            // Every profile with agent i doing nothing stands for the others' choices in it.
            for p in (0..total).filter(|p| (p / stride) % sizes[i] == 0) {
                let taken: HashSet<usize> = (0..n)
                    .filter(|&j| j != i)
                    .filter_map(|j| {
                        let stride_j: usize = sizes[..j].iter().product();
                        let c = (p / stride_j) % sizes[j];
                        (c > 0).then(|| options[j][c - 1])
                    })
                    .collect();
                let post = g.infer(|v| match g.vars[v].schema.role {
                    _ if mine.contains(&v) => Some(1),
                    PredicateRole::Action if owner.get(&v).is_some_and(|&j| j != i) => {
                        Some(usize::from(taken.contains(&v)))
                    }
                    PredicateRole::Action if !own_vars.contains(&v) => Some(0),
                    PredicateRole::Goal | PredicateRole::Subgoal => Some(0),
                    _ => None,
                });
                for (k, &a) in options[i].iter().enumerate() {
                    let score = post[a].get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
                    payoffs[p + (k + 1) * stride][i] = score;
                }
            }
            stride *= sizes[i];
        }
        let precision = self.selection.temperature_after(self.decisions).map_or(GREEDY_PRECISION, |t| 1.0 / t);
        let eq = logit_equilibrium(&payoffs, &sizes, precision);
        let models = others
            .iter()
            .enumerate()
            .map(|(i, other)| {
                let prefix = format!("{}.", other.name);
                let unprefix = |v: usize| {
                    let n = &g.vars[v].schema.name;
                    n.strip_prefix(&prefix).unwrap_or(n).to_string()
                };
                let sigma = &eq.strategies[i];
                let mut order: Vec<usize> = (0..sigma.len()).collect();
                order.sort_by(|&a, &b| sigma[b].total_cmp(&sigma[a]));
                let clear = order.get(1).is_none_or(|&second| sigma[order[0]] - sigma[second] > 1e-3);
                let predicted = (clear && order[0] > 0).then(|| unprefix(options[i][order[0] - 1]));
                MindModel {
                    agent: other.name.clone(),
                    predicted_action: predicted,
                    action_beliefs: options[i].iter().zip(&sigma[1..]).map(|(&v, &p)| (unprefix(v), p)).collect(),
                    nested: Vec::new(),
                }
            })
            .collect();
        Ok(JointModel {
            agents: models,
            variables: joint.vars.len(),
            links: tied,
            profiles: total,
            precision,
            regret: eq.regret,
            converged: eq.converged,
        })
    }

    /// Our knowledge without our working memory, goals, memories or learned models.
    fn perspective(&self) -> SigmaEngine {
        let mut e = SigmaEngine {
            vars: self.vars.clone(),
            index: self.index.clone(),
            factors: self.factors.iter().filter(|f| !f.memory).cloned().collect(),
            skills: self.skills.clone(),
            initial: self.initial.clone(),
            ..SigmaEngine::default()
        };
        e.vars.iter_mut().for_each(|v| v.evidence = None);
        e
    }

    /// Attention: when a budget is set, only the most salient factors take part in this
    /// cycle's elaboration. Salience is the posterior of `@Attend(f)` in an attention graph
    /// solved by the engine's message passing: evidence from the factor's utility and its
    /// relevance (on a path from a stacked goal or not), raised by the surprise of its
    /// variables, which factors sharing a variable share.
    pub(crate) fn attend(&self, surprise: &[f32]) -> Option<Vec<bool>> {
        let k = self.attention_budget?;
        let relevant: HashSet<usize> =
            self.goal_stack.iter().filter_map(|g| self.index.get(g)).flat_map(|&v| self.reachable(v).0).collect();
        // Attention is inferred by message passing, in a graph of its own: `@Attend(f)` for each
        // skill factor, with its utility and its relevance to the stacked goals as evidence, and
        // `@Novel(v)` for each surprising variable, which raises the attention of every factor
        // that touches it.
        let mut g = SigmaEngine::new();
        let mut b = crate::graph_memory::Builder::new("@attention");
        let var = |g: &mut SigmaEngine, name: String| {
            g.register_predicate(&crate::PredicateSchema { name, domain_size: 2, role: crate::PredicateRole::Context })
                .expect("fresh names")
        };
        let c = crate::PatternKind::Condact;
        let mut attend: Vec<(usize, usize)> = Vec::new();
        let mut novel: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for (fi, f) in self.factors.iter().enumerate().filter(|(_, f)| !f.memory) {
            let a = var(&mut g, format!("@Attend({fi})"));
            attend.push((fi, a));
            let u = f.utility_score.clamp(0.01, 0.99);
            b.add(vec![a], vec![c], &[2], vec![1.0 - u, u], None);
            let r = if relevant.contains(&fi) { 0.8 } else { 0.2 };
            b.add(vec![a], vec![c], &[2], vec![1.0 - r, r], None);
            for &v in &f.vars {
                let s = surprise.get(v).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                if s <= 0.0 {
                    continue;
                }
                let n = *novel.entry(v).or_insert_with(|| {
                    let n = var(&mut g, format!("@Novel({v})"));
                    b.add(vec![n], vec![c], &[2], vec![1.0 - s, s], None);
                    n
                });
                // A novel variable doubles the odds of attending to the factors it is in.
                b.add(vec![n, a], vec![c, c], &[2, 2], vec![1.0, 1.0, 1.0, 2.0], None);
            }
        }
        g.factors.extend(b.factors);
        let p = g.infer(|_| None);
        let mut ranked: Vec<(usize, f32)> = attend.iter().map(|&(fi, a)| (fi, p[a][1])).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        // Memories and models are always attended and take no part of the budget.
        let mut mask: Vec<bool> = self.factors.iter().map(|f| f.memory).collect();
        ranked.iter().take(k).for_each(|&(fi, _)| mask[fi] = true);
        Some(mask)
    }
}
