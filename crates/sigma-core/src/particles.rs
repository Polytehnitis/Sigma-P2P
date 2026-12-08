//! Particle-based message passing over continuous variables, in the style of PySigma.
//!
//! With `SigmaEngine::particle_count` set, each continuous variable is represented inside
//! the graph by a set of particles instead of its fixed regions. Factor functions are
//! evaluated at the particles' exact values (analytic piecewise-linear and Gaussian forms
//! directly, tables through their regions), messages are vectors over the particles, and
//! importance weights (prior density / proposal density) keep the sums over particles
//! unbiased estimates of the integrals that sum-product needs (particle belief propagation).
//! An `Action` slot, which sends its factor no belief, sends the importance weights alone (the
//! uniform measure over the range, seen through the particles). Max-product maximizes instead
//! of integrating, so it weighs particles by the prior density alone, and a region's belief is
//! the largest of its particles' beliefs, not their sum.
//! After each round, every variable's particles are resampled from its belief with a
//! Gaussian kernel folded back into the range at both ends, which focuses them where the
//! posterior mass is.
//!
//! Variational message passing and expectation propagation are defined on the exact path or
//! the grid only: under them, `particle_belief` draws its particles from that posterior.
//!
//! Discrete variables and the rest of the cycle are unchanged: beliefs over continuous
//! variables are reported both as particles and as region histograms.

use crate::exact::Belief;
use crate::{normalize, Particles, SigmaEngine, MAX_FACTOR_VALUE, MAX_TABLE_LEN};
use ndarray::{ArrayD, IxDyn};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::{BTreeMap, HashMap};

/// Resampling rounds of particle message passing.
const ROUNDS: usize = 4;
/// Most particles per continuous variable.
pub const MAX_PARTICLES: usize = 512;
/// Particles used by `particle_belief` when `particle_count` is not set.
pub const DEFAULT_PARTICLES: usize = 64;

impl Particles {
    /// Draws `n` equally weighted particles in proportion to the weights.
    pub fn resample(&self, n: usize, rng: &mut impl Rng) -> Particles {
        let total: f32 = self.weights.iter().sum();
        let values = (0..n)
            .map(|_| {
                let mut u = rng.gen::<f32>() * total;
                let k = self.weights.iter().position(|w| {
                    u -= w;
                    u < 0.0
                });
                self.values[k.unwrap_or(self.values.len() - 1)]
            })
            .collect();
        Particles { values, weights: vec![1.0 / n.max(1) as f32; n] }
    }

    pub fn variance(&self) -> f32 {
        let z: f32 = self.weights.iter().sum();
        let m = self.mean();
        self.values.iter().zip(&self.weights).map(|(x, w)| w * (x - m).powi(2)).sum::<f32>() / z
    }
}

/// A continuous variable's particles during one inference, with the proposal density each
/// was drawn from. A delta domain is one exact value (continuous evidence).
struct Domain {
    points: Vec<f32>,
    proposal: Vec<f32>,
    delta: bool,
}

/// A weighted Gaussian kernel density on `[lo, hi)`, each kernel folded back into the range by
/// reflection at both ends as often as it reaches past them. [`Kde::sample`] draws from exactly
/// [`Kde::density`], so importance weights `p(x)/q(x)` built from them stay unbiased near the
/// ends of the range as well.
struct Kde {
    points: Vec<f32>,
    weights: Vec<f32>,
    h: f32,
    lo: f32,
    hi: f32,
}

impl Kde {
    fn new(points: &[f32], weights: &[f32], (lo, hi): (f32, f32)) -> Self {
        let weights = normalize(weights.to_vec());
        let p = Particles { values: points.to_vec(), weights: weights.clone() };
        let n = points.len().max(1) as f32;
        let h = (1.06 * p.variance().sqrt() * n.powf(-0.2)).max((hi - lo) * 1e-3);
        Kde { points: points.to_vec(), weights, h, lo, hi }
    }

    /// The density of the folded kernels at `x`. Folding `y ~ N(p, h²)` onto `[lo, hi)` (see
    /// [`fold`]) sends to `x` every `y = x + 2kL` and `y = 2·lo - x + 2kL` (`L = hi - lo`, `k`
    /// any integer), so the density sums the kernel over those images of `p` that lie within
    /// [`KERNEL_REACH`] bandwidths of `x` (the rest add under 1e-14 of a kernel's peak).
    fn density(&self, x: f32) -> f32 {
        let (lo, hi, h, x) = (f64::from(self.lo), f64::from(self.hi), f64::from(self.h), f64::from(x));
        let period = 2.0 * (hi - lo);
        let norm = 1.0 / (h * (2.0 * std::f64::consts::PI).sqrt());
        let images = |c: f64| -> f64 {
            // Images c + k·period within reach of x.
            let first = ((x - c - KERNEL_REACH * h) / period).ceil() as i64;
            let last = ((x - c + KERNEL_REACH * h) / period).floor() as i64;
            (first..=last).map(|k| (-0.5 * ((x - c - k as f64 * period) / h).powi(2)).exp()).sum()
        };
        let total: f64 = self
            .points
            .iter()
            .zip(&self.weights)
            .map(|(&p, &w)| f64::from(w) * (images(f64::from(p)) + images(2.0 * lo - f64::from(p))))
            .sum();
        (total * norm) as f32
    }

    /// A draw: a particle by its weight, a Gaussian step from it, folded into the range.
    fn sample(&self, rng: &mut impl Rng) -> f32 {
        let k = Particles { values: self.points.clone(), weights: self.weights.clone() }.resample(1, rng).values[0];
        let y = f64::from(k) + f64::from(self.h) * f64::from(normal(rng));
        let x = fold(y, f64::from(self.lo), f64::from(self.hi)) as f32;
        // Rounding to f32 can land on `hi` itself, which is outside `[lo, hi)`.
        x.clamp(self.lo, self.hi.next_down().max(self.lo))
    }
}

/// How many bandwidths from `x` a kernel image still counts in [`Kde::density`].
const KERNEL_REACH: f64 = 8.0;

/// `y` reflected back into `[lo, hi]` at both ends as often as needed: the path of a point
/// bouncing between the ends.
fn fold(y: f64, lo: f64, hi: f64) -> f64 {
    let span = hi - lo;
    let t = (y - lo).rem_euclid(2.0 * span);
    lo + if t > span { 2.0 * span - t } else { t }
}

fn normal(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.gen::<f32>().max(f32::MIN_POSITIVE);
    let u2: f32 = rng.gen();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Region beliefs of every variable, and the particles of the continuous ones.
pub(crate) type ParticleBeliefs = (Vec<Vec<f32>>, HashMap<usize, Particles>);

impl SigmaEngine {
    /// The posterior of a continuous predicate as a particle message, given working memory
    /// alone. Uses `particle_count` particles (or `DEFAULT_PARTICLES`).
    ///
    /// Under variational message passing or expectation propagation, which are not defined on
    /// particles, the particles are drawn (equally weighted, seeded by `particle_seed`) from the
    /// posterior those compute on the exact path or the grid.
    pub fn particle_belief(&self, name: &str) -> Option<Particles> {
        let v = *self.index.get(name)?;
        let n = self.particle_count.unwrap_or(DEFAULT_PARTICLES);
        if self.inference.grid_only() {
            self.vars[v].range?;
            let mut rng = StdRng::seed_from_u64(self.particle_seed);
            return self.posterior_draws(v, n.clamp(1, MAX_PARTICLES), &mut rng);
        }
        self.infer_particles(&|_| None, n)?.1.remove(&v)
    }

    /// `n` equally weighted draws from the posterior of continuous variable `v` without
    /// particles: from the exact piecewise-linear density where that path applies (all at the
    /// value itself for exact evidence), else from the region posterior (a region by its
    /// probability, then a uniform point inside it).
    pub(crate) fn posterior_draws(&self, v: usize, n: usize, rng: &mut impl Rng) -> Option<Particles> {
        let (lo, hi) = self.vars[v].range?;
        let weights = vec![1.0 / n.max(1) as f32; n];
        if let Some(state) = self.exact_state(&|_| None) {
            let values = match state.belief(self, v, None) {
                Belief::Point(x) => vec![x as f32; n],
                Belief::Density(p) => (0..n)
                    .map(|_| p.sample_1d(rng).map(|x| (x as f32).clamp(lo, hi.next_down().max(lo))))
                    .collect::<Option<_>>()?,
            };
            return Some(Particles { values, weights });
        }
        let post = self.infer(|_| None).swap_remove(v);
        let width = (hi - lo) / post.len() as f32;
        let values = (0..n)
            .map(|_| {
                let mut u: f32 = rng.gen::<f32>() * post.iter().sum::<f32>();
                let r = post.iter().position(|p| {
                    u -= p;
                    u < 0.0
                });
                let r = r.unwrap_or(post.len() - 1);
                (lo + (r as f32 + rng.gen::<f32>()) * width).min(hi.next_down())
            })
            .collect();
        Some(Particles { values, weights })
    }

    /// Particle belief propagation. Returns region beliefs for every variable plus the
    /// particle beliefs of continuous ones, or `None` when there is nothing continuous to do
    /// (or a particle table would be too large), in which case the caller uses the grid.
    #[allow(clippy::type_complexity)]
    pub(crate) fn infer_particles(&self, clamp: &dyn Fn(usize) -> Option<usize>, n: usize) -> Option<ParticleBeliefs> {
        self.infer_particles_traced(clamp, n, None)
    }

    /// [`SigmaEngine::infer_particles`], recording every sweep of every round in `trace`
    /// (messages are vectors over the particles of that round).
    pub(crate) fn infer_particles_traced(
        &self,
        clamp: &dyn Fn(usize) -> Option<usize>,
        n: usize,
        mut trace: Option<&mut crate::inspect::Recorder>,
    ) -> Option<ParticleBeliefs> {
        // VMP and EP are defined on the exact path and the grid only: their projections read a
        // message as a density over sorted region centres, which particles are not.
        if self.inference.grid_only() {
            return None;
        }
        let maximize = self.inference == crate::Inference::MaxProduct;
        let n = n.clamp(1, MAX_PARTICLES);
        let cont: Vec<usize> = (0..self.vars.len())
            .filter(|&v| self.vars[v].range.is_some() && self.factors.iter().any(|f| f.vars.contains(&v)))
            .collect();
        if cont.is_empty() {
            return None;
        }
        let mut rng = StdRng::seed_from_u64(self.particle_seed);
        let grid = self.grid_prior(&clamp);
        let mut doms: BTreeMap<usize, Domain> =
            cont.iter().map(|&v| (v, self.initial_domain(v, clamp, n, &mut rng))).collect();
        let mut beliefs = Vec::new();
        for round in 0..ROUNDS {
            // Sum-product integrates over each variable, so a particle drawn from proposal q
            // weighs p(x)/q(x); max-product only compares values, so it weighs p(x).
            let weight = |q: f32, p: f32| if maximize { p } else { p / q.max(1e-12) };
            let prior: Vec<Vec<f32>> = (0..self.vars.len())
                .map(|v| match doms.get(&v) {
                    Some(d) if d.delta => vec![1.0],
                    Some(d) => d
                        .points
                        .iter()
                        .zip(&d.proposal)
                        .map(|(&x, &q)| weight(q, self.prior_density(v, x, clamp)))
                        .collect(),
                    None => grid[v].clone(),
                })
                .collect();
            // What an `Action` slot sends its factor: no belief, only the measure the sum over
            // the particles integrates against (uniform over the range: 1/q per particle).
            let base: Vec<Vec<f32>> = (0..self.vars.len())
                .map(|v| match doms.get(&v) {
                    Some(d) if d.delta => vec![1.0],
                    Some(d) => normalize(d.proposal.iter().map(|&q| weight(q, 1.0)).collect()),
                    None => normalize(vec![1.0; grid[v].len()]),
                })
                .collect();
            let owned: Vec<Option<ArrayD<f32>>> = (0..self.factors.len())
                .map(|fi| {
                    if self.factors[fi].vars.iter().any(|v| doms.contains_key(v)) {
                        self.particle_table(fi, &doms).map(Some)
                    } else {
                        Some(None)
                    }
                })
                .collect::<Option<_>>()?;
            let tables: Vec<&ArrayD<f32>> =
                self.factors.iter().zip(&owned).map(|(f, t)| t.as_ref().unwrap_or(&f.table)).collect();
            if let Some(t) = trace.as_deref_mut() {
                t.round = round;
            }
            let msgs = self.message_passing_traced(&prior, &tables, Some(&base), trace.as_deref_mut());
            beliefs = self.beliefs(&prior, &msgs);
            if round + 1 < ROUNDS {
                for (&v, d) in doms.iter_mut().filter(|(_, d)| !d.delta) {
                    let kde = Kde::new(&d.points, &beliefs[v], self.vars[v].range.expect("continuous"));
                    let points: Vec<f32> = (0..n).map(|_| kde.sample(&mut rng)).collect();
                    let proposal = points.iter().map(|&x| kde.density(x)).collect();
                    *d = Domain { points, proposal, delta: false };
                }
            }
        }
        let mut particles = HashMap::new();
        let regions = (0..self.vars.len())
            .map(|v| match doms.get(&v) {
                Some(d) => {
                    // A region's mass sums its particles' weights; its max-marginal is the largest
                    // of their max-marginals (summing would count how densely the proposal
                    // sampled the region, not how good its best value is).
                    let mut hist = vec![0.0f32; self.vars[v].schema.domain_size];
                    for (&x, &w) in d.points.iter().zip(&beliefs[v]) {
                        let r = &mut hist[self.region(v, x)];
                        *r = if maximize { r.max(w) } else { *r + w };
                    }
                    particles.insert(v, Particles { values: d.points.clone(), weights: beliefs[v].clone() });
                    normalize(hist)
                }
                None => beliefs[v].clone(),
            })
            .collect();
        Some((regions, particles))
    }

    fn region(&self, v: usize, x: f32) -> usize {
        let (lo, hi) = self.vars[v].range.expect("continuous");
        let bins = self.vars[v].schema.domain_size;
        (((x - lo) / (hi - lo) * bins as f32).floor().max(0.0) as usize).min(bins - 1)
    }

    /// First particles: the exact value, the evidenced region, the perceived particles or
    /// regions, or the whole range.
    fn initial_domain(&self, v: usize, clamp: &dyn Fn(usize) -> Option<usize>, n: usize, rng: &mut impl Rng) -> Domain {
        let (lo, hi) = self.vars[v].range.expect("continuous");
        let width = (hi - lo) / self.vars[v].schema.domain_size as f32;
        let in_region = |r: usize, rng: &mut StdRng| lo + (r as f32 + rng.gen::<f32>()) * width;
        let mut rng = StdRng::seed_from_u64(rng.gen());
        let evidence = self.vars[v].evidence;
        if let Some(r) = evidence.or_else(|| clamp(v)) {
            if let (Some(_), Some(&x)) = (evidence, self.exact.get(&v)) {
                return Domain { points: vec![x], proposal: vec![1.0], delta: true };
            }
            let points = (0..n).map(|_| in_region(r, &mut rng)).collect();
            return Domain { points, proposal: vec![1.0 / width; n], delta: false };
        }
        if let Some(p) = self.particle_percepts.get(&v) {
            let kde = Kde::new(&p.values, &p.weights, (lo, hi));
            let points: Vec<f32> = (0..n).map(|_| kde.sample(&mut rng)).collect();
            let proposal = points.iter().map(|&x| kde.density(x)).collect();
            return Domain { points, proposal, delta: false };
        }
        if let Some(dist) = self.percepts.get(&v) {
            let regions = Particles { values: (0..dist.len()).map(|r| r as f32).collect(), weights: dist.clone() };
            let points: Vec<f32> =
                regions.resample(n, &mut rng).values.iter().map(|&r| in_region(r as usize, &mut rng)).collect();
            let proposal = points.iter().map(|&x| dist[self.region(v, x)] / width).collect();
            return Domain { points, proposal, delta: false };
        }
        let points = (0..n).map(|_| lo + rng.gen::<f32>() * (hi - lo)).collect();
        Domain { points, proposal: vec![1.0 / (hi - lo); n], delta: false }
    }

    /// Density of what working memory says about `v` at `x`.
    fn prior_density(&self, v: usize, x: f32, clamp: &dyn Fn(usize) -> Option<usize>) -> f32 {
        let (lo, hi) = self.vars[v].range.expect("continuous");
        let width = (hi - lo) / self.vars[v].schema.domain_size as f32;
        if let Some(r) = self.vars[v].evidence.or_else(|| clamp(v)) {
            return if self.region(v, x) == r { 1.0 / width } else { 0.0 };
        }
        if let Some(p) = self.particle_percepts.get(&v) {
            return Kde::new(&p.values, &p.weights, (lo, hi)).density(x);
        }
        if let Some(dist) = self.percepts.get(&v) {
            return dist[self.region(v, x)] / width;
        }
        1.0 / (hi - lo)
    }

    /// A factor's table over the current particles: analytic functions at the exact values
    /// (scaled by any learning applied to their region), tables through their regions.
    fn particle_table(&self, fi: usize, doms: &BTreeMap<usize, Domain>) -> Option<ArrayD<f32>> {
        let f = &self.factors[fi];
        let dims: Vec<usize> =
            f.vars.iter().map(|v| doms.get(v).map_or(self.vars[*v].schema.domain_size, |d| d.points.len())).collect();
        dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).filter(|&n| n <= 4 * MAX_TABLE_LEN)?;
        let init = self.initial.get(&f.skill.skill_name)?;
        let shape = f.table.shape().to_vec();
        Some(ArrayD::from_shape_fn(IxDyn(&dims), |idx| {
            let point = |s: usize| doms.get(&f.vars[s]).map(|d| d.points[idx[s]]);
            let grid: Vec<usize> =
                (0..dims.len()).map(|s| point(s).map_or(idx[s], |x| self.region(f.vars[s], x))).collect();
            let live = f.table[IxDyn(&grid)];
            let value = match &f.analytic {
                None => live,
                Some(a) => {
                    let coords: Vec<f32> = (0..dims.len()).map(|s| point(s).unwrap_or(idx[s] as f32)).collect();
                    let flat = grid.iter().zip(&shape).fold(0, |acc, (&g, &d)| acc * d + g);
                    let i0 = init.get(f.weight_index(flat)).copied().unwrap_or(0.0);
                    if i0 > 0.0 {
                        a.eval(&coords) * live / i0
                    } else {
                        live
                    }
                }
            };
            value.clamp(0.0, MAX_FACTOR_VALUE)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_draws_follow_the_kernel_density() {
        // Audit 1.C.2: draws were reflected once at each end and then clamped, while the density
        // counted one reflection per end, so near the ends importance weights p/q were biased.
        // Two particles at the ends of [0, 1) give a bandwidth of about half the range, so many
        // draws bounce more than once.
        let kde = Kde::new(&[0.02, 0.98], &[1.0, 1.0], (0.0, 1.0));
        assert!(kde.h > 0.4, "{}", kde.h);
        let bins = 10;
        let cells = 1000;
        let mass: Vec<f64> = (0..bins)
            .map(|b| {
                (0..cells)
                    .map(|i| f64::from(kde.density((b as f32 + (i as f32 + 0.5) / cells as f32) / bins as f32)))
                    .sum::<f64>()
                    / (cells * bins) as f64
            })
            .collect();
        let total: f64 = mass.iter().sum();
        assert!((total - 1.0).abs() < 1e-3, "the density integrates to {total}");
        let mut rng = StdRng::seed_from_u64(11);
        let draws = 200_000;
        let mut hist = vec![0.0f64; bins];
        for _ in 0..draws {
            let x = kde.sample(&mut rng);
            assert!((0.0..1.0).contains(&x), "{x}");
            hist[((x * bins as f32) as usize).min(bins - 1)] += 1.0 / f64::from(draws);
        }
        for b in 0..bins {
            assert!((hist[b] - mass[b]).abs() < 0.005, "bin {b}: drawn {} vs density {}", hist[b], mass[b]);
        }
    }
}
