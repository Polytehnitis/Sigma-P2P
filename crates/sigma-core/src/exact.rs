//! Exact message passing over continuous variables with piecewise-linear functions.
//!
//! Unless `SigmaEngine::tabulate_continuous` is set (or particles are in use), a graph with
//! continuous variables is solved on [`Plm`]s, as in Sigma: every factor function becomes a
//! piecewise-linear function whose slices fall only where the function changes (a
//! piecewise-linear conditional keeps its own pieces, not the region grid), every message is
//! a one-dimensional piecewise-linear density, and each factor-to-variable message is the
//! exact integral of the factor times its incoming messages. Continuous evidence set with
//! `set_value` stays an exact point. A discrete variable is a dimension of unit slices, so on
//! a purely discrete graph this is ordinary sum-product.
//!
//! Beliefs still come out as region histograms (each region's exact mass) for the rest of the
//! cycle; [`SigmaEngine::density`] gives the exact posterior density, and
//! `expected_value` its exact mean. Gradient learning keeps updating the region tables, and
//! a learned change scales the exact function region by region.

use crate::plm::{merge_bounds, Plm, MAX_REGIONS, MAX_SLICES};
use crate::program::{Analytic, Function};
use crate::{Damping, PatternKind, SigmaEngine, BP_ITERS};

/// Message changes (L1) below this end message passing.
const TOLERANCE: f64 = 1e-5;
/// Weight of one piecewise-linear region against a table entry, when deciding whether a
/// sweep is worth running on several threads.
const EXACT_WORK: usize = 64;
/// Most combinations of the other slots' quadrature nodes per value of a VMP message.
const MAX_VMP_NODES: usize = 4_000;
/// How closely a message laid out from its log-density follows it (see [`layout`]): each
/// piece's chord, times the message's cavity, is within this share of the peak of the message
/// times its cavity of the curve at its middle.
const LAYOUT_TOLERANCE: f64 = 1e-4;
/// Deepest halving of one span when laying a message out.
const MAX_LAYOUT_DEPTH: usize = 30;

/// Quadrature nodes `(x, weight)` for the expectation over density `q`, over the slices of
/// `q` and of `function_bounds` together: 3 Gauss–Legendre nodes per slice (or the midpoint
/// when `gauss` is false), weighted by `q` there. The weights sum to 1.
fn quadrature(function_bounds: &[f64], q: &Plm, gauss: bool) -> Vec<(f64, f64)> {
    const NODES: [(f64, f64); 3] =
        [(-0.774_596_669_241_483_4, 5.0 / 9.0), (0.0, 8.0 / 9.0), (0.774_596_669_241_483_4, 5.0 / 9.0)];
    let bounds = merge_bounds(function_bounds, &q.bounds[0]);
    let mut out = Vec::new();
    for w in bounds.windows(2) {
        let (c, h) = ((w[0] + w[1]) / 2.0, (w[1] - w[0]) / 2.0);
        if gauss {
            for (t, wt) in NODES {
                let x = c + h * t;
                out.push((x, wt * h * q.eval(&[x]).max(0.0)));
            }
        } else {
            out.push((c, 2.0 * h * q.eval(&[c]).max(0.0)));
        }
    }
    let z: f64 = out.iter().map(|p| p.1).sum();
    if z > 0.0 {
        out.iter_mut().for_each(|p| p.1 /= z);
        out.retain(|p| p.1 > 0.0);
    }
    out
}

/// What a variable's prior or belief is: a density, or an exact point (continuous evidence).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Belief {
    Density(Plm),
    Point(f64),
}

/// Priors and converged messages of one exact inference.
pub(crate) struct ExactState {
    prior: Vec<Belief>,
    /// Per factor, per slot: the factor-to-variable message.
    msgs: Vec<Vec<Plm>>,
    /// Per factor, per slot: an EP message's Gaussian, when it is one (see [`Site`]).
    sites: Vec<Vec<Option<Site>>>,
}

/// An expectation-propagation message into a continuous variable, in the Gaussian family:
/// `exp(-precision·x²/2 + shift·x)`, by its natural parameters. A uniform message is the site
/// with both zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Site {
    pub(crate) precision: f64,
    pub(crate) shift: f64,
}

impl Site {
    /// Damping in natural parameters: `(1 - t)·self + t·old`. The result is again a Gaussian
    /// (a convex mix of two Gaussian densities would not be).
    fn mix(self, old: Site, t: f64) -> Site {
        Site {
            precision: (1.0 - t) * self.precision + t * old.precision,
            shift: (1.0 - t) * self.shift + t * old.shift,
        }
    }

    fn log_value(self, x: f64) -> f64 {
        -0.5 * self.precision * x * x + self.shift * x
    }
}

/// A new message, with (for an EP site) the site and its cavity's natural parameters.
pub(crate) type Update = (Plm, Option<(Site, Site)>);

/// A message's log-density, as a function of its variable's value.
type LogDensity<'a> = Box<dyn Fn(f64) -> f64 + 'a>;

impl SigmaEngine {
    /// Whether this graph is solved exactly: it has a continuous variable that a factor uses,
    /// and neither particles (for an inference that runs on them) nor the fixed grid were asked
    /// for.
    pub(crate) fn uses_exact(&self) -> bool {
        (self.particle_count.is_none() || self.inference.grid_only())
            && !self.tabulate_continuous
            && self.factors.iter().any(|f| f.vars.iter().any(|&v| self.vars[v].range.is_some()))
    }

    /// The exact posterior density of a continuous predicate given working memory, as a
    /// piecewise-linear function over its range (`None` for a discrete predicate, or when the
    /// value is known exactly: see `expected_value`).
    pub fn density(&self, name: &str) -> Option<Plm> {
        let v = *self.index.get(name)?;
        self.vars[v].range?;
        let state = self.exact_state(&|_| None)?;
        match state.belief(self, v, None) {
            Belief::Density(p) => Some(p),
            Belief::Point(_) => None,
        }
    }

    /// The exact posterior mean of continuous predicate `v`, if exact inference applies.
    pub(crate) fn exact_mean(&self, v: usize) -> Option<f32> {
        let state = self.exact_state(&|_| None)?;
        Some(match state.belief(self, v, None) {
            Belief::Density(p) => p.mean() as f32,
            Belief::Point(x) => x as f32,
        })
    }

    /// Region beliefs of every variable by exact inference, or `None` when it does not apply.
    pub(crate) fn infer_exact(&self, clamp: &dyn Fn(usize) -> Option<usize>) -> Option<Vec<Vec<f32>>> {
        let state = self.exact_state(clamp)?;
        Some((0..self.vars.len()).map(|v| state.grid_belief(self, v, None)).collect())
    }

    /// Runs exact message passing to quiescence.
    pub(crate) fn exact_state(&self, clamp: &dyn Fn(usize) -> Option<usize>) -> Option<ExactState> {
        self.exact_state_traced(clamp, None)
    }

    /// [`SigmaEngine::exact_state`], recording every sweep in `trace` (each piecewise-linear
    /// message as its mass on the variable's regions).
    pub(crate) fn exact_state_traced(
        &self,
        clamp: &dyn Fn(usize) -> Option<usize>,
        mut trace: Option<&mut crate::inspect::Recorder>,
    ) -> Option<ExactState> {
        if !self.uses_exact() {
            return None;
        }
        let functions: Vec<Plm> = (0..self.factors.len()).map(|fi| self.factor_plm(fi)).collect::<Option<_>>()?;
        let prior: Vec<Belief> = (0..self.vars.len()).map(|v| self.exact_prior(v, clamp)).collect();
        let uniform = |v: usize| self.uniform(v);
        let maximize = self.inference == crate::Inference::MaxProduct;
        let variational = self.inference == crate::Inference::VariationalMessagePassing;
        let ep = self.inference == crate::Inference::ExpectationPropagation;
        let gaussian_slot = |v: usize| ep && self.vars[v].range.is_some();
        let mut state = ExactState {
            msgs: self.factors.iter().map(|f| f.vars.iter().map(|&v| uniform(v)).collect()).collect(),
            // EP's messages into continuous variables start as the uniform site.
            sites: self
                .factors
                .iter()
                .map(|f| {
                    f.vars.iter().map(|&v| gaussian_slot(v).then_some(Site { precision: 0.0, shift: 0.0 })).collect()
                })
                .collect(),
            prior,
        };
        // Exact messages are costly: a graph of a few dozen factors is worth spreading.
        let threads = self.worker_threads(functions.iter().map(|p| p.regions() * EXACT_WORK).sum());
        let mut damping = Damping::default();
        for _ in 0..BP_ITERS {
            let raw: Vec<Vec<Update>> = crate::par_map(self.factors.len(), threads, |fi| {
                let f = &self.factors[fi];
                if self.masked(fi) {
                    return f.vars.iter().map(|&v| (uniform(v), None)).collect();
                }
                let inbound: Vec<Belief> = f
                    .vars
                    .iter()
                    .enumerate()
                    .map(|(s, &v)| match f.kinds[s] {
                        PatternKind::Action => Belief::Density(uniform(v)),
                        // Mean field: the other variables' whole beliefs, not cavities.
                        _ if variational => state.belief(self, v, None),
                        _ => state.belief(self, v, Some((fi, s))),
                    })
                    .collect();
                (0..f.vars.len())
                    .map(|s| {
                        if f.kinds[s] == PatternKind::Condition {
                            return (uniform(f.vars[s]), None);
                        }
                        if variational {
                            let cavity = state.belief(self, f.vars[s], Some((fi, s)));
                            return (self.vmp_message(fi, s, &functions[fi], &inbound, &cavity), None);
                        }
                        let mut g = functions[fi].clone();
                        for j in (0..f.vars.len()).rev().filter(|&j| j != s) {
                            g = match &inbound[j] {
                                Belief::Point(x) => g.substitute(j, *x),
                                // Max-product, or a multi-valued predicate: maximized over.
                                Belief::Density(m) if maximize || !self.options_of(f.vars[j]).unique => {
                                    g.mul_max_out(j, m)
                                }
                                Belief::Density(m) => g.mul_sum_out(j, m),
                            };
                        }
                        let msg = nonnegative(g).simplified().normalized();
                        if gaussian_slot(f.vars[s]) {
                            // EP's cavity is the variable's belief without this factor, on an
                            // `Action` slot too: there the variable's belief does not flow into
                            // the factor, but the message still meets it in that belief.
                            if let Some((cavity, natural)) = state.ep_cavity(self, f.vars[s], (fi, s)) {
                                return self.ep_project_plm(f.vars[s], &cavity, natural, msg);
                            }
                        }
                        (msg, None)
                    })
                    .collect()
            });
            // The largest change the undamped update makes: the residual, which decides
            // convergence.
            let delta = raw
                .iter()
                .flatten()
                .zip(state.msgs.iter().flatten())
                .fold(0.0f64, |m, ((a, _), b)| m.max(a.l1_distance(b)));
            damping.observe(delta, TOLERANCE);
            let next: Vec<Vec<Update>> = if damping.share > 0.0 {
                let t = damping.share;
                raw.into_iter()
                    .enumerate()
                    .map(|(fi, slots)| {
                        slots
                            .into_iter()
                            .enumerate()
                            .map(|(s, update)| {
                                let v = self.factors[fi].vars[s];
                                self.damped(v, update, &state.msgs[fi][s], state.sites[fi][s], t)
                            })
                            .collect()
                    })
                    .collect()
            } else {
                raw
            };
            let (next, sites): (Vec<Vec<Plm>>, Vec<Vec<Option<Site>>>) = next
                .into_iter()
                .map(|slots| slots.into_iter().map(|(m, site)| (m, site.map(|(site, _)| site))).unzip())
                .unzip();
            if let Some(t) = trace.as_deref_mut() {
                let masses = |msgs: &[Vec<Plm>]| -> Vec<Vec<Vec<f32>>> {
                    msgs.iter()
                        .zip(&self.factors)
                        .map(|(fm, f)| {
                            fm.iter()
                                .zip(&f.vars)
                                .map(|(m, &v)| m.masses(&self.grid_bounds(v)).into_iter().map(|x| x as f32).collect())
                                .collect()
                        })
                        .collect()
                };
                t.record(&masses(&state.msgs), &masses(&next), delta as f32);
            }
            state.msgs = next;
            state.sites = sites;
            if delta < TOLERANCE {
                break;
            }
        }
        Some(state)
    }

    /// A new message into `v` mixed with the old one (`old`, with its site `old_site`), the old
    /// one's share being `t`. An EP site is mixed in its natural parameters, so it stays a
    /// Gaussian: halfway between N(0, 1) and N(4, 1) is N(2, 1), where mixing the densities
    /// would give a two-humped curve of variance 5. A VMP message `exp(E_q[ln f])` is mixed in
    /// log space, its natural parameters; any other message linearly.
    pub(crate) fn damped(&self, v: usize, new: Update, old: &Plm, old_site: Option<Site>, t: f64) -> Update {
        match (new, old_site) {
            ((_, Some((site, cavity))), Some(old_site)) => {
                let mixed = site.mix(old_site, t);
                (self.site_message(v, mixed, cavity), Some((mixed, cavity)))
            }
            ((msg, _), _) if self.inference == crate::Inference::VariationalMessagePassing => {
                (geometric_mix(&msg, old, t), None)
            }
            ((msg, _), _) => (msg.mix_1d(old, t).normalized(), None),
        }
    }

    /// Variational message passing on exact functions: the message into slot `s` (variable
    /// `v`) is `exp(E_q[ln f])`, the expectation over the other slots' whole beliefs `q`.
    ///
    /// For a Gaussian factor `ln f` is quadratic in the slots, so under the factorized `q` its
    /// expectation needs only each other slot's mean: the message is exactly the Gaussian
    /// `exp(-(a·x + E[r])²/2σ²)`, `r` being the rest of the residual (see [`Self::vmp_gaussian`]).
    /// Any other function is read from its exact piecewise-linear form (see
    /// [`Self::vmp_quadrature`]). Either way the message is laid out from its exact log-density
    /// at knots placed where it curves ([`layout`]), or taken value by value for a discrete
    /// variable.
    fn vmp_message(&self, fi: usize, s: usize, function: &Plm, inbound: &[Belief], cavity: &Belief) -> Plm {
        let v = self.factors[fi].vars[s];
        let (log_value, centre): (LogDensity<'_>, Option<(f64, f64)>) = match self.vmp_gaussian(fi, s, inbound) {
            Some((g, centre)) => (Box::new(g), centre),
            None => (Box::new(self.vmp_quadrature(fi, s, function, inbound)), None),
        };
        let bounds = self.grid_bounds(v);
        if self.vars[v].range.is_none() {
            let logs: Vec<f64> = (0..bounds.len() - 1).map(|i| log_value(i as f64)).collect();
            let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let values: Vec<f64> = logs.iter().map(|l| (l - top).exp()).collect();
            return Plm::steps(bounds, &values).simplified().normalized();
        }
        let mut knots = merge_bounds(&function.bounds[s], &bounds);
        if let Some((mean, sd)) = centre {
            knots = merge_bounds(&knots, &around(mean, sd, bounds[0], bounds[bounds.len() - 1]));
        }
        match cavity {
            Belief::Density(c) => layout(&knots, log_value, |x| c.eval(&[x]).ln()),
            Belief::Point(_) => layout(&knots, log_value, |_| 0.0),
        }
    }

    /// [`Self::vmp_message`]'s `E_q[ln f]` as a function of slot `s`'s value, for a Gaussian
    /// factor `N(x_t; m0 + Σ m_i·x_i, σ)`, with the centre and spread of the Gaussian it makes
    /// (when `x_s` enters the residual). `ln f = -r²/2σ² + const` with the residual
    /// `r = a_s·x_s + Σ_{j≠s} a_j·x_j + b` linear in the slots, so
    /// `E_q[r²] = (a_s·x_s + E_q[r_rest])² + Var_q[r_rest]` and only the first term depends on
    /// `x_s`. A factor whose regions learning
    /// has rescaled adds `E_q[ln ratio]` over the other slots' regions (exact: the ratios are
    /// constant on each region).
    #[allow(clippy::type_complexity)]
    fn vmp_gaussian(
        &self,
        fi: usize,
        s: usize,
        inbound: &[Belief],
    ) -> Option<(impl Fn(f64) -> f64 + '_, Option<(f64, f64)>)> {
        let f = &self.factors[fi];
        let a = f.analytic.as_ref()?;
        let Function::Gaussian { target, mean, std } = &a.function else { return None };
        let k = a.prefix.len();
        // Coefficients of the residual x_t - m0 - Σ_{i≠t} m_i·x_i over the prefix and the slots.
        let coef = |i: usize| if i == *target { 1.0 } else { -f64::from(mean[i + 1]) };
        let mut rest =
            -f64::from(mean[0]) + a.prefix.iter().enumerate().map(|(i, &x)| coef(i) * f64::from(x)).sum::<f64>();
        for (j, b) in inbound.iter().enumerate().filter(|&(j, _)| j != s) {
            if coef(k + j) != 0.0 {
                rest += coef(k + j) * self.slot_mean(f.vars[j], b);
            }
        }
        let (a_s, sigma) = (coef(k + s), f64::from(*std));
        let v = f.vars[s];
        let ratios = self.vmp_log_ratios(fi, s, inbound);
        let centre = (a_s != 0.0).then(|| (-rest / a_s, sigma / a_s.abs()));
        let log_value = move |x: f64| {
            let step = ratios.as_ref().map_or(0.0, |r| r[self.region_index(v, x)]);
            -0.5 * ((a_s * x + rest) / sigma).powi(2) + step
        };
        Some((log_value, centre))
    }

    /// [`Self::vmp_message`]'s `E_q[ln f]` for any function, from its exact piecewise-linear
    /// form. The expectation over a continuous slot takes 3 Gauss–Legendre nodes per slice of
    /// the function and the belief together, over a discrete slot every value, over exact
    /// evidence its value. When the combinations of the other slots' nodes would pass
    /// [`MAX_VMP_NODES`], the longest continuous lists are halved by merging neighbouring
    /// nodes into one at their mean (each pair's mass and mean are kept), and after those the
    /// least likely discrete values are dropped, until they fit.
    fn vmp_quadrature<'a>(
        &'a self,
        fi: usize,
        s: usize,
        function: &'a Plm,
        inbound: &[Belief],
    ) -> impl Fn(f64) -> f64 + 'a {
        let f = &self.factors[fi];
        let n = inbound.len();
        // Quadrature nodes `(x, weight)` of every other slot, weights summing to 1.
        let mut nodes: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n);
        for (j, b) in inbound.iter().enumerate() {
            nodes.push(match b {
                _ if j == s => vec![(0.0, 1.0)],
                Belief::Point(x) => vec![(*x, 1.0)],
                Belief::Density(q) if self.vars[f.vars[j]].range.is_none() => {
                    let masses = q.masses(&self.grid_bounds(f.vars[j]));
                    let z: f64 = masses.iter().sum();
                    masses.iter().enumerate().filter(|(_, &m)| m > 0.0).map(|(i, &m)| (i as f64, m / z)).collect()
                }
                Belief::Density(q) => quadrature(&function.bounds[j], q, true),
            });
        }
        let continuous = |j: usize| j != s && self.vars[f.vars[j]].range.is_some();
        while nodes.iter().try_fold(1usize, |a, l| a.checked_mul(l.len().max(1))).is_none_or(|c| c > MAX_VMP_NODES) {
            let longest = |pick: &dyn Fn(usize) -> bool| {
                (0..n).filter(|&j| pick(j) && nodes[j].len() > 1).max_by_key(|&j| nodes[j].len())
            };
            if let Some(j) = longest(&continuous) {
                nodes[j] = nodes[j]
                    .chunks(2)
                    .map(|c| {
                        let w: f64 = c.iter().map(|p| p.1).sum();
                        let x = if w > 0.0 { c.iter().map(|p| p.0 * p.1).sum::<f64>() / w } else { c[0].0 };
                        (x, w)
                    })
                    .collect();
            } else if let Some(j) = longest(&|j| j != s) {
                let (drop, _) = nodes[j].iter().enumerate().min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)).expect("nodes");
                nodes[j].remove(drop);
                let z: f64 = nodes[j].iter().map(|p| p.1).sum();
                nodes[j].iter_mut().for_each(|p| p.1 /= z.max(f64::MIN_POSITIVE));
            } else {
                break;
            }
        }
        move |x: f64| -> f64 {
            let mut total = 0.0;
            let mut at = vec![0.0; n];
            let mut idx = vec![0usize; n];
            loop {
                let mut w = 1.0;
                for j in 0..n {
                    if j == s {
                        at[j] = x;
                    } else {
                        let (xj, wj) = nodes[j][idx[j]];
                        at[j] = xj;
                        w *= wj;
                    }
                }
                if w > 0.0 {
                    total += w * function.eval(&at).max(1e-30).ln();
                }
                // Next combination.
                let mut j = 0;
                loop {
                    if j == n {
                        return total;
                    }
                    if j != s && idx[j] + 1 < nodes[j].len() {
                        idx[j] += 1;
                        break;
                    }
                    idx[j] = 0;
                    j += 1;
                }
            }
        }
    }

    /// The mean of a slot's value under a belief: a discrete variable's value is its index.
    fn slot_mean(&self, v: usize, b: &Belief) -> f64 {
        match b {
            Belief::Point(x) => *x,
            Belief::Density(q) if self.vars[v].range.is_none() => {
                let masses = q.masses(&self.grid_bounds(v));
                let z: f64 = masses.iter().sum();
                masses.iter().enumerate().map(|(i, m)| i as f64 * m).sum::<f64>() / z.max(f64::MIN_POSITIVE)
            }
            Belief::Density(q) => q.mean(),
        }
    }

    /// The region (or value) of `v` that holds `x`.
    fn region_index(&self, v: usize, x: f64) -> usize {
        let b = self.grid_bounds(v);
        b.partition_point(|&e| e <= x).clamp(1, b.len() - 1) - 1
    }

    /// `E_q[ln ratio]` over the other slots' regions, per region of slot `s`, where `ratio` is
    /// how far learning has scaled each region of factor `fi` from its initial table (`None`
    /// when it has not).
    fn vmp_log_ratios(&self, fi: usize, s: usize, inbound: &[Belief]) -> Option<Vec<f64>> {
        let f = &self.factors[fi];
        let init = self.initial.get(&f.skill.skill_name)?;
        let ratio = |i: usize, w: f32| match init.get(f.weight_index(i)) {
            Some(&i0) if i0 > 0.0 => f64::from(w) / f64::from(i0),
            _ => 1.0,
        };
        if f.table.iter().enumerate().all(|(i, &w)| (ratio(i, w) - 1.0).abs() < 1e-6) {
            return None;
        }
        // Each other slot's mass on its regions.
        let masses: Vec<Vec<f64>> = inbound
            .iter()
            .enumerate()
            .map(|(j, b)| {
                let v = f.vars[j];
                let n = self.vars[v].schema.domain_size;
                match b {
                    _ if j == s => vec![1.0; n],
                    Belief::Point(x) => (0..n).map(|r| f64::from(u8::from(r == self.region_index(v, *x)))).collect(),
                    Belief::Density(q) => {
                        let m = q.masses(&self.grid_bounds(v));
                        let z: f64 = m.iter().sum();
                        m.iter().map(|x| x / z.max(f64::MIN_POSITIVE)).collect()
                    }
                }
            })
            .collect();
        let mut out = vec![0.0; self.vars[f.vars[s]].schema.domain_size];
        let mut i = 0;
        crate::for_each_indexed(&f.table, |idx, w| {
            let q: f64 = (0..idx.len()).filter(|&j| j != s).map(|j| masses[j][idx[j]]).product();
            out[idx[s]] += q * ratio(i, w).max(1e-30).ln();
            i += 1;
        });
        Some(out)
    }

    /// Expectation propagation on exact functions: the tilted belief `cavity · msg` is
    /// moment-matched exactly (its mean and variance from the piecewise-linear density), and
    /// the message is that Gaussian divided by the cavity, in natural parameters (a [`Site`]),
    /// laid out from its exact log-density ([`layout`]). `natural` is the cavity's own natural
    /// parameters (see [`ExactState::ep_cavity`]): the other EP sites' sum, so that the belief
    /// the message makes with the cavity is the tilted belief's Gaussian itself.
    ///
    /// The quotient's precision is negative where the tilted belief is wider than the cavity
    /// (a factor with several modes widens it): that is still the EP message, and on a bounded
    /// range a proper density. Only a tilted belief without spread leaves the exact message.
    fn ep_project_plm(&self, v: usize, cavity: &Plm, natural: Site, msg: Plm) -> (Plm, Option<(Site, Site)>) {
        if self.vars[v].range.is_none() {
            return (msg, None);
        }
        let tilted = cavity.mul_1d(&msg).normalized();
        let (mt, vt) = tilted.mean_variance();
        if !(vt > 1e-12 && vt.is_finite() && mt.is_finite()) {
            return (msg, None);
        }
        let site = Site { precision: 1.0 / vt - natural.precision, shift: mt / vt - natural.shift };
        (self.site_message(v, site, natural), Some((site, natural)))
    }

    /// An EP site over `v`'s range, laid out from its log-density where it meets its cavity
    /// (`cavity`, in natural parameters): around their product, the new belief's Gaussian.
    pub(crate) fn site_message(&self, v: usize, site: Site, cavity: Site) -> Plm {
        let bounds = self.grid_bounds(v);
        let (lo, hi) = (bounds[0], bounds[bounds.len() - 1]);
        let belief = Site { precision: site.precision + cavity.precision, shift: site.shift + cavity.shift };
        let knots = if belief.precision > 0.0 {
            merge_bounds(&bounds, &around(belief.shift / belief.precision, belief.precision.sqrt().recip(), lo, hi))
        } else {
            bounds
        };
        layout(&knots, |x| site.log_value(x), |x| cavity.log_value(x))
    }

    /// Slice boundaries of a variable's whole domain (unit slices for a discrete variable,
    /// its regions for a continuous one).
    fn grid_bounds(&self, v: usize) -> Vec<f64> {
        let d = self.vars[v].schema.domain_size;
        match self.vars[v].range {
            Some((lo, hi)) => (0..=d).map(|i| lo as f64 + (hi - lo) as f64 * i as f64 / d as f64).collect(),
            None => (0..=d).map(|i| i as f64).collect(),
        }
    }

    fn uniform(&self, v: usize) -> Plm {
        let b = self.grid_bounds(v);
        Plm::constant(vec![vec![b[0], b[b.len() - 1]]], 1.0).normalized()
    }

    /// Evidence or a clamp (a point for exact continuous evidence, else the region), else a
    /// percept, else uniform.
    fn exact_prior(&self, v: usize, clamp: &dyn Fn(usize) -> Option<usize>) -> Belief {
        let bounds = self.grid_bounds(v);
        let evidence = self.vars[v].evidence;
        if let Some(r) = evidence.or_else(|| clamp(v)) {
            if let (Some(_), Some(&x)) = (evidence, self.exact.get(&v)) {
                return Belief::Point(x as f64);
            }
            let values: Vec<f64> = (0..bounds.len() - 1).map(|i| f64::from(u8::from(i == r))).collect();
            return Belief::Density(Plm::steps(bounds, &values).simplified().normalized());
        }
        if let Some(dist) = self.percepts.get(&v) {
            let values: Vec<f64> = dist.iter().zip(bounds.windows(2)).map(|(&p, w)| p as f64 / (w[1] - w[0])).collect();
            return Belief::Density(Plm::steps(bounds, &values).simplified().normalized());
        }
        if self.vars[v].range.is_none() {
            // A discrete predicate's working-memory default (closed world, a multi-valued set).
            let dist = self.open_prior(v);
            let values: Vec<f64> = dist.iter().zip(bounds.windows(2)).map(|(&p, w)| p as f64 / (w[1] - w[0])).collect();
            return Belief::Density(Plm::steps(bounds, &values).simplified().normalized());
        }
        Belief::Density(self.uniform(v))
    }

    /// A factor's function as a piecewise-linear function over its slots' domains.
    fn factor_plm(&self, fi: usize) -> Option<Plm> {
        let f = &self.factors[fi];
        let grid: Vec<Vec<f64>> = f.vars.iter().map(|&v| self.grid_bounds(v)).collect();
        let live = Plm {
            coef: f.table.iter().flat_map(|&w| one_region(w as f64, grid.len())).collect(),
            bounds: grid.clone(),
        };
        let Some(a) = &f.analytic else { return Some(live.simplified()) };
        let continuous: Vec<Option<(f64, f64)>> =
            f.vars.iter().map(|&v| self.vars[v].range.map(|(lo, hi)| (lo as f64, hi as f64))).collect();
        let exact = match &a.function {
            // Mapped forms are resolved at grounding; a table has no exact form.
            // A neural function has no exact piecewise-linear form: its region table is used.
            Function::Table(_) | Function::Mapped { .. } | Function::Neural(_) => return Some(live.simplified()),
            Function::PiecewiseLinear { default, pieces } => {
                let k = a.prefix.len();
                let bounds: Vec<Vec<f64>> = (0..f.vars.len())
                    .map(|s| match continuous[s] {
                        None => grid[s].clone(),
                        Some((lo, hi)) => {
                            let cuts: Vec<f64> = pieces
                                .iter()
                                .flat_map(|p| [p.lo[k + s] as f64, p.hi[k + s] as f64])
                                .filter(|&x| x > lo && x < hi)
                                .collect();
                            merge_bounds(&[lo, hi], &cuts)
                        }
                    })
                    .collect();
                build(bounds, &continuous, |centre| {
                    let point: Vec<f32> = a.prefix.iter().copied().chain(centre.iter().map(|&x| x as f32)).collect();
                    let inside = |p: &&crate::program::Piece| {
                        point.iter().zip(p.lo.iter().zip(&p.hi)).all(|(v, (l, h))| l <= v && v < h)
                    };
                    match pieces.iter().find(inside) {
                        None => (*default as f64, vec![0.0; centre.len()]),
                        Some(p) => {
                            let c0 = p.coef[0] as f64
                                + p.coef[1..=k].iter().zip(&a.prefix).map(|(c, x)| (c * x) as f64).sum::<f64>();
                            let slopes: Vec<f64> = (0..centre.len()).map(|s| p.coef[1 + k + s] as f64).collect();
                            (c0, slopes)
                        }
                    }
                })?
            }
            Function::Gaussian { target, mean, std } => {
                // Slices a quarter of a standard deviation apart (along the target, and along
                // each dimension the mean moves with, scaled by how fast it moves).
                let k = a.prefix.len();
                let mut counts: Vec<usize> = (0..f.vars.len())
                    .map(|s| match continuous[s] {
                        None => grid[s].len() - 1,
                        Some((lo, hi)) => {
                            let speed = if k + s == *target { 1.0 } else { (mean[1 + k + s] as f64).abs() };
                            let width = (*std as f64 / 4.0) / speed.max(1e-6);
                            (((hi - lo) / width).ceil() as usize).clamp(grid[s].len() - 1, 4096)
                        }
                    })
                    .collect();
                while counts.iter().try_fold(1usize, |a, &c| a.checked_mul(c)).is_none_or(|n| n > MAX_REGIONS / 4) {
                    let (s, _) =
                        counts.iter().enumerate().filter(|&(s, _)| continuous[s].is_some()).max_by_key(|&(_, &c)| c)?;
                    counts[s] = (counts[s] / 2).max(1);
                }
                let bounds: Vec<Vec<f64>> = (0..f.vars.len())
                    .map(|s| match continuous[s] {
                        None => grid[s].clone(),
                        Some((lo, hi)) => {
                            (0..=counts[s]).map(|i| lo + (hi - lo) * i as f64 / counts[s] as f64).collect()
                        }
                    })
                    .collect();
                sampled(a, bounds, &continuous)?
            }
        };
        // Learning changes the region tables; scale the exact function by the change.
        let init = self.initial.get(&f.skill.skill_name)?;
        let ratios: Vec<f64> = f
            .table
            .iter()
            .enumerate()
            .map(|(i, &w)| match init.get(f.weight_index(i)) {
                Some(&i0) if i0 > 0.0 => w as f64 / i0 as f64,
                _ => 1.0,
            })
            .collect();
        let exact = if ratios.iter().all(|r| (r - 1.0).abs() < 1e-6) {
            exact
        } else {
            let scale = Plm { coef: ratios.iter().flat_map(|&r| one_region(r, grid.len())).collect(), bounds: grid };
            times_steps(&exact, &scale)?
        };
        Some(nonnegative(exact).simplified())
    }
}

impl ExactState {
    /// The mass that factor `fi`'s message to its slot `s` puts on value `x` (discrete).
    pub(crate) fn message_mass(&self, fi: usize, s: usize, x: usize) -> f32 {
        self.msgs[fi][s].moments(x as f64, x as f64 + 1.0).0 as f32
    }

    /// EP's cavity for the message from `skip` (a factor and slot) into `v`, as a density and
    /// in natural parameters (`None` for exact evidence). The natural parameters add up the other
    /// EP sites into `v` exactly; whatever else shapes the cavity (a prior that is not uniform,
    /// messages that are not sites) is added as its moment-matched Gaussian.
    pub(crate) fn ep_cavity(&self, e: &SigmaEngine, v: usize, skip: (usize, usize)) -> Option<(Plm, Site)> {
        let Belief::Density(prior) = &self.prior[v] else { return None };
        let mut natural = Site { precision: 0.0, shift: 0.0 };
        let mut rest = prior.clone();
        let mut density = prior.clone();
        for (fi, f) in e.factors.iter().enumerate() {
            for (s, _) in f.vars.iter().enumerate().filter(|&(s, &u)| u == v && skip != (fi, s)) {
                density = density.mul_1d(&self.msgs[fi][s]);
                match self.sites[fi][s] {
                    Some(site) => {
                        natural.precision += site.precision;
                        natural.shift += site.shift;
                    }
                    None => rest = rest.mul_1d(&self.msgs[fi][s]),
                }
            }
        }
        let rest = rest.simplified();
        let flat = rest.bounds[0].len() == 2 && rest.coef[1] == 0.0;
        if !flat {
            let (m, var) = rest.normalized().mean_variance();
            if var > 1e-12 && var.is_finite() {
                natural.precision += 1.0 / var;
                natural.shift += m / var;
            }
        }
        Some((density.normalized(), natural))
    }

    /// Prior times every incoming message except `skip` (a factor and slot).
    pub(crate) fn belief(&self, e: &SigmaEngine, v: usize, skip: Option<(usize, usize)>) -> Belief {
        let mut b = match &self.prior[v] {
            Belief::Point(x) => return Belief::Point(*x),
            Belief::Density(p) => p.clone(),
        };
        for (fi, f) in e.factors.iter().enumerate() {
            for (s, _) in f.vars.iter().enumerate().filter(|&(s, &u)| u == v && skip != Some((fi, s))) {
                b = b.mul_1d(&self.msgs[fi][s]);
            }
        }
        Belief::Density(b.normalized())
    }

    /// A belief as region masses (a point falls in one region). Under max-product a belief
    /// is a max-marginal, and a region's is the largest value in it, not its integral.
    pub(crate) fn grid_belief(&self, e: &SigmaEngine, v: usize, skip: Option<(usize, usize)>) -> Vec<f32> {
        let bounds = e.grid_bounds(v);
        match self.belief(e, v, skip) {
            Belief::Point(x) => {
                let k = bounds.partition_point(|&b| b <= x).clamp(1, bounds.len() - 1) - 1;
                (0..bounds.len() - 1).map(|i| f32::from(u8::from(i == k))).collect()
            }
            Belief::Density(p) if e.inference == crate::Inference::MaxProduct => {
                crate::normalize(p.maxima(&bounds).into_iter().map(|m| m as f32).collect())
            }
            Belief::Density(p) => crate::normalize(p.masses(&bounds).into_iter().map(|m| m as f32).collect()),
        }
    }
}

fn one_region(value: f64, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n + 1];
    c[0] = value;
    c
}

fn region_count(bounds: &[Vec<f64>]) -> Option<usize> {
    bounds.iter().try_fold(1usize, |a, b| a.checked_mul(b.len() - 1)).filter(|&n| n <= MAX_REGIONS)
}

/// Builds a function region by region: `at(centre)` gives the region's constant term and its
/// slope along each dimension (slopes along discrete dimensions are folded into the constant,
/// since a discrete value is a point).
fn build(
    bounds: Vec<Vec<f64>>,
    continuous: &[Option<(f64, f64)>],
    at: impl Fn(&[f64]) -> (f64, Vec<f64>),
) -> Option<Plm> {
    let n = bounds.len();
    let total = region_count(&bounds)?;
    let shape: Vec<usize> = bounds.iter().map(|b| b.len() - 1).collect();
    let mut coef = Vec::with_capacity(total * (n + 1));
    let mut idx = vec![0usize; n];
    for _ in 0..total {
        let centre: Vec<f64> = (0..n)
            .map(|d| match continuous[d] {
                Some(_) => (bounds[d][idx[d]] + bounds[d][idx[d] + 1]) / 2.0,
                None => bounds[d][idx[d]],
            })
            .collect();
        let (mut c0, slopes) = at(&centre);
        let mut region = vec![0.0; n + 1];
        for d in 0..n {
            match continuous[d] {
                Some(_) => region[d + 1] = slopes[d],
                None => c0 += slopes[d] * centre[d],
            }
        }
        region[0] = c0;
        coef.extend(region);
        for d in (0..n).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Some(Plm { bounds, coef })
}

/// A smooth analytic function (a Gaussian) approximated by linear pieces: on each region, the
/// value at the centre and the secant slope across the region along each continuous dimension.
fn sampled(a: &Analytic, bounds: Vec<Vec<f64>>, continuous: &[Option<(f64, f64)>]) -> Option<Plm> {
    let widths: Vec<Vec<f64>> = bounds.iter().map(|b| b.windows(2).map(|w| w[1] - w[0]).collect()).collect();
    let eval = |x: &[f64]| -> f64 {
        let x: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        a.eval(&x) as f64
    };
    let bref = &bounds;
    build(bounds.clone(), continuous, |centre| {
        let value = eval(centre);
        let slopes: Vec<f64> = (0..centre.len())
            .map(|d| {
                if continuous[d].is_none() {
                    return 0.0;
                }
                let k = bref[d].partition_point(|&b| b <= centre[d]) - 1;
                let h = widths[d][k] / 2.0;
                let (mut lo, mut hi) = (centre.to_vec(), centre.to_vec());
                lo[d] -= h;
                hi[d] += h;
                (eval(&hi) - eval(&lo)) / (2.0 * h)
            })
            .collect();
        (value - slopes_dot(&slopes, centre, continuous), slopes)
    })
}

fn slopes_dot(slopes: &[f64], centre: &[f64], continuous: &[Option<(f64, f64)>]) -> f64 {
    slopes.iter().zip(centre).zip(continuous).filter(|(_, c)| c.is_some()).map(|((s, x), _)| s * x).sum()
}

/// `f` times a function that is constant on every region of its own grid (exact).
fn times_steps(f: &Plm, steps: &Plm) -> Option<Plm> {
    let n = f.dims();
    let bounds: Vec<Vec<f64>> = (0..n).map(|d| merge_bounds(&f.bounds[d], &steps.bounds[d])).collect();
    let continuous = vec![Some((0.0, 0.0)); n];
    let fb = &bounds;
    build(bounds.clone(), &continuous, |centre| {
        let s = steps.eval(centre);
        // f's region at this centre: value and slopes.
        let v = f.eval(centre);
        let slopes: Vec<f64> = (0..n)
            .map(|d| {
                let k = fb[d].partition_point(|&b| b <= centre[d]) - 1;
                let h = (fb[d][k + 1] - fb[d][k]) / 4.0;
                let (mut lo, mut hi) = (centre.to_vec(), centre.to_vec());
                lo[d] -= h;
                hi[d] += h;
                (f.eval(&hi) - f.eval(&lo)) / (2.0 * h) * s
            })
            .collect();
        (v * s - slopes.iter().zip(centre).map(|(a, b)| a * b).sum::<f64>(), slopes)
    })
}

/// Makes every region that dips below zero non-negative, keeping its mass: its slopes are all
/// scaled down by the same factor until its lowest corner touches zero, which keeps its value
/// at the centre (its mean, for a linear function on a box) and the direction it slopes in. A
/// region whose mean is negative, or that is not finite, becomes zero.
fn nonnegative(mut f: Plm) -> Plm {
    let n = f.dims();
    let regions = f.regions();
    let shape: Vec<usize> = f.bounds.iter().map(|b| b.len() - 1).collect();
    let mut idx = vec![0usize; n];
    for r in 0..regions {
        let c = &mut f.coef[r * (n + 1)..(r + 1) * (n + 1)];
        let (mut lo, mut hi, mut mid) = (c[0], c[0], c[0]);
        for d in 0..n {
            let (a, b) = (f.bounds[d][idx[d]], f.bounds[d][idx[d] + 1]);
            lo += (c[d + 1] * a).min(c[d + 1] * b);
            hi += (c[d + 1] * a).max(c[d + 1] * b);
            mid += c[d + 1] * (a + b) / 2.0;
        }
        if !(lo.is_finite() && hi.is_finite() && mid.is_finite()) || (lo < 0.0 && mid <= 0.0) {
            c.iter_mut().for_each(|x| *x = 0.0);
        } else if lo < 0.0 {
            let t = mid / (mid - lo);
            c[1..].iter_mut().for_each(|x| *x *= t);
            c[0] = mid - (0..n).map(|d| c[d + 1] * (f.bounds[d][idx[d]] + f.bounds[d][idx[d] + 1]) / 2.0).sum::<f64>();
        }
        for d in (0..n).rev() {
            idx[d] += 1;
            if idx[d] < shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    f
}

/// Knots every half spread from 4 spreads below `mean` to 4 above, inside `(lo, hi)`: where a
/// Gaussian message curves most, so [`layout`] starts with its peak in view.
fn around(mean: f64, spread: f64, lo: f64, hi: f64) -> Vec<f64> {
    if !(mean.is_finite() && spread.is_finite() && spread > 0.0) {
        return Vec::new();
    }
    (-8..=8).map(|k| mean + 0.5 * f64::from(k) * spread).filter(|&x| x > lo && x < hi).collect()
}

/// The message `exp(log_value(x))` over `[knots[0], knots.last()]`, normalized, as linear pieces.
/// Every span between two `knots` (sorted; the only places `log_value` may jump) starts as one
/// piece, running from the value at its start to the limit at its end, so jumps at the knots
/// are kept. Then, while the message has fewer than [`MAX_SLICES`] pieces, the pieces whose
/// chord misses the curve at its middle by more than [`LAYOUT_TOLERANCE`] are halved, the worst
/// first.
///
/// The miss is measured where the message will be used: times `exp(log_weight(x))`, the rest
/// of the variable's belief (its cavity), and against the peak of that product. A message only
/// ever meets its cavity, so its own peak can lie where the belief has no mass (an EP site of
/// negative precision rises to an end of the range) without costing accuracy where it has.
fn layout(knots: &[f64], log_value: impl Fn(f64) -> f64, log_weight: impl Fn(f64) -> f64) -> Plm {
    let nan_as_zero = |l: f64| if l.is_nan() { f64::NEG_INFINITY } else { l };
    let log_value = |x: f64| nan_as_zero(log_value(x));
    let log_weight = |x: f64| nan_as_zero(log_weight(x));
    #[derive(Clone, Copy)]
    struct Span {
        a: f64,
        la: f64,
        b: f64,
        lb: f64,
        lm: f64,
        // The log weight at the start, the end and the middle.
        wa: f64,
        wb: f64,
        wm: f64,
        depth: usize,
    }
    let span = |a: f64, la: f64, wa: f64, b: f64, lb: f64, wb: f64, depth: usize| {
        let m = 0.5 * (a + b);
        Span { a, la, b, lb, lm: log_value(m), wa, wb, wm: log_weight(m), depth }
    };
    let mut spans: Vec<Span> = knots
        .windows(2)
        .map(|w| {
            let end = w[1] - (w[1] - w[0]) * 1e-9;
            span(w[0], log_value(w[0]), log_weight(w[0]), w[1], log_value(end), log_weight(end), 0)
        })
        .collect();
    let peak = |spans: &[Span]| spans.iter().flat_map(|s| [s.la, s.lb, s.lm]).fold(f64::NEG_INFINITY, f64::max);
    let weighted_peak = |spans: &[Span]| {
        spans.iter().flat_map(|s| [s.la + s.wa, s.lb + s.wb, s.lm + s.wm]).fold(f64::NEG_INFINITY, f64::max)
    };
    loop {
        let top = weighted_peak(&spans);
        let room = MAX_SLICES.saturating_sub(spans.len());
        if !top.is_finite() || room == 0 {
            break;
        }
        // At the middle: the chord's miss, times the weight there, against the weighted peak.
        let miss = |s: &Span| {
            let e = |l: f64| (l + s.wm - top).exp();
            (e(s.lm) - 0.5 * (e(s.la) + e(s.lb))).abs()
        };
        let mut worst: Vec<(f64, usize)> = spans
            .iter()
            .enumerate()
            .filter(|(_, s)| s.depth < MAX_LAYOUT_DEPTH)
            .map(|(i, s)| (miss(s), i))
            .filter(|&(miss, _)| miss > LAYOUT_TOLERANCE)
            .collect();
        if worst.is_empty() {
            break;
        }
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        worst.truncate(room);
        for (_, i) in worst {
            let s = spans[i];
            let mid = 0.5 * (s.a + s.b);
            spans[i] = span(s.a, s.la, s.wa, mid, s.lm, s.wm, s.depth + 1);
            spans.push(span(mid, s.lm, s.wm, s.b, s.lb, s.wb, s.depth + 1));
        }
    }
    spans.sort_by(|p, q| p.a.total_cmp(&q.a));
    let top = peak(&spans);
    let e = |l: f64| if top.is_finite() { (l - top).exp() } else { 0.0 };
    let mut bounds: Vec<f64> = spans.iter().map(|s| s.a).collect();
    bounds.push(knots[knots.len() - 1]);
    let pieces: Vec<(f64, f64)> = spans
        .iter()
        .map(|s| {
            let (va, vb) = (e(s.la), e(s.lb));
            let slope = (vb - va) / (s.b - s.a);
            (va - slope * s.a, slope)
        })
        .collect();
    Plm::linear_pieces(bounds, &pieces).simplified().normalized()
}

/// `new^(1-t)·old^t`, normalized: damping in log space, which for VMP's messages
/// `exp(E_q[ln f])` is damping in their natural parameters. Taken at both ends of every slice
/// of the two together and linear between (VMP lays its messages out that way). A value the new
/// message rules out stays zero; one the old message had at zero is floored at the smallest
/// positive value, so it recovers.
fn geometric_mix(new: &Plm, old: &Plm, t: f64) -> Plm {
    let bounds = merge_bounds(&new.bounds[0], &old.bounds[0]);
    let at = |x: f64| {
        let (n, o) = (new.eval(&[x]), old.eval(&[x]));
        if n > 0.0 {
            ((1.0 - t) * n.ln() + t * o.max(f64::MIN_POSITIVE).ln()).exp()
        } else {
            0.0
        }
    };
    let pieces: Vec<(f64, f64)> = bounds
        .windows(2)
        .map(|w| {
            let (va, vb) = (at(w[0]), at(w[1] - (w[1] - w[0]) * 1e-9));
            let slope = (vb - va) / (w[1] - w[0]);
            (va - slope * w[0], slope)
        })
        .collect();
    Plm::linear_pieces(bounds, &pieces).simplified().normalized()
}
