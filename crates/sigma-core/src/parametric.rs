//! Learning the parameters of analytic functions, as PySigma does for its parametric
//! distributions, rather than only rescaling their region tables.
//!
//! * **Gaussians.** A learnable conditional whose function is a [`Function::Gaussian`] learns
//!   its mean (the affine coefficients of the other coordinates, by normalized least mean
//!   squares) and its spread (by gradient ascent on the log-density) from each fully observed
//!   assignment, using the exact value behind continuous evidence.
//! * **Neural functions.** A learnable conditional whose function is a [`Function::Neural`] net
//!   is trained by backpropagation through the factor's incoming messages: one step of
//!   gradient ascent on the factor's local evidence, the net's softmax over the `normal`
//!   pattern's values weighted by what the messages say of each assignment (see
//!   [`crate::neural::NeuralNet::evidence_step`]). A slot that is not observed is learned
//!   through, not skipped.
//!
//! A conditional's function is one function of its function variables and its patterns; each
//! binding of the function variables grounds factors that read it at that binding's
//! coordinates (a slice). Its parameters are shared by every slice: they are keyed by where the
//! conditional's function starts in the skill's weights ([`crate::program::Analytic::function_offset`]),
//! a step learned from any slice changes them for all, and after a step the function is
//! tabulated again over the region grid for every factor of every slice, so grid, exact and
//! particle inference all see the learned form. Learned functions are kept in
//! [`crate::LearnedModels::functions`] (persisted with the memories) and re-applied when the
//! skill is compiled again, e.g. after a restart. Each one is also a sync register
//! (`function/<skill>#<offset>`), so a function learned on one device reaches the user's
//! paired devices; the newest write wins, and a function that fails [`function_is_valid`] or
//! does not fit the receiving skill's factor is ignored.

use crate::{Function, SigmaEngine, MAX_FACTOR_VALUE};
use ndarray::Dimension;
use std::sync::Arc;

/// Most coordinates a synced Gaussian may have.
const MAX_FUNCTION_DIMS: usize = 64;

/// Most learned functions kept (and accepted from paired devices).
pub const MAX_LEARNED_FUNCTIONS: usize = 256;

/// Whether a learned function received from elsewhere is well formed: a Gaussian with finite
/// parameters and a positive spread, or a neural net that passes its own checks. (Its fit to a
/// particular factor is checked when it is applied.)
pub fn function_is_valid(function: &Function) -> bool {
    match function {
        Function::Gaussian { target, mean, std } => {
            *target < MAX_FUNCTION_DIMS
                && !mean.is_empty()
                && mean.len() <= MAX_FUNCTION_DIMS + 1
                && mean.iter().all(|m| m.is_finite())
                && std.is_finite()
                && *std >= MIN_STD
        }
        Function::Neural(net) => net.check(net.inputs()).is_ok(),
        _ => false,
    }
}

/// Smallest standard deviation a learned Gaussian keeps.
const MIN_STD: f32 = 1e-3;

/// Most net evaluations one neural learning step may take (points times parameters), which
/// bounds the tape: beyond the likeliest assignment, those the messages make least likely are
/// left out past it.
const MAX_NEURAL_WORK: usize = 1 << 20;

impl SigmaEngine {
    /// Coordinate and width of each value of variable `v`: a symbol's index (width 1) or a
    /// region's midpoint (width of the region).
    fn axis_of(&self, v: usize) -> (Vec<f32>, f32) {
        let d = self.vars[v].schema.domain_size;
        match self.vars[v].range {
            Some((lo, hi)) => {
                let w = (hi - lo) / d as f32;
                ((0..d).map(|i| lo + (i as f32 + 0.5) * w).collect(), w)
            }
            None => ((0..d).map(|i| i as f32).collect(), 1.0),
        }
    }

    /// The observed coordinate of every slot of factor `fi` (the exact value behind continuous
    /// evidence), with each slot's observed index, when every slot is observed.
    fn observed_point(&self, fi: usize) -> Option<(Vec<usize>, Vec<f32>)> {
        let f = &self.factors[fi];
        let mut idx = Vec::with_capacity(f.vars.len());
        let mut x = Vec::with_capacity(f.vars.len());
        for &v in &f.vars {
            let e = self.vars[v].evidence?;
            idx.push(e);
            x.push(match self.exact.get(&v) {
                Some(&value) => value,
                None => self.axis_of(v).0[e],
            });
        }
        Some((idx, x))
    }

    /// Tabulates factor `fi`'s analytic function over the region grid again.
    fn retabulate(&mut self, fi: usize) {
        let Some(a) = self.factors[fi].analytic.clone() else { return };
        let axes: Vec<(Vec<f32>, f32)> = self.factors[fi].vars.iter().map(|&v| self.axis_of(v)).collect();
        let widths: Vec<f32> = a.prefix.iter().map(|_| 1.0).chain(axes.iter().map(|a| a.1)).collect();
        for (idx, w) in self.factors[fi].table.indexed_iter_mut() {
            let point: Vec<f32> =
                a.prefix.iter().copied().chain(axes.iter().enumerate().map(|(s, ax)| ax.0[idx[s]])).collect();
            let value = a.function.eval(&point, &widths);
            *w = if value.is_finite() { value.clamp(0.0, MAX_FACTOR_VALUE) } else { 0.0 };
        }
    }

    /// The learned-function key of factor `fi`: its skill and where its conditional's function
    /// starts (shared by every slice of that function).
    fn function_key(&self, fi: usize) -> Option<(String, usize)> {
        let f = &self.factors[fi];
        let a = f.analytic.as_ref().filter(|_| !f.memory)?;
        Some((f.skill.skill_name.clone(), a.function_offset))
    }

    /// Gives every factor grounded from the same conditional function as `fi`, in every slice,
    /// the function `function` and tabulates it again; records it as learned.
    fn set_learned_function(&mut self, fi: usize, function: Function) {
        let Some((skill, offset)) = self.function_key(fi) else { return };
        for fj in 0..self.factors.len() {
            if self.function_key(fj).as_ref().is_none_or(|k| k.0 != skill || k.1 != offset) {
                continue;
            }
            let Some(a) = &self.factors[fj].analytic else { continue };
            let mut a = (**a).clone();
            a.function = function.clone();
            self.factors[fj].analytic = Some(Arc::new(a));
            self.retabulate(fj);
        }
        if self.models.functions.len() < MAX_LEARNED_FUNCTIONS
            || self.models.functions.contains_key(&(skill.clone(), offset))
        {
            self.models.functions.insert((skill, offset), function);
        }
    }

    /// Takes a function learned on one of the user's other devices for skill `skill`'s
    /// conditional whose function starts at weight offset `offset`, and applies it to that
    /// conditional's factors. Returns whether it was kept.
    pub fn adopt_learned_function(&mut self, skill: &str, offset: usize, function: Function) -> bool {
        let key = (skill.to_string(), offset);
        if skill.is_empty()
            || !function_is_valid(&function)
            || (!self.models.functions.contains_key(&key) && self.models.functions.len() >= MAX_LEARNED_FUNCTIONS)
        {
            return false;
        }
        self.models.functions.insert(key, function);
        self.apply_learned_functions();
        true
    }

    /// One learning step of a Gaussian or neural factor, given the messages `inbound` it
    /// receives (one per slot). A Gaussian learns from the observed assignment, when every slot
    /// is observed; a neural net learns through the messages (see
    /// [`crate::neural::NeuralNet::evidence_step`]). Returns the log-likelihood (local
    /// evidence) before the step, or `None` when the factor has no such function or, for a
    /// Gaussian, is not fully observed.
    pub(crate) fn learn_analytic(&mut self, fi: usize, rate: f32, inbound: &[Vec<f32>]) -> Option<f32> {
        let a = self.factors[fi].analytic.clone()?;
        let (function, log_likelihood) = match &a.function {
            Function::Neural(net) => {
                let mut net = net.clone();
                let ll = self.neural_step(fi, &a, &mut net, inbound, rate)?;
                (Function::Neural(net), ll)
            }
            Function::Gaussian { target, mean, std } => {
                let (_, x) = self.observed_point(fi)?;
                let point: Vec<f32> = a.prefix.iter().copied().chain(x.iter().copied()).collect();
                let t = *target;
                let others = |i: &usize| *i != t;
                let mu = mean[0] + (0..point.len()).filter(others).map(|i| mean[i + 1] * point[i]).sum::<f32>();
                let e = point[t] - mu;
                let ll = -0.5 * (e / std).powi(2) - (std * (2.0 * std::f32::consts::PI).sqrt()).ln();
                let norm = 1.0 + (0..point.len()).filter(others).map(|i| point[i] * point[i]).sum::<f32>();
                let mut mean = mean.clone();
                mean[0] += rate * e / norm;
                for i in (0..point.len()).filter(others) {
                    mean[i + 1] += rate * e * point[i] / norm;
                }
                // The spread moves toward the size of the error, on a log scale.
                let ratio = ((e / std).powi(2) - 1.0).clamp(-4.0, 4.0);
                let std = (std * (0.5 * rate * ratio).exp()).max(MIN_STD);
                (Function::Gaussian { target: t, mean, std }, ll)
            }
            _ => return None,
        };
        self.set_learned_function(fi, function);
        Some(log_likelihood)
    }

    /// One step of neural factor `fi` (function `a`, net `net`) through its incoming messages:
    /// every assignment the messages leave possible is a term weighted by their product, and is
    /// normalized over the `normal` pattern's values with its other coordinates (or over the
    /// whole table, when it is small and has no `normal` pattern). A slot observed with an exact
    /// value is read there, the others at their regions' midpoints.
    fn neural_step(
        &self,
        fi: usize,
        a: &crate::program::Analytic,
        net: &mut crate::neural::NeuralNet,
        inbound: &[Vec<f32>],
        rate: f32,
    ) -> Option<f32> {
        let f = &self.factors[fi];
        let shape = f.table.shape();
        if inbound.len() != f.vars.len() || inbound.iter().zip(shape).any(|(m, &d)| m.len() != d) {
            return None;
        }
        if f.normal.is_none() && f.table.len() > 256 {
            return None;
        }
        let axes: Vec<Vec<f32>> = f.vars.iter().map(|&v| self.axis_of(v).0).collect();
        let coord = |s: usize, i: usize| -> f32 {
            let v = f.vars[s];
            match (self.vars[v].evidence, self.exact.get(&v)) {
                (Some(e), Some(&x)) if e == i => x,
                _ => axes[s][i],
            }
        };
        let point = |idx: &[usize]| -> Vec<f32> {
            a.prefix.iter().copied().chain((0..idx.len()).map(|s| coord(s, idx[s]))).collect()
        };
        // Every assignment with weight, likeliest first.
        let mut weighted: Vec<(Vec<usize>, f32)> = f
            .table
            .indexed_iter()
            .map(|(idx, _)| {
                let idx = idx.slice().to_vec();
                let w: f32 = idx.iter().enumerate().map(|(s, &x)| inbound[s][x]).product();
                (idx, w)
            })
            .filter(|(_, w)| *w > 0.0 && w.is_finite())
            .collect();
        weighted.sort_by(|x, y| y.1.total_cmp(&x.1));
        let top = weighted.first()?.1;
        let cost = net.parameter_count().max(1);
        let mut groups: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut keys: Vec<Vec<usize>> = Vec::new();
        let mut terms = Vec::new();
        let mut work = 0;
        for (idx, w) in weighted.into_iter().take_while(|(_, w)| *w >= top * 1e-6) {
            // The term's group: its assignment with the normal slot left out (or the table).
            let key: Vec<usize> = match f.normal {
                Some(n) => idx.iter().enumerate().filter(|&(s, _)| s != n).map(|(_, &x)| x).collect(),
                None => Vec::new(),
            };
            let g = match keys.iter().position(|k| *k == key) {
                Some(g) => g,
                None => {
                    let members: Vec<Vec<f32>> = match f.normal {
                        Some(n) => (0..shape[n])
                            .map(|i| {
                                let mut p = point(&idx);
                                p[a.prefix.len() + n] = axes[n][i];
                                p
                            })
                            .collect(),
                        None => f.table.indexed_iter().map(|(at, _)| point(at.slice())).collect(),
                    };
                    // The likeliest assignment's group always fits (a fully observed factor
                    // learns as it did before messages were used); later ones within budget.
                    if !groups.is_empty() && (work + members.len() + 1) * cost > MAX_NEURAL_WORK {
                        break;
                    }
                    work += members.len();
                    groups.push(members);
                    keys.push(key);
                    groups.len() - 1
                }
            };
            if !terms.is_empty() && (work + 1) * cost > MAX_NEURAL_WORK {
                break;
            }
            work += 1;
            terms.push((point(&idx), g, w / top));
        }
        net.evidence_step(&groups, &terms, rate)
    }

    /// Re-applies learned functions to the skill factors they were learned for (after a
    /// restart, or when the skill is compiled again).
    pub(crate) fn apply_learned_functions(&mut self) {
        if self.models.functions.is_empty() {
            return;
        }
        for fi in 0..self.factors.len() {
            let Some(key) = self.function_key(fi) else { continue };
            let f = &self.factors[fi];
            let (Some(learned), Some(a)) = (self.models.functions.get(&key), &f.analytic) else { continue };
            if a.function == *learned || std::mem::discriminant(&a.function) != std::mem::discriminant(learned) {
                continue;
            }
            let n = f.vars.len() + a.prefix.len();
            if learned.check_dims(n).is_err() {
                continue;
            }
            let mut a = (**a).clone();
            a.function = learned.clone();
            self.factors[fi].analytic = Some(Arc::new(a));
            self.retabulate(fi);
        }
    }

    /// The learned parameters of the Gaussian or neural function of skill `skill`'s
    /// conditional whose function starts at weight offset `offset`, if any were learned.
    pub fn learned_function(&self, skill: &str, offset: usize) -> Option<&Function> {
        self.models.functions.get(&(skill.to_string(), offset))
    }
}
