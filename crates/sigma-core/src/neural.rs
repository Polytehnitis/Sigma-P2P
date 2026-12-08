//! PySigma's neural side, small and dependency-free: reverse-mode automatic differentiation
//! ([`Tape`]) and multilayer perceptrons ([`NeuralNet`]) that a conditional can use as its
//! function ([`crate::Function::Neural`]).
//!
//! A neural function is an energy: the factor's value at a point is `exp(net(x))`, kept within
//! the engine's factor bounds, where `x` are the conditional's coordinates (function
//! variables, then each pattern's value: a symbol's index or a continuous value). It is
//! tabulated over the region grid like every analytic form, and evaluated at exact points by
//! the particle path. Gradient learning ([`crate::SigmaEngine::learn_gradient`]) trains it by
//! backpropagation through the factor's incoming messages: the factor's local evidence
//! `Σ_x q(x) p(x)`, with `q` the product of the messages it receives and `p` the net's energy
//! normalized over the conditional's `normal` pattern (a softmax over that pattern's values),
//! is raised by one step of gradient ascent computed on the tape (see
//! [`NeuralNet::evidence_step`]). With every slot observed this is the observed assignment's
//! probability; with a slot unobserved, what the rest of the graph believes about it weights
//! each of its values.

use crate::MAX_FACTOR_VALUE;
use serde::{Deserialize, Serialize};

/// Most parameters a neural function may carry.
pub const MAX_PARAMETERS: usize = 4096;
/// Most layers.
pub const MAX_LAYERS: usize = 8;

/// One value on a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(usize);

#[derive(Clone, Debug)]
struct Node {
    value: f64,
    /// Up to two parents with the local derivative of this node with respect to each.
    parents: [(usize, f64); 2],
    arity: usize,
}

/// A reverse-mode automatic differentiation tape: operations record their inputs and local
/// derivatives as they are computed; [`Tape::gradient`] then propagates the derivative of one
/// output back to every value.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, value: f64, parents: &[(usize, f64)]) -> Var {
        let mut p = [(0, 0.0); 2];
        p[..parents.len()].copy_from_slice(parents);
        self.nodes.push(Node { value, parents: p, arity: parents.len() });
        Var(self.nodes.len() - 1)
    }

    /// A leaf (an input or a parameter).
    pub fn leaf(&mut self, value: f64) -> Var {
        self.push(value, &[])
    }

    pub fn value(&self, v: Var) -> f64 {
        self.nodes[v.0].value
    }

    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.push(self.value(a) + self.value(b), &[(a.0, 1.0), (b.0, 1.0)])
    }

    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.push(self.value(a) - self.value(b), &[(a.0, 1.0), (b.0, -1.0)])
    }

    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let (x, y) = (self.value(a), self.value(b));
        self.push(x * y, &[(a.0, y), (b.0, x)])
    }

    pub fn scale(&mut self, a: Var, k: f64) -> Var {
        self.push(self.value(a) * k, &[(a.0, k)])
    }

    pub fn tanh(&mut self, a: Var) -> Var {
        let t = self.value(a).tanh();
        self.push(t, &[(a.0, 1.0 - t * t)])
    }

    pub fn relu(&mut self, a: Var) -> Var {
        let x = self.value(a);
        self.push(x.max(0.0), &[(a.0, if x > 0.0 { 1.0 } else { 0.0 })])
    }

    pub fn exp(&mut self, a: Var) -> Var {
        let e = self.value(a).exp();
        self.push(e, &[(a.0, e)])
    }

    pub fn ln(&mut self, a: Var) -> Var {
        let x = self.value(a).max(1e-300);
        self.push(x.ln(), &[(a.0, 1.0 / x)])
    }

    /// Sum of several values.
    pub fn sum(&mut self, xs: &[Var]) -> Var {
        let mut it = xs.iter();
        let Some(&first) = it.next() else { return self.leaf(0.0) };
        it.fold(first, |acc, &x| self.add(acc, x))
    }

    /// `log Σ exp(x_i)`, stably.
    pub fn log_sum_exp(&mut self, xs: &[Var]) -> Var {
        let m = xs.iter().map(|&x| self.value(x)).fold(f64::NEG_INFINITY, f64::max);
        let shift = self.leaf(if m.is_finite() { m } else { 0.0 });
        let exps: Vec<Var> = xs
            .iter()
            .map(|&x| {
                let d = self.sub(x, shift);
                self.exp(d)
            })
            .collect();
        let total = self.sum(&exps);
        let l = self.ln(total);
        self.add(l, shift)
    }

    /// The derivative of `output` with respect to every value on the tape.
    pub fn gradient(&self, output: Var) -> Vec<f64> {
        let mut g = vec![0.0; self.nodes.len()];
        g[output.0] = 1.0;
        for i in (0..=output.0).rev() {
            if g[i] == 0.0 {
                continue;
            }
            let n = &self.nodes[i];
            for &(p, d) in &n.parents[..n.arity] {
                g[p] += g[i] * d;
            }
        }
        g
    }
}

/// A layer's nonlinearity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    Linear,
    Tanh,
    Relu,
}

/// A fully connected layer: `outputs × inputs` weights (row-major) and `outputs` biases.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub activation: Activation,
}

/// A multilayer perceptron with one output, used as a conditional's (log) function.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NeuralNet {
    pub layers: Vec<Layer>,
}

/// Small deterministic generator for initial weights (so a skill's bytes are reproducible).
fn xorshift(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

impl NeuralNet {
    /// A net with layer sizes `sizes` (`[inputs, hidden…, 1]`), tanh hidden layers, a linear
    /// output and small seeded weights.
    pub fn new(sizes: &[usize], seed: u64) -> Self {
        let mut state = seed.max(1);
        let n = sizes.len().saturating_sub(1);
        let layers = sizes
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let scale = 1.0 / (w[0].max(1) as f32).sqrt();
                Layer {
                    inputs: w[0],
                    outputs: w[1],
                    weights: (0..w[0] * w[1]).map(|_| xorshift(&mut state) * scale).collect(),
                    bias: vec![0.0; w[1]],
                    activation: if i + 1 == n { Activation::Linear } else { Activation::Tanh },
                }
            })
            .collect();
        NeuralNet { layers }
    }

    pub fn inputs(&self) -> usize {
        self.layers.first().map_or(0, |l| l.inputs)
    }

    pub fn parameter_count(&self) -> usize {
        self.layers.iter().map(|l| l.weights.len() + l.bias.len()).sum()
    }

    /// Shape and bounds checks: a chain of layers ending in one output, finite parameters.
    pub fn check(&self, inputs: usize) -> Result<(), &'static str> {
        let chained = self.layers.windows(2).all(|w| w[0].outputs == w[1].inputs);
        // Sizes come from skills peers send: an overflowing product is malformed, not a panic.
        let shaped = self
            .layers
            .iter()
            .all(|l| l.inputs.checked_mul(l.outputs) == Some(l.weights.len()) && l.bias.len() == l.outputs);
        let finite = self.layers.iter().flat_map(|l| l.weights.iter().chain(&l.bias)).all(|w| w.is_finite());
        if self.layers.is_empty()
            || self.layers.len() > MAX_LAYERS
            || !chained
            || !shaped
            || !finite
            || self.inputs() != inputs
            || self.layers.last().map(|l| l.outputs) != Some(1)
            || self.parameter_count() > MAX_PARAMETERS
        {
            return Err("invalid neural function");
        }
        Ok(())
    }

    /// The net's output at `x`.
    pub fn forward(&self, x: &[f32]) -> f32 {
        let mut h: Vec<f32> = x.to_vec();
        for l in &self.layers {
            h = (0..l.outputs)
                .map(|o| {
                    let z = l.bias[o] + (0..l.inputs).map(|i| l.weights[o * l.inputs + i] * h[i]).sum::<f32>();
                    match l.activation {
                        Activation::Linear => z,
                        Activation::Tanh => z.tanh(),
                        Activation::Relu => z.max(0.0),
                    }
                })
                .collect();
        }
        h[0]
    }

    /// The factor value at `x`: `exp(net(x))` within the factor bounds.
    pub fn value(&self, x: &[f32]) -> f32 {
        let y = self.forward(x);
        if y.is_finite() {
            y.min(MAX_FACTOR_VALUE.ln()).exp().clamp(0.0, MAX_FACTOR_VALUE)
        } else {
            0.0
        }
    }

    /// Records the net's parameters on `tape` as leaves (weights then biases, layer by layer).
    fn on_tape(&self, tape: &mut Tape) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.weights.iter().chain(&l.bias)).map(|&w| tape.leaf(w as f64)).collect()
    }

    fn forward_on(&self, tape: &mut Tape, params: &[Var], x: &[f32]) -> Var {
        let mut h: Vec<Var> = x.iter().map(|&v| tape.leaf(v as f64)).collect();
        let mut at = 0;
        for l in &self.layers {
            let (w, b) =
                (&params[at..at + l.weights.len()], &params[at + l.weights.len()..at + l.weights.len() + l.outputs]);
            at += l.weights.len() + l.outputs;
            h = (0..l.outputs)
                .map(|o| {
                    let terms: Vec<Var> = (0..l.inputs).map(|i| tape.mul(w[o * l.inputs + i], h[i])).collect();
                    let s = tape.sum(&terms);
                    let z = tape.add(s, b[o]);
                    match l.activation {
                        Activation::Linear => z,
                        Activation::Tanh => tape.tanh(z),
                        Activation::Relu => tape.relu(z),
                    }
                })
                .collect();
        }
        h[0]
    }

    /// One step of gradient ascent on `log softmax(net)[observed]` over the `candidates`
    /// points (the observed point is `candidates[observed]`), computed by backpropagation on a
    /// [`Tape`]. Returns the log-probability before the step.
    pub fn softmax_step(&mut self, candidates: &[Vec<f32>], observed: usize, rate: f32) -> f32 {
        let Some(point) = candidates.get(observed) else { return 0.0 };
        self.evidence_step(&[candidates.to_vec()], &[(point.clone(), 0, 1.0)], rate).unwrap_or(0.0)
    }

    /// One step of gradient ascent on the log of a factor's local evidence under its incoming
    /// messages, `log Σ_t w_t · p(x_t)`, computed by backpropagation on a [`Tape`]. Each term
    /// `(x_t, g_t, w_t)` is a point of the factor with the product of its incoming messages
    /// there; `p(x_t) = exp(net(x_t)) / Σ_{y ∈ groups[g_t]} exp(net(y))` normalizes the net's
    /// energy over the term's group (the `normal` pattern's values, with the other coordinates
    /// as in the term). Returns the objective before the step, or `None` when no term has
    /// positive weight.
    ///
    /// The gradient is `Σ_t b_t ∇ log p(x_t)` with `b_t ∝ w_t p(x_t)`, the factor's belief: the
    /// gradient of the Bethe free energy with respect to the factor's parameters at a fixed
    /// point of message passing. So a net learns from what the rest of the graph says about a
    /// slot it does not observe, not only from fully observed assignments; with every slot
    /// observed there is one term, and this is [`Self::softmax_step`].
    pub fn evidence_step(
        &mut self,
        groups: &[Vec<Vec<f32>>],
        terms: &[(Vec<f32>, usize, f32)],
        rate: f32,
    ) -> Option<f32> {
        let terms: Vec<&(Vec<f32>, usize, f32)> =
            terms.iter().filter(|t| t.2 > 0.0 && t.2.is_finite() && t.1 < groups.len()).collect();
        if terms.is_empty() {
            return None;
        }
        let mut tape = Tape::new();
        let params = self.on_tape(&mut tape);
        let norms: Vec<Var> = groups
            .iter()
            .map(|g| {
                let outs: Vec<Var> = g.iter().map(|x| self.forward_on(&mut tape, &params, x)).collect();
                tape.log_sum_exp(&outs)
            })
            .collect();
        let logs: Vec<Var> = terms
            .iter()
            .map(|(x, g, w)| {
                let out = self.forward_on(&mut tape, &params, x);
                let log_p = tape.sub(out, norms[*g]);
                let log_w = tape.leaf((*w as f64).ln());
                tape.add(log_p, log_w)
            })
            .collect();
        let objective = tape.log_sum_exp(&logs);
        let g = tape.gradient(objective);
        let mut i = 0;
        for l in &mut self.layers {
            for w in l.weights.iter_mut().chain(l.bias.iter_mut()) {
                let step = (rate as f64 * g[params[i].0]).clamp(-1.0, 1.0) as f32;
                *w += step;
                i += 1;
            }
        }
        Some(tape.value(objective) as f32)
    }
}
