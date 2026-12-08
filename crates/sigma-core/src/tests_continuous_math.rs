//! Regression tests for the continuous-inference audit: piecewise-linear messages, EP and VMP
//! on the exact path and the grid, adaptive damping, and particle belief propagation.

use super::*;
use crate::tests_v2::signed_program;

fn pred(name: &str, role: PredicateRole, value_type: Option<&str>) -> PredicateDef {
    PredicateDef { name: name.into(), role, args: vec![], value_type: value_type.map(Into::into) }
}

fn pat(kind: PatternKind, name: &str) -> Pattern {
    Pattern { kind, predicate: name.into(), args: vec![] }
}

fn conditional(patterns: Vec<Pattern>, function: Function) -> Conditional {
    Conditional { name: "c".into(), patterns, function_vars: vec![], function, learnable: false, normal: None }
}

fn engine(types: Vec<TypeDef>, predicates: Vec<PredicateDef>, conditionals: Vec<Conditional>) -> SigmaEngine {
    let mut engine = SigmaEngine::new();
    let program = Program { types, predicates, conditionals };
    engine.compile_skill(signed_program(&NodeIdentity::generate(), "s", program)).unwrap();
    engine
}

/// Cold ∈ {0, 1} and Temp ∈ [0, 40): Cold is nine times likelier while Temp is in [20, 40).
fn cold_above_twenty() -> SigmaEngine {
    engine(
        vec![TypeDef::continuous("celsius", 0.0, 40.0, 4)],
        vec![pred("Cold", PredicateRole::Context, None), pred("Temp", PredicateRole::Context, Some("celsius"))],
        vec![conditional(
            vec![pat(PatternKind::Condact, "Cold"), pat(PatternKind::Condact, "Temp")],
            Function::PiecewiseLinear {
                default: 1.0,
                pieces: vec![Piece { lo: vec![0.5, 20.0], hi: vec![1.5, 40.0], coef: vec![9.0, 0.0, 0.0] }],
            },
        )],
    )
}

#[test]
fn a_reading_at_the_top_of_the_range_is_inside_it() {
    // Audit 1.A.2: `set_value(name, hi)` stored x = hi, which every half-open piece misses, so
    // the factor's message went uniform on the exact and particle paths.
    let mut engine = cold_above_twenty();
    for (path, particles) in [("exact", None), ("particles", Some(64))] {
        engine.particle_count = particles;
        for reading in [39.0, 40.0, 55.0] {
            engine.set_value("Temp", reading).unwrap();
            let cold = engine.posterior("Cold").unwrap()[1];
            assert!((cold - 0.9).abs() < 1e-4, "{path}, Temp = {reading}: P(Cold) = {cold}");
        }
        engine.set_value("Temp", -3.0).unwrap();
        assert!((engine.posterior("Cold").unwrap()[1] - 0.5).abs() < 1e-4, "{path}: below the range");
    }
    // The stored value stays in the range: the largest f32 below 40.
    engine.set_value("Temp", 40.0).unwrap();
    assert_eq!(engine.exact[&engine.index["Temp"]], 40.0f32.next_down());
    // A piecewise-linear function holds its last piece up to the top of its domain.
    let f = Plm::linear_pieces(vec![0.0, 1.0, 2.0], &[(1.0, 0.0), (0.0, 3.0)]);
    assert_eq!(f.eval(&[2.0]), 6.0);
    assert_eq!(f.eval(&[2.0 + 1e-9]), 0.0, "outside the domain");
}

/// X ∈ [-10, 20): a Gaussian prior N(4, 2) and an asymmetric two-bump likelihood on another
/// conditional, whose pattern over X is `kind`. The range reaches 7 spreads past the prior on
/// both sides, so no Gaussian here is cut short by it.
fn ep_with_likelihood(kind: PatternKind) -> SigmaEngine {
    engine(
        vec![TypeDef::continuous("x", -10.0, 20.0, 60)],
        vec![pred("X", PredicateRole::Context, Some("x"))],
        vec![
            conditional(
                vec![pat(PatternKind::Condact, "X")],
                Function::Gaussian { target: 0, mean: vec![4.0, 0.0], std: 2.0 },
            ),
            conditional(
                vec![pat(kind, "X")],
                Function::PiecewiseLinear {
                    default: 0.05,
                    pieces: vec![
                        Piece { lo: vec![1.0], hi: vec![3.0], coef: vec![1.0, 0.0] },
                        Piece { lo: vec![6.0], hi: vec![9.0], coef: vec![0.5, 0.25] },
                    ],
                },
            ),
        ],
    )
}

fn grid_moments(p: &[f32], lo: f32, hi: f32) -> (f32, f32) {
    let w = (hi - lo) / p.len() as f32;
    let c = |i: usize| lo + (i as f32 + 0.5) * w;
    let mean: f32 = p.iter().enumerate().map(|(i, q)| q * c(i)).sum();
    (mean, p.iter().enumerate().map(|(i, q)| q * (c(i) - mean).powi(2)).sum())
}

#[test]
fn ep_divides_by_the_true_cavity_on_action_slots() {
    // Audit 1.B.1: with X on an `Action` slot, EP took a uniform cavity, so the belief was the
    // prior times the likelihood's own Gaussian, not the projection of prior × likelihood.
    // With one EP factor its fixed point keeps the exact posterior's mean and variance.
    let mut engine = ep_with_likelihood(PatternKind::Action);
    let (me, ve) = engine.density("X").unwrap().mean_variance();
    engine.inference = Inference::ExpectationPropagation;
    let (mp, vp) = engine.density("X").unwrap().mean_variance();
    assert!((me - mp).abs() < 0.02, "exact path: mean {mp} vs {me}");
    assert!((ve - vp).abs() < 0.02 * ve, "exact path: variance {vp} vs {ve}");
    // The same on the grid.
    engine.tabulate_continuous = true;
    engine.inference = Inference::SumProduct;
    let (me, ve) = grid_moments(&engine.posterior("X").unwrap(), -10.0, 20.0);
    engine.inference = Inference::ExpectationPropagation;
    let (mp, vp) = grid_moments(&engine.posterior("X").unwrap(), -10.0, 20.0);
    assert!((me - mp).abs() < 0.03, "grid: mean {mp} vs {me}");
    assert!((ve - vp).abs() < 0.05 * ve, "grid: variance {vp} vs {ve}");
}

/// Four binary variables, every pair coupled to differ (`[a, 1, 1, a]`, `a < 1`), with fields
/// of their own: a frustrated loop on which undamped synchronous propagation never settles (its
/// largest change is still 0.16 after 50 sweeps). Damped, it reaches the fixed point where
/// P(x = 1) is 0.4925, 0.7704, 0.2862 and 0.3613 (found independently, by synchronous loopy
/// propagation in floating point with the same damping).
fn frustrated_square(with_continuous: bool) -> SigmaEngine {
    let names = ["A", "B", "C", "D"];
    let couplings = [(0, 1, 0.333), (0, 2, 0.1), (0, 3, 0.368), (1, 2, 0.074), (1, 3, 0.202), (2, 3, 0.273)];
    let mut predicates: Vec<PredicateDef> = names.iter().map(|&n| pred(n, PredicateRole::Context, None)).collect();
    let mut conditionals: Vec<Conditional> = couplings
        .iter()
        .map(|&(i, j, a)| {
            conditional(
                vec![pat(PatternKind::Condact, names[i]), pat(PatternKind::Condact, names[j])],
                Function::Table(vec![a, 1.0, 1.0, a]),
            )
        })
        .collect();
    for (&n, u) in names.iter().zip([0.3, 7.0, 0.2, 0.5]) {
        conditionals.push(conditional(vec![pat(PatternKind::Condact, n)], Function::Table(vec![1.0, u])));
    }
    let mut types = Vec::new();
    if with_continuous {
        // A continuous variable hanging off A puts the whole graph on the exact path.
        types.push(TypeDef::continuous("x", 0.0, 1.0, 2));
        predicates.push(pred("X", PredicateRole::Context, Some("x")));
        conditionals.push(conditional(
            vec![pat(PatternKind::Condact, "A"), pat(PatternKind::Condact, "X")],
            Function::PiecewiseLinear { default: 1.0, pieces: vec![] },
        ));
    }
    engine(types, predicates, conditionals)
}

#[test]
fn non_converging_loops_are_damped_into_convergence() {
    // Audit 1.B.2: neither path damped its synchronous updates, so a loop whose messages keep
    // moving ran to the sweep limit, and the beliefs were wherever it stopped.
    for (path, continuous) in [("grid", false), ("exact", true)] {
        let engine = frustrated_square(continuous);
        let trace = engine.trace_messages();
        assert_eq!(trace.path == inspect::TracePath::Exact, continuous, "{path}");
        let last = trace.sweeps.last().unwrap().delta;
        assert!(trace.converged, "{path}: {} sweeps, last change {last}", trace.sweeps.len());
        // Loopy propagation's fixed point (not the exact marginals), the same on both paths.
        for (name, want) in [("A", 0.4925), ("B", 0.7704), ("C", 0.2862), ("D", 0.3613)] {
            let got = engine.posterior(name).unwrap()[1];
            assert!((got - want).abs() < 1e-3, "{path}: P({name}) = {got}, want {want}");
        }
    }
}

#[test]
fn trees_still_converge_without_damping() {
    // Damping starts only on a two-cycle: a chain converges as fast as before.
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    let program = Program {
        types: vec![],
        predicates: vec![pred("A", PredicateRole::Context, None), pred("B", PredicateRole::Context, None)],
        conditionals: vec![
            conditional(vec![pat(PatternKind::Condact, "A")], Function::Table(vec![1.0, 3.0])),
            conditional(
                vec![pat(PatternKind::Condact, "A"), pat(PatternKind::Condact, "B")],
                Function::Table(vec![4.0, 1.0, 1.0, 4.0]),
            ),
        ],
    };
    engine.compile_skill(signed_program(&id, "chain", program)).unwrap();
    let trace = engine.trace_messages();
    assert!(trace.converged && trace.sweeps.len() <= 4, "{} sweeps", trace.sweeps.len());
    assert!((engine.posterior("B").unwrap()[1] - 0.65).abs() < 1e-4);
}

#[test]
fn ep_damping_keeps_its_messages_gaussian_on_the_exact_path() {
    // Audit: EP was damped linearly, mixing two Gaussian messages into a two-humped density
    // that is no EP site. Damping mixes the sites' natural parameters: halfway between N(0, 1)
    // and N(4, 1) is N(2, 1), where the linear mix has variance 1 + 2² = 5.
    let mut engine = ep_with_likelihood(PatternKind::Condact);
    engine.inference = Inference::ExpectationPropagation;
    let v = engine.index["X"];
    let gaussian = |mean: f64| crate::exact::Site { precision: 1.0, shift: mean };
    let flat = crate::exact::Site { precision: 0.0, shift: 0.0 };
    let (new, old) = (gaussian(0.0), gaussian(4.0));
    let old_msg = engine.site_message(v, old, flat);
    let update = (engine.site_message(v, new, flat), Some((new, flat)));
    let (msg, site) = engine.damped(v, update, &old_msg, Some(old), 0.5);
    let (mean, var) = msg.mean_variance();
    assert!((mean - 2.0).abs() < 1e-3 && (var - 1.0).abs() < 1e-2, "N({mean}, {var})");
    let (site, _) = site.expect("still a site");
    assert!((site.precision - 1.0).abs() < 1e-12 && (site.shift - 2.0).abs() < 1e-12, "{site:?}");
    // Sum-product's messages are mixed linearly, as densities.
    engine.inference = Inference::SumProduct;
    let update = (engine.site_message(v, new, flat), None);
    let (msg, _) = engine.damped(v, update, &old_msg, None, 0.5);
    let (_, var) = msg.mean_variance();
    assert!((var - 5.0).abs() < 0.05, "linear mix: variance {var}");
}

#[test]
fn ep_damping_keeps_its_messages_gaussian_on_the_grid() {
    // The same on the grid: EP's messages into a continuous variable are damped in log space,
    // which mixes the natural parameters of Gaussian sites. Discrete variables and sum-product
    // stay linear.
    let mut engine = ep_with_likelihood(PatternKind::Condact);
    engine.tabulate_continuous = true;
    engine.inference = Inference::ExpectationPropagation;
    let v = engine.index["X"];
    let (lo, hi, bins) = (-10.0f32, 20.0f32, 60);
    let w = (hi - lo) / bins as f32;
    let gaussian = |mean: f32| -> Vec<f32> {
        normalize((0..bins).map(|i| (-0.5 * (lo + (i as f32 + 0.5) * w - mean).powi(2)).exp()).collect())
    };
    assert!(engine.damps_in_log_space(v));
    let mixed = damp_grid(gaussian(0.0), &gaussian(4.0), 0.5, engine.damps_in_log_space(v));
    let (mean, var) = grid_moments(&mixed, lo, hi);
    assert!((mean - 2.0).abs() < 1e-3 && (var - 1.0).abs() < 1e-2, "N({mean}, {var})");
    // Its log is still a parabola: the second difference is the same everywhere it is defined.
    let logs: Vec<f32> = mixed.iter().map(|p| p.ln()).collect();
    let curvature = |i: usize| logs[i + 1] - 2.0 * logs[i] + logs[i - 1];
    for i in 20..32 {
        assert!((curvature(i) - curvature(24)).abs() < 1e-3, "region {i}: {} vs {}", curvature(i), curvature(24));
    }
    engine.inference = Inference::SumProduct;
    assert!(!engine.damps_in_log_space(v));
    let mixed = damp_grid(gaussian(0.0), &gaussian(4.0), 0.5, engine.damps_in_log_space(v));
    let (_, var) = grid_moments(&mixed, lo, hi);
    assert!((var - 5.0).abs() < 0.05, "linear mix: variance {var}");
}

/// X ~ N(10, 1), Y ~ N(15, 1), Z ~ N(X + Y, 0.5²) over [0, 40), with Z observed at 27.
fn sum_of_two(bins: usize) -> SigmaEngine {
    let c = |v: &str| pat(PatternKind::Condact, v);
    let mut engine = engine(
        vec![TypeDef::continuous("v", 0.0, 40.0, bins)],
        vec![
            pred("X", PredicateRole::Context, Some("v")),
            pred("Y", PredicateRole::Context, Some("v")),
            pred("Z", PredicateRole::Context, Some("v")),
        ],
        vec![
            conditional(vec![c("X")], Function::Gaussian { target: 0, mean: vec![10.0, 0.0], std: 1.0 }),
            conditional(vec![c("Y")], Function::Gaussian { target: 0, mean: vec![15.0, 0.0], std: 1.0 }),
            conditional(
                vec![c("X"), c("Y"), c("Z")],
                Function::Gaussian { target: 2, mean: vec![0.0, 1.0, 1.0, 0.0], std: 0.5 },
            ),
        ],
    );
    engine.set_value("Z", 27.0).unwrap();
    engine.inference = Inference::VariationalMessagePassing;
    engine
}

#[test]
fn vmp_on_gaussian_factors_reaches_the_mean_field_answer() {
    // Audit 1.B.3: VMP took ln of the factor's piecewise-linear approximation (a three-slot
    // Gaussian gets slices far wider than its spread to stay within the region budget) and laid
    // the message out at 2 chords per slice. For linear Gaussians mean field is known exactly:
    // the precision of (X, Y) is [[5, 4], [4, 5]], so the means are J⁻¹h = (98/9, 143/9) and
    // the mean-field variances 1/J_ii = 1/5.
    let engine = sum_of_two(8);
    let (mx, vx) = engine.density("X").unwrap().mean_variance();
    let (my, vy) = engine.density("Y").unwrap().mean_variance();
    assert!((mx - 98.0 / 9.0).abs() < 0.01, "E[X] = {mx}");
    assert!((my - 143.0 / 9.0).abs() < 0.01, "E[Y] = {my}");
    assert!((vx - 0.2).abs() < 0.004 && (vy - 0.2).abs() < 0.004, "Var = {vx}, {vy}");
}

#[test]
fn vmp_quadrature_stays_within_its_node_budget() {
    // Audit 1.B.3: the product of the other slots' quadrature nodes was uncapped, so a factor
    // over four continuous variables with peaked beliefs evaluated its function millions of
    // times per value of a message. Here that took 80 s (unoptimized); now at most
    // `MAX_VMP_NODES` combinations take under a second.
    let c = |v: &str| pat(PatternKind::Condact, v);
    let names = ["W", "X", "Y", "Z"];
    let mut conditionals: Vec<Conditional> = names[..3]
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            conditional(vec![c(v)], Function::Gaussian { target: 0, mean: vec![2.0 + i as f32, 0.0], std: 0.3 })
        })
        .collect();
    conditionals.push(conditional(
        names.iter().map(|&v| c(v)).collect(),
        Function::PiecewiseLinear {
            default: 0.1,
            pieces: vec![Piece { lo: vec![0.0; 4], hi: vec![10.0; 4], coef: vec![1.0, 0.1, 0.1, 0.1, 0.2] }],
        },
    ));
    let mut engine = engine(
        vec![TypeDef::continuous("v", 0.0, 10.0, 4)],
        names.iter().map(|&v| pred(v, PredicateRole::Context, Some("v"))).collect(),
        conditionals,
    );
    engine.inference = Inference::VariationalMessagePassing;
    let started = std::time::Instant::now();
    let z = engine.density("Z").unwrap();
    let (mw, _) = engine.density("W").unwrap().mean_variance();
    assert!(started.elapsed().as_secs() < 10, "{:?}", started.elapsed());
    // Z's message favours large Z (the function rises with it); its other slots average out.
    assert!(z.mean() > 5.0, "E[Z] = {}", z.mean());
    assert!((mw - 2.0).abs() < 0.1, "E[W] = {mw}");
}

#[test]
fn particle_beliefs_follow_ep_not_particles() {
    // Audit 1.B.4: `particle_belief` ran particle propagation under EP, whose projection reads
    // a message as a density over sorted region centres, which particles are not.
    let mut engine = ep_with_likelihood(PatternKind::Condact);
    engine.inference = Inference::ExpectationPropagation;
    let (mean, var) = engine.density("X").unwrap().mean_variance();
    engine.particle_count = Some(256);
    let p = engine.particle_belief("X").unwrap();
    assert_eq!(p.values.len(), 256);
    assert!((p.mean() as f64 - mean).abs() < 0.3, "{} vs {mean}", p.mean());
    assert!((p.variance() as f64 - var).abs() < 0.25 * var, "{} vs {var}", p.variance());
    assert_eq!(engine.particle_belief("X").unwrap(), p, "seeded");
    assert!((engine.expected_value("X").unwrap() as f64 - mean).abs() < 1e-3);
    let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
    let drawn = engine.sample_particles("X", 2000, &mut rng).unwrap();
    assert!((drawn.mean() as f64 - mean).abs() < 0.15, "{} vs {mean}", drawn.mean());
}

#[test]
fn particle_max_product_keeps_the_highest_peak() {
    // Audit 1.C.1: max-product's region histogram summed its particles' max-marginals, so a
    // wide plateau with many particles beat a higher, narrower peak (and particles were
    // weighed by 1/q, which only integrals need).
    let mut engine = engine(
        vec![TypeDef::continuous("x", 0.0, 10.0, 2)],
        vec![pred("X", PredicateRole::Context, Some("x"))],
        vec![conditional(
            vec![pat(PatternKind::Condact, "X")],
            Function::PiecewiseLinear {
                default: 0.1,
                pieces: vec![
                    Piece { lo: vec![0.0], hi: vec![5.0], coef: vec![1.0, 0.0] },
                    Piece { lo: vec![7.0], hi: vec![7.5], coef: vec![3.0, 0.0] },
                ],
            },
        )],
    );
    engine.inference = Inference::MaxProduct;
    let exact = engine.posterior("X").unwrap();
    assert!((exact[1] - 0.75).abs() < 1e-3, "max-marginals 1 and 3: {exact:?}");
    engine.particle_count = Some(128);
    let particles = engine.posterior("X").unwrap();
    assert!(particles[1] > 0.6, "{particles:?}");
}

#[test]
fn particle_action_slots_integrate_against_the_range() {
    // Audit 1.C.2: an `Action` slot sent its factor equal weights over its particles, which
    // integrates against the proposal they were drawn from, not over the range. D's message
    // integrates f(x, d) over all of X: ∫ f(x, 1) = ∫ f(x, 0) = 5.5, so P(D) = 1/2 whatever X's
    // particles favour (here a percept that puts 70% of them in [0, 2.5)).
    let mut engine = engine(
        vec![TypeDef::continuous("x", 0.0, 10.0, 4)],
        vec![pred("D", PredicateRole::Context, None), pred("X", PredicateRole::Context, Some("x"))],
        vec![conditional(
            vec![pat(PatternKind::Condact, "D"), pat(PatternKind::Action, "X")],
            Function::PiecewiseLinear {
                default: 0.1,
                pieces: vec![
                    Piece { lo: vec![0.5, 0.0], hi: vec![1.5, 5.0], coef: vec![1.0, 0.0, 0.0] },
                    Piece { lo: vec![-0.5, 5.0], hi: vec![0.5, 10.0], coef: vec![1.0, 0.0, 0.0] },
                ],
            },
        )],
    );
    engine.perceive("X", &[0.7, 0.1, 0.1, 0.1]).unwrap();
    let exact = engine.posterior("D").unwrap();
    assert!((exact[1] - 0.5).abs() < 1e-4, "{exact:?}");
    engine.particle_count = Some(256);
    let d = engine.posterior("D").unwrap();
    assert!((d[1] - 0.5).abs() < 0.08, "{d:?}");
}
