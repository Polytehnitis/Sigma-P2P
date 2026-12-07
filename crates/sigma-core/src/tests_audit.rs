//! Regressions from a review of the engine's numerics and input handling: each test is a case
//! that used to produce NaN, panic, or leave state out of order.

use super::*;
use crate::neural::{Layer, NeuralNet};
use crate::tests_v2::signed_program;

fn pred(name: &str, value_type: Option<&str>) -> PredicateDef {
    PredicateDef {
        name: name.into(),
        role: PredicateRole::Context,
        args: vec![],
        value_type: value_type.map(Into::into),
    }
}

fn pat(kind: PatternKind, name: &str) -> Pattern {
    Pattern { kind, predicate: name.into(), args: vec![] }
}

/// `P(Wet | Rain)` with the row for no rain all zeros: a parent value the function rules out.
fn ruled_out_row() -> Program {
    Program {
        types: vec![],
        predicates: vec![pred("Rain", None), pred("Wet", None)],
        conditionals: vec![Conditional {
            name: "wet-given-rain".into(),
            patterns: vec![pat(PatternKind::Condition, "Rain"), pat(PatternKind::Condact, "Wet")],
            function_vars: vec![],
            function: Function::Table(vec![0.0, 0.0, 1.0, 1.0]),
            learnable: true,
            normal: Some(1),
        }],
    }
}

#[test]
fn gradient_learning_keeps_a_row_without_mass_finite() {
    let mut engine = SigmaEngine::new();
    engine.compile_skill(signed_program(&NodeIdentity::generate(), "weather", ruled_out_row())).unwrap();
    for (rain, wet) in [(1, 1), (0, 1), (1, 0), (0, 0)] {
        engine.set_evidence("Rain", rain).unwrap();
        engine.set_evidence("Wet", wet).unwrap();
        assert!(engine.learn_gradient(0.1).is_finite());
        let w = engine.skill_weights("weather").unwrap();
        assert!(w.iter().all(|x| x.is_finite() && *x >= 0.0), "weights stay finite: {w:?}");
    }
    // The row that had mass kept it (2), so only its shape was learned.
    let w = engine.skill_weights("weather").unwrap();
    assert!((w[2] + w[3] - 2.0).abs() < 1e-4, "{w:?}");
    // Inference over the learned function still says something about Wet.
    engine.clear_evidence("Wet");
    engine.set_evidence("Rain", 1).unwrap();
    let p = engine.posterior("Wet").unwrap();
    assert!(p.iter().all(|x| x.is_finite()) && (p.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{p:?}");
}

#[test]
fn a_learned_conditional_row_without_mass_stays_finite_in_the_models() {
    // The same step the action and transition models take (`learn_table`).
    let mut table = vec![0.0, 0.0, 0.5, 0.5];
    crate::graph_memory::learn_table(&mut table, &[2, 2], &[0, 1], 1, 0.3);
    assert!(table.iter().all(|x| x.is_finite()), "{table:?}");
    crate::graph_memory::learn_table(&mut table, &[2, 2], &[1, 1], 1, 0.3);
    assert!(table.iter().all(|x| x.is_finite()), "{table:?}");
    assert!(table[3] > table[2], "the row with mass learned: {table:?}");
}

/// An episode stamped later than its replica's clock (a replica written by an older or
/// faulty build): merging it in moves the clock past it, so the next episode recorded comes
/// after it and lookups by time still find both.
#[test]
fn the_episodic_clock_never_runs_behind_its_episodes() {
    let mut other = EpisodicMemory::default();
    other.record(vec!["G".into()], vec![("A".into(), 1)], None);
    other.episodes[0].time = 40; // its clock is still 1
    let mut mine = EpisodicMemory::default();
    mine.record(vec!["G".into()], vec![("B".into(), 1)], None);
    assert!(mine.merge(&other));
    mine.record(vec!["G".into()], vec![("C".into(), 1)], None);
    let times: Vec<u64> = mine.episodes.iter().map(|e| e.time).collect();
    assert!(times.windows(2).all(|w| w[0] < w[1]), "in time order: {times:?}");
    assert_eq!(mine.at(41).map(|e| e.state[0].0.as_str()), Some("C"));
    assert_eq!(mine.at(40).map(|e| e.state[0].0.as_str()), Some("A"));
    // Recall weighs recency by age, which is never negative.
    let recalled = mine.recall(&["G".into()], &[("A".into(), 1)], |_| true).unwrap();
    assert_eq!(recalled.episode.time, 40);
    // Merging stays commutative and idempotent with the clock catching up.
    let mut a = EpisodicMemory::default();
    a.merge(&other);
    let mut b = other.clone();
    b.merge(&EpisodicMemory::default());
    assert_eq!(a, b);
    assert!(!a.clone().merge(&a));
}

#[test]
fn activation_with_accesses_past_the_clock_does_not_overflow() {
    // Bookkeeping read back from storage that was written inconsistently.
    let mut a = crate::activation::Activation::default();
    a.access("kb", "x");
    a.accesses.get_mut(&("kb".to_string(), "x".to_string())).unwrap()[0] = 99;
    let level = a.base_level("kb", "x");
    assert!(level.is_finite(), "{level}");
}

#[test]
fn neural_functions_with_overflowing_layer_sizes_are_rejected() {
    // Sizes a peer could put in a skill: their product overflows `usize`.
    let net = NeuralNet {
        layers: vec![Layer {
            inputs: 2,
            outputs: usize::MAX,
            weights: vec![],
            bias: vec![],
            activation: crate::neural::Activation::Linear,
        }],
    };
    assert!(net.check(2).is_err());
    assert!(!crate::parametric::function_is_valid(&Function::Neural(net)));
}

/// Outside ~ continuous over [0, 40); Inside ~ N(5 + 0.5 Outside, 1).
fn insulation() -> SigmaEngine {
    let program = Program {
        types: vec![TypeDef::continuous("celsius", 0.0, 40.0, 4)],
        predicates: vec![pred("Outside", Some("celsius")), pred("Inside", Some("celsius"))],
        conditionals: vec![Conditional {
            name: "c".into(),
            patterns: vec![pat(PatternKind::Condition, "Outside"), pat(PatternKind::Condact, "Inside")],
            function_vars: vec![],
            function: Function::Gaussian { target: 1, mean: vec![5.0, 0.5, 0.0], std: 1.0 },
            learnable: false,
            normal: None,
        }],
    };
    let mut engine = SigmaEngine::new();
    engine.compile_skill(signed_program(&NodeIdentity::generate(), "insulation", program)).unwrap();
    engine
}

#[test]
fn weightless_particles_do_not_reach_the_particle_messages() {
    let belief = |values: Vec<f32>, weights: Vec<f32>| {
        let mut engine = insulation();
        engine.particle_count = Some(64);
        engine.perceive_particles("Outside", &Particles { values, weights }).unwrap();
        (engine.particle_belief("Outside").unwrap(), engine.particle_belief("Inside").unwrap())
    };
    // A reading of about 22 degrees, alone and with samples that carry no usable weight: one
    // without weight whose value is not a number, one with a negative weight.
    let alone = belief(vec![22.0, 21.5], vec![1.0, 1.0]);
    assert!((alone.1.mean() - 15.9).abs() < 0.6, "E[Inside] = {}", alone.1.mean());
    for (values, weights) in
        [(vec![22.0, f32::NAN, 21.5], vec![1.0, 0.0, 1.0]), (vec![22.0, 30.0, 21.5], vec![1.0, -1.0, 1.0])]
    {
        let with = belief(values, weights);
        assert!(with.1.values.iter().chain(&with.1.weights).all(|x| x.is_finite()), "{with:?}");
        assert_eq!(with, alone);
    }
}

#[test]
fn predicates_need_a_domain_the_engine_can_hold() {
    let mut engine = SigmaEngine::new();
    let schema = |d: usize| PredicateSchema { name: "P".into(), domain_size: d, role: PredicateRole::Context };
    assert!(engine.register_predicate(&schema(0)).is_err());
    assert!(engine.register_predicate(&schema(MAX_TABLE_LEN + 1)).is_err());
    assert!(engine.register_predicate(&schema(usize::MAX)).is_err());
    assert!(engine.variables().is_empty());
    assert!(engine.register_predicate(&schema(3)).is_ok());
    assert_eq!(engine.posterior("P").unwrap().len(), 3);
}
