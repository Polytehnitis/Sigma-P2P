//! Gradient-descent learning over factor functions.

use super::*;
use crate::tests_v2::signed_program;

fn weather_program(learnable: bool) -> Program {
    let pred =
        |name: &str| PredicateDef { name: name.into(), role: PredicateRole::Context, args: vec![], value_type: None };
    let pat = |kind, name: &str| Pattern { kind, predicate: name.into(), args: vec![] };
    Program {
        types: vec![],
        predicates: vec![pred("Rain"), pred("Wet")],
        conditionals: vec![Conditional {
            name: "wet-given-rain".into(),
            patterns: vec![pat(PatternKind::Condition, "Rain"), pat(PatternKind::Condact, "Wet")],
            function_vars: vec![],
            function: Function::Table(vec![1.0, 1.0, 1.0, 1.0]),
            learnable,
            normal: Some(1),
        }],
    }
}

/// Feeds `rounds` x 10 observations: Wet in 9/10 rainy cases and 2/10 dry ones.
fn train(engine: &mut SigmaEngine, rounds: usize) -> Vec<f32> {
    let mut fit = Vec::new();
    for _ in 0..rounds {
        let mut total = 0.0;
        for i in 0..10 {
            for (rain, wet) in [(1, usize::from(i < 9)), (0, usize::from(i < 2))] {
                engine.set_evidence("Rain", rain).unwrap();
                engine.set_evidence("Wet", wet).unwrap();
                total += engine.learn_gradient(0.02);
            }
        }
        fit.push(total);
    }
    fit
}

#[test]
fn gradient_learning_fits_a_conditional_distribution() {
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    engine.compile_skill(signed_program(&id, "weather", weather_program(true))).unwrap();
    let fit = train(&mut engine, 60);
    assert!(fit.last() > fit.first(), "likelihood proxy rises");

    // Rows (Rain=0) and (Rain=1) are distributions over Wet that kept their mass (2).
    let w = engine.skill_weights("weather").unwrap();
    assert!((w[0] + w[1] - 2.0).abs() < 1e-4 && (w[2] + w[3] - 2.0).abs() < 1e-4);
    assert!((w[3] / 2.0 - 0.9).abs() < 0.06, "P(Wet | Rain) = {}", w[3] / 2.0);
    assert!((w[1] / 2.0 - 0.2).abs() < 0.06, "P(Wet | no rain) = {}", w[1] / 2.0);

    // The learned function now predicts: rain makes wet likely.
    engine.clear_evidence("Wet");
    engine.set_evidence("Rain", 1).unwrap();
    assert!(engine.infer(|_| None)[1][1] > 0.8);

    // Functions not marked learnable stay as signed.
    let mut fixed = SigmaEngine::new();
    fixed.compile_skill(signed_program(&id, "weather", weather_program(false))).unwrap();
    train(&mut fixed, 5);
    assert_eq!(fixed.skill_weights("weather").unwrap(), [1.0; 4]);
}

#[test]
fn gradient_learning_works_through_hidden_variables_and_v1_tables() {
    // v1 skills are learnable over the whole table; partial evidence spreads the update.
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    engine.compile_skill(crate::tests::skill_sync(&id)).unwrap();
    let before = engine.skill_weights("sync-on-mounted-nas").unwrap();
    for _ in 0..50 {
        engine.set_evidence("ActionSyncFiles", 0).unwrap();
        engine.learn_gradient(0.05);
    }
    let after = engine.skill_weights("sync-on-mounted-nas").unwrap();
    let mass = |w: &[f32]| w.iter().sum::<f32>();
    assert!((mass(&after) - mass(&before)).abs() < 1e-3);
    assert!(after[0] + after[2] > before[0] + before[2], "mass moved to ActionSyncFiles = 0");
}

/// A hidden cause `H` of two observed effects `A` and `B`, each `P(effect | H)` learnable and
/// started slightly apart.
fn latent_program() -> Program {
    let pred =
        |name: &str| PredicateDef { name: name.into(), role: PredicateRole::Context, args: vec![], value_type: None };
    let pat = |name: &str| Pattern { kind: PatternKind::Condact, predicate: name.into(), args: vec![] };
    let effect = |name: &str| Conditional {
        name: format!("{name}-given-h"),
        patterns: vec![pat("H"), pat(name)],
        function_vars: vec![],
        function: Function::Table(vec![0.6, 0.4, 0.4, 0.6]),
        learnable: true,
        normal: Some(1),
    };
    let prior = Conditional {
        name: "h".into(),
        patterns: vec![pat("H")],
        function_vars: vec![],
        function: Function::Table(vec![1.0, 1.0]),
        learnable: false,
        normal: None,
    };
    Program {
        types: vec![],
        predicates: vec![pred("H"), pred("A"), pred("B")],
        conditionals: vec![prior, effect("A"), effect("B")],
    }
}

#[test]
fn gradient_learning_specializes_latent_values() {
    // The effects always agree (both 0 or both 1): a hidden two-valued cause explains them,
    // one value per case. Learning steps toward the factor's belief f·q/Z (EM), so the hidden
    // values specialize. A step toward q alone weighed the hidden values by the messages only,
    // never by what P(A | H) already said of them, and after the same training its rows were
    // still about where they started (0.59 and 0.39).
    let id = NodeIdentity::generate();
    let mut engine = SigmaEngine::new();
    engine.compile_skill(signed_program(&id, "latent", latent_program())).unwrap();
    for _ in 0..300 {
        for x in [0, 1] {
            engine.set_evidence("A", x).unwrap();
            engine.set_evidence("B", x).unwrap();
            engine.learn_gradient(0.05);
        }
    }
    let w = engine.skill_weights("latent").unwrap();
    // Weights: the prior (2), then P(A | H) row-major (4), then P(B | H) (4).
    let (a, b) = (&w[2..6], &w[6..10]);
    for p in [a, b] {
        assert!(p[0] > 0.9 && p[2] < 0.1, "P(effect = 0 | H) per row: {} {}", p[0], p[2]);
    }
    // H now carries the cause: seeing A predicts B through it.
    engine.clear_evidence("B");
    engine.set_evidence("A", 1).unwrap();
    assert!(engine.posterior("B").unwrap()[1] > 0.8);
}
