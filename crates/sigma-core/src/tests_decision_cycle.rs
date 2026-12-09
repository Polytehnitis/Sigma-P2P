//! Defects found in the decision cycle by an audit: selecting on scores that are not
//! probabilities, conflicting preferences, chunks that did not settle the impasse they were
//! learned from, utility backups made before the goal stack was settled, an emotion chosen by
//! a fixed order of appraisals, and other agents predicted by one posterior that desired every
//! agent's goals at once.

use super::*;
use crate::decision::Preferred;
use crate::tests::signed;
use PredicateRole::*;

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

/// A and B are equally good means to G (as in `tests_decision`).
fn tied(id: &NodeIdentity) -> SigmaEngine {
    let mut engine = SigmaEngine::new();
    for a in ["A", "B"] {
        let s = signed(id, &a.to_lowercase(), vec![bin("G", Goal), bin(a, Action)], vec![1.0, 1.0, 1.0, 10.0]);
        engine.compile_skill(s).unwrap();
    }
    engine.push_goal("G");
    engine
}

fn preferred(ranked: &[(usize, f32)]) -> Preferred {
    Preferred { ranked: ranked.to_vec(), ..Preferred::default() }
}

/// How often each of `ranked` is selected in `n` decisions.
fn frequencies(engine: &mut SigmaEngine, ranked: &[(usize, f32)], n: usize) -> Vec<f32> {
    let p = preferred(ranked);
    let mut counts = vec![0usize; ranked.len()];
    for _ in 0..n {
        let v = engine.select_operator(&p).unwrap();
        counts[ranked.iter().position(|c| c.0 == v).unwrap()] += 1;
    }
    counts.into_iter().map(|c| c as f32 / n as f32).collect()
}

#[test]
fn a_score_that_is_not_a_probability_neither_leads_nor_panics() {
    let id = NodeIdentity::generate();
    let mut e = tied(&id);
    let (a, b) = (e.index["A"], e.index["B"]);
    // Under Best, a NaN sorted first left no leader within the tie margin of it, and the
    // choice panicked on an empty pool.
    assert_eq!(e.select_operator(&preferred(&[(a, f32::NAN), (b, 0.7)])), Ok(b));
    assert_eq!(e.select_operator(&preferred(&[(a, f32::INFINITY), (b, 0.7)])), Ok(b));
    assert_eq!(e.select_operator(&preferred(&[(a, -3.0), (b, 0.7)])), Ok(b));
    // Two scores without support tie.
    assert_eq!(e.select_operator(&preferred(&[(a, f32::NAN), (b, f32::NAN)])), Err(vec![a, b]));
    // Nothing to choose from is an empty tie, not a panic.
    assert_eq!(e.select_operator(&preferred(&[])), Err(vec![]));
    // Sampling never takes the candidate without support.
    for selection in [Selection::ProbabilityMatching, Selection::Boltzmann { temperature: 0.05 }] {
        e.selection = selection;
        assert_eq!(frequencies(&mut e, &[(a, f32::NAN), (b, 0.7)], 200), [0.0, 1.0], "{selection:?}");
        let d = e.operator_distribution(&[(a, f32::NAN), (b, 0.7)]);
        assert!(d.iter().all(|o| o.1.is_finite()) && (d.iter().map(|o| o.1).sum::<f32>() - 1.0).abs() < 1e-6);
    }
}

#[test]
fn probability_matching_over_zero_probabilities_is_uniform() {
    let id = NodeIdentity::generate();
    let mut e = tied(&id);
    let (a, b) = (e.index["A"], e.index["B"]);
    e.selection = Selection::ProbabilityMatching;
    let zero = [(a, 0.0), (b, 0.0)];
    // No proportion to follow: the limit of equal small probabilities, not the last
    // (worst-ranked) candidate every time, and a distribution that sums to 1.
    let d = e.operator_distribution(&zero);
    assert!(d.iter().all(|o| (o.1 - 0.5).abs() < 1e-6), "{d:?}");
    let f = frequencies(&mut e, &zero, 2000);
    assert!((f[0] - 0.5).abs() < 0.05, "{f:?}");
    // A candidate with no probability is never sampled beside one with some.
    assert_eq!(frequencies(&mut e, &[(a, 0.6), (b, 0.0)], 200), [1.0, 0.0]);
}

#[test]
fn a_cycle_of_better_preferences_is_a_conflict_impasse() {
    let id = NodeIdentity::generate();
    let better = |a: &str, b: &str| Preference::new(a, PreferenceKind::Better { other: b.into() });
    // A better than B and B better than A: no candidate is undominated, but candidates are not
    // missing. It used to be reported as a none impasse.
    let mut e = tied(&id);
    e.add_preference(better("A", "B")).unwrap();
    e.add_preference(better("B", "A")).unwrap();
    let out = e.cognitive_cycle();
    let imp = out.decision_impasse.unwrap();
    assert_eq!(imp.kind, ImpasseKind::Conflict);
    let mut candidates = imp.candidates.clone();
    candidates.sort();
    assert_eq!(candidates, ["A", "B"]);
    assert_eq!(out.substate.unwrap().impasse, ImpasseKind::Conflict);

    // A longer cycle is the same contradiction; every candidate that reached the better
    // filter is a candidate of the conflict (as Soar's better/worse filter returns).
    let mut e = tied(&id);
    let c = signed(&id, "c", vec![bin("G", Goal), bin("C", Action)], vec![1.0, 1.0, 1.0, 10.0]);
    e.compile_skill(c).unwrap();
    for (x, y) in [("A", "B"), ("B", "C"), ("C", "A")] {
        e.add_preference(better(x, y)).unwrap();
    }
    let imp = e.cognitive_cycle().decision_impasse.unwrap();
    assert_eq!(imp.kind, ImpasseKind::Conflict);
    assert_eq!(imp.candidates.len(), 3);

    // A consistent order still decides at once.
    let mut e = tied(&id);
    e.add_preference(better("B", "A")).unwrap();
    let out = e.cognitive_cycle();
    assert_eq!((out.selected_action.as_deref(), out.decision_impasse), (Some("B"), None));
}

#[test]
fn a_chunk_settles_a_conflict_between_preferences() {
    let id = NodeIdentity::generate();
    let better = |a: &str, b: &str| Preference::new(a, PreferenceKind::Better { other: b.into() });
    let mut e = SigmaEngine::new();
    // A leads to G more surely than B, but the preferences contradict each other.
    e.compile_skill(signed(&id, "a", vec![bin("G", Goal), bin("A", Action)], vec![1.0, 1.0, 1.0, 10.0])).unwrap();
    e.compile_skill(signed(&id, "b", vec![bin("G", Goal), bin("B", Action)], vec![1.0, 1.0, 1.0, 4.0])).unwrap();
    e.register_predicate(&bin("Clock", Context)).unwrap();
    e.add_preference(better("A", "B")).unwrap();
    e.add_preference(better("B", "A")).unwrap();
    e.set_evidence("Clock", 0).unwrap();
    e.chunk_author = Some(id.clone());
    e.push_goal("G");
    let first = e.cognitive_cycle();
    let imp = first.decision_impasse.unwrap();
    assert_eq!((imp.kind, imp.resolved), (ImpasseKind::Conflict, true));
    assert_eq!(first.selected_action.as_deref(), Some("A"));
    assert!(first.chunk.is_some());
    e.take_motor_commands();
    e.set_evidence("Clock", 1).unwrap();
    // The preferences still conflict, but the chunk is what reasoning about them concluded.
    let second = e.cognitive_cycle();
    assert_eq!(second.decision_impasse, None, "{:?}", second.decision_impasse);
    assert_eq!(second.selected_action.as_deref(), Some("A"));
    assert!(e.substates().is_empty());
}

#[test]
fn a_chunk_settles_a_conflict_it_resolved_on_another_candidate() {
    let id = NodeIdentity::generate();
    let mut e = SigmaEngine::new();
    // G calls strongly for A (twice over), but Danger opposes A: a conflict. B serves G less
    // surely, but has paid off before (its backed-up utility), so reasoning about the conflict
    // settles on B.
    let skills = [
        signed(&id, "want", vec![bin("G", Goal), bin("A", Action)], vec![1.0, 1.0, 1.0, 100.0]),
        signed(&id, "want-too", vec![bin("G", Goal), bin("A", Action)], vec![1.0, 1.0, 1.0, 100.0]),
        signed(&id, "danger", vec![bin("Danger", Context), bin("A", Action)], vec![1.0, 1.0, 9.0, 1.0]),
        signed(&id, "b", vec![bin("G", Goal), bin("B", Action)], vec![1.0, 1.0, 1.0, 9.0]),
    ];
    for s in skills {
        e.compile_skill(s).unwrap();
    }
    e.models.q_features.insert(("B".into(), String::new()), 1.0);
    e.register_predicate(&bin("Clock", Context)).unwrap();
    e.set_evidence("Danger", 1).unwrap();
    e.set_evidence("Clock", 0).unwrap();
    e.chunk_author = Some(id.clone());
    e.push_goal("G");
    let first = e.cognitive_cycle();
    let imp = first.decision_impasse.unwrap();
    assert_eq!((imp.kind, imp.resolved), (ImpasseKind::Conflict, true));
    assert_eq!(first.selected_action.as_deref(), Some("B"));
    assert!(first.chunk.is_some());
    // The chunk votes for B, not on A. Both are near certain now, so B cannot rise clear of A:
    // the same impasse came back every cycle, reasoned out and chunked again each time.
    for clock in [1, 0, 1] {
        e.take_motor_commands();
        e.set_evidence("Clock", clock).unwrap();
        let out = e.cognitive_cycle();
        assert_eq!(out.decision_impasse, None, "{:?}", out.decision_impasse);
        assert_eq!(out.selected_action.as_deref(), Some("B"));
        assert!(out.chunk.is_none() && e.substates().is_empty());
    }
}

/// Breakfast needs MakeCoffee, decomposed into Boil then Brew (see `tests_operators`). Whistle
/// is an action unrelated to it.
fn breakfast(id: &NodeIdentity) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for skill in [
        signed(
            id,
            "breakfast",
            vec![bin("GoalBreakfast", Goal), bin("CoffeeMade", Goal), bin("MakeCoffee", Action)],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 0.1],
        ),
        signed(
            id,
            "coffee-needs-water",
            vec![bin("CoffeeMade", Goal), bin("WaterHot", Subgoal)],
            vec![1.0, 1.0, 1.0, 10.0],
        ),
        signed(id, "boil", vec![bin("WaterHot", Subgoal), bin("Boil", Action)], vec![1.0, 4.0, 1.0, 0.1]),
    ] {
        e.compile_skill(skill).unwrap();
    }
    e.register_predicate(&bin("Whistle", Action)).unwrap();
    e.decompose_operator("MakeCoffee", "CoffeeMade").unwrap();
    e.push_goal("GoalBreakfast");
    e
}

#[test]
fn a_retracted_operator_is_credited_in_the_state_it_ended_in() {
    let id = NodeIdentity::generate();
    let mut e = breakfast(&id);
    // Whistling has paid off in every state (its bias feature): a state that is not terminal
    // is worth that much to go on from.
    e.models.q_features.insert(("Whistle".into(), String::new()), 2.0);
    assert_eq!(e.cognitive_cycle().selected_action.as_deref(), Some("MakeCoffee"));
    let start = e.operator_stack()[0].state.clone();
    // Breakfast happened some other way: MakeCoffee is retracted with its goal, and nothing
    // is left to pursue. No reward came, and the end state is terminal: nothing to back up.
    // The backup used to run while CoffeeMade was still on the stack, so it bootstrapped from
    // Whistle's utility in a state that was still pursuing coffee.
    e.set_evidence("GoalBreakfast", 1).unwrap();
    let out = e.cognitive_cycle();
    assert!(e.goal_stack.is_empty() && out.operator_stack.is_empty());
    assert_eq!(e.models.utility("MakeCoffee", &start), 0.0);
}

#[test]
fn reaching_the_last_goal_is_a_terminal_transition() {
    let id = NodeIdentity::generate();
    let mut e = SigmaEngine::new();
    e.compile_skill(signed(&id, "a", vec![bin("G", Goal), bin("A", Action)], vec![1.0, 1.0, 1.0, 10.0])).unwrap();
    e.register_predicate(&bin("Whistle", Action)).unwrap();
    e.models.q_features.insert(("Whistle".into(), String::new()), 2.0);
    e.push_goal("G");
    assert_eq!(e.cognitive_cycle().selected_action.as_deref(), Some("A"));
    let s = e.state_key();
    e.take_motor_commands();
    // A reaches G, rewarded 1. Nothing is left to pursue, so the target is the reward alone:
    // Q(s, A) moves Q_RATE of the way to 1, half of that step on the exact state. It used to
    // back up while G was still on the stack, and add the discounted utility of Whistle.
    e.set_evidence("G", 1).unwrap();
    e.reinforce_factors(1.0);
    e.cognitive_cycle();
    assert!(e.goal_stack.is_empty());
    let q = e.models.utility("A", &s);
    assert!((q - 0.5 * crate::graph_memory::Q_RATE).abs() < 1e-5, "Q(s, A) = {q}");
}

#[test]
fn the_most_intense_appraisal_is_the_emotion_felt() {
    use crate::appraisal::{emotion_intensities, EMOTIONS};
    use crate::mind::{Appraisal, Emotion};
    let mut e = SigmaEngine::new();
    let feel = |e: &mut SigmaEngine, desirability: f32, surprise: f32, control: f32, stuck: bool| {
        e.appraise(Appraisal { desirability, surprise, control, ..Appraisal::default() }, stuck)
    };
    // A fixed order used to put any outcome above 0.3 first, then surprise, then coping. Now
    // what is felt depends on how strong each appraisal is.
    assert_eq!(feel(&mut e, 0.4, 0.9, 0.0, false).emotion, Emotion::Surprise);
    assert_eq!(feel(&mut e, 0.9, 0.4, 0.0, false).emotion, Emotion::Joy);
    assert_eq!(feel(&mut e, 0.35, 0.0, 0.9, false).emotion, Emotion::Hope);
    assert_eq!(feel(&mut e, 0.9, 0.0, 0.6, false).emotion, Emotion::Joy);
    // Stuck with no control: the goal is likely lost, fear; a small setback does not outweigh it.
    assert_eq!(feel(&mut e, -0.4, 0.0, 0.0, true).emotion, Emotion::Fear);
    assert_eq!(feel(&mut e, -0.9, 0.0, 0.5, true).emotion, Emotion::Distress);
    assert_eq!(feel(&mut e, 0.1, 0.1, 0.1, false).emotion, Emotion::Neutral);
    // The emotion's distribution is reported, and sums to 1.
    let a = feel(&mut e, 0.4, 0.9, 0.0, false);
    assert!((a.emotions.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{:?}", a.emotions);
    assert!(a.emotions[1] > 0.1 && a.emotions[3] > a.emotions[1]);
    // With the measures alone as evidence, emotions are ordered as their intensities are.
    for d in [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0] {
        for u in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for c in [0.0, 0.5, 1.0] {
                for stuck in [false, true] {
                    let i = emotion_intensities(d, u, f32::from(u8::from(stuck)), c);
                    let mut order: Vec<usize> = (0..6).collect();
                    order.sort_by(|&x, &y| i[y].total_cmp(&i[x]));
                    if i[order[0]] - i[order[1]] < 0.05 {
                        continue; // tied
                    }
                    let felt = feel(&mut e, d, u, c, stuck).emotion;
                    assert_eq!(felt, EMOTIONS[order[0]], "d {d} u {u} c {c} stuck {stuck}: {i:?}");
                }
            }
        }
    }
}

/// Carol goes for lunch, on the left more surely than on the right. Bob would rather she went
/// right (his goal is met when she does), and he goes where she goes.
fn lunch(id: &NodeIdentity) -> (OtherAgent, OtherAgent) {
    let carol = OtherAgent {
        name: "carol".into(),
        goals: vec!["Lunch".into()],
        skills: Some(vec![
            signed(id, "left", vec![bin("Lunch", Goal), bin("GoLeft", Action)], vec![1.0, 1.0, 1.0, 9.0]).into(),
            signed(id, "right", vec![bin("Lunch", Goal), bin("GoRight", Action)], vec![1.0, 1.0, 1.0, 3.0]).into(),
        ]),
        ..OtherAgent::default()
    };
    let follow = |dir: &str| {
        signed(
            id,
            &format!("follow-{dir}"),
            vec![bin("Meet", Goal), bin(&format!("Does(carol,{dir})"), Context), bin(dir, Action)],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0],
        )
        .into()
    };
    let wish =
        signed(id, "wish", vec![bin("Meet", Goal), bin("Does(carol,GoRight)", Context)], vec![1.0, 1.0, 1.0, 50.0]);
    let bob = OtherAgent {
        name: "bob".into(),
        goals: vec!["Meet".into()],
        skills: Some(vec![follow("GoLeft"), follow("GoRight"), wish.into()]),
        ..OtherAgent::default()
    };
    (bob, carol)
}

#[test]
fn no_agent_is_predicted_to_act_for_anothers_goal() {
    let id = NodeIdentity::generate();
    let (bob, carol) = lunch(&id);
    let joint = SigmaEngine::new().model_agents_jointly(&[bob, carol], &[]).unwrap();
    assert_eq!(joint.links, 2);
    let [b, c] = &joint.agents[..] else { panic!("two agents") };
    // Carol's own goal calls for the left. Desiring every agent's goals at once in one
    // posterior had Bob's wish pull her to the right, and Bob with her.
    assert_eq!(c.predicted_action.as_deref(), Some("GoLeft"), "{:?}", c.action_beliefs);
    assert_eq!(b.predicted_action.as_deref(), Some("GoLeft"), "{:?}", b.action_beliefs);
}

#[test]
fn joint_predictions_are_responses_to_each_other() {
    let id = NodeIdentity::generate();
    let (bob, carol) = lunch(&id);
    // Dave goes where Bob goes.
    let follow = |dir: &str| {
        signed(
            &id,
            &format!("dave-{dir}"),
            vec![bin("Meet", Goal), bin(&format!("Does(bob,{dir})"), Context), bin(dir, Action)],
            vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0],
        )
        .into()
    };
    let dave = OtherAgent {
        name: "dave".into(),
        goals: vec!["Meet".into()],
        skills: Some(vec![follow("GoLeft"), follow("GoRight")]),
        ..OtherAgent::default()
    };
    let joint = SigmaEngine::new().model_agents_jointly(&[dave, bob, carol], &[]).unwrap();
    let acts: Vec<Option<&str>> = joint.agents.iter().map(|m| m.predicted_action.as_deref()).collect();
    assert_eq!(acts, [Some("GoLeft"), Some("GoLeft"), Some("GoLeft")]);
    // An equilibrium: no agent's score would rise by switching, and the trace converged.
    assert!(joint.converged && joint.regret < 1e-3, "{joint:?}");
    assert_eq!(joint.profiles, 3 * 3 * 3);
    assert_eq!(joint.precision, 1000.0);
    // Each agent's beliefs are its strategy: a distribution over its options.
    for m in &joint.agents {
        let p: f32 = m.action_beliefs.iter().map(|b| b.1).sum();
        assert!(p <= 1.0 + 1e-5 && p > 0.99, "{m:?}");
    }
    // Under Boltzmann selection, agents are modelled as choosing as we do: less sharply.
    let mut warm = SigmaEngine::new();
    warm.selection = Selection::Boltzmann { temperature: 0.5 };
    let (bob, carol) = lunch(&id);
    let joint = warm.model_agents_jointly(&[bob, carol], &[]).unwrap();
    assert_eq!(joint.precision, 2.0);
    let c = &joint.agents[1];
    let left = c.action_beliefs.iter().find(|b| b.0 == "GoLeft").unwrap().1;
    assert!(left > 0.3 && left < 0.9, "{:?}", c.action_beliefs);
}

#[test]
fn a_coordination_game_with_nothing_to_choose_between_its_equilibria_stays_undecided() {
    let id = NodeIdentity::generate();
    // Bob goes where Carol goes and Carol where Bob goes: both left and both right are
    // equilibria, and nothing tells them apart.
    let follower = |me: &str, other: &str| {
        let follow = |dir: &str| {
            signed(
                &id,
                &format!("{me}-{dir}"),
                vec![bin("Meet", Goal), bin(&format!("Does({other},{dir})"), Context), bin(dir, Action)],
                vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0],
            )
            .into()
        };
        OtherAgent {
            name: me.into(),
            goals: vec!["Meet".into()],
            skills: Some(vec![follow("GoLeft"), follow("GoRight")]),
            ..OtherAgent::default()
        }
    };
    let joint =
        SigmaEngine::new().model_agents_jointly(&[follower("bob", "carol"), follower("carol", "bob")], &[]).unwrap();
    for m in &joint.agents {
        assert_eq!(m.predicted_action, None, "{m:?}");
        let (l, r) = (m.action_beliefs[0].1, m.action_beliefs[1].1);
        assert!((l - r).abs() < 1e-3, "{m:?}");
    }
    // A habit of Carol's tells them apart: both go her way.
    let mut carol = follower("carol", "bob");
    let habit = signed(&id, "habit", vec![bin("Meet", Goal), bin("GoRight", Action)], vec![1.0, 1.0, 1.0, 2.0]);
    carol.skills.as_mut().unwrap().push(habit.into());
    let joint = SigmaEngine::new().model_agents_jointly(&[follower("bob", "carol"), carol], &[]).unwrap();
    let acts: Vec<Option<&str>> = joint.agents.iter().map(|m| m.predicted_action.as_deref()).collect();
    assert_eq!(acts, [Some("GoRight"), Some("GoRight")], "{joint:?}");
    assert!(joint.regret < 1e-3, "{joint:?}");
}
