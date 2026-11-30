//! Operators carried out by substates (Soar's operator no-change).

use super::*;
use crate::tests::signed;
use PredicateRole::*;

fn bin(name: &str, role: PredicateRole) -> PredicateSchema {
    PredicateSchema::binary(name, role)
}

/// Breakfast needs MakeCoffee, a complex operator: making coffee needs hot water (Boil) and
/// then brewing (Brew).
fn breakfast(id: &NodeIdentity) -> SigmaEngine {
    let mut e = SigmaEngine::new();
    for skill in [
        // Make coffee for breakfast, unless it is made.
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
        // Brewing only once the water is hot.
        signed(
            id,
            "brew",
            vec![bin("CoffeeMade", Goal), bin("WaterHot", Subgoal), bin("Brew", Action)],
            vec![1.0, 0.1, 1.0, 1.0, 1.0, 0.1, 1.0, 10.0],
        ),
    ] {
        e.compile_skill(skill).unwrap();
    }
    e.decompose_operator("MakeCoffee", "CoffeeMade").unwrap();
    e.push_goal("GoalBreakfast");
    e
}

#[test]
fn a_decomposed_operator_is_carried_out_by_sub_operators() {
    let id = NodeIdentity::generate();
    let mut e = breakfast(&id);
    // MakeCoffee is selected, but opens a substate instead of reaching the motor buffer.
    let out = e.cognitive_cycle();
    assert_eq!(out.selected_action.as_deref(), Some("MakeCoffee"));
    assert!(e.take_motor_commands().is_empty());
    assert_eq!(out.operator_stack.len(), 1);
    assert_eq!(out.operator_stack[0].goal, "CoffeeMade");
    assert_eq!(e.goal_stack, ["GoalBreakfast", "CoffeeMade"]);

    // Inside it, the sub-operators run: hot water first, then brewing.
    let mut taken = Vec::new();
    for _ in 0..4 {
        let out = e.cognitive_cycle();
        if out.completed_operators == ["MakeCoffee"] {
            break;
        }
        for a in e.take_motor_commands() {
            match a.as_str() {
                "Boil" => e.set_evidence("WaterHot", 1).unwrap(),
                "Brew" => e.set_evidence("CoffeeMade", 1).unwrap(),
                _ => {}
            }
            taken.push(a);
        }
    }
    assert_eq!(taken, ["Boil", "Brew"]);
    assert!(e.operator_stack().is_empty(), "applied once its goal was achieved");
    assert_eq!(e.goal_stack, ["GoalBreakfast"]);
    assert_ne!(e.cognitive_cycle().selected_action.as_deref(), Some("MakeCoffee"), "the coffee is made");
    // A decomposed operator is not a primitive action anymore.
    assert!(e.decompose_operator("WaterHot", "CoffeeMade").is_err());
}

#[test]
fn a_decomposed_operator_is_retracted_when_its_goal_goes_away() {
    let id = NodeIdentity::generate();
    let mut e = breakfast(&id);
    e.cognitive_cycle();
    assert_eq!(e.operator_stack().len(), 1);
    // Breakfast happened some other way: the operator chosen for it, and its substate, go.
    e.set_evidence("GoalBreakfast", 1).unwrap();
    let out = e.cognitive_cycle();
    assert!(out.completed_operators.is_empty() && out.operator_stack.is_empty());
    assert!(e.goal_stack.is_empty());
}

#[test]
fn a_decomposed_operator_is_not_selected_inside_itself() {
    let id = NodeIdentity::generate();
    let mut e = breakfast(&id);
    // MakeCoffee also looks good for CoffeeMade (a loop a skill could create).
    let loopy =
        signed(&id, "loop", vec![bin("CoffeeMade", Goal), bin("MakeCoffee", Action)], vec![1.0, 1.0, 1.0, 50.0]);
    e.compile_skill(loopy).unwrap();
    e.cognitive_cycle();
    let out = e.cognitive_cycle();
    assert_ne!(out.selected_action.as_deref(), Some("MakeCoffee"));
    assert!(!out.operators.iter().any(|(a, _)| a == "MakeCoffee"));
}
