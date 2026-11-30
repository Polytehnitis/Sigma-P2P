//! Soar productions read into skills, preferences and application rules.

use super::*;
use crate::soar_rules::SoarAgent;

/// A small Soar agent: initialize, then turn the light on (only while the power is on, which
/// an elaboration derives), then halt.
const LIGHTS: &str = r#"
# A light-switch agent.
sp {propose*initialize-lights
   "Name the state."
   (state <s> ^superstate nil -^name)
-->
   (<s> ^operator <o> +)
   (<o> ^name initialize-lights)}

sp {apply*initialize-lights
   (state <s> ^operator <o>)
   (<o> ^name initialize-lights)
-->
   (<s> ^name lights ^light off ^power on)
   (write |Ready.| (crlf))}

sp {elaborate*can-switch
   (state <s> ^power on)
-->
   (<s> ^can-switch yes)}

sp {propose*switch
   (state <s> ^name lights ^light off ^can-switch yes)
-->
   (<s> ^operator <o> + =)
   (<o> ^name switch ^to on)}

sp {propose*wait
   (state <s> ^name lights ^light off)
-->
   (<s> ^operator <o> +)
   (<o> ^name wait)}

sp {prefer*switch*over*wait
   (state <s> ^operator <o1> + ^operator <o2> +)
   (<o1> ^name switch)
   (<o2> ^name wait)
-->
   (<s> ^operator <o1> > <o2>)}

sp {apply*switch
   (state <s> ^operator <o> ^light <old>)
   (<o> ^name switch ^to <new>)
-->
   (<s> ^light <old> - ^light <new>)}

sp {propose*done
   (state <s> ^name lights ^light on)
-->
   (<s> ^operator <o> +)
   (<o> ^name done)}

sp {apply*done
   (state <s> ^operator <o>)
   (<o> ^name done)
-->
   (halt)}

sp {apply*count
   (state <s> ^operator <o> ^count <c>)
   (<o> ^name count)
-->
   (<s> ^count (+ <c> 1))}

sp {propose*greater
   (state <s> ^count > 3)
-->
   (<s> ^operator <o> +)
   (<o> ^name stop)}
"#;

#[test]
fn soar_rules_are_read_into_proposals_preferences_and_applications() {
    let agent = SoarAgent::parse("lights", "GoalLights", LIGHTS).unwrap();
    let skipped: Vec<&str> = agent.skipped.iter().map(|s| s.0.as_str()).collect();
    assert_eq!(skipped, ["apply*count", "propose*greater"], "{:?}", agent.skipped);
    let ops: Vec<&str> = agent.operators.keys().map(String::as_str).collect();
    assert_eq!(ops, ["Done", "InitializeLights", "Switch(on)", "Wait"]);
    assert!(agent
        .preferences
        .iter()
        .any(|p| p.operator == "Switch(on)" && p.kind == PreferenceKind::Better { other: "Wait".into() }));
    let switch =
        agent.applications.iter().find(|r| r.rule == "apply*switch" && r.conditions[0].0.args[0] == "off").unwrap();
    let names: Vec<(String, bool)> = switch.effects.iter().map(|(a, add)| (a.name(), *add)).collect();
    assert_eq!(names, [("Light(off)".to_string(), false), ("Light(on)".to_string(), true)]);
    assert!(agent.applications.iter().any(|r| r.rule == "apply*done" && r.halt));
    // Observed attributes are closed world; derived ones are inferred.
    assert!(agent.options.iter().any(|(p, o)| p == "Light" && o.closed_world));
    assert!(!agent.options.iter().any(|(p, _)| p == "CanSwitch"));
    let id = NodeIdentity::generate();
    assert_eq!(agent.skill(&id).validate(), Ok(()));
}

#[test]
fn a_soar_agent_runs_in_the_decision_cycle() {
    let id = NodeIdentity::generate();
    let agent = SoarAgent::parse("lights", "GoalLights", LIGHTS).unwrap();
    let mut engine = SigmaEngine::new();
    engine.install_soar_agent(&agent, &id).unwrap();
    let run = engine.run_soar_agent(&agent, 10);
    let actions: Vec<Option<&str>> = run.iter().map(|o| o.selected_action.as_deref()).collect();
    assert_eq!(actions, [Some("InitializeLights"), Some("Switch(on)"), Some("Done")]);
    let wm = engine.working_memory();
    assert!(wm.contains(&("Light(on)".into(), 1)) && wm.contains(&("Light(off)".into(), 0)));
    assert!(!engine.goal_stack.contains(&"GoalLights".to_string()), "halt achieves the goal");
}

#[test]
fn soar_operators_without_preferences_tie_as_in_soar() {
    let src = r#"
sp {propose*a (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name left)}
sp {propose*b (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name right)}
"#;
    let id = NodeIdentity::generate();
    let agent = SoarAgent::parse("tie", "GoalTie", src).unwrap();
    let mut engine = SigmaEngine::new();
    engine.install_soar_agent(&agent, &id).unwrap();
    // Nothing is proposed while `^ready yes` is absent (closed world).
    let out = engine.cognitive_cycle();
    assert_eq!(out.selected_action, None);
    assert!(out.operators.is_empty(), "{:?}", out.operators);
    engine.set_evidence("Ready(yes)", 1).unwrap();
    let out = engine.cognitive_cycle();
    assert_eq!(out.decision_impasse.map(|d| d.kind), Some(ImpasseKind::Tie));
    // An indifferent preference read from a rule settles it.
    let src2 = format!("{src}\nsp {{indifferent (state <s> ^operator <o> +) --> (<s> ^operator <o> =)}}");
    let agent = SoarAgent::parse("tie2", "GoalTie2", &src2).unwrap();
    let mut engine = SigmaEngine::new();
    engine.install_soar_agent(&agent, &id).unwrap();
    engine.set_evidence("Ready(yes)", 1).unwrap();
    let out = engine.cognitive_cycle();
    assert!(matches!(out.selected_action.as_deref(), Some("Left" | "Right")), "{out:?}");
}

#[test]
fn input_link_paths_and_variables_ground_over_mentioned_values() {
    let src = r#"
sp {propose*move
   (state <s> ^io.input-link.direction <d>)
-->
   (<s> ^operator <o> +)
   (<o> ^name move ^dir <d>)}
sp {mention (state <s> ^io.input-link.direction north ^io.input-link.direction south) --> (<s> ^seen both)}
"#;
    let id = NodeIdentity::generate();
    let agent = SoarAgent::parse("io", "GoalMove", src).unwrap();
    assert!(agent.operators.contains_key("Move(north)") && agent.operators.contains_key("Move(south)"));
    let mut engine = SigmaEngine::new();
    engine.install_soar_agent(&agent, &id).unwrap();
    engine.set_evidence("IoInputLinkDirection(south)", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("Move(south)"));
}
