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

/// Parses `src` into an agent with goal `Goal<name>`, every rule read, and installs it.
fn installed(name: &str, src: &str) -> (SoarAgent, SigmaEngine) {
    let agent = SoarAgent::parse(name, &format!("Goal{name}"), src).unwrap();
    assert!(agent.skipped.is_empty(), "{:?}", agent.skipped);
    let mut engine = SigmaEngine::new();
    engine.install_soar_agent(&agent, &NodeIdentity::generate()).unwrap();
    (agent, engine)
}

/// Two operators that tie unless a preference settles it, proposed while `^ready yes`.
const LEFT_RIGHT: &str = r#"
sp {propose*left (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name left)}
sp {propose*right (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name right)}
"#;

#[test]
fn negated_closed_world_conditions_fire_preferences() {
    let src = format!(
        "{LEFT_RIGHT}\nsp {{prefer*left (state <s> ^operator <o> + -^blocked yes) (<o> ^name left) --> (<s> ^operator <o> >)}}"
    );
    let decide = |blocked: bool| {
        let (_, mut engine) = installed("Neg", &src);
        engine.set_evidence("Ready(yes)", 1).unwrap();
        if blocked {
            engine.set_evidence("Blocked(yes)", 1).unwrap();
        }
        let out = engine.cognitive_cycle();
        (out.selected_action, out.decision_impasse.map(|d| d.kind))
    };
    // `^blocked yes` is not in working memory, so it is false (closed world): left is best.
    assert_eq!(decide(false), (Some("Left".to_string()), None));
    // Once it is there, the preference does not hold and the operators tie.
    assert_eq!(decide(true).1, Some(ImpasseKind::Tie));
}

#[test]
fn elaborated_attributes_fire_preferences() {
    let src = format!(
        "{LEFT_RIGHT}
sp {{elaborate*safe (state <s> ^door open) --> (<s> ^safe yes)}}
sp {{prefer*left (state <s> ^operator <o> + ^safe yes) (<o> ^name left) --> (<s> ^operator <o> >)}}
sp {{prefer*right (state <s> ^operator <o> + -^safe yes) (<o> ^name right) --> (<s> ^operator <o> >)}}"
    );
    let decide = |door: bool| {
        let (agent, mut engine) = installed("Elab", &src);
        assert!(!agent.options.iter().any(|(p, _)| p == "Safe"), "`^safe` is derived, not closed world");
        engine.set_evidence("Ready(yes)", 1).unwrap();
        if door {
            engine.set_evidence("Door(open)", 1).unwrap();
        }
        let out = engine.cognitive_cycle();
        (out.selected_action, out.decision_impasse.map(|d| d.kind))
    };
    // The open door elaborates `^safe yes`, which prefers left; without it, right.
    assert_eq!(decide(true), (Some("Left".to_string()), None));
    assert_eq!(decide(false), (Some("Right".to_string()), None));
}

#[test]
fn elaborated_and_negated_conditions_fire_application_rules() {
    let src = r#"
sp {elaborate*safe (state <s> ^door open) --> (<s> ^safe yes)}
sp {propose*go (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name go)}
sp {apply*go*safe (state <s> ^operator <o> ^safe yes) (<o> ^name go) --> (<s> ^moved yes)}
sp {apply*go*unsafe (state <s> ^operator <o> -^safe yes) (<o> ^name go) --> (<s> ^hurt yes)}
sp {apply*go*unlocked (state <s> ^operator <o> -^locked yes) (<o> ^name go) --> (<s> ^tried yes)}
"#;
    let changes = |door: bool| {
        let (agent, mut engine) = installed("Go", src);
        engine.set_evidence("Ready(yes)", 1).unwrap();
        if door {
            engine.set_evidence("Door(open)", 1).unwrap();
        }
        assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("Go"));
        let mut changes = agent.apply(&mut engine, "Go");
        changes.sort();
        changes
    };
    let changed = |names: [&str; 2]| names.map(|n| (n.to_string(), 1));
    // The elaboration derives `^safe yes` from the open door; `^locked yes` is absent.
    assert_eq!(changes(true), changed(["Moved(yes)", "Tried(yes)"]));
    // Without the door, `^safe yes` is not derived.
    assert_eq!(changes(false), changed(["Hurt(yes)", "Tried(yes)"]));
}

#[test]
fn a_state_level_halt_stops_the_agent_without_a_selected_operator() {
    let src = r#"
sp {propose*switch (state <s> ^light off) --> (<s> ^operator <o> +) (<o> ^name switch)}
sp {apply*switch (state <s> ^operator <o> ^light off) (<o> ^name switch) --> (<s> ^light off - ^light on)}
sp {halt*when*lit (state <s> ^light on) --> (halt)}
"#;
    let (agent, mut engine) = installed("Lit", src);
    let halts: Vec<(&str, Vec<(String, bool)>)> = agent
        .halts
        .iter()
        .map(|h| (h.rule.as_str(), h.conditions.iter().map(|(a, p)| (a.name(), *p)).collect()))
        .collect();
    assert_eq!(halts, [("halt*when*lit", vec![("Light(on)".to_string(), true)])]);
    // A host that applies the action itself sees the goal achieved among the changes.
    engine.set_evidence("Light(off)", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("Switch"));
    let changes = agent.apply(&mut engine, "Switch");
    assert_eq!(changes.last(), Some(&(agent.goal.clone(), 1)), "{changes:?}");
    // In a run, the application turns the light on, and the halt rule then achieves the goal.
    let (agent, mut engine) = installed("Lit", src);
    engine.set_evidence("Light(off)", 1).unwrap();
    let run = engine.run_soar_agent(&agent, 5);
    let actions: Vec<Option<&str>> = run.iter().map(|o| o.selected_action.as_deref()).collect();
    assert_eq!(actions, [Some("Switch")]);
    assert!(!engine.goal_stack.contains(&agent.goal), "the halt rule achieves the goal");
    // When its conditions hold from the start, the agent halts before any decision.
    let (agent, mut engine) = installed("Lit", src);
    engine.set_evidence("Light(on)", 1).unwrap();
    assert!(engine.run_soar_agent(&agent, 5).is_empty());
    assert!(!engine.goal_stack.contains(&agent.goal));
    // An elaborated attribute can halt the agent too.
    let src = r#"
sp {elaborate*safe (state <s> ^door open) --> (<s> ^safe yes)}
sp {halt*when*safe (state <s> ^safe yes) --> (halt)}
"#;
    let (agent, mut engine) = installed("Safe", src);
    engine.set_evidence("Door(open)", 1).unwrap();
    assert!(engine.run_soar_agent(&agent, 5).is_empty());
    assert!(!engine.goal_stack.contains(&agent.goal));
    // Not while nothing derives it.
    let (agent, mut engine) = installed("Safe", src);
    assert!(!agent.halt_if_done(&mut engine));
    assert!(engine.goal_stack.contains(&agent.goal));
}

#[test]
fn a_halt_on_a_proposed_operator_is_not_guessed_at() {
    // Without a selected operator, the halt would hold whatever is proposed.
    let src = r#"
sp {propose*done (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name done)}
sp {halt*proposed (state <s> ^operator <o> +) (<o> ^name done) --> (halt)}
sp {mark*proposed (state <s> ^operator <o> +) (<o> ^name done) --> (<s> ^marked yes)}
"#;
    let agent = SoarAgent::parse("proposed", "GoalProposed", src).unwrap();
    let skipped: Vec<&str> = agent.skipped.iter().map(|s| s.0.as_str()).collect();
    assert_eq!(skipped, ["halt*proposed", "mark*proposed"], "{:?}", agent.skipped);
}

#[test]
fn a_worse_preference_is_read_once_per_pair() {
    let src = r#"
sp {propose*move (state <s> ^dir <d>) --> (<s> ^operator <o> +) (<o> ^name move ^to <d>)}
sp {propose*wait (state <s> ^ready yes) --> (<s> ^operator <o> +) (<o> ^name wait)}
sp {wait*worse
   (state <s> ^operator <o1> + ^operator <o2> +)
   (<o1> ^name wait)
   (<o2> ^name move)
-->
   (<s> ^operator <o1> < <o2>)}
sp {mention (state <s> ^dir north ^dir south ^dir east) --> (<s> ^seen all)}
"#;
    let (agent, mut engine) = installed("Worse", src);
    let prefs: Vec<(&str, &PreferenceKind)> =
        agent.preferences.iter().map(|p| (p.operator.as_str(), &p.kind)).collect();
    let wait = PreferenceKind::Better { other: "Wait".into() };
    // `<o1> < <o2>`: every move is better than waiting, once each.
    assert_eq!(prefs, [("Move(east)", &wait), ("Move(north)", &wait), ("Move(south)", &wait)]);
    engine.set_evidence("Ready(yes)", 1).unwrap();
    engine.set_evidence("Dir(south)", 1).unwrap();
    assert_eq!(engine.cognitive_cycle().selected_action.as_deref(), Some("Move(south)"));
}
