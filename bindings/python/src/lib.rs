//! Python bindings for the Sigma engine, as Soar's SML bindings let Python drive a Soar
//! kernel: build an engine, compile skills, set working memory, run decision cycles, read
//! beliefs, ask semantic memory and explain choices.
//!
//! ```python
//! import sigma
//! e = sigma.Engine()
//! e.add_table_skill("dry", [("GoalDry", 2, "goal"), ("Rain", 2, "context"), ("Umbrella", 2, "action")],
//!                   [1, 1, 1, 1, 1, 0.2, 1, 9])
//! e.push_goal("GoalDry"); e.set("Rain", 1)
//! print(e.cycle()["selected_action"])   # Umbrella
//! print(e.explain("Umbrella"))
//! ```

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sigma_core::console::Console;
use sigma_core::{NodeIdentity, PredicateRole, PredicateSchema, SigmaEngine, SkillPackage};

fn role(name: &str) -> PyResult<PredicateRole> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "context" => PredicateRole::Context,
        "goal" => PredicateRole::Goal,
        "subgoal" => PredicateRole::Subgoal,
        "action" => PredicateRole::Action,
        other => return Err(PyValueError::new_err(format!("unknown role `{other}`"))),
    })
}

/// A retrieval: the identifier and its attributes with their values.
type Retrieved = (String, Vec<(String, Vec<String>)>);

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A Sigma engine with its own signing identity (skills added from Python are signed by it).
#[pyclass(unsendable)]
struct Engine {
    engine: SigmaEngine,
    identity: NodeIdentity,
    console: Console,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (starting_knowledge = false))]
    fn new(starting_knowledge: bool) -> PyResult<Self> {
        let identity = NodeIdentity::generate();
        let mut engine = SigmaEngine::new();
        if starting_knowledge {
            engine.install_starting_knowledge(&identity).map_err(err)?;
        }
        Ok(Self { engine, identity, console: Console::new() })
    }

    /// Adds a v1 table skill: `predicates` as `(name, domain_size, role)`, `values` row-major.
    fn add_table_skill(
        &mut self,
        name: &str,
        predicates: Vec<(String, usize, String)>,
        values: Vec<f32>,
    ) -> PyResult<()> {
        let predicates: Vec<PredicateSchema> = predicates
            .into_iter()
            .map(|(n, d, r)| Ok(PredicateSchema { name: n, domain_size: d, role: role(&r)? }))
            .collect::<PyResult<_>>()?;
        let mut package = SkillPackage {
            skill_name: name.into(),
            version: 1,
            author_pubkey: [0; 32],
            signature: Vec::new(),
            factor_shape: predicates.iter().map(|p| p.domain_size).collect(),
            predicates,
            factor_values: values,
        };
        self.identity.sign_skill(&mut package);
        self.engine.compile_skill(package).map_err(err)
    }

    fn set(&mut self, atom: &str, value: usize) -> PyResult<()> {
        self.engine.set_evidence(atom, value).map_err(err)
    }

    fn clear(&mut self, atom: &str) {
        self.engine.clear_evidence(atom);
    }

    /// Soft evidence for one cycle.
    fn perceive(&mut self, atom: &str, distribution: Vec<f32>) -> PyResult<()> {
        self.engine.perceive(atom, &distribution).map_err(err)
    }

    fn push_goal(&mut self, goal: &str) {
        self.engine.push_goal(goal);
    }

    #[getter]
    fn goal_stack(&self) -> Vec<String> {
        self.engine.goal_stack.clone()
    }

    fn working_memory(&self) -> Vec<(String, usize)> {
        self.engine.working_memory()
    }

    fn posterior(&self, atom: &str) -> Option<Vec<f32>> {
        self.engine.posterior(atom)
    }

    /// One decision cycle; returns its outcome as a dict.
    fn cycle<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let o = self.engine.cognitive_cycle();
        let d = PyDict::new(py);
        d.set_item("selected_action", o.selected_action)?;
        d.set_item("goal_stack", o.goal_stack)?;
        d.set_item("operators", o.operators)?;
        d.set_item("impasse", o.decision_impasse.map(|i| (format!("{:?}", i.kind), i.goal, i.resolved)))?;
        d.set_item("awaiting_confirmation", o.awaiting_confirmation.map(|p| p.action))?;
        d.set_item("chunk", o.chunk.map(|c| c.skill_name))?;
        d.set_item("motor", self.engine.take_motor_commands())?;
        Ok(d)
    }

    /// Rewards the last decision (-1..1).
    fn reward(&mut self, r: f32) {
        self.engine.reinforce_factors(r);
    }

    /// Why an action would or would not be chosen now, as text.
    fn explain(&self, action: &str) -> Option<String> {
        self.engine.explain(action).map(|e| e.to_text())
    }

    /// A semantic-memory retrieval: the identifier and its attributes.
    fn ask(&self, kb: &str, cue: Vec<(String, String)>) -> Option<Retrieved> {
        self.engine.ask(kb, &cue).map(|r| (r.node, r.attributes))
    }

    /// An English question to the starting knowledge.
    fn answer(&self, question: &str) -> Option<String> {
        self.engine.answer_text(question)
    }

    /// Talks to Sigma: a statement, a question, small talk or a follow-up, in a conversation
    /// that remembers what was said (see `sigma_core::conversation`). Returns Sigma's reply.
    fn converse(&mut self, text: &str) -> String {
        self.engine.converse(text).text
    }

    /// A console command (see `help`).
    fn command(&mut self, line: &str) -> String {
        self.console.execute(&mut self.engine, line)
    }

    /// The factor graph as JSON (variables, factors and beliefs).
    fn graph_json(&self) -> String {
        self.engine.graph_snapshot().visible().to_json()
    }
}

#[pymodule]
fn sigma(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    Ok(())
}
