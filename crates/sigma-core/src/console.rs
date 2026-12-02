//! An interactive console over an engine, in the manner of Soar's command line: run decision
//! cycles, watch them, inspect working memory, goals, candidates, preferences and substates,
//! change working memory, and ask why an action is chosen (see [`crate::explain`]).
//!
//! [`Console::execute`] runs one command line and returns its output, so the same console works
//! in a terminal (`sigma-daemon --console`), in tests, or behind any other front end.

use crate::{CycleOutcome, SigmaEngine};
use std::fmt::Write;

/// Console state: the watch level and the last cycle.
#[derive(Debug, Default)]
pub struct Console {
    /// 0: quiet; 1: decisions; 2: also goals, operators and motor commands; 3: also substates.
    pub watch: u8,
    /// Cycles run from the console.
    pub cycles: u64,
    pub last: Option<CycleOutcome>,
}

const HELP: &str = "\
commands:
  run [n] | step         run n decision cycles (default 1); actions taken are drained and shown
  watch [0-3]            how much each cycle prints (0 quiet .. 3 substates)
  wm                     working memory
  set ATOM VALUE         put a value in working memory      clear ATOM   take it out
  goals                  the goal stack       push GOAL     pop
  candidates | matches   the last decision's operators with their probabilities
  prefs                  operator preferences
  explain [ACTION]       why an action is (not) chosen (default: the last selected)
  substates              the state stack below the top state
  reward R               reward the last decision (-1..1)
  episodes [n]           the newest n episodes (default 5)
  ask KB attr=value ...  a semantic-memory retrieval
  say TEXT               talk to Sigma: tell it something, ask, or follow up (what about Bob?)
  skills                 compiled skills
  stats                  sizes and counts
  write LANG TASK        write code for a task in Python, Rust, C, C++ or Dart, checked by its compiler
  assess PATH            run the language's linters and compilers (and Sigma's checks) on a file or project
  test PATH              assess, and run the project's tests
  profile PATH [N times] [ARGS]  build optimized, run and time it (cProfile's hot functions for Python)
  help                   this text";

impl Console {
    pub fn new() -> Self {
        Self { watch: 1, ..Self::default() }
    }

    /// Runs one command line; returns what it prints.
    pub fn execute(&mut self, engine: &mut SigmaEngine, line: &str) -> String {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((&cmd, args)) = words.split_first() else { return String::new() };
        let mut out = String::new();
        match cmd {
            "help" | "?" => out.push_str(HELP),
            "say" => {
                if args.is_empty() {
                    out.push_str("usage: say TEXT\n");
                } else {
                    _ = writeln!(out, "{}", engine.converse(&args.join(" ")).text);
                }
            }
            "run" | "step" | "r" => {
                let n: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(1).clamp(1, 10_000);
                for _ in 0..n {
                    let o = engine.cognitive_cycle();
                    self.cycles += 1;
                    let motor = engine.take_motor_commands();
                    self.print_cycle(&mut out, &o, &motor);
                    let idle = o.goal_stack.is_empty();
                    self.last = Some(o);
                    if idle {
                        let _ = writeln!(out, "no goal: stopped");
                        break;
                    }
                }
                if self.watch == 0 {
                    let _ = writeln!(out, "ran to cycle {}", self.cycles);
                }
            }
            "watch" | "w" => {
                if let Some(level) = args.first().and_then(|a| a.parse::<u8>().ok()) {
                    self.watch = level.min(3);
                }
                let _ = writeln!(out, "watch {}", self.watch);
            }
            "wm" | "print" | "p" => {
                let wm = engine.working_memory();
                if wm.is_empty() {
                    out.push_str("(empty)\n");
                }
                for (atom, v) in wm {
                    let _ = writeln!(out, "{atom} = {v}");
                }
            }
            "set" => match args {
                [atom, value] => {
                    match value.parse::<usize>().map_err(|_| "not a value").and_then(|v| engine.set_evidence(atom, v)) {
                        Ok(()) => _ = writeln!(out, "{atom} = {value}"),
                        Err(e) => _ = writeln!(out, "error: {e}"),
                    }
                }
                _ => out.push_str("usage: set ATOM VALUE\n"),
            },
            "clear" => match args {
                [atom] => {
                    engine.clear_evidence(atom);
                    let _ = writeln!(out, "{atom} cleared");
                }
                _ => out.push_str("usage: clear ATOM\n"),
            },
            "goals" => {
                if engine.goal_stack.is_empty() {
                    out.push_str("(no goals)\n");
                }
                for (i, g) in engine.goal_stack.iter().enumerate() {
                    let _ = writeln!(out, "{}{g}", "  ".repeat(i));
                }
            }
            "push" => match args {
                [goal] => {
                    engine.push_goal(goal);
                    let _ = writeln!(out, "pushed {goal}");
                }
                _ => out.push_str("usage: push GOAL\n"),
            },
            "pop" => match engine.goal_stack.pop() {
                Some(g) => _ = writeln!(out, "popped {g}"),
                None => out.push_str("(no goals)\n"),
            },
            "candidates" | "matches" | "operators" => match &self.last {
                Some(o) if !o.operators.is_empty() => {
                    for (a, p) in &o.operators {
                        let mark = if o.selected_action.as_deref() == Some(a) { "*" } else { " " };
                        let _ = writeln!(out, "{mark} {a}  {p:.3}");
                    }
                }
                Some(_) => out.push_str("(no candidates last cycle)\n"),
                None => out.push_str("(no cycle run yet)\n"),
            },
            "prefs" | "preferences" => {
                if engine.preferences.is_empty() {
                    out.push_str("(no preferences)\n");
                }
                for p in &engine.preferences {
                    let when: Vec<String> = p.when.iter().map(|(n, v)| format!("{n}={v}")).collect();
                    let when = if when.is_empty() { String::new() } else { format!(" when {}", when.join(", ")) };
                    let _ = writeln!(out, "{} {:?}{when}", p.operator, p.kind);
                }
            }
            "explain" | "why" => {
                let action = args
                    .first()
                    .map(|a| a.to_string())
                    .or_else(|| self.last.as_ref().and_then(|o| o.selected_action.clone()));
                match action.and_then(|a| engine.explain(&a)) {
                    Some(e) => out.push_str(&e.to_text()),
                    None => out.push_str("usage: explain ACTION (an action; no action was selected last)\n"),
                }
            }
            "substates" => {
                if engine.substates().is_empty() {
                    out.push_str("(no substates)\n");
                }
                for s in engine.substates() {
                    let evals: Vec<String> = s.evaluations.iter().map(|(a, v)| format!("{a}={v:.3}")).collect();
                    let _ = writeln!(
                        out,
                        "{}{:?} impasse on {} (horizon {}, {} cycles): {}",
                        "  ".repeat(s.depth - 1),
                        s.impasse,
                        s.goal,
                        s.horizon,
                        s.cycles,
                        evals.join(", ")
                    );
                }
            }
            "reward" => match args.first().and_then(|r| r.parse::<f32>().ok()) {
                Some(r) => {
                    engine.reinforce_factors(r);
                    let _ = writeln!(out, "rewarded {r}");
                }
                None => out.push_str("usage: reward R\n"),
            },
            "episodes" => {
                let n: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(5);
                let eps: Vec<_> = engine.episodic.episodes.iter().rev().take(n).collect();
                if eps.is_empty() {
                    out.push_str("(no episodes)\n");
                }
                for e in eps.into_iter().rev() {
                    let state: Vec<String> = e.state.iter().map(|(a, v)| format!("{a}={v}")).collect();
                    let _ = writeln!(
                        out,
                        "t{} {} -> {} (reward {}) [{}]",
                        e.time,
                        e.goals.join(","),
                        e.action.as_deref().unwrap_or("-"),
                        e.reward,
                        state.join(", ")
                    );
                }
            }
            "ask" => match args.split_first() {
                Some((kb, cue)) if !cue.is_empty() => {
                    let cue: Option<Vec<(String, String)>> =
                        cue.iter().map(|c| c.split_once('=').map(|(a, v)| (a.to_string(), v.to_string()))).collect();
                    match cue.and_then(|c| engine.ask(kb, &c)) {
                        Some(r) => {
                            let _ = writeln!(out, "{} ({:.3})", r.node, r.confidence);
                            for (a, vs) in &r.attributes {
                                let _ = writeln!(out, "  ^{a} {}", vs.join(" "));
                            }
                        }
                        None => out.push_str("retrieval failure\n"),
                    }
                }
                _ => out.push_str("usage: ask KB attr=value ...\n"),
            },
            "skills" => {
                for s in engine.skills() {
                    let _ = writeln!(out, "{} v{} (format {})", s.skill_name, s.version, s.format_version());
                }
            }
            "stats" => {
                let _ = writeln!(
                    out,
                    "cycles {}  skills {}  factors {} (+{} memory)  variables {}  episodes {}  goals {}",
                    self.cycles,
                    engine.skills().len(),
                    engine.factors().len(),
                    engine.memory_factors().len(),
                    engine.variables().len(),
                    engine.episodic.episodes.len(),
                    engine.goal_stack.len()
                );
            }
            // Code (see [`crate::code`]): compilers and the user's own programs run here, on
            // the request of whoever typed at this console.
            "write" | "assess" | "check" | "lint" | "review" | "test" | "profile" | "time" | "benchmark" => {
                match crate::code::respond(line, engine.docs().map(|d| d.as_ref())) {
                    Some(reply) => out.push_str(&reply),
                    None => out.push_str(
                        "usage: write LANGUAGE TASK (\"write a python function that reverses a string\") | assess PATH [and run its tests] | test PATH | profile PATH [N times] [ARGS]\n",
                    ),
                }
            }
            other => {
                let _ = writeln!(out, "unknown command `{other}` (try help)");
            }
        }
        out
    }

    fn print_cycle(&self, out: &mut String, o: &CycleOutcome, motor: &[String]) {
        if self.watch == 0 {
            return;
        }
        let what = match (&o.selected_action, &o.decision_impasse) {
            (Some(a), _) => format!("O: {a}"),
            (None, Some(i)) => format!("==> {:?} impasse on {}", i.kind, i.goal),
            (None, None) => "(nothing)".into(),
        };
        let _ = writeln!(out, "{:>5}: {what}", self.cycles);
        if self.watch >= 2 {
            let _ = writeln!(out, "       goals: {}", o.goal_stack.join(" > "));
            if !o.operators.is_empty() {
                let ops: Vec<String> = o.operators.iter().map(|(a, p)| format!("{a} {p:.2}")).collect();
                let _ = writeln!(out, "       operators: {}", ops.join(", "));
            }
            if !motor.is_empty() {
                let _ = writeln!(out, "       motor: {}", motor.join(", "));
            }
            if let Some(p) = &o.awaiting_confirmation {
                let _ = writeln!(out, "       awaiting confirmation: {}", p.action);
            }
        }
        if self.watch >= 3 {
            if let Some(s) = &o.substate {
                let evals: Vec<String> = s.evaluations.iter().map(|(a, v)| format!("{a}={v:.3}")).collect();
                let _ = writeln!(out, "       substate depth {} horizon {}: {}", s.depth, s.horizon, evals.join(", "));
            }
            if let Some(c) = &o.chunk {
                let _ = writeln!(out, "       chunk: {}", c.skill_name);
            }
        }
    }
}
