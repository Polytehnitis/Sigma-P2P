//! How much of a set of Soar agents the rule loader reads: `cargo run --example soar_coverage -- FILE.soar…`.
//! Prints the rules read and, for the rest, how often each reason for skipping a rule came up.

use sigma_core::soar_rules::SoarAgent;
use std::collections::BTreeMap;

fn main() {
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let (mut files, mut read, mut total, mut failed) = (0, 0, 0, 0);
    for path in std::env::args().skip(1) {
        let Ok(source) = std::fs::read_to_string(&path) else { continue };
        files += 1;
        match SoarAgent::parse("agent", "GoalAgent", &source) {
            Ok(agent) => {
                read += agent.rules.len();
                total += agent.rules.len() + agent.skipped.len();
                for (_, reason) in &agent.skipped {
                    let key = reason.split(" <").next().unwrap_or(reason).to_string();
                    *reasons.entry(key).or_default() += 1;
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("{path}: {e}");
            }
        }
    }
    println!("{files} files ({failed} failed), {read} of {total} rules read");
    let mut reasons: Vec<_> = reasons.into_iter().collect();
    reasons.sort_by_key(|r| std::cmp::Reverse(r.1));
    for (reason, n) in reasons {
        println!("{n:7}  {reason}");
    }
}
