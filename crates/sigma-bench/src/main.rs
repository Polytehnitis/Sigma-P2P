//! Runs the benchmark and prints each domain's report (`--failures` also lists the tasks Sigma
//! did not solve).

fn main() {
    let failures = std::env::args().any(|a| a == "--failures");
    for domain in sigma_bench::domains::all() {
        let report = sigma_bench::run(&domain);
        println!("{report}");
        if failures {
            for (task, _) in domain.tasks.iter().zip(&report.outcomes).filter(|(_, o)| !o.solved) {
                println!("  not solved ({}): {:?} from {:?}", task.split.label(), task.goal, task.start);
            }
            println!();
        }
    }
}
