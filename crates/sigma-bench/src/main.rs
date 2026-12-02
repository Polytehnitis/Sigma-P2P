//! Runs the benchmark and prints each domain's report, the first worlds' and the harder ones'.
//! `--failures` also lists the tasks Sigma did not solve; `--ground-only` plans with each
//! action's own schema only, without general action models, for comparison; `--no-blocks` plans
//! without the building blocks Sigma invents (see `sigma_core::blocks`); `--no-world-model`
//! leaves Sigma's world model out (what things are like, laws, processes). Any other argument
//! runs only the worlds whose names start with it (`one`, `office`).

fn main() {
    let failures = std::env::args().any(|a| a == "--failures");
    let ground_only = std::env::args().any(|a| a == "--ground-only");
    let no_blocks = std::env::args().any(|a| a == "--no-blocks");
    let world_model = !std::env::args().any(|a| a == "--no-world-model");
    let settings = sigma_bench::Settings { ground_only, no_blocks, world_model };
    let args: Vec<String> = std::env::args().collect();
    let only: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    let mut worlds = sigma_bench::domains::all();
    worlds.extend(sigma_bench::harder::all());
    worlds.extend(sigma_bench::beyond::all());
    for domain in worlds.into_iter().filter(|d| only.is_empty() || only.iter().any(|o| d.name.starts_with(o.as_str())))
    {
        let report = sigma_bench::run_settings(&domain, settings);
        println!("{report}");
        if failures {
            for (task, _) in domain.tasks.iter().zip(&report.outcomes).filter(|(_, o)| !o.solved) {
                println!("  not solved ({}): {:?} from {:?}", task.split.label(), task.goal, task.start);
            }
            println!();
        }
    }
}
