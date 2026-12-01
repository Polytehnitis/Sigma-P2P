//! Message passing speed on one and several threads, and whether the beliefs agree bit for bit.
//!
//! `cargo run --release -p sigma-core --example parallel_bench [repeats]`
//!
//! Workloads: questions answered from the starting knowledge (the app's chat), a decision
//! cycle with the starting knowledge loaded, and random loopy graphs of three sizes.

use sigma_core::{files, Inference, NodeIdentity, PredicateRole, PredicateSchema, SigmaEngine, SkillPackage};
use std::time::{Duration, Instant};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn weight(&mut self) -> f32 {
        0.1 + (self.next() % 1000) as f32 / 100.0
    }
}

/// `vars` variables of `domain` values: a random tree plus as many extra edges (loops).
fn loopy(vars: usize, domain: usize, seed: u64) -> SigmaEngine {
    let id = NodeIdentity::generate();
    let mut rng = Lcg(seed);
    let mut e = SigmaEngine::new();
    let schema =
        |v: usize| PredicateSchema { name: format!("W{v}"), domain_size: domain, role: PredicateRole::Context };
    for v in 0..vars {
        e.register_predicate(&schema(v)).unwrap();
    }
    let mut pairs: Vec<(usize, usize)> = (1..vars).map(|v| (rng.below(v), v)).collect();
    pairs.extend((0..vars).map(|_| {
        let a = rng.below(vars);
        (a, (a + 1 + rng.below(vars - 1)) % vars)
    }));
    for (i, (a, b)) in pairs.into_iter().enumerate() {
        let mut skill = SkillPackage {
            skill_name: format!("p{i}"),
            version: 1,
            author_pubkey: [0; 32],
            signature: vec![],
            factor_shape: vec![domain, domain],
            predicates: vec![schema(a), schema(b)],
            factor_values: (0..domain * domain).map(|_| rng.weight()).collect(),
        };
        id.sign_skill(&mut skill);
        e.compile_skill(skill).unwrap();
    }
    e.set_evidence("W3", 1).unwrap();
    e
}

fn starting() -> SigmaEngine {
    let id = NodeIdentity::generate();
    let mut e = SigmaEngine::new();
    e.install_starting_knowledge(&id).unwrap();
    e.compile_skill(files::backup_skill(&id)).unwrap();
    e
}

/// Median time of `repeats` runs of `f` (after one warm-up run), and that warm-up's output.
fn time<T>(repeats: usize, mut f: impl FnMut() -> T) -> (Duration, T) {
    let out = f();
    let mut runs: Vec<Duration> = (0..repeats)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(f());
            t.elapsed()
        })
        .collect();
    runs.sort();
    (runs[runs.len() / 2], out)
}

fn main() {
    let repeats: usize = std::env::args().nth(1).map_or(9, |s| s.parse().expect("repeats is a number"));
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut counts = vec![1, 2, 4];
    if cores > 4 {
        counts.push(cores.min(8));
    }
    println!("{cores} cores; median of {repeats} runs\n");
    print!("{:<36}", "workload");
    for t in &counts {
        print!("{:>12}", format!("{t} thread{}", if *t == 1 { "" } else { "s" }));
    }
    println!("{:>12}", "same?");

    let report = |name: &str, results: Vec<(Duration, String)>| {
        print!("{name:<36}");
        for (d, _) in &results {
            print!("{:>12}", format!("{:.2} ms", d.as_secs_f64() * 1e3));
        }
        let same = results.iter().all(|(_, r)| *r == results[0].1);
        println!("{:>12}", if same { "yes" } else { "NO" });
    };

    let mut e = starting();
    for q in ["what is a dog", "what is 12 plus 30"] {
        let results = counts
            .iter()
            .map(|&t| {
                e.threads = t;
                let (d, a) = time(repeats, || e.answer_text(q));
                (d, format!("{a:?}"))
            })
            .collect();
        report(&format!("answer {q:?}"), results);
    }
    let results = counts
        .iter()
        .map(|&t| {
            let mut e = starting();
            e.threads = t;
            e.push_goal(files::BACKUP_GOAL);
            let (d, out) = time(repeats, || e.graph_snapshot());
            let beliefs: Vec<_> = out.variables.into_iter().map(|v| v.belief).collect();
            (d, format!("{beliefs:?}"))
        })
        .collect();
    report("starting knowledge, all beliefs", results);

    for (vars, domain, label) in [(40, 16, "small"), (200, 32, "medium"), (400, 64, "large")] {
        for inference in [Inference::SumProduct, Inference::MaxProduct] {
            let mut e = loopy(vars, domain, 77);
            e.inference = inference;
            let results = counts
                .iter()
                .map(|&t| {
                    e.threads = t;
                    let (d, out) = time(repeats, || e.graph_snapshot());
                    let beliefs: Vec<_> = out.variables.into_iter().map(|v| v.belief).collect();
                    (d, format!("{beliefs:?}"))
                })
                .collect();
            report(&format!("{label} loopy {vars}x{domain} {inference:?}"), results);
        }
    }
}
