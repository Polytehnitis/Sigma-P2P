//! Builds a common-sense store from ConceptNet's dump and asks it questions.
//!
//! ```text
//! cargo run --release -p sigma-core --example commonsense -- import conceptnet-assertions-5.7.0.csv.gz commonsense.redb
//! cargo run --release -p sigma-core --example commonsense -- ask commonsense.redb "what is a knife used for?" "can a poodle bark?"
//! cargo run --release -p sigma-core --example commonsense -- ask commonsense.redb "tell:Rex is a dog." "can Rex bark?"
//! ```

use sigma_core::commonsense::{self, Limits, Store};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("import") if args.len() == 3 => {
            let start = Instant::now();
            let file = std::fs::File::open(&args[1]).map_err(|e| e.to_string())?;
            let report = commonsense::import_conceptnet(
                file,
                args[1].ends_with(".gz"),
                Path::new(&args[2]),
                &Limits::default(),
                None,
                &mut |p| {
                    if p.lines % 5_000_000 == 0 || p.writing {
                        eprintln!(
                            "{} MB read, {} lines, {} kept{}",
                            p.bytes >> 20,
                            p.lines,
                            p.kept,
                            if p.writing { ", writing" } else { "" }
                        );
                    }
                    true
                },
            )?;
            let size = std::fs::metadata(&args[2]).map(|m| m.len()).unwrap_or(0);
            println!(
                "{} concepts, {} assertions, {} MB on disk, in {:.0?}; source digest {}",
                report.concepts,
                report.edges,
                size >> 20,
                start.elapsed(),
                report.digest
            );
            Ok(())
        }
        Some("ask") if args.len() >= 3 => {
            let store = Store::open(Path::new(&args[1]), Limits::default().cache_bytes)?;
            let mut engine = sigma_core::SigmaEngine::new();
            engine.set_commonsense(Some(Arc::new(store)));
            for q in &args[2..] {
                // "tell:Rex is a dog." tells Sigma a fact first.
                if let Some(sentence) = q.strip_prefix("tell:") {
                    println!("{sentence}\n  -> {}", engine.tell(sentence).unwrap_or_else(|e| e));
                    continue;
                }
                let start = Instant::now();
                let a = engine.answer_text(q);
                println!("{q}\n  -> {} ({:.1?})", a.as_deref().unwrap_or("(no answer)"), start.elapsed());
            }
            Ok(())
        }
        _ => Err("usage: commonsense import DUMP.csv[.gz] OUT.redb | commonsense ask STORE.redb QUESTION…".into()),
    }
}
