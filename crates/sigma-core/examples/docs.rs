//! Builds a documentation pack from folders of documentation and asks it questions.
//!
//! ```text
//! cargo run --release -p sigma-core --example docs -- build docs.redb "python|Python 3.15 documentation|C:\docs\python-3.15-docs-text" "rust|The Rust Programming Language|C:\docs\book-main\src"
//! cargo run --release -p sigma-core --example docs -- ask docs.redb "what is str.split?" "how do I read a file in python?"
//! ```
//!
//! Each source is `LANG|LABEL|FOLDER`. The app and `sigma-daemon` load `docs.redb` from their
//! storage folder when it is there.

use sigma_core::docs::{self, Source, Store};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("build") if args.len() >= 3 => {
            let start = Instant::now();
            let sources = args[2..]
                .iter()
                .map(|s| match s.splitn(3, '|').collect::<Vec<_>>()[..] {
                    [lang, label, root] => {
                        Ok(Source { lang: lang.to_lowercase(), label: label.into(), root: PathBuf::from(root) })
                    }
                    _ => Err(format!("{s}: expected LANG|LABEL|FOLDER")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let report = docs::build(&sources, Path::new(&args[1]), &mut |label, n| {
                if n > 0 && n % 2000 == 0 {
                    eprintln!("{label}: {n} files read");
                }
                true
            })?;
            for (label, n) in &report.per_source {
                println!("{label}: {n} topics");
            }
            let size = std::fs::metadata(&args[1]).map(|m| m.len()).unwrap_or(0);
            println!(
                "{} topics and {} code examples from {} files, {} MB, in {:.0?}",
                report.topics,
                report.examples,
                report.files,
                size >> 20,
                start.elapsed()
            );
            Ok(())
        }
        Some("ask") if args.len() >= 3 => {
            let mut engine = sigma_core::SigmaEngine::new();
            engine.set_docs(Some(Arc::new(Store::open(Path::new(&args[1]))?)));
            for q in &args[2..] {
                let start = Instant::now();
                let a = engine.answer_text(q);
                println!("{q}\n  -> {} ({:.1?})", a.as_deref().unwrap_or("(no answer)"), start.elapsed());
            }
            Ok(())
        }
        _ => Err("usage: docs build OUT.redb LANG|LABEL|FOLDER… | docs ask PACK.redb QUESTION…".into()),
    }
}
