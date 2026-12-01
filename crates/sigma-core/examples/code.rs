//! Asks Sigma to write, assess or profile code, without a language model (see `sigma_core::code`).
//!
//! ```text
//! cargo run --release -p sigma-core --example code -- --docs docs.redb "write a rust function that reverses a string"
//! cargo run --release -p sigma-core --example code -- --docs docs.redb "assess C:\code\app.py and run its tests"
//! cargo run --release -p sigma-core --example code -- "profile bench.c 5 times with 1000"
//! ```
//!
//! `--docs` names a documentation pack (see the `docs` example); without one, Sigma writes only
//! from its own recipes and assesses without pointing to the documentation.

use sigma_core::{code, docs::Store};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut store = None;
    if args.first().map(String::as_str) == Some("--docs") && args.len() >= 2 {
        store = Some(Store::open(Path::new(&args[1]))?);
        args.drain(..2);
    }
    if args.is_empty() {
        return Err("usage: code [--docs PACK.redb] REQUEST…".into());
    }
    for request in &args {
        let start = Instant::now();
        match code::respond(request, store.as_ref()) {
            Some(reply) => println!("> {request}\n{reply}({:.1?})\n", start.elapsed()),
            None => println!("> {request}\nThat isn't a request to write, assess or profile code.\n"),
        }
    }
    Ok(())
}
