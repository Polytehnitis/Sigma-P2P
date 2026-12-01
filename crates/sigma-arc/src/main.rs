//! `sigma-arc`: plays ARC-AGI-3 games over stdin/stdout, one JSON line per step (see
//! `sigma_arc::protocol`). Run it through `driver/run_arc.py`.

use sigma_arc::protocol::{Input, Output};
use sigma_arc::Player;
use std::io::{BufRead, Write};

fn main() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    let mut game = String::new();
    let mut player = Player::new();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) if !l.trim().is_empty() => l,
            Ok(_) => continue,
            Err(_) => break,
        };
        let input: Input = match serde_json::from_str(&line) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("sigma-arc: bad input: {e}");
                std::process::exit(2);
            }
        };
        let log = std::env::var_os("SIGMA_ARC_LOG").is_some();
        if input.game != game {
            if log && !game.is_empty() {
                eprintln!("[{game}] {}", player.summary());
            }
            game = input.game.clone();
            player = Player::new();
        }
        let obs = match input.observation() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("sigma-arc: {e}");
                std::process::exit(2);
            }
        };
        if log && player.actions.is_multiple_of(250) {
            eprintln!("[{game}] {}", player.summary());
        }
        let out: Output = player.act(&obs).into();
        serde_json::to_writer(&mut stdout, &out).unwrap();
        stdout.write_all(b"\n").unwrap();
        stdout.flush().unwrap();
    }
}
