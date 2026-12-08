//! Sigma playing ARC-AGI-3.
//!
//! [ARC-AGI-3](https://arcprize.org/arc-agi/3) is a benchmark of small turn-based games no one
//! has seen before. A player is shown a 64×64 grid of colors and a handful of actions (four
//! directions, an "interact" key, a click anywhere, undo) and is told nothing else: not the
//! rules, not the goal. It is scored on how many levels it completes and how few actions it takes
//! compared with people playing the game for the first time.
//!
//! Sigma plays with no language model and no knowledge of any game: see [`agent`] for how it
//! explores and [`frame`] for what it sees. The `sigma-arc` binary speaks a line-per-step JSON
//! protocol, and `driver/run_arc.py` connects it to the ARC Prize Foundation's own game engine
//! and scorer.

pub mod agent;
pub mod effects;
pub mod frame;
pub mod protocol;
pub mod sigma;

pub use agent::{Act, GameState, Observation, Player};
pub use frame::{Frame, Mask, Segment};

#[cfg(test)]
mod tests;
