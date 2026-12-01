//! The JSON lines `sigma-arc` reads and writes.
//!
//! In, one per line: `{"game": "ls20-…", "state": "NOT_FINISHED", "levels_completed": 0,
//! "win_levels": 7, "available_actions": [1, 2, 3, 4], "width": 64, "height": 64,
//! "frame": [64×64 colors, row by row]}`. A line with a `game` Sigma has not been playing
//! starts a new game.
//!
//! Out, one per line: `{"action": 6, "x": 12, "y": 40}` (`x` and `y` only for a click;
//! action 0 is `RESET`).

use crate::agent::{Act, GameState, Observation};
use crate::frame::Frame;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct Input {
    pub game: String,
    pub state: String,
    pub levels_completed: u32,
    pub win_levels: u32,
    pub available_actions: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub frame: Vec<u8>,
}

#[derive(Serialize, Debug, PartialEq, Eq)]
pub struct Output {
    pub action: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<u8>,
}

impl Input {
    pub fn observation(&self) -> Result<Observation, String> {
        if self.frame.len() != self.width * self.height {
            return Err(format!("frame has {} cells, not {}×{}", self.frame.len(), self.width, self.height));
        }
        let state = match self.state.as_str() {
            "NOT_PLAYED" => GameState::NotPlayed,
            "NOT_FINISHED" => GameState::NotFinished,
            "WIN" => GameState::Win,
            "GAME_OVER" => GameState::GameOver,
            other => return Err(format!("unknown game state {other}")),
        };
        Ok(Observation {
            frame: Frame::new(self.width, self.height, self.frame.clone()),
            state,
            levels_completed: self.levels_completed,
            win_levels: self.win_levels,
            available: self.available_actions.clone(),
        })
    }
}

impl From<Act> for Output {
    fn from(a: Act) -> Output {
        match a {
            Act::Click(x, y) => Output { action: 6, x: Some(x), y: Some(y) },
            other => Output { action: other.id(), x: None, y: None },
        }
    }
}
