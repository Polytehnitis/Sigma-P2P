use super::*;

fn blank(color: u8) -> Frame {
    Frame::new(64, 64, vec![color; 64 * 64])
}

fn paint(f: &mut Frame, x0: usize, y0: usize, x1: usize, y1: usize, color: u8) {
    for y in y0..=y1 {
        for x in x0..=x1 {
            f.cells[y * 64 + x] = color;
        }
    }
}

#[test]
fn segments_are_one_color_regions_clicked_near_their_center() {
    let mut f = blank(0);
    paint(&mut f, 10, 10, 14, 12, 3);
    paint(&mut f, 40, 40, 40, 40, 5);
    let segs = f.segments();
    assert_eq!(segs.len(), 3);
    assert_eq!(segs[0].color, 0);
    let rect = segs.iter().find(|s| s.color == 3).unwrap();
    assert_eq!(rect.size, 15);
    assert_eq!(rect.bbox, (10, 10, 14, 12));
    assert_eq!(rect.click, (12, 11));
    assert!(rect.is_rect());
    let dot = segs.iter().find(|s| s.color == 5).unwrap();
    assert_eq!(dot.click, (40, 40));
}

#[test]
fn a_step_counter_is_masked_and_a_moving_sprite_is_not() {
    let mut mask = Mask::default();
    let mut prev = blank(0);
    paint(&mut prev, 0, 63, 63, 63, 2);
    let mut x = 5;
    for step in 0..20 {
        let mut next = prev.clone();
        // The bar on the bottom row loses a cell every step.
        next.cells[63 * 64 + (63 - step)] = 0;
        // A 3×3 sprite moves right every other step.
        if step % 2 == 0 {
            paint(&mut next, x, 20, x + 2, 22, 0);
            x += 3;
            paint(&mut next, x, 20, x + 2, 22, 7);
        }
        mask.observe(&next.diff(&prev));
        prev = next;
    }
    assert!(mask.rows().contains(&63));
    assert!(!mask.rows().iter().any(|r| (20..=22).contains(r)));
    assert!(mask.cols().is_empty());
    // Frames that differ only in the counter are one state.
    let mut a = blank(0);
    let mut b = blank(0);
    a.cells[63 * 64 + 3] = 2;
    b.cells[63 * 64 + 9] = 2;
    assert_eq!(a.key(&mask), b.key(&mask));
    b.cells[0] = 1;
    assert_ne!(a.key(&mask), b.key(&mask));
}

/// A small game Sigma has never seen: move a dot through a maze to a door. A bar counts down
/// the steps; when it runs out the game is lost. The second level has the door elsewhere.
struct Maze {
    pos: (usize, usize),
    door: (usize, usize),
    level: u32,
    steps: usize,
    lost: bool,
}

const MAZE: [&str; 8] =
    ["........", ".######.", ".#....#.", ".#.##.#.", ".#.#..#.", ".#.####.", ".#......", ".########"];
const LIFE: usize = 40;

impl Maze {
    fn new() -> Maze {
        Maze { pos: (0, 0), door: (2, 4), level: 0, steps: 0, lost: false }
    }

    fn wall(&self, x: usize, y: usize) -> bool {
        MAZE[y].as_bytes().get(x).is_none_or(|&c| c == b'#')
    }

    fn frame(&self) -> Frame {
        let mut f = blank(0);
        for y in 0..8 {
            for x in 0..8 {
                if self.wall(x, y) {
                    paint(&mut f, x * 4, y * 4, x * 4 + 3, y * 4 + 3, 5);
                }
            }
        }
        paint(&mut f, self.door.0 * 4, self.door.1 * 4, self.door.0 * 4 + 3, self.door.1 * 4 + 3, 9);
        paint(&mut f, self.pos.0 * 4, self.pos.1 * 4, self.pos.0 * 4 + 3, self.pos.1 * 4 + 3, 12);
        for i in 0..LIFE - self.steps {
            f.cells[63 * 64 + i] = 3;
        }
        f
    }

    fn observe(&self) -> Observation {
        let state = if self.level == 2 {
            GameState::Win
        } else if self.lost {
            GameState::GameOver
        } else {
            GameState::NotFinished
        };
        Observation {
            frame: self.frame(),
            state,
            levels_completed: self.level,
            win_levels: 2,
            available: vec![1, 2, 3, 4],
        }
    }

    fn step(&mut self, a: Act) {
        if a == Act::Reset {
            self.pos = (0, 0);
            self.steps = 0;
            self.lost = false;
            return;
        }
        let (x, y) = (self.pos.0 as i64, self.pos.1 as i64);
        let (nx, ny) = match a {
            Act::Key(1) => (x, y - 1),
            Act::Key(2) => (x, y + 1),
            Act::Key(3) => (x - 1, y),
            Act::Key(4) => (x + 1, y),
            _ => (x, y),
        };
        if (0..8).contains(&nx) && (0..8).contains(&ny) && !self.wall(nx as usize, ny as usize) {
            self.pos = (nx as usize, ny as usize);
        }
        self.steps += 1;
        if self.pos == self.door {
            self.level += 1;
            self.pos = (0, 0);
            self.door = (5, 4);
            self.steps = 0;
        } else if self.steps >= LIFE {
            self.lost = true;
        }
    }
}

#[test]
fn sigma_explores_an_unseen_maze_to_both_doors() {
    let mut game = Maze::new();
    let mut player = Player::new();
    let mut actions = 0;
    let mut previous = None;
    while game.level < 2 && actions < 2000 {
        let obs = game.observe();
        let a = player.act(&obs);
        // Two resets in a row restart the whole game: never while it is being played.
        assert!(
            !(a == Act::Reset && previous == Some(Act::Reset) && obs.state == GameState::NotFinished),
            "reset twice at action {actions}"
        );
        previous = Some(a);
        game.step(a);
        actions += 1;
    }
    assert_eq!(game.level, 2, "{}", player.summary());
    assert!(actions < 600, "took {actions} actions");
}

#[test]
fn clicks_on_objects_that_never_change_anything_are_left_for_last() {
    // Twelve gray squares do nothing; one red square, once clicked, wins.
    let mut f = blank(0);
    for i in 0..12 {
        paint(&mut f, 2 + i * 5, 2, 4 + i * 5, 4, 5);
    }
    paint(&mut f, 30, 40, 32, 42, 2);
    let obs = |level| Observation {
        frame: f.clone(),
        state: GameState::NotFinished,
        levels_completed: level,
        win_levels: 2,
        available: vec![6],
    };
    let mut player = Player::new();
    let mut clicks = Vec::new();
    for _ in 0..13 {
        match player.act(&obs(0)) {
            Act::Click(x, y) => clicks.push((x, y)),
            other => panic!("expected a click, got {other:?}"),
        }
    }
    // Every object was tried once on the first level, background last.
    assert!(clicks.contains(&(31, 41)));
    // On the next level, gray squares have shown they do nothing: red comes before them.
    let first = player.act(&obs(1));
    let gray_first = matches!(first, Act::Click(_, 3));
    assert!(!gray_first, "clicked {first:?} first");
}

#[test]
fn protocol_round_trips() {
    let line = format!(
        r#"{{"game":"x","state":"NOT_FINISHED","levels_completed":0,"win_levels":3,"available_actions":[1,6],"width":64,"height":64,"frame":[{}]}}"#,
        vec!["0"; 4096].join(",")
    );
    let input: protocol::Input = serde_json::from_str(&line).unwrap();
    let obs = input.observation().unwrap();
    assert_eq!(obs.available, vec![1, 6]);
    let out: protocol::Output = Act::Click(3, 4).into();
    assert_eq!(serde_json::to_string(&out).unwrap(), r#"{"action":6,"x":3,"y":4}"#);
    let out: protocol::Output = Act::Reset.into();
    assert_eq!(serde_json::to_string(&out).unwrap(), r#"{"action":0}"#);
}

#[test]
fn keys_that_move_a_sprite_make_it_the_avatar_and_a_win_names_the_goal() {
    let mut fx = effects::Effects::default();
    let mask = Mask::default();
    let at = |x: usize, y: usize| {
        let mut f = blank(0);
        paint(&mut f, 40, 40, 43, 43, 9); // something to reach
        paint(&mut f, x, y, x + 2, y + 2, 12);
        f
    };
    fx.observe_key(4, &at(10, 10), &at(13, 10), &mask);
    fx.observe_key(4, &at(13, 10), &at(16, 10), &mask);
    fx.observe_key(2, &at(16, 10), &at(16, 13), &mask);
    assert_eq!(fx.shift(4, 12), Some((3, 0)));
    assert_eq!(fx.shift(2, 12), Some((0, 3)));
    assert_eq!(fx.avatar(), Some(12));
    // Stepping right onto the yellow square won the level.
    fx.observe_win(&at(37, 40), 4, None);
    assert!(fx.summary().contains("goal colors [9]"), "{}", fx.summary());
    // In a new level, the distance to yellow shrinks when moving toward it.
    let f = at(10, 40);
    let segs = f.segments();
    let now = fx.goal_distance(&f, &segs).unwrap();
    let after = fx.goal_distance_after(&f, &segs, (3, 0)).unwrap();
    assert!(after < now);
}

#[test]
fn every_choice_of_what_to_try_is_a_decision_cycle_and_every_walk_a_plan() {
    let mut game = Maze::new();
    let mut player = Player::new();
    let mut actions = 0;
    while game.level < 2 && actions < 2000 {
        let a = player.act(&game.observe());
        game.step(a);
        actions += 1;
    }
    assert_eq!(game.level, 2, "{}", player.summary());
    // What to try was decided by Sigma's cognitive cycle each time (it used to be a loop over
    // the options, and the engine was never run), and the way back to untried states was
    // planned by Sigma's planner (it used to be a breadth-first search of the agent's own).
    let mind = &player.mind;
    assert!(mind.decisions > 10, "{}", player.summary());
    assert_eq!(mind.decisions, mind.cycles, "{}", player.summary());
    assert_eq!(player.undecided, 0);
    assert!(mind.plans > 0, "{}", player.summary());
    // And the engine learned what each key does: all four moved the dot at some point.
    for k in 1..=4 {
        let r = mind.reliability(&format!("key{k}"));
        assert!(r > 0.5 && r < 1.0, "key{k}: {r}");
    }
}

#[test]
fn sigma_learns_which_kinds_of_action_do_something_and_weighs_that_with_what_it_sees() {
    use crate::sigma::Mind;
    let mut mind = Mind::new();
    let offer = |a: f32, b: f32| vec![("a".to_string(), a), ("b".to_string(), b)];
    // Nothing known: alike, so the first.
    assert_eq!(mind.decide(&offer(1.0, 1.0)).as_deref(), Some("a"));
    mind.observe(false);
    // `a` did nothing: the engine learned it (a third, from a half), and now prefers `b`.
    assert_eq!(mind.reliability("b"), 0.5);
    assert!((mind.reliability("a") - 1.0 / 3.0).abs() < 1e-6);
    assert_eq!(mind.decide(&offer(1.0, 1.0)).as_deref(), Some("b"));
    mind.observe(true);
    assert!((mind.reliability("b") - 2.0 / 3.0).abs() < 1e-6);
    // What is seen counts too: `b`'s object here is so faint that `a`, half as likely to do
    // anything, is the better bet (3 tries on average against 1.5 / 0.2 = 7.5).
    assert_eq!(mind.decide(&offer(1.0, 0.2)).as_deref(), Some("a"));
    mind.observe(false);
    // What the player takes on its own account is learned from all the same.
    mind.took("c");
    mind.observe(false);
    assert!((mind.reliability("c") - 1.0 / 3.0).abs() < 1e-6);
    assert_eq!(mind.decisions, 3);
}

#[test]
fn the_way_to_the_frontier_is_planned_however_long_and_weighs_distance_against_promise() {
    use crate::sigma::Mind;
    let mut mind = Mind::new();
    // A corridor 0 - 1 - … - 30, both ways.
    let mut moves = Vec::new();
    for n in 0..30 {
        moves.push((n, n + 1));
        moves.push((n + 1, n));
    }
    // Far beyond the engine's own 12 steps, one promising state at the end.
    let route = mind.plan_route(0, &moves, &[(30, 0.0)], 31).expect("a way");
    assert_eq!(route.len(), 30);
    assert!(route.iter().enumerate().all(|(i, &m)| moves[m] == (i, i + 1)));
    // Not when the try runs out before (31 steps, the trying included).
    assert_eq!(mind.plan_route(0, &moves, &[(30, 0.0)], 30), None);
    // A near state with little promise against a farther, surer one: the cheaper in all.
    let route = mind.plan_route(10, &moves, &[(12, 9.0), (16, 0.0)], 40).unwrap();
    assert_eq!(route.len(), 6, "6 steps and a sure try (7) beat 2 steps and a doubtful one (12)");
    let route = mind.plan_route(10, &moves, &[(12, 3.0), (16, 0.0)], 40).unwrap();
    assert_eq!(route.len(), 2);
}
