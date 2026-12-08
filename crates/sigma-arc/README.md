# sigma-arc: Sigma on ARC-AGI-3

[ARC-AGI-3](https://arcprize.org/arc-agi/3) is a set of turn-based games, each new to whoever plays it. A player sees a 64×64 grid of 16 colors and the actions the game allows (`ACTION1`–`ACTION4`, usually directions; `ACTION5`, "interact"; `ACTION6`, a click at x, y; `ACTION7`, undo; and `RESET`). Nothing says what the game is about or how to win. A game has 6 to 10 levels.

**Score (RHAE).** For each level completed, `(human actions / Sigma's actions)²`, capped; a game's score is the average over its levels weighted by level number (level 6 counts six times as much as level 1), and only the levels completed count. The total is the average over games. Human actions are the upper median of people playing the game for the first time.

## How Sigma plays

No language model, and nothing written for a particular game. See `src/agent.rs`, `src/sigma.rs` and `src/frame.rs`. The player perceives (frames, objects, counters, what keys move) and keeps the map; what to try is decided by Sigma's cognitive cycle (`sigma_core::SigmaEngine`), and the way back to the frontier by Sigma's planner (`sigma_core::planner`).

* **States are frames.** Every distinct frame is a state on a map; each action taken from it is an edge to what came next.
* **Counters are not state.** Most games show a step or energy bar that moves a cell or two with every action. A row or column that changes in at most three cells in at least 80% of the steps that changed anything (and is not one of many such lines, which would be an animation) is a counter and is left out of the state, so states can repeat.
* **Curiosity on a map.** In a state with an untried action worth trying, Sigma decides which to try with a decision cycle. Otherwise its planner finds the cheapest known way to a state with a promising untried action; then dull ones; then it starts the level again.
* **What to try is a decision cycle.** Each kind of action (a key, or a click on an object of a given color and size) is an action of Sigma's engine, with a schema proposed for it: taken, something changes (the goal `Novel`). The kinds untried here are offered (the others are rejected, as Soar rejects an operator not proposed) and `Novel` is stacked. No skill links an action to it, so the cycle reaches a none impasse and plans with the schemas; the step of the cheapest plan is the action. A kind's step costs the tries it takes on average to change something (the engine's learned reliability), divided by how salient its best object here is. What followed is learned at the start of the next cycle, and from the actions the player takes on its own account (steps on a planned way) all the same.
* **The way to the frontier is planned.** The map goes to the core planner as schemas: one per known move (`at(n)` to `at(m)`), one per state with something worth trying (trying it there, at a cost that grows as its promise falls: an option of value `v`, from its score and how near a goal-colored object the state is, costs `(1/v - 1) / 0.15` steps more than a sure one), and the plan to the cheapest is followed. A plan may be as long as the map (the planner's own searches stop at 12 steps), and no longer than what is left of a try when an energy bar runs out.
* **Clicks are aimed at objects.** One click candidate per one-color region, at the cell nearest its center, ranked first by how salient it looks (small or middling, rare color) and then by what Sigma has learned.
* **It learns what does anything.** For every kind of action, how often it changed something is learned by the engine across the whole game, as any learned schema's reliability is (Laplace's rule, a half before it is tried), so what level 1 taught (gray walls do nothing) holds in level 5. An option whose salience times that chance is below 0.09 is dull: left until all else is tried.
* **Losing.** An action that lost the game is not taken again from there. Two losses at the same step of a try mean the try has a fixed length (an energy bar): those actions are cleared, and Sigma only walks to frontiers it can reach in the steps it has left, starting again when it can't.
* **What actions do to objects** (`src/effects.rs`). After a key press, each object that changed is looked for again up to 8 cells away; if it reappears whole, that key moves objects of that color by that offset. A color two or more keys move, each always the same way, is the *avatar*.
* **What a win looked like.** At the step that completes a level, Sigma notes the colors the avatar moved onto, or the color it clicked. In later levels those are goal colors: keys predicted to bring the avatar nearer the nearest goal-colored object are tried first, frontier states nearer one are preferred, and clicks on goal-colored objects come first.
* **Never two resets in a row.** A `RESET` with no action since the last one restarts the whole game and loses every level completed, so Sigma does something else instead.
* **Hidden state.** If every reachable state has been tried without winning, the screen can't be all there is, so states are told apart by the last action that led to them too (then the last two, then three).

## Running

```sh
pip install arc-agi            # Python ≥ 3.12: the ARC Prize Foundation's games and scorer
cargo build -p sigma-arc --release
python crates/sigma-arc/driver/run_arc.py --agent target/release/sigma-arc --budget 2000 --json results.json
```

The first run downloads the public games into `environment_files/` (with an anonymous key unless `ARC_API_KEY` is set; a registered key unlocks more games); add `--offline` afterwards. Games run locally at a few thousand actions per second, scored by the toolkit's own scorecard. `SIGMA_ARC_LOG=1` prints what Sigma knows every 250 actions. The driver never looks inside a game; neither does Sigma.

## Results

25 public games, 2,000 actions per game, December 2026:

| game | levels | score % | Sigma's actions vs people's, per level completed |
|---|---|---|---|
| ar25 | 2/8 | 0.50 | 231 vs 32, 176 vs 50 |
| bp35 | 1/9 | 0.04 | 165 vs 21 |
| cd82 | 1/6 | 0.07 | 463 vs 55 |
| cn04 | 0/6 | 0 | |
| dc22 | 0/6 | 0 | |
| ft09 | 1/6 | 0.02 | 701 vs 43 |
| g50t | 0/7 | 0 | |
| ka59 | 0/7 | 0 | |
| lf52 | 1/10 | 1.82 | 21 vs 32 |
| lp85 | 1/8 | 2.78 | 8 vs 17 |
| ls20 | 1/7 | 0.03 | 248 vs 22 |
| m0r0 | 0/6 | 0 | |
| r11l | 1/6 | 0.00 | 753 vs 22 |
| re86 | 0/8 | 0 | |
| s5i5 | 1/8 | 0.00 | 855 vs 20 |
| sb26 | 0/8 | 0 | |
| sc25 | 2/6 | 0.88 | 84 vs 36, 509 vs 6 |
| sk48 | 0/8 | 0 | |
| sp80 | 1/6 | 0.01 | 925 vs 39 |
| su15 | 1/9 | 0.00 | 572 vs 22 |
| tn36 | 1/7 | 3.57 | 10 vs 32 |
| tr87 | 0/6 | 0 | |
| tu93 | 2/9 | 2.85 | 296 vs 19, 20 vs 16 |
| vc33 | 2/7 | 0.17 | 33 vs 7, 417 vs 18 |
| wa30 | 0/9 | 0 | |
| **total** | **19/183** | **0.51** | |

Steering by what won before is what took tu93's second level from 37 actions to 20 (people take 16) and found ar25's second level. For comparison, random play completes 3 levels (0.01%). With 10,000 actions per game Sigma completes 23 levels and scores 0.52%: extra levels come at hundreds of actions each.

Before Sigma's engine decided what to try and its planner found the way (a loop over the options and a breadth-first search of the player's own), the same games gave 20 levels and 0.51%. The benchmark is sensitive to small changes at 2,000 actions: that earlier player with ties between equally promising actions broken the other way completes 19 levels and scores 0.80%. The engine in the loop takes about 7 seconds a game (some 3 ms an action, game included).

## What is missing

Exploring every state finds the first level of many games, but people finish a level in tens of actions because they guess what the game wants. Sigma does not yet:

* **Guess a goal.** It has no idea of what winning looks like (fill a pattern, reach a marked place, match two shapes), so it searches blind. This is where almost all of the gap to people is.
* **Carry richer rules between levels.** It now knows which key moves the avatar which way and which colors a win involved, but not other effects (this click recolors its object, pushing a box moves it), and a goal guessed from one win is often wrong or incomplete.
* **Model objects.** States are whole frames; a game where a sprite walks over a large board has more frames than Sigma can try, though the rule ("up moves the blue square up unless a wall is there") is one fact.
