#!/usr/bin/env python3
"""Runs Sigma (the `sigma-arc` binary) on ARC-AGI-3 games and prints the official score.

The games and the scorer are the ARC Prize Foundation's own (`pip install arc-agi`). This
script only passes frames to Sigma and Sigma's actions back; it never looks inside a game.

    python run_arc.py --agent ../../../target/release/sigma-arc            # every public game
    python run_arc.py --agent ... --games ls20 ft09 --budget 2000

The first run downloads the public games into --env-dir (an anonymous API key is used unless
ARC_API_KEY is set); later runs can pass --offline.
"""

import argparse
import json
import subprocess
import sys
import time

import arc_agi
from arc_agi import OperationMode
from arcengine import GameAction, GameState


def frame_of(obs):
    last = obs.frame[-1]
    h = len(last)
    w = len(last[0]) if h else 0
    flat = [int(c) for row in last for c in row]
    return w, h, flat


def message(game_id, obs):
    w, h, flat = frame_of(obs)
    return {
        "game": game_id,
        "state": obs.state.name,
        "levels_completed": int(obs.levels_completed),
        "win_levels": int(obs.win_levels),
        "available_actions": [int(a) for a in obs.available_actions],
        "width": w,
        "height": h,
        "frame": flat,
    }


def play(arc, agent, game_id, budget, verbose):
    env = arc.make(game_id)
    if env is None:
        print(f"{game_id}: could not start", file=sys.stderr)
        return None
    obs = env.reset()
    actions = 0
    started = time.time()
    while actions < budget:
        agent.stdin.write(json.dumps(message(game_id, obs)) + "\n")
        agent.stdin.flush()
        reply = agent.stdout.readline()
        if not reply:
            raise RuntimeError("sigma-arc stopped")
        out = json.loads(reply)
        a = out["action"]
        actions += 1
        if a == 0:
            new = env.reset()
        else:
            data = {"x": out["x"], "y": out["y"]} if a == 6 else {}
            new = env.step(GameAction.from_id(a), data=data)
        if new is not None:
            obs = new
        if obs.state == GameState.WIN:
            break
        if verbose and actions % 500 == 0:
            print(f"  {game_id}: {actions} actions, {obs.levels_completed}/{obs.win_levels} levels", file=sys.stderr)
    return {
        "game": game_id,
        "levels": int(obs.levels_completed),
        "win_levels": int(obs.win_levels),
        "actions": actions,
        "won": obs.state == GameState.WIN,
        "seconds": round(time.time() - started, 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", required=True, help="path to the sigma-arc binary")
    p.add_argument("--games", nargs="*", help="game ids or prefixes (default: every game available)")
    p.add_argument("--budget", type=int, default=5000, help="actions per game, resets included")
    p.add_argument("--env-dir", default="environment_files")
    p.add_argument("--offline", action="store_true", help="use only games already downloaded")
    p.add_argument("--json", help="write the results and scorecard here")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    mode = OperationMode.OFFLINE if args.offline else OperationMode.NORMAL
    arc = arc_agi.Arcade(operation_mode=mode, environments_dir=args.env_dir)
    ids = sorted(e.game_id for e in arc.get_environments())
    if args.games:
        ids = [g for g in ids if any(g.startswith(x) for x in args.games)]

    agent = subprocess.Popen([args.agent], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    results = []
    for g in ids:
        r = play(arc, agent, g, args.budget, args.verbose)
        if r:
            results.append(r)
            print(f"{g}: {r['levels']}/{r['win_levels']} levels in {r['actions']} actions ({r['seconds']}s)", flush=True)
    agent.stdin.close()
    agent.wait()

    card = arc.get_scorecard()
    data = json.loads(card.model_dump_json()) if hasattr(card, "model_dump_json") else {}
    per_game = {}
    for env in data.get("environments", []):
        for run in env.get("runs", []):
            per_game[env["id"]] = run.get("score", 0.0)
    total_levels = sum(r["levels"] for r in results)
    all_levels = sum(r["win_levels"] for r in results)
    print()
    print(f"{'game':<16}{'levels':>9}{'actions':>9}{'score':>9}")
    for r in results:
        print(f"{r['game']:<16}{r['levels']:>5}/{r['win_levels']:<3}{r['actions']:>9}{per_game.get(r['game'], 0.0):>9.2f}")
    print(f"levels completed: {total_levels}/{all_levels}")
    print(f"ARC-AGI-3 score (RHAE, scorer's own): {data.get('score', 0.0):.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"results": results, "scorecard": data}, f, indent=1)


if __name__ == "__main__":
    main()
