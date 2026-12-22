"""Experiment 1: strong-play games (shipped model, time-limited search,
exact endgame) + exact-solvability and solvedness analysis per position.

Runs 64 balanced games (32 canonical openings x both colours) at a small
per-move time limit (0.25s) in parallel workers. For every visited position it
records the shipped search's completed depth/time, and runs a dedicated exact
win/loss solver with a fixed node budget to measure exact solvability cost.

Usage:
  NUMBA_NUM_THREADS=1 .venv/bin/python exp1_strong_games.py \
      --time-limit 0.25 --games 64 --workers 8 --out results/exp1_strong_025

Writes <out>.npz with per-ply arrays and <out>_summary.json.
"""
from __future__ import annotations

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SNAP))

import ai
import pawnrace as pr
import probe_lib as pl
import exact_lib as ex

MODEL_PATH = SNAP / "ai_model.json"
MAX_PLIES = 128
EX_BUDGET = 2_000_000
EX_TT_SIZE = 1 << 20


def _reset_backend(be):
    be.tt_keys.fill(0)
    be.tt_flags.fill(0)
    be.tt_values.fill(0.0)
    be.tt_moves.fill(-1)
    be.hint_keys.fill(0)
    be.hint_moves.fill(-1)


def _play_one(model, backends, wi, bi, white_ai, time_limit, discount):
    for be in backends:
        _reset_backend(be)
    us = pr.RANK_2 & ~(1 << (8 + wi))
    them = pr.RANK_7 & ~(1 << (48 + bi))
    ep = 0
    turn_white = True
    out = {
        "us": [], "them": [], "ep": [], "turn_white": [],
        "moves": [], "dt_ms": [], "depth": [], "numba_kind": [],
    }
    winner_white = None
    ply_times = []
    for ply in range(MAX_PLIES):
        if not pr.has_legal_move(us, them, ep):
            winner_white = not turn_white
            break
        state = (us, them, ep)
        out["us"].append(us)
        out["them"].append(them)
        out["ep"].append(ep)
        out["turn_white"].append(1 if turn_white else 0)
        is_ai_turn = turn_white == (white_ai == 1)
        side_idx = 0 if turn_white else 1
        t0 = time.monotonic()
        if us.bit_count() + them.bit_count() <= ai.EXACT_ENDGAME_MAX_PAWNS:
            moves = pr.generate_moves(us, them, ep)
            mv = ai._choose_exact_endgame_move(us, them, ep, moves, rng=None)
            depth = -1
            kind = 2  # exact endgame
        elif is_ai_turn:
            # The game is model-vs-itself; use the backend of the side to move.
            be = backends[side_idx]
            mv = be.choose_move(
                us, them, ep,
                max_depth=None,
                time_limit=time_limit,
                stop_event=None,
            )
            depth = be.last_completed_depth
            kind = 1
        else:
            # same model controls both sides, still use side's own backend
            be = backends[side_idx]
            mv = be.choose_move(
                us, them, ep,
                max_depth=None,
                time_limit=time_limit,
                stop_event=None,
            )
            depth = be.last_completed_depth
            kind = 1
        dt = time.monotonic() - t0
        ply_times.append(dt)
        fb, tb, fl = mv
        out["moves"].append((fb, tb, fl))
        out["dt_ms"].append(dt * 1000.0)
        out["depth"].append(depth)
        out["numba_kind"].append(kind)
        if tb & pr.RANK_8:
            winner_white = turn_white
            break
        us, them, ep = pr.make_child(us, them, ep, mv)
        if not pr.has_legal_move(us, them, ep):
            winner_white = turn_white
            break
        turn_white = not turn_white
    return out, winner_white, ply_times


def _analyze_position(state, tt, exact_budget=EX_BUDGET):
    us, them, ep = state
    tt[4].fill(0)  # clear flags only; other arrays are gated by flag
    t0 = time.monotonic()
    res, used = ex.exact_win(state, tt=tt, node_budget=exact_budget)
    dt = time.monotonic() - t0
    unst = ai._unstoppable_win_plies(us, them)
    return {
        "pawns": us.bit_count() + them.bit_count(),
        "bound": ex.remaining_bound(us, them),
        "unst": unst,
        "exact_res": res,
        "exact_nodes": used,
        "exact_ms": dt * 1000.0,
    }


def _worker(args):
    chunk, time_limit, discount = args
    lm = pl.LoadedModel(MODEL_PATH)
    model = lm.model
    backends = [
        ai.NumbaPlayBackend(model, discount=discount),
        ai.NumbaPlayBackend(model, discount=discount),
    ]
    # warm up exact solver
    ex.exact_win(pl.initial_state(0, 0), node_budget=100)
    ex_tt = ex.alloc_exact_tt(EX_TT_SIZE)
    records = []
    for wi, bi, white_ai in chunk:
        t0 = time.monotonic()
        game, winner_white, ply_times = _play_one(
            model, backends, wi, bi, white_ai, time_limit, discount
        )
        game_ms = (time.monotonic() - t0) * 1000.0
        n = len(game["us"])
        pos_analysis = []
        for ply in range(n):
            st = (game["us"][ply], game["them"][ply], game["ep"][ply])
            a = _analyze_position(st, ex_tt)
            pos_analysis.append(a)
        records.append({
            "wi": wi, "bi": bi, "white_ai": white_ai,
            "winner_white": winner_white, "n_plies": n,
            "game_ms": game_ms, "ply_times_ms": ply_times,
            "game": game, "analysis": pos_analysis,
        })
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=0.25)
    ap.add_argument("--games", type=int, default=64, choices=(64, 128))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "exp1_strong_025")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    openings = pl.opening_list(args.games)
    chunks = [openings[i::args.workers] for i in range(args.workers)]
    tasks = [(c, args.time_limit, 0.98) for c in chunks if c]
    t0 = time.monotonic()
    all_games = []
    if args.workers == 1:
        for task in tasks:
            all_games.extend(_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for recs in pool.map(_worker, tasks):
                all_games.extend(recs)
    wall = time.monotonic() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Flatten per-position arrays up to MAX_PLIES
    n = len(all_games)
    us_arr = np.zeros((n, MAX_PLIES), dtype=np.uint64)
    them_arr = np.zeros((n, MAX_PLIES), dtype=np.uint64)
    ep_arr = np.zeros((n, MAX_PLIES), dtype=np.uint64)
    turn_arr = np.zeros((n, MAX_PLIES), dtype=np.int8)
    move_arr = np.zeros((n, MAX_PLIES, 3), dtype=np.uint64)
    dt_arr = np.zeros((n, MAX_PLIES), dtype=np.float64)
    depth_arr = np.zeros((n, MAX_PLIES), dtype=np.int64)
    kind_arr = np.zeros((n, MAX_PLIES), dtype=np.int8)
    exact_res_arr = np.full((n, MAX_PLIES), -2, dtype=np.int8)
    exact_nodes_arr = np.zeros((n, MAX_PLIES), dtype=np.int64)
    exact_ms_arr = np.zeros((n, MAX_PLIES), dtype=np.float64)
    pawns_arr = np.zeros((n, MAX_PLIES), dtype=np.int64)
    bound_arr = np.zeros((n, MAX_PLIES), dtype=np.int64)
    unst_arr = np.zeros((n, MAX_PLIES), dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    winners_white = np.full(n, -1, dtype=np.int8)
    opening_w = np.zeros(n, dtype=np.int64)
    opening_b = np.zeros(n, dtype=np.int64)
    opening_turn = np.zeros(n, dtype=np.int8)
    for i, rec in enumerate(all_games):
        count = rec["n_plies"]
        counts[i] = count
        winners_white[i] = 1 if rec["winner_white"] else (0 if rec["winner_white"] is not None else -1)
        opening_w[i] = rec["wi"]
        opening_b[i] = rec["bi"]
        opening_turn[i] = rec["white_ai"]
        g = rec["game"]
        for ply in range(count):
            us_arr[i, ply] = g["us"][ply]
            them_arr[i, ply] = g["them"][ply]
            ep_arr[i, ply] = g["ep"][ply]
            turn_arr[i, ply] = g["turn_white"][ply]
            move_arr[i, ply] = g["moves"][ply]
            dt_arr[i, ply] = g["dt_ms"][ply]
            depth_arr[i, ply] = g["depth"][ply]
            kind_arr[i, ply] = g["numba_kind"][ply]
            a = rec["analysis"][ply]
            exact_res_arr[i, ply] = a["exact_res"]
            exact_nodes_arr[i, ply] = a["exact_nodes"]
            exact_ms_arr[i, ply] = a["exact_ms"]
            pawns_arr[i, ply] = a["pawns"]
            bound_arr[i, ply] = a["bound"]
            unst_arr[i, ply] = a["unst"]

    np.savez_compressed(
        args.out.with_suffix(".npz"),
        us=us_arr, them=them_arr, ep=ep_arr, turn=turn_arr, moves=move_arr,
        dt_ms=dt_arr, depth=depth_arr, kind=kind_arr,
        exact_res=exact_res_arr, exact_nodes=exact_nodes_arr,
        exact_ms=exact_ms_arr, pawns=pawns_arr, bound=bound_arr,
        unst=unst_arr, counts=counts, winners_white=winners_white,
        opening_w=opening_w, opening_b=opening_b, opening_turn=opening_turn,
        time_limit=np.array([args.time_limit]),
    )

    # Summary statistics over positions (all plies, and aggregate per game)
    total_plies = int(counts.sum())
    valid = np.arange(MAX_PLIES)[None, :] < counts[:, None]
    stats = {}
    stats["wall_seconds"] = wall
    stats["games"] = n
    stats["time_limit"] = args.time_limit
    stats["total_plies"] = total_plies
    stats["mean_game_plies"] = float(counts.mean())
    stats["game_plies_median"] = float(np.median(counts))
    stats["solved_fraction"] = float((exact_res_arr[valid] >= 0).mean())
    for budget in (5_000, 20_000, 50_000, 200_000, 500_000, 2_000_000):
        solved = (exact_res_arr >= 0) & (exact_nodes_arr <= budget)
        stats[f"solved_frac_{budget}"] = float(solved[valid].mean())
        stats[f"games_all_solved_{budget}"] = int(
            sum(bool(solved[i, :counts[i]].all()) for i in range(n))
        )
        # first ply from which every remaining position is solvable within budget
        firsts = []
        for i in range(n):
            c = int(counts[i])
            row = solved[i, :c]
            # last unsolved position
            unsolved_idx = np.where(~row)[0]
            first = 0 if len(unsolved_idx) == 0 else int(unsolved_idx[-1] + 1)
            if first < c:
                firsts.append((first, c))
        stats[f"mean_first_all_solved_ply_{budget}"] = (
            float(np.mean([f for f, _ in firsts])) if firsts else None
        )
        stats[f"post_decision_fraction_{budget}"] = (
            float(sum(c - f for f, c in firsts) / total_plies) if firsts else 0.0
        )
        stats[f"games_with_all_solved_{budget}"] = len(firsts)
    stats["mean_move_ms"] = float(dt_arr[valid].mean())
    stats["median_move_ms"] = float(np.median(dt_arr[valid]))
    stats["mean_depth"] = float(depth_arr[valid].mean())
    stats["max_depth"] = int(depth_arr[valid].max())
    # by-ply aggregates
    by_ply = {}
    for ply in range(int(counts.max())):
        m = valid[:, ply]
        if not m.any():
            continue
        er = exact_res_arr[m, ply]
        en = exact_nodes_arr[m, ply]
        by_ply[str(ply)] = {
            "count": int(m.sum()),
            "mean_pawns": float(pawns_arr[m, ply].mean()),
            "mean_bound": float(bound_arr[m, ply].mean()),
            "mean_depth": float(depth_arr[m, ply].mean()),
            "mean_ms": float(dt_arr[m, ply].mean()),
            "exact_solved_frac": float((er >= 0).mean()),
            "exact_solved_frac_20k": float(((er >= 0) & (en <= 20_000)).mean()),
            "exact_solved_frac_200k": float(((er >= 0) & (en <= 200_000)).mean()),
            "unst_frac": float((unst_arr[m, ply] > 0).mean()),
        }
    stats["by_ply"] = by_ply
    # exact solve outcome agreement with actual game winner (where solved)
    agree = 0
    total_solved = 0
    for i in range(n):
        c = int(counts[i])
        winner_white = int(winners_white[i])
        for ply in range(c):
            r = int(exact_res_arr[i, ply])
            if r < 0:
                continue
            turn_white = int(turn_arr[i, ply])
            pred_white_wins = bool(r == 1) == bool(turn_white)
            total_solved += 1
            agree += int(pred_white_wins == bool(winner_white))
    stats["exact_vs_actual_agree"] = agree
    stats["exact_vs_actual_total"] = total_solved
    stats["exact_vs_actual_frac"] = agree / total_solved if total_solved else None
    args.out.with_suffix("").with_name(args.out.name + "_summary.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in stats.items() if k != "by_ply"}, indent=2))


if __name__ == "__main__":
    main()
