"""Experiment 4: exact-solver augmented fixed-depth-6 play vs baseline
(shipped evaluation settings: depth 6, win_delay_penalty=0.02, exact endgame).

Policy:
  baseline: eval_shipped fixed-depth-6 Numba search (with exact endgame <=4).
  solved  : before searching, attempt a dedicated exact W/L solve from ply
            >= min_ply with node budget `ex_budget` (persistent per-game TT).
            If solved for the side to move, play the exact move (with
            `use_losing` controlling whether losing positions also use the
            solver's first move; otherwise fall back to baseline d6 search).

Usage:
  NUMBA_NUM_THREADS=1 .venv/bin/python exp4_search_eval.py --games 128 \
      --a-mode solved --b-mode baseline --ex-budget 20000 --min-ply 8 \
      --workers 8 --out results/exp4_solved_vs_base_128
"""
from __future__ import annotations

import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import json
import math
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
import train
import exact_lib as ex
import eval_shipped_snap as es

_U64 = np.uint64
_U64_0 = _U64(0)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)


def _reset_tt(tt):
    tt[0].fill(0)
    tt[1].fill(0)
    tt[2].fill(0.0)
    tt[3].fill(-1)


def _play_chunk(args):
    (model_a_path, model_b_path, a_mode, b_mode, depth, n_games,
     game_indices, ex_budget, min_ply, use_losing) = args
    a_2l, a = es._load(Path(model_a_path))
    b_2l, b = es._load(Path(model_b_path))
    wf_all, bf_all, aw_all = es._openings(n_games)
    discount = 0.98
    tt_a = train._alloc_tt_pool(1, es._TT_SIZE)
    tt_b = train._alloc_tt_pool(1, es._TT_SIZE)
    stack_depth = depth + 3
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    tmp_feats = np.empty(ai.FEATURE_DIM, dtype=np.float64)
    hidden_max = max(int(a["W_h"].shape[0]), int(b["W_h"].shape[0]))
    scratch_h1 = np.empty(hidden_max, dtype=np.float64)
    ex_tt_a = ex.alloc_dist_tt(1 << 20)[:6]  # placeholder unused
    # Use the standard exact TT (hash, us, them, ep, flag, move)
    ex_tt_a = ex.alloc_exact_tt(1 << 20)
    ex_tt_b = ex.alloc_exact_tt(1 << 20)
    stats = {
        "a_wins": 0, "b_wins": 0, "draws": 0,
        "a_moves": 0, "b_moves": 0,
        "a_exact_attempts": 0, "a_exact_solved": 0,
        "a_exact_win_moves": 0, "a_exact_loss_moves": 0,
        "b_exact_attempts": 0, "b_exact_solved": 0,
        "b_exact_win_moves": 0, "b_exact_loss_moves": 0,
    }
    t0 = time.monotonic()
    for g in game_indices:
        _reset_tt(tt_a)
        _reset_tt(tt_b)
        ex_tt_a[4].fill(0)
        ex_tt_b[4].fill(0)
        us = _U64(pr.RANK_2) & ~(_U64(1) << _U64(8 + int(wf_all[g])))
        them = _U64(pr.RANK_7) & ~(_U64(1) << _U64(48 + int(bf_all[g])))
        ep = _U64_0
        turn_white = True
        winner_a = -1
        for ply in range(200):
            if not pr.has_legal_move(int(us), int(them), int(ep)):
                is_a_turn = turn_white == (aw_all[g] == 1)
                winner_a = 0 if is_a_turn else 1
                break
            is_a_turn = turn_white == (aw_all[g] == 1)
            a_turn = is_a_turn
            mode = a_mode if a_turn else b_mode
            if a_turn:
                stats["a_moves"] += 1
            else:
                stats["b_moves"] += 1
            state = (int(us), int(them), int(ep))
            pawns = state[0].bit_count() + state[1].bit_count()
            chosen = None
            if depth > 1 and pawns <= ai.EXACT_ENDGAME_MAX_PAWNS:
                ordered = ai._gen_ordered(*state)
                chosen = ai._choose_exact_endgame_move(*state, ordered, rng=None)
            else:
                if mode == "solved" and ply >= min_ply:
                    ex_tt = ex_tt_a if a_turn else ex_tt_b
                    if a_turn:
                        stats["a_exact_attempts"] += 1
                    else:
                        stats["b_exact_attempts"] += 1
                    res, used, mv = ex.exact_win_with_move(
                        state, tt=ex_tt, node_budget=ex_budget
                    )
                    if res >= 0:
                        if a_turn:
                            stats["a_exact_solved"] += 1
                        else:
                            stats["b_exact_solved"] += 1
                        if mv is not None and (res == 1 or use_losing):
                            chosen = mv
                            if a_turn:
                                if res == 1:
                                    stats["a_exact_win_moves"] += 1
                                else:
                                    stats["a_exact_loss_moves"] += 1
                            else:
                                if res == 1:
                                    stats["b_exact_win_moves"] += 1
                                else:
                                    stats["b_exact_loss_moves"] += 1
                if chosen is None:
                    if a_turn:
                        is2l = a_2l
                        m = a
                        tk, tf, tv, tm = tt_a[0][0], tt_a[1][0], tt_a[2][0], tt_a[3][0]
                    else:
                        is2l = b_2l
                        m = b
                        tk, tf, tv, tm = tt_b[0][0], tt_b[1][0], tt_b[2][0], tt_b[3][0]
                    fb, tb, fl, _ok = es._choose_move_shipped_nb(
                        us, them, ep, depth, discount, is2l,
                        m["W_h"], m["b_h"], m["W_h2"], m["b_h2"],
                        m["W_o"], float(m["b_o"]),
                        tk, tf, tv, tm, moves_stack, tmp_feats, scratch_h1,
                    )
                    chosen = (int(fb), int(tb), int(fl))
            fb, tb, fl = chosen
            fb = _U64(fb); tb = _U64(tb); fl = _U64(fl)
            if tb & _RANK_8:
                winner_a = 1 if a_turn else 0
                break
            new_us, new_them, new_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
            us = _U64(new_us); them = _U64(new_them); ep = _U64(new_ep)
            if not train._has_legal_move_nb(us, them, ep):
                winner_a = 1 if a_turn else 0
                break
            turn_white = not turn_white
        if winner_a == 1:
            stats["a_wins"] += 1
        elif winner_a == 0:
            stats["b_wins"] += 1
        else:
            stats["draws"] += 1
    stats["seconds"] = time.monotonic() - t0
    stats["games"] = len(game_indices)
    return stats


def _wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return (100 * (c - h), 100 * (c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=128, choices=(64, 128, 256))
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--a-mode", choices=("baseline", "solved"), default="solved")
    ap.add_argument("--b-mode", choices=("baseline", "solved"), default="baseline")
    ap.add_argument("--model-a", type=str, default=str(SNAP / "ai_model.json"))
    ap.add_argument("--model-b", type=str, default=str(SNAP / "ai_model.json"))
    ap.add_argument("--ex-budget", type=int, default=20_000)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--use-losing", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "exp4_search_eval")
    args = ap.parse_args()

    # Build balanced games list (repeat _openings if games=256)
    if args.games == 128:
        idx = list(range(128))
    elif args.games == 64:
        idx = list(range(64))
    else:
        idx = list(range(256))
    # chunks of 16 contiguous games (4 complete gap-pair x mirror x colour blocks)
    chunk_size = 16
    chunks = [idx[i:i + chunk_size] for i in range(0, len(idx), chunk_size)]
    tasks = [
        (args.model_a, args.model_b, args.a_mode, args.b_mode, args.depth,
         args.games, c, args.ex_budget, args.min_ply, args.use_losing)
        for c in chunks
    ]
    t0 = time.monotonic()
    totals = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for st in pool.map(_play_chunk, tasks):
            for k, v in st.items():
                if k == "seconds":
                    continue
                totals[k] = totals.get(k, 0) + v
    wall = time.monotonic() - t0
    n_dec = totals["a_wins"] + totals["b_wins"]
    pct = 100.0 * totals["a_wins"] / max(1, n_dec)
    lo, hi = _wilson(totals["a_wins"], n_dec)
    res = {
        "args": vars(args) | {"out": str(args.out)},
        "total_wall_seconds": wall,
        "totals": totals,
        "a_win_pct": pct,
        "ci95": [lo, hi],
        "mean_moves": (totals["a_moves"] + totals["b_moves"]) / args.games,
        "a_solved_frac": totals["a_exact_solved"] / max(1, totals["a_exact_attempts"]),
        "b_solved_frac": totals["b_exact_solved"] / max(1, totals["b_exact_attempts"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
