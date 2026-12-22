"""Evaluate models at shipped play settings with Numba-accelerated search.

Settings: search_depth=6, win_delay_penalty=0.02, exact_endgame=True.
Balanced canonical openings (128 games = all 64 gap pairs x 2 colors).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
_SCALE = _REPO_ROOT / "research-findings" / "scale_2k"
for p in (str(_REPO_ROOT), str(_SCALE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import pawnrace as pr
import train
import train_1layer as t1

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_TT_SIZE = train._TT_SIZE

_gen_moves_nb = train._gen_moves_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_has_legal_move_nb = train._has_legal_move_nb
_fill_features_nb = train._fill_features_nb
_child_window_nb = train._child_window_nb
_mlp2_predict_buf_nb = train._mlp_predict_buf_nb
_mlp1_predict_buf_nb = t1._mlp1_predict_buf_nb
_search_fast_2l_nb = train._search_fast_nb
_search_fast_1l_nb = t1._search_fast_1l_nb


@njit
def _choose_move_shipped_nb(
    us,
    them,
    ep,
    search_depth,
    discount,
    is_2layer,
    W_h,
    b_h,
    W_h2,
    b_h2,
    W_o,
    b_o,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
    moves_stack,
    tmp_feats,
    scratch_h1,
):
    moves_buf = moves_stack[0]
    num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return _U64_0, _U64_0, _U64_0, False
    best_k = 0
    for depth in range(1, search_depth + 1):
        alpha = 0.0
        local_best = 0
        local_value = -1.0
        for k in range(num_moves):
            from_bit = moves_buf[k, 0]
            to_bit = moves_buf[k, 1]
            flags = moves_buf[k, 2]
            if to_bit & _RANK_8:
                value = 1.0
            else:
                c_us, c_them, c_ep = _apply_move_nb(
                    us, them, ep, from_bit, to_bit, flags
                )
                low, high = _child_window_nb(alpha, 1.0, discount)
                if is_2layer:
                    opp = _search_fast_2l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_h2, b_h2, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, 1, tmp_feats, scratch_h1,
                    )
                else:
                    opp = _search_fast_1l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, 1, tmp_feats,
                    )
                if opp == 0.0 and not _has_legal_move_nb(
                    c_us, c_them, c_ep
                ):
                    value = 1.0
                else:
                    if discount == 1.0:
                        value = 1.0 - opp
                    else:
                        value = (
                            0.5 * (1.0 - discount)
                            + discount * (1.0 - opp)
                        )
                    if value > _NEXTAFTER_1:
                        value = _NEXTAFTER_1
            if value > local_value:
                local_value = value
                local_best = k
            if value > alpha:
                alpha = value
            if alpha >= 1.0:
                break
        best_k = local_best
        if local_value >= 1.0:
            break
        if best_k != 0:
            for col in range(3):
                tmp = moves_buf[0, col]
                moves_buf[0, col] = moves_buf[best_k, col]
                moves_buf[best_k, col] = tmp
            best_k = 0
    return moves_buf[best_k, 0], moves_buf[best_k, 1], moves_buf[best_k, 2], True


def _load(path: Path) -> tuple[bool, dict[str, np.ndarray | float]]:
    model = ai.ValueNetwork.load(path)
    if isinstance(model, ai.ValueNetwork):
        return True, {
            "W_h": np.asarray(model.hidden_weights, dtype=np.float64),
            "b_h": np.asarray(model.hidden_bias, dtype=np.float64),
            "W_h2": np.asarray(model.hidden2_weights, dtype=np.float64),
            "b_h2": np.asarray(model.hidden2_bias, dtype=np.float64),
            "W_o": np.asarray(model.output_weights, dtype=np.float64),
            "b_o": float(model.output_bias),
        }
    return False, {
        "W_h": np.asarray(model.hidden_weights, dtype=np.float64),
        "b_h": np.asarray(model.hidden_bias, dtype=np.float64),
        "W_h2": np.zeros((1, 1), dtype=np.float64),
        "b_h2": np.zeros(1, dtype=np.float64),
        "W_o": np.asarray(model.output_weights, dtype=np.float64),
        "b_o": float(model.output_bias),
    }


def _openings(n_games: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    canon = ai.CANONICAL_GAP_PAIRS
    files = pr.FILES
    openings: list[tuple[int, int]] = []
    if n_games == 128:
        for wg, bg in canon:
            wi, bi = files.index(wg), files.index(bg)
            openings.append((wi, bi))
            openings.append((7 - wi, 7 - bi))
    elif n_games == 64:
        for wg, bg in canon:
            openings.append((files.index(wg), files.index(bg)))
    else:
        for i in range(n_games // 2):
            wg, bg = canon[i % len(canon)]
            wi, bi = files.index(wg), files.index(bg)
            if (i // len(canon)) % 2 == 1:
                wi, bi = 7 - wi, 7 - bi
            openings.append((wi, bi))
    wf: list[int] = []
    bf: list[int] = []
    aw: list[int] = []
    for wi, bi in openings:
        wf.extend((wi, wi))
        bf.extend((bi, bi))
        aw.extend((1, 0))
    return (
        np.asarray(wf, dtype=np.int64),
        np.asarray(bf, dtype=np.int64),
        np.asarray(aw, dtype=np.int8),
    )


def _play_worker(
    args: tuple[str, str, str, str, int, int, int, int],
) -> dict[str, object]:
    (
        a_name,
        a_path,
        b_name,
        b_path,
        depth,
        n_games,
        perturb_plies,
        perturb_seed,
    ) = args
    os.environ["NUMBA_NUM_THREADS"] = "1"
    if depth < 1:
        raise ValueError("depth must be a positive integer")
    if n_games < 2 or n_games % 2 != 0:
        raise ValueError("games must be a positive even integer")
    if perturb_plies < 0:
        raise ValueError("perturb_plies must be non-negative")
    a_2l, a = _load(Path(a_path))
    b_2l, b = _load(Path(b_path))
    for loaded in (a, b):
        if int(loaded["W_h"].shape[1]) != ai.FEATURE_DIM:
            raise ValueError("model input width must match FEATURE_DIM")
    penalty = 0.02
    discount = 1.0 - penalty
    t0 = time.monotonic()
    wf, bf, aw = _openings(n_games)
    tt_a = train._alloc_tt_pool(1, _TT_SIZE)
    tt_b = train._alloc_tt_pool(1, _TT_SIZE)
    stack_depth = depth + 3
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    tmp_feats = np.empty(ai.FEATURE_DIM, dtype=np.float64)
    hidden_max = max(int(a["W_h"].shape[0]), int(b["W_h"].shape[0]))
    scratch_h1 = np.empty(hidden_max, dtype=np.float64)
    a_wins = b_wins = draws = 0
    for g in range(n_games):
        for arr in tt_a:
            arr.fill(0)
        for arr in tt_b:
            arr.fill(0)
        us = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + int(wf[g])))
        them = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + int(bf[g])))
        ep = _U64_0
        turn_white = True
        winner_a = -1
        game_rng = random.Random(
            perturb_seed * 1000003 + (g // 2) * 7919 + 17
        )
        for ply in range(200):
            if not pr.has_legal_move(int(us), int(them), int(ep)):
                is_a_turn = turn_white == (aw[g] == 1)
                winner_a = 0 if is_a_turn else 1
                break
            is_a_turn = turn_white == (aw[g] == 1)
            if ply < perturb_plies:
                legal = pr.generate_moves(int(us), int(them), int(ep))
                mv = game_rng.choice(legal)
                fb, tb, fl = _U64(mv[0]), _U64(mv[1]), _U64(mv[2])
            elif (
                depth > 1
                and int(us).bit_count() + int(them).bit_count()
                <= ai.EXACT_ENDGAME_MAX_PAWNS
            ):
                state = (int(us), int(them), int(ep))
                ordered = ai._gen_ordered(*state)
                mv = ai._choose_exact_endgame_move(
                    *state, ordered, rng=None
                )
                fb, tb, fl = _U64(mv[0]), _U64(mv[1]), _U64(mv[2])
            else:
                if is_a_turn:
                    is2l = a_2l
                    m = a
                    tk, tf, tv, tm = tt_a[0][0], tt_a[1][0], tt_a[2][0], tt_a[3][0]
                else:
                    is2l = b_2l
                    m = b
                    tk, tf, tv, tm = tt_b[0][0], tt_b[1][0], tt_b[2][0], tt_b[3][0]
                fb, tb, fl, _ok = _choose_move_shipped_nb(
                    us, them, ep, depth, discount, is2l,
                    m["W_h"], m["b_h"], m["W_h2"], m["b_h2"],
                    m["W_o"], float(m["b_o"]),
                    tk, tf, tv, tm, moves_stack, tmp_feats, scratch_h1,
                )
            fb = _U64(fb)
            tb = _U64(tb)
            fl = _U64(fl)
            if tb & _RANK_8:
                winner_a = 1 if is_a_turn else 0
                break
            new_us, new_them, new_ep = _apply_move_nb(
                us, them, ep, fb, tb, fl
            )
            us = _U64(new_us)
            them = _U64(new_them)
            ep = _U64(new_ep)
            if not _has_legal_move_nb(us, them, ep):
                winner_a = 1 if is_a_turn else 0
                break
            turn_white = not turn_white
        if winner_a == 1:
            a_wins += 1
        elif winner_a == 0:
            b_wins += 1
        else:
            draws += 1
    dt = time.monotonic() - t0
    return {
        "a": a_name,
        "b": b_name,
        "depth": depth,
        "games": n_games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_pct": 100.0 * a_wins / max(1, a_wins + b_wins),
        "seconds": dt,
    }


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (100.0 * (center - half), 100.0 * (center + half))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", action="append", nargs=2, metavar=("NAME", "PATH"))
    ap.add_argument("--b", nargs=2, metavar=("NAME", "PATH"))
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--perturb-plies",
        type=int,
        default=0,
        help="random legal moves for the first N plies (seeded, balanced)",
    )
    ap.add_argument("--perturb-seed", type=int, default=1)
    args = ap.parse_args()
    if not args.a:
        ap.error("--a NAME PATH is required")
    if args.depth < 1:
        ap.error("--depth must be a positive integer")
    if args.games < 2 or args.games % 2 != 0:
        ap.error("--games must be a positive even integer")
    if args.perturb_plies < 0:
        ap.error("--perturb-plies must be non-negative")
    b_name, b_path = args.b or (
        "shipped", str(_REPO_ROOT / "ai_model.json")
    )
    tasks = [
        (
            name,
            path,
            b_name,
            b_path,
            args.depth,
            args.games,
            args.perturb_plies,
            args.perturb_seed,
        )
        for name, path in args.a
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_play_worker, tasks):
            lo, hi = _wilson_ci(int(res["a_wins"]), int(res["games"]))
            res["ci95_lo"] = lo
            res["ci95_hi"] = hi
            results.append(res)
            print(
                f"d{res['depth']} p={0.02:.2f} exact {res['a']} vs {res['b']} "
                f"({res['games']}g): {res['a_wins']}-{res['b_wins']} "
                f"({res['a_win_pct']:.1f}%, CI [{lo:.1f}, {hi:.1f}]) "
                f"[{res['seconds']:.1f}s]",
                flush=True,
            )
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
