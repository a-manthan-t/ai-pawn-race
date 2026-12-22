"""Capture model-vs-model self-play positions for feature research.

Read-only study: imports project modules without modifying them. Writes only
inside research-findings/features_v4/. Based on
research-findings/scale_2k/train_1layer.py::_simulate_one_1l, extended to record
normalised bitboard states and raw final outcomes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "research-findings" / "scale_2k"))

import ai
import pawnrace as pr
import train
import train_1layer as t1

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_msb64 = train._msb64
_apply_move_nb = train._apply_move_nb
_gen_moves_nb = train._gen_moves_nb
_gen_ordered_nb = train._gen_ordered_nb
_has_legal_move_nb = train._has_legal_move_nb
_fill_features_nb = train._fill_features_nb
_mlp1_predict_buf_nb = t1._mlp1_predict_buf_nb
_search_fast_1l_nb = t1._search_fast_1l_nb
_child_window_nb = train._child_window_nb
_splitmix64 = train._splitmix64
_rand_float = train._rand_float


@njit
def _simulate_capture_nb(
    seed,
    white_file,
    black_file,
    epsilon,
    temperature,
    search_depth,
    max_plies,
    random_plies,
    W_h,
    b_h,
    W_o,
    b_o,
    us_out,
    them_out,
    ep_out,
    move_out,
    feature_out,
    values_out,
    game_index,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
):
    white = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_file))
    black = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_file))
    us = white
    them = black
    ep = _U64_0
    turn_white = True
    winner_code = -1
    count = 0
    moves_buf = np.empty((64, 3), dtype=np.uint64)
    best_idx = np.empty(64, dtype=np.int64)
    move_scores = np.empty(64, dtype=np.float64)
    tmp_feats = np.empty(77, dtype=np.float64)
    stack_depth = search_depth + 2 if search_depth > 1 else 2
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    discount = 1.0
    half_gap = 0.0
    is_undisc = True
    for ply in range(max_plies):
        if search_depth == 1:
            num_moves = _gen_moves_nb(us, them, ep, moves_buf)
        else:
            num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
        if num_moves == 0:
            winner_code = 0 if turn_white else 1
            break
        us_out[game_index, ply] = us
        them_out[game_index, ply] = them
        ep_out[game_index, ply] = ep
        _fill_features_nb(us, them, ep, feature_out[game_index, ply])
        values_out[game_index, ply] = _mlp1_predict_buf_nb(
            feature_out[game_index, ply], W_h, b_h, W_o, b_o
        )
        count = ply + 1
        chosen = np.int64(-1)
        use_softmax = temperature > 0.0
        if ply < random_plies:
            seed, z = _splitmix64(seed)
            chosen = np.int64(z % _U64(num_moves))
        elif not use_softmax and epsilon > 0.0:
            seed, z = _splitmix64(seed)
            if _rand_float(z) < epsilon:
                seed, z = _splitmix64(seed)
                chosen = np.int64(z % _U64(num_moves))
        if chosen < np.int64(0):
            best_score = -1.0
            tie_count = 0
            promo_found = False
            for k in range(num_moves):
                from_bit = moves_buf[k, 0]
                to_bit = moves_buf[k, 1]
                flags = moves_buf[k, 2]
                if to_bit & _RANK_8:
                    score = 1.0
                    promo_found = True
                elif search_depth == 1:
                    c_us, c_them, c_ep = _apply_move_nb(
                        us, them, ep, from_bit, to_bit, flags
                    )
                    if not _has_legal_move_nb(c_us, c_them, c_ep):
                        score = 1.0
                    else:
                        _fill_features_nb(c_us, c_them, c_ep, tmp_feats)
                        value = _mlp1_predict_buf_nb(
                            tmp_feats, W_h, b_h, W_o, b_o
                        )
                        score = 1.0 - value
                else:
                    c_us, c_them, c_ep = _apply_move_nb(
                        us, them, ep, from_bit, to_bit, flags
                    )
                    if use_softmax:
                        low, high = 0.0, 1.0
                    else:
                        tie_alpha = best_score - 1e-12
                        if tie_alpha < 0.0:
                            tie_alpha = 0.0
                        low, high = _child_window_nb(tie_alpha, 1.0, discount)
                    opponent = _search_fast_1l_nb(
                        c_us, c_them, c_ep, search_depth - 1, low, high,
                        discount, W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, 0, tmp_feats,
                    )
                    if opponent == 0.0 and not _has_legal_move_nb(
                        c_us, c_them, c_ep
                    ):
                        score = 1.0
                    else:
                        score = 1.0 - opponent
                move_scores[k] = score
                if score > best_score:
                    best_score = score
                    best_idx[0] = k
                    tie_count = 1
                elif score == best_score:
                    best_idx[tie_count] = k
                    tie_count += 1
            if use_softmax and not promo_found and best_score < 1.0:
                eff_tau = (
                    temperature if ply < 10 else max(
                        min(0.015, temperature), temperature * 0.4
                    )
                )
                total_w = 0.0
                for k in range(num_moves):
                    w = math.exp((move_scores[k] - best_score) / eff_tau)
                    move_scores[k] = w
                    total_w += w
                seed, z = _splitmix64(seed)
                target = _rand_float(z) * total_w
                acc = 0.0
                chosen = np.int64(num_moves - 1)
                for k in range(num_moves):
                    acc += move_scores[k]
                    if acc >= target:
                        chosen = np.int64(k)
                        break
            else:
                seed, z = _splitmix64(seed)
                chosen = best_idx[np.int64(z % _U64(tie_count))]
        from_bit = moves_buf[chosen, 0]
        to_bit = moves_buf[chosen, 1]
        flags = moves_buf[chosen, 2]
        move_out[game_index, ply, 0] = from_bit
        move_out[game_index, ply, 1] = to_bit
        move_out[game_index, ply, 2] = flags
        if to_bit & _RANK_8:
            winner_code = 1 if turn_white else 0
            break
        us, them, ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
        if not _has_legal_move_nb(us, them, ep):
            winner_code = 1 if turn_white else 0
            break
        turn_white = not turn_white
    return count, winner_code


@njit(parallel=True)
def _simulate_capture_parallel_nb(
    seeds,
    white_files,
    black_files,
    epsilon,
    temperature,
    search_depth,
    max_plies,
    random_plies,
    W_h,
    b_h,
    W_o,
    b_o,
    us_out,
    them_out,
    ep_out,
    move_out,
    feature_out,
    values_out,
    counts,
    winners,
    tt_keys_pool,
    tt_flags_pool,
    tt_values_pool,
    tt_moves_pool,
):
    n_threads = tt_keys_pool.shape[0]
    game_count = seeds.shape[0]
    for tid in prange(n_threads):
        tk = tt_keys_pool[tid]
        tf = tt_flags_pool[tid]
        tv = tt_values_pool[tid]
        tm = tt_moves_pool[tid]
        for game_index in range(tid, game_count, n_threads):
            count, winner = _simulate_capture_nb(
                seeds[game_index], white_files[game_index],
                black_files[game_index], epsilon, temperature,
                search_depth, max_plies, random_plies,
                W_h, b_h, W_o, b_o,
                us_out, them_out, ep_out, move_out, feature_out, values_out,
                game_index, tk, tf, tv, tm,
            )
            counts[game_index] = count
            winners[game_index] = winner


def balanced_openings(n_games: int, seed: int) -> tuple[list[int], list[int], list[int]]:
    import random
    rng = random.Random(seed)
    pairs = ai.CANONICAL_GAP_PAIRS
    files = pr.FILES
    wf, bf, seeds = [], [], []
    for i in range(n_games):
        wg, bg = pairs[i % len(pairs)]
        if (i // len(pairs)) % 2 == 1 or rng.random() < 0.5:
            wg = files[7 - files.index(wg)]
            bg = files[7 - files.index(bg)]
        wf.append(files.index(wg))
        bf.append(files.index(bg))
        seeds.append(rng.getrandbits(64))
    return wf, bf, seeds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--random-plies", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model = ai.ValueNetwork.load(_ROOT / "ai_model.json")
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)

    wf, bf, seeds = balanced_openings(args.games, args.seed)
    max_plies = 128
    n = args.games
    us_out = np.zeros((n, max_plies), dtype=np.uint64)
    them_out = np.zeros((n, max_plies), dtype=np.uint64)
    ep_out = np.zeros((n, max_plies), dtype=np.uint64)
    move_out = np.zeros((n, max_plies, 3), dtype=np.uint64)
    feature_out = np.zeros((n, max_plies, 77), dtype=np.float64)
    values_out = np.zeros((n, max_plies), dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)
    winners = np.zeros(n, dtype=np.int8)
    tt_pool = train._alloc_tt_pool(args.threads, 1 << 19 if args.depth > 1 else 1)

    t0 = time.time()
    _simulate_capture_parallel_nb(
        np.asarray(seeds, dtype=np.uint64),
        np.asarray(wf, dtype=np.int64),
        np.asarray(bf, dtype=np.int64),
        float(args.epsilon), float(args.temperature), int(args.depth),
        int(max_plies), int(args.random_plies), W_h, b_h, W_o, b_o,
        us_out, them_out, ep_out, move_out, feature_out, values_out,
        counts, winners, *tt_pool,
    )
    dt = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        us=us_out, them=them_out, ep=ep_out, moves=move_out,
        features=feature_out, values=values_out,
        counts=counts, winners=winners,
        white_files=np.asarray(wf, dtype=np.int64),
        black_files=np.asarray(bf, dtype=np.int64),
        meta=np.asarray([args.depth, args.seed, args.games, args.epsilon, args.temperature]),
    )
    print(json.dumps({
        "games": n, "depth": args.depth, "seconds": round(dt, 3),
        "ms_per_game": round(1000 * dt / n, 3),
        "positions": int(counts.sum()),
        "white_wins": int((winners == 1).sum()),
        "black_wins": int((winners == 0).sum()),
        "draws": int((winners < 0).sum()),
        "out": str(args.out),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
