"""Scratch self-play simulator with state/move recording and optional exact
solvedness truncation for the solved_depth8 research question.

Pinned to snapshot/ copies of ai.py, train.py, pawnrace.py, train_1layer.py.
Follows train_1layer's move-selection, exploration, TD(lambda) target and
evaluation semantics closely; extra outputs are for research measurements.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

SNAP = Path(__file__).resolve().parent / "snapshot"
sys.path.insert(0, str(SNAP))

import ai
import pawnrace as pr
import train
import train_1layer as t1
import exact_lib as ex

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)

_gen_moves_nb = train._gen_moves_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_has_legal_move_nb = train._has_legal_move_nb
_fill_features_nb = train._fill_features_nb
_child_window_nb = train._child_window_nb
_splitmix64 = train._splitmix64
_rand_float = train._rand_float
_popcount64 = train._popcount64
_mlp1_predict_buf_nb = t1._mlp1_predict_buf_nb
_search_fast_1l_nb = t1._search_fast_1l_nb
_exact_win_nb = ex._exact_win_nb


@njit
def _sim_one_nb(
    seed,
    white_file,
    black_file,
    epsilon,
    temperature,
    td_lambda,
    discount,
    search_depth,
    max_plies,
    solve_budget,
    solve_min_ply,
    W_h,
    b_h,
    W_o,
    b_o,
    us_out,
    them_out,
    ep_out,
    moves_out,
    features_out,
    values_out,
    outcomes_out,
    root_scores_out,
    num_moves_out,
    pawns_out,
    solved_ply_out,
    exact_nodes_out,
    game_index,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
    ex_hash,
    ex_us,
    ex_them,
    ex_ep,
    ex_flag,
    ex_move,
):
    white = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_file))
    black = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_file))
    us = white
    them = black
    ep = _U64_0
    turn_white = True
    winner_code = -1
    last_turn_white = True
    count = 0
    solved_ply = np.int64(-1)
    exact_nodes_total = np.int64(0)
    moves_buf = np.empty((64, 3), dtype=np.uint64)
    best_idx = np.empty(64, dtype=np.int64)
    move_scores = np.empty(64, dtype=np.float64)
    state_values = np.empty(max_plies, dtype=np.float64)
    tmp_feats = np.empty(77, dtype=np.float64)
    stack_depth = search_depth + 2 if search_depth > 1 else 2
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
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
        _fill_features_nb(us, them, ep, features_out[game_index, ply])
        state_values[ply] = _mlp1_predict_buf_nb(
            features_out[game_index, ply], W_h, b_h, W_o, b_o
        )
        values_out[game_index, ply] = state_values[ply]
        pawns_out[game_index, ply] = np.int64(_popcount64(us) + _popcount64(them))
        last_turn_white = turn_white
        count = ply + 1
        if solve_budget > 0 and ply >= solve_min_ply:
            counter = np.zeros(1, dtype=np.int64)
            counter[0] = solve_budget
            res = _exact_win_nb(
                us, them, ep,
                ex_hash, ex_us, ex_them, ex_ep, ex_flag, ex_move,
                counter, True,
            )
            used = solve_budget - counter[0]
            exact_nodes_total += used
            if res >= 0:
                if res == 1:
                    winner_code = 1 if turn_white else 0
                else:
                    winner_code = 0 if turn_white else 1
                solved_ply = np.int64(ply)
                break
        chosen = np.int64(-1)
        use_softmax = temperature > 0.0
        if not use_softmax and epsilon > 0.0:
            seed, z = _splitmix64(seed)
            if _rand_float(z) < epsilon:
                seed, z = _splitmix64(seed)
                chosen = np.int64(z % _U64(num_moves))
        best_score = -1.0
        tie_count = 0
        if chosen < np.int64(0):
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
                        score = (
                            1.0 - value
                            if is_undisc
                            else half_gap + discount * (1.0 - value)
                        )
                        if score > _NEXTAFTER_1:
                            score = _NEXTAFTER_1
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
                        low, high = _child_window_nb(
                            tie_alpha, 1.0, discount
                        )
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
                        score = (
                            1.0 - opponent
                            if is_undisc
                            else half_gap + discount * (1.0 - opponent)
                        )
                        if score > _NEXTAFTER_1:
                            score = _NEXTAFTER_1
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
                    temperature
                    if ply < 10
                    else max(min(0.015, temperature), temperature * 0.4)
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
        root_scores_out[game_index, ply] = best_score
        num_moves_out[game_index, ply] = np.int64(num_moves)
        from_bit = moves_buf[chosen, 0]
        to_bit = moves_buf[chosen, 1]
        flags = moves_buf[chosen, 2]
        moves_out[game_index, ply, 0] = from_bit
        moves_out[game_index, ply, 1] = to_bit
        moves_out[game_index, ply, 2] = flags
        if to_bit & _RANK_8:
            winner_code = 1 if turn_white else 0
            break
        us, them, ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
        if not _has_legal_move_nb(us, them, ep):
            winner_code = 1 if turn_white else 0
            break
        turn_white = not turn_white

    solved_ply_out[game_index] = solved_ply
    exact_nodes_out[game_index] = exact_nodes_total
    if count > 0:
        if winner_code < 0:
            final_outcome = 0.5
        else:
            winner_white = winner_code == 1
            final_outcome = 1.0 if last_turn_white == winner_white else 0.0
        returns = np.empty(count, dtype=np.float64)
        returns[count - 1] = 2.0 * final_outcome - 1.0
        for idx in range(count - 2, -1, -1):
            next_q = 2.0 * state_values[idx + 1] - 1.0
            returns[idx] = -discount * (
                (1.0 - td_lambda) * next_q + td_lambda * returns[idx + 1]
            )
        for idx in range(count):
            outcomes_out[game_index, idx] = 0.5 * (1.0 + returns[idx])
    return count, winner_code


@njit(parallel=True)
def simulate_parallel_nb(
    seeds,
    white_files,
    black_files,
    epsilon,
    temperature,
    td_lambda,
    discount,
    search_depth,
    max_plies,
    solve_budget,
    solve_min_ply,
    W_h,
    b_h,
    W_o,
    b_o,
    us_out,
    them_out,
    ep_out,
    moves_out,
    features_out,
    values_out,
    outcomes_out,
    root_scores_out,
    num_moves_out,
    pawns_out,
    solved_ply_out,
    exact_nodes_out,
    counts,
    winners,
    tt_keys_pool,
    tt_flags_pool,
    tt_values_pool,
    tt_moves_pool,
    ex_hash_pool,
    ex_us_pool,
    ex_them_pool,
    ex_ep_pool,
    ex_flag_pool,
    ex_move_pool,
):
    n_threads = tt_keys_pool.shape[0]
    game_count = seeds.shape[0]
    for tid in prange(n_threads):
        tk = tt_keys_pool[tid]
        tf = tt_flags_pool[tid]
        tv = tt_values_pool[tid]
        tm = tt_moves_pool[tid]
        eh = ex_hash_pool[tid]
        eu = ex_us_pool[tid]
        et = ex_them_pool[tid]
        ee = ex_ep_pool[tid]
        ef = ex_flag_pool[tid]
        em = ex_move_pool[tid]
        for game_index in range(tid, game_count, n_threads):
            count, winner_code = _sim_one_nb(
                seeds[game_index],
                white_files[game_index],
                black_files[game_index],
                epsilon,
                temperature,
                td_lambda,
                discount,
                search_depth,
                max_plies,
                solve_budget,
                solve_min_ply,
                W_h,
                b_h,
                W_o,
                b_o,
                us_out,
                them_out,
                ep_out,
                moves_out,
                features_out,
                values_out,
                outcomes_out,
                root_scores_out,
                num_moves_out,
                pawns_out,
                solved_ply_out,
                exact_nodes_out,
                game_index,
                tk,
                tf,
                tv,
                tm,
                eh,
                eu,
                et,
                ee,
                ef,
                em,
            )
            counts[game_index] = count
            winners[game_index] = winner_code


def alloc_exact_pool(n_threads: int, size: int = 1 << 18):
    return tuple(
        np.zeros((n_threads, size), dtype=dt)
        for dt in (np.uint64, np.uint64, np.uint64, np.uint64, np.int8, np.int32)
    )


def clear_exact_pool(pool):
    pool[4].fill(0)


def make_openings(n_games: int, seed: int):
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
    return np.asarray(wf, dtype=np.int64), np.asarray(bf, dtype=np.int64), np.asarray(seeds, dtype=np.uint64)


def simulate_games(
    model_path: str | Path,
    *,
    games: int,
    seed: int = 7,
    depth: int = 3,
    epsilon: float = 0.05,
    temperature: float = 0.03,
    search_depth: int | None = None,
    td_lambda: float = 0.9,
    discount: float = 1.0,
    max_plies: int = 128,
    solve_budget: int = 0,
    solve_min_ply: int = 0,
    threads: int = 2,
    tt_size: int = 1 << 19,
    ex_size: int = 1 << 18,
):
    if search_depth is None:
        search_depth = depth
    model = ai.ValueNetwork.load(model_path)
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    wf, bf, seeds = make_openings(games, seed)
    n = games
    us_out = np.zeros((n, max_plies), dtype=np.uint64)
    them_out = np.zeros((n, max_plies), dtype=np.uint64)
    ep_out = np.zeros((n, max_plies), dtype=np.uint64)
    moves_out = np.zeros((n, max_plies, 3), dtype=np.uint64)
    features_out = np.zeros((n, max_plies, 77), dtype=np.float64)
    values_out = np.zeros((n, max_plies), dtype=np.float64)
    outcomes_out = np.zeros((n, max_plies), dtype=np.float64)
    root_scores_out = np.zeros((n, max_plies), dtype=np.float64)
    num_moves_out = np.zeros((n, max_plies), dtype=np.int64)
    pawns_out = np.zeros((n, max_plies), dtype=np.int64)
    solved_ply_out = np.full(n, -1, dtype=np.int64)
    exact_nodes_out = np.zeros(n, dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    winners = np.zeros(n, dtype=np.int8)
    tt_pool = train._alloc_tt_pool(threads, tt_size if depth > 1 else 1)
    ex_pool = alloc_exact_pool(threads, ex_size)
    simulate_parallel_nb(
        seeds, wf, bf,
        float(epsilon), float(temperature), float(td_lambda), float(discount),
        int(search_depth), int(max_plies), int(solve_budget), int(solve_min_ply),
        W_h, b_h, W_o, b_o,
        us_out, them_out, ep_out, moves_out, features_out, values_out,
        outcomes_out, root_scores_out, num_moves_out, pawns_out,
        solved_ply_out, exact_nodes_out, counts, winners,
        *tt_pool, *ex_pool,
    )
    return {
        "us": us_out, "them": them_out, "ep": ep_out, "moves": moves_out,
        "features": features_out, "values": values_out, "outcomes": outcomes_out,
        "root_scores": root_scores_out, "num_moves": num_moves_out,
        "pawns": pawns_out, "solved_ply": solved_ply_out,
        "exact_nodes": exact_nodes_out, "counts": counts, "winners": winners,
        "white_files": wf, "black_files": bf, "seeds": seeds,
    }
