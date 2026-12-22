"""Deterministic search-work profiler (nodes/leaf evaluations per ply).

Generated from the pinned snapshot train_1layer search kernel with a counter
parameter added; used to measure work distribution across game phases without
wall-clock noise.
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

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_canonical_ep_nb = train._canonical_ep_nb
_has_legal_move_nb = train._has_legal_move_nb
_has_immediate_win_nb = train._has_immediate_win_nb
_unstoppable_win_plies_nb = train._unstoppable_win_plies_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_encode_move_nb = train._encode_move_nb
_tt_key_nb = train._tt_key_nb
_child_window_nb = train._child_window_nb
_fill_features_nb = train._fill_features_nb
_mlp1_predict_buf_nb = t1._mlp1_predict_buf_nb
_splitmix64 = train._splitmix64
_rand_float = train._rand_float

@njit
def _search_count_1l_nb(
    us,
    them,
    ep,
    depth,
    alpha,
    beta,
    discount,
    W_h,
    b_h,
    W_o,
    b_o,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
    moves_stack,
    stack_idx,
    scratch_feats,
    counter,
):
    counter[0] += 1
    if us == _U64_0:
        return 0.0
    ep = _canonical_ep_nb(ep, us)
    if them == _U64_0 and not _has_legal_move_nb(us, them, ep):
        return 0.0
    if beta <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return 1.0
    if them == _U64_0 or _has_immediate_win_nb(us, them):
        return 1.0
    alpha_orig = alpha
    beta_orig = beta
    storable = (
        alpha_orig >= 0.0 and beta_orig <= 1.0 and alpha_orig < beta_orig
    )
    tt_key = _tt_key_nb(us, them, ep, depth, discount)
    tt_index = np.int64(tt_key & _U64(tt_keys.shape[0] - 1))
    tt_move_code = np.int32(-1)
    if tt_keys[tt_index] == tt_key:
        tt_move_code = tt_moves[tt_index]
        tt_flag = tt_flags[tt_index]
        tt_value = tt_values[tt_index]
        if tt_flag == np.int8(0):
            return tt_value
        if tt_flag == np.int8(1):
            if tt_value >= beta:
                return tt_value
            if tt_value > alpha:
                alpha = tt_value
        else:
            if tt_value <= alpha:
                return tt_value
            if tt_value < beta:
                beta = tt_value
    proven_lb = 0.0
    win_plies = _unstoppable_win_plies_nb(us, them)
    if win_plies:
        if discount == 1.0:
            return _NEXTAFTER_1
        exponent = win_plies - 1 if win_plies > 1 else 0
        proven_lb = 0.5 * (1.0 + discount**exponent)
        if proven_lb >= beta:
            return proven_lb
        if proven_lb > alpha:
            alpha = proven_lb
    if depth <= 0:
        if not _has_legal_move_nb(us, them, ep):
            return 0.0
        counter[1] += 1
        _fill_features_nb(us, them, ep, scratch_feats)
        raw = _mlp1_predict_buf_nb(scratch_feats, W_h, b_h, W_o, b_o)
        if raw < 1e-12:
            raw = 1e-12
        elif raw > _NEXTAFTER_1:
            raw = _NEXTAFTER_1
        if proven_lb > raw:
            return proven_lb
        if storable:
            tt_keys[tt_index] = tt_key
            tt_flags[tt_index] = np.int8(0)
            tt_values[tt_index] = raw
            tt_moves[tt_index] = np.int32(-1)
        return raw
    moves_buf = moves_stack[stack_idx]
    num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return 0.0
    if tt_move_code >= np.int32(0):
        code = int(tt_move_code)
        target_from = _U64_1 << _U64(code & 63)
        target_to = _U64_1 << _U64((code >> 6) & 63)
        move_flags = _U64((code >> 12) & 7)
        for hint_index in range(num_moves):
            if (
                moves_buf[hint_index, 0] == target_from
                and moves_buf[hint_index, 1] == target_to
                and moves_buf[hint_index, 2] == move_flags
            ):
                if hint_index != 0:
                    for col in range(3):
                        tmp = moves_buf[0, col]
                        moves_buf[0, col] = moves_buf[hint_index, col]
                        moves_buf[hint_index, col] = tmp
                break
    best = 0.0
    best_from = moves_buf[0, 0]
    best_to = moves_buf[0, 1]
    best_flags = moves_buf[0, 2]
    first = True
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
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
            if first:
                low, high = _child_window_nb(alpha, beta, discount)
                opponent = _search_count_1l_nb(
                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                    W_h, b_h, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves,
                    moves_stack, stack_idx + 1, scratch_feats, counter,
                )
                if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                    value = 1.0
                elif is_undisc:
                    value = 1.0 - opponent
                else:
                    value = half_gap + discount * (1.0 - opponent)
                first = False
            else:
                edge = alpha + 1e-12
                if edge > 1.0:
                    edge = 1.0
                if edge <= alpha:
                    low, high = _child_window_nb(alpha, beta, discount)
                    opponent = _search_count_1l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, stack_idx + 1, scratch_feats, counter,
                    )
                    if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                        value = 1.0
                    elif is_undisc:
                        value = 1.0 - opponent
                    else:
                        value = half_gap + discount * (1.0 - opponent)
                else:
                    low, high = _child_window_nb(alpha, edge, discount)
                    opponent = _search_count_1l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, stack_idx + 1, scratch_feats, counter,
                    )
                    if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                        value = 1.0
                    else:
                        value = (
                            1.0 - opponent
                            if is_undisc
                            else half_gap + discount * (1.0 - opponent)
                        )
                        if alpha < value < beta:
                            low, high = _child_window_nb(alpha, beta, discount)
                            opponent = _search_count_1l_nb(
                                c_us, c_them, c_ep, depth - 1, low, high, discount,
                                W_h, b_h, W_o, b_o,
                                tt_keys, tt_flags, tt_values, tt_moves,
                                moves_stack, stack_idx + 1, scratch_feats, counter,
                            )
                            if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                                value = 1.0
                            elif is_undisc:
                                value = 1.0 - opponent
                            else:
                                value = half_gap + discount * (1.0 - opponent)
            if value > _NEXTAFTER_1:
                value = _NEXTAFTER_1
        if value > best:
            best = value
            best_from = from_bit
            best_to = to_bit
            best_flags = flags
        if value > alpha:
            alpha = value
        if alpha >= beta or best >= 1.0:
            break
    proof_clamped = False
    if proven_lb > best:
        best = proven_lb
        proof_clamped = True
    if storable and not proof_clamped:
        if best >= 1.0:
            tt_flag = np.int8(0)
        elif best <= alpha_orig:
            tt_flag = np.int8(2)
        elif best >= beta_orig:
            tt_flag = np.int8(1)
        else:
            tt_flag = np.int8(0)
        tt_keys[tt_index] = tt_key
        tt_flags[tt_index] = tt_flag
        tt_values[tt_index] = best
        tt_moves[tt_index] = _encode_move_nb(best_from, best_to, best_flags)
    return best




@njit
def _sim_count_one_nb(
    seed,
    white_file,
    black_file,
    epsilon,
    temperature,
    search_depth,
    max_plies,
    W_h,
    b_h,
    W_o,
    b_o,
    nodes_out,
    leaves_out,
    root_scores_out,
    counts_out,
    winners_out,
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
    counter = np.zeros(2, dtype=np.int64)
    discount = 1.0
    for ply in range(max_plies):
        if search_depth == 1:
            num_moves = train._gen_moves_nb(us, them, ep, moves_buf)
        else:
            num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
        if num_moves == 0:
            winner_code = 0 if turn_white else 1
            break
        counter[0] = 0
        counter[1] = 0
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
                    c_us, c_them, c_ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
                    if not _has_legal_move_nb(c_us, c_them, c_ep):
                        score = 1.0
                    else:
                        counter[1] += 1
                        _fill_features_nb(c_us, c_them, c_ep, tmp_feats)
                        value = _mlp1_predict_buf_nb(tmp_feats, W_h, b_h, W_o, b_o)
                        score = 1.0 - value
                        if score > _NEXTAFTER_1:
                            score = _NEXTAFTER_1
                else:
                    c_us, c_them, c_ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
                    if use_softmax:
                        low, high = 0.0, 1.0
                    else:
                        tie_alpha = best_score - 1e-12
                        if tie_alpha < 0.0:
                            tie_alpha = 0.0
                        low, high = _child_window_nb(tie_alpha, 1.0, discount)
                    opponent = _search_count_1l_nb(
                        c_us, c_them, c_ep, search_depth - 1, low, high, discount,
                        W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, 0, tmp_feats, counter,
                    )
                    if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                        score = 1.0
                    else:
                        score = 1.0 - opponent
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
                eff_tau = temperature if ply < 10 else max(min(0.015, temperature), temperature * 0.4)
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
        nodes_out[game_index, ply] = counter[0]
        leaves_out[game_index, ply] = counter[1]
        root_scores_out[game_index, ply] = best_score
        count = ply + 1
        from_bit = moves_buf[chosen, 0]
        to_bit = moves_buf[chosen, 1]
        flags = moves_buf[chosen, 2]
        if to_bit & _RANK_8:
            winner_code = 1 if turn_white else 0
            break
        us, them, ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
        if not _has_legal_move_nb(us, them, ep):
            winner_code = 1 if turn_white else 0
            break
        turn_white = not turn_white
    counts_out[game_index] = count
    winners_out[game_index] = winner_code
    return count


@njit(parallel=True)
def profile_games_nb(
    seeds,
    white_files,
    black_files,
    epsilon,
    temperature,
    search_depth,
    max_plies,
    W_h,
    b_h,
    W_o,
    b_o,
    nodes_out,
    leaves_out,
    root_scores_out,
    counts_out,
    winners_out,
    tt_keys_pool,
    tt_flags_pool,
    tt_values_pool,
    tt_moves_pool,
):
    n_threads = tt_keys_pool.shape[0]
    n_games = seeds.shape[0]
    for tid in prange(n_threads):
        tk = tt_keys_pool[tid]
        tf = tt_flags_pool[tid]
        tv = tt_values_pool[tid]
        tm = tt_moves_pool[tid]
        for g in range(tid, n_games, n_threads):
            _sim_count_one_nb(
                seeds[g], white_files[g], black_files[g],
                epsilon, temperature, search_depth, max_plies,
                W_h, b_h, W_o, b_o,
                nodes_out, leaves_out, root_scores_out, counts_out, winners_out,
                g, tk, tf, tv, tm,
            )


def run_profile(model_path, *, games=1024, depth=3, temperature=0.03, epsilon=0.05,
                seed=7, threads=4, max_plies=64, tt_size=1 << 19, clear_every=0):
    model = ai.ValueNetwork.load(model_path)
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    import sim_lib as sl
    wf, bf, seeds = sl.make_openings(games, seed)
    n = games
    nodes = np.zeros((n, max_plies), dtype=np.int64)
    leaves = np.zeros((n, max_plies), dtype=np.int64)
    roots = np.zeros((n, max_plies), dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)
    winners = np.zeros(n, dtype=np.int8)
    tt = train._alloc_tt_pool(threads, tt_size if depth > 1 else 1)
    if clear_every <= 0:
        profile_games_nb(
            seeds, wf, bf, float(epsilon), float(temperature),
            int(depth), int(max_plies),
            W_h, b_h, W_o, b_o,
            nodes, leaves, roots, counts, winners,
            *tt,
        )
    else:
        # Simulate training generations: clear TT keys every `clear_every` games.
        for start in range(0, games, clear_every):
            stop = min(games, start + clear_every)
            tt[0].fill(0)
            profile_games_nb(
                seeds[start:stop], wf[start:stop], bf[start:stop],
                float(epsilon), float(temperature),
                int(depth), int(max_plies),
                W_h, b_h, W_o, b_o,
                nodes[start:stop], leaves[start:stop], roots[start:stop],
                counts[start:stop], winners[start:stop],
                *tt,
            )
    return {
        "nodes": nodes, "leaves": leaves, "root_scores": roots,
        "counts": counts, "winners": winners,
    }
