"""Final time-limited depth/NPS benchmark and balanced head-to-head matches."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/Users/manthan/Desktop/ai-pawn-race")
OUT = ROOT / "research-findings" / "round2" / "search_opt"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

import numpy as np
from numba import njit
import pawnrace as pr
import ai
import train
import bench_search as bs

assert ai._ensure_numba_play_helpers()

_U64 = np.uint64
_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_RANK_8 = np.uint64(0xFF << 56)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_STACK_DEPTH = 132


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


@njit(nogil=True)
def _final_search_iter(
    root_us, root_them, root_ep, root_depth, root_alpha, root_beta,
    discount, W_h, b_h, W_hT, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals, history,
    control, moves_stack, scratch_feats, scratch_acc,
    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
    f_is_null, stats, node_tick,
    tt_ge, use_pvs, use_hm, use_unstop, fast_mlp,
):
    tt_mask = _U64((tt_keys.shape[0] >> 1) - 1)
    leaf_mask = _U64(leaf_keys.shape[0] - 1)
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
    f_us[0] = root_us
    f_them[0] = root_them
    f_ep[0] = root_ep
    f_depth[0] = root_depth
    f_alpha[0] = root_alpha
    f_beta[0] = root_beta
    f_is_null[0] = np.int8(0)
    sp = 0
    have_child = False
    child_value = 0.0
    ticks = node_tick[0]
    while True:
        if not have_child:
            ticks += 1
            if (ticks & 1023) == 0:
                if control[0] != 0.0:
                    node_tick[0] = ticks
                    return -1.0
            stats[0] += 1
            us = f_us[sp]
            them = f_them[sp]
            ep = train._canonical_ep_nb(f_ep[sp], us)
            f_ep[sp] = ep
            depth = f_depth[sp]
            alpha = f_alpha[sp]
            beta = f_beta[sp]
            result = 0.0
            immediate = False
            if us == _U64_0:
                result = 0.5
                immediate = True
            elif not train._has_legal_move_nb(us, them, ep):
                result = 0.5
                immediate = True
            elif beta <= 0.0:
                result = 0.0
                immediate = True
            elif alpha >= 1.0:
                result = 1.0
                immediate = True
            elif train._has_immediate_win_nb(us, them):
                result = 1.0
                immediate = True
            elif them == _U64_0:
                result = 0.5
                immediate = True
            alpha_orig = alpha
            beta_orig = beta
            storable = alpha_orig >= 0.0 and beta_orig <= 1.0 and alpha_orig < beta_orig
            proven_lb = 0.0
            tt_move_code = np.int32(-1)
            tt_key = _U64_0
            tt_index = np.int64(0)
            if not immediate:
                tt_key = bs._state_hash(us, them, ep)
                bucket = np.int64(tt_key & tt_mask) << 1
                tt_index = bucket
                if depth > 0:
                    for slot in range(2):
                        idx = bucket + slot
                        if tt_keys[idx] == tt_key:
                            if tt_move_code < np.int32(0):
                                tt_move_code = tt_moves[idx]
                            if (tt_depths[idx] >= depth) if tt_ge else (tt_depths[idx] == depth):
                                tt_flag = tt_flags[idx]
                                tt_value = tt_values[idx]
                                if tt_flag == np.int8(0):
                                    result = tt_value
                                    immediate = True
                                elif tt_flag == np.int8(1):
                                    if tt_value >= beta:
                                        result = tt_value
                                        immediate = True
                                    elif tt_value > alpha:
                                        alpha = tt_value
                                else:
                                    if tt_value <= alpha:
                                        result = tt_value
                                        immediate = True
                                    elif tt_value < beta:
                                        beta = tt_value
                                break
            if not immediate and use_unstop:
                wp = bs._sound_multi_win_plies_nb(us, them)
                if wp > 0:
                    if is_undisc:
                        result = _NEXTAFTER_1
                        immediate = True
                    else:
                        pv = 0.5 * (1.0 + discount ** (wp - 1))
                        if pv > _NEXTAFTER_1:
                            pv = _NEXTAFTER_1
                        if wp == 3:
                            result = pv
                            immediate = True
                        else:
                            proven_lb = pv
                            if proven_lb >= beta:
                                result = proven_lb
                                immediate = True
                            elif proven_lb > alpha:
                                alpha = proven_lb
            if not immediate and depth <= 0:
                li = np.int64(tt_key & leaf_mask)
                if leaf_keys[li] == tt_key:
                    raw = leaf_vals[li]
                else:
                    stats[1] += 1
                    train._fill_features_nb(us, them, ep, scratch_feats)
                    if fast_mlp:
                        raw = bs._mlp1_fast_buf(scratch_feats, W_hT, b_h, W_o, b_o, scratch_acc)
                    else:
                        raw = ai._NB_MLP1_PREDICT(scratch_feats, W_h, b_h, W_o, b_o)
                    if raw < 1e-12:
                        raw = 1e-12
                    elif raw > _NEXTAFTER_1:
                        raw = _NEXTAFTER_1
                    leaf_keys[li] = tt_key
                    leaf_vals[li] = raw
                result = proven_lb if proven_lb > raw else raw
                immediate = True
            if immediate:
                if sp == 0:
                    node_tick[0] = ticks
                    return result
                sp -= 1
                child_value = result
                have_child = True
                continue
            moves_buf = moves_stack[sp + 1]
            num_moves = train._gen_ordered_nb(us, them, ep, moves_buf)
            if num_moves == 0:
                result = 0.5
                if sp == 0:
                    node_tick[0] = ticks
                    return result
                sp -= 1
                child_value = result
                have_child = True
                continue
            ordered_start = 0
            if tt_move_code >= np.int32(0):
                code = int(tt_move_code)
                tf = _U64_1 << _U64(code & 63)
                tt = _U64_1 << _U64((code >> 6) & 63)
                tfl = _U64((code >> 12) & 7)
                for ri in range(num_moves):
                    if moves_buf[ri, 0] == tf and moves_buf[ri, 1] == tt and moves_buf[ri, 2] == tfl:
                        if ri != 0:
                            for col in range(3):
                                tmp = moves_buf[0, col]
                                moves_buf[0, col] = moves_buf[ri, col]
                                moves_buf[ri, col] = tmp
                        ordered_start = 1
                        break
            if use_hm and ordered_start < num_moves - 1:
                q_start = ordered_start
                while q_start < num_moves:
                    if (moves_buf[q_start, 2] & _U64(5)) != _U64_0 or (moves_buf[q_start, 1] & _RANK_8) != _U64_0:
                        q_start += 1
                    else:
                        break
                if q_start < num_moves - 1:
                    for i in range(q_start + 1, num_moves):
                        fbi = moves_buf[i, 0]
                        tbi = moves_buf[i, 1]
                        fli = moves_buf[i, 2]
                        si = history[(train._msb64(fbi) << 6) | train._msb64(tbi)]
                        j = i - 1
                        while j >= q_start:
                            sj = history[(train._msb64(moves_buf[j, 0]) << 6) | train._msb64(moves_buf[j, 1])]
                            if sj >= si:
                                break
                            moves_buf[j + 1, 0] = moves_buf[j, 0]
                            moves_buf[j + 1, 1] = moves_buf[j, 1]
                            moves_buf[j + 1, 2] = moves_buf[j, 2]
                            j -= 1
                        moves_buf[j + 1, 0] = fbi
                        moves_buf[j + 1, 1] = tbi
                        moves_buf[j + 1, 2] = fli
            f_alpha[sp] = alpha
            f_beta[sp] = beta
            f_alpha_orig[sp] = alpha_orig
            f_beta_orig[sp] = beta_orig
            f_best[sp] = 0.0
            f_best_from[sp] = moves_buf[0, 0]
            f_best_to[sp] = moves_buf[0, 1]
            f_best_flags[sp] = moves_buf[0, 2]
            f_num_moves[sp] = num_moves
            f_move_idx[sp] = 0
            f_tt_key[sp] = tt_key
            f_tt_index[sp] = tt_index
            f_storable[sp] = storable
            f_proven_lb[sp] = proven_lb
            f_is_null[sp] = np.int8(0)
            fb = moves_buf[0, 0]
            tb = moves_buf[0, 1]
            fl = moves_buf[0, 2]
            c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
            low, high = train._child_window_nb(alpha, beta, discount)
            sp += 1
            f_us[sp] = c_us
            f_them[sp] = c_them
            f_ep[sp] = c_ep
            f_depth[sp] = depth - 1
            f_alpha[sp] = low
            f_beta[sp] = high
            have_child = False
            continue
        if child_value < 0.0:
            node_tick[0] = ticks
            return -1.0
        us = f_us[sp]
        them = f_them[sp]
        ep = f_ep[sp]
        depth = f_depth[sp]
        alpha = f_alpha[sp]
        beta = f_beta[sp]
        k = f_move_idx[sp]
        moves_buf = moves_stack[sp + 1]
        fb = moves_buf[k, 0]
        tb = moves_buf[k, 1]
        fl = moves_buf[k, 2]
        value = 1.0 - child_value if is_undisc else half_gap + discount * (1.0 - child_value)
        if value > _NEXTAFTER_1:
            value = _NEXTAFTER_1
        if f_is_null[sp] != 0:
            f_is_null[sp] = np.int8(0)
            if alpha < value < beta:
                c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
                low, high = train._child_window_nb(alpha, beta, discount)
                sp += 1
                f_us[sp] = c_us
                f_them[sp] = c_them
                f_ep[sp] = c_ep
                f_depth[sp] = depth - 1
                f_alpha[sp] = low
                f_beta[sp] = high
                have_child = False
                continue
        best = f_best[sp]
        if value > best:
            best = value
            f_best[sp] = best
            f_best_from[sp] = fb
            f_best_to[sp] = tb
            f_best_flags[sp] = fl
        if value > alpha:
            alpha = value
            f_alpha[sp] = alpha
        num_moves = f_num_moves[sp]
        next_idx = k + 1
        cutoff = alpha >= beta or best >= 1.0
        if cutoff or next_idx >= num_moves:
            if cutoff and use_hm and (fl & _U64(5)) == _U64_0 and (tb & _RANK_8) == _U64_0:
                bonus = depth * depth
                hidx = (train._msb64(fb) << 6) | train._msb64(tb)
                history[hidx] += bonus - (history[hidx] * bonus) // 16384
                for pi in range(k):
                    pfl = moves_buf[pi, 2]
                    ptb = moves_buf[pi, 1]
                    if (pfl & _U64(5)) == _U64_0 and (ptb & _RANK_8) == _U64_0:
                        pidx_m = (train._msb64(moves_buf[pi, 0]) << 6) | train._msb64(ptb)
                        history[pidx_m] += -bonus - (history[pidx_m] * bonus) // 16384
            proof_clamped = False
            proven_lb = f_proven_lb[sp]
            if proven_lb > best:
                best = proven_lb
                proof_clamped = True
            if f_storable[sp] != 0 and not proof_clamped:
                alpha_orig = f_alpha_orig[sp]
                beta_orig = f_beta_orig[sp]
                if best >= 1.0:
                    tt_flag = np.int8(0)
                elif best <= alpha_orig:
                    tt_flag = np.int8(2)
                elif best >= beta_orig:
                    tt_flag = np.int8(1)
                else:
                    tt_flag = np.int8(0)
                move_code_out = train._encode_move_nb(f_best_from[sp], f_best_to[sp], f_best_flags[sp])
                tt_key = f_tt_key[sp]
                bucket = f_tt_index[sp]
                s0 = bucket
                s1 = bucket + 1
                d8 = np.int8(depth)
                if tt_keys[s0] == tt_key:
                    if d8 > tt_depths[s0] or (d8 == tt_depths[s0] and (tt_flag == np.int8(0) or tt_flags[s0] != np.int8(0))):
                        tt_depths[s0] = d8
                        tt_flags[s0] = tt_flag
                        tt_values[s0] = best
                        tt_moves[s0] = move_code_out
                elif tt_keys[s0] == _U64_0 or d8 >= tt_depths[s0]:
                    tt_keys[s1] = tt_keys[s0]
                    tt_depths[s1] = tt_depths[s0]
                    tt_flags[s1] = tt_flags[s0]
                    tt_values[s1] = tt_values[s0]
                    tt_moves[s1] = tt_moves[s0]
                    tt_keys[s0] = tt_key
                    tt_depths[s0] = d8
                    tt_flags[s0] = tt_flag
                    tt_values[s0] = best
                    tt_moves[s0] = move_code_out
                else:
                    tt_keys[s1] = tt_key
                    tt_depths[s1] = d8
                    tt_flags[s1] = tt_flag
                    tt_values[s1] = best
                    tt_moves[s1] = move_code_out
            if sp == 0:
                node_tick[0] = ticks
                return best
            sp -= 1
            child_value = best
            have_child = True
            continue
        f_move_idx[sp] = next_idx
        fb = moves_buf[next_idx, 0]
        tb = moves_buf[next_idx, 1]
        fl = moves_buf[next_idx, 2]
        c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
        if use_pvs:
            edge = alpha + 1e-12
            if edge > 1.0:
                edge = 1.0
            if edge > alpha and edge < beta:
                low, high = train._child_window_nb(alpha, edge, discount)
                f_is_null[sp] = np.int8(1)
            else:
                low, high = train._child_window_nb(alpha, beta, discount)
                f_is_null[sp] = np.int8(0)
        else:
            low, high = train._child_window_nb(alpha, beta, discount)
            f_is_null[sp] = np.int8(0)
        sp += 1
        f_us[sp] = c_us
        f_them[sp] = c_them
        f_ep[sp] = c_ep
        f_depth[sp] = depth - 1
        f_alpha[sp] = low
        f_beta[sp] = high
        have_child = False


@njit(nogil=True)
def final_choose_play(
    us, them, ep, max_depth, discount, W_h, b_h, W_hT, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals, history,
    control, moves_stack, tmp_feats, scratch_acc, stats,
    tt_ge, use_pvs, use_hm, asp_delta, use_unstop, fast_mlp,
):
    moves_buf = moves_stack[0]
    num_moves = train._gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return _U64_0, _U64_0, _U64_0, 0.5, np.int64(0)
    best_from = moves_buf[0, 0]
    best_to = moves_buf[0, 1]
    best_flags = moves_buf[0, 2]
    best_val = 0.0
    completed = np.int64(0)
    f_us = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_them = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_ep = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_depth = np.empty(_STACK_DEPTH, dtype=np.int64)
    f_alpha = np.empty(_STACK_DEPTH, dtype=np.float64)
    f_beta = np.empty(_STACK_DEPTH, dtype=np.float64)
    f_alpha_orig = np.empty(_STACK_DEPTH, dtype=np.float64)
    f_beta_orig = np.empty(_STACK_DEPTH, dtype=np.float64)
    f_best = np.empty(_STACK_DEPTH, dtype=np.float64)
    f_best_from = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_best_to = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_best_flags = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_num_moves = np.empty(_STACK_DEPTH, dtype=np.int64)
    f_move_idx = np.empty(_STACK_DEPTH, dtype=np.int64)
    f_tt_key = np.empty(_STACK_DEPTH, dtype=np.uint64)
    f_tt_index = np.empty(_STACK_DEPTH, dtype=np.int64)
    f_storable = np.empty(_STACK_DEPTH, dtype=np.int8)
    f_proven_lb = np.empty(_STACK_DEPTH, dtype=np.float64)
    f_is_null = np.empty(_STACK_DEPTH, dtype=np.int8)
    node_tick = np.zeros(1, dtype=np.int64)
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
    remaining_bound = ai._NB_REMAINING_BOUND(us, them)
    prev_value = 0.5
    if use_hm:
        history[:] = history >> 1
    for depth in range(1, max_depth + 1):
        if control[0] != 0.0:
            break
        if asp_delta > 0.0 and depth >= 3 and 0.0 < prev_value < 1.0:
            delta = asp_delta
            asp_alpha = prev_value - delta
            asp_beta = prev_value + delta
            if asp_alpha < 0.0:
                asp_alpha = 0.0
            if asp_beta > 1.0:
                asp_beta = 1.0
        else:
            delta = 1.0
            asp_alpha = 0.0
            asp_beta = 1.0
        aborted = False
        local_best = 0
        local_value = -1.0
        while True:
            alpha = asp_alpha
            beta = asp_beta
            local_best = 0
            local_value = -1.0
            for k in range(num_moves):
                if control[0] != 0.0:
                    aborted = True
                    break
                fb = moves_buf[k, 0]
                tb = moves_buf[k, 1]
                fl = moves_buf[k, 2]
                if tb & _RANK_8:
                    value = 1.0
                else:
                    c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
                    if use_pvs and k > 0:
                        edge = alpha + 1e-12
                        if edge > 1.0:
                            edge = 1.0
                        if edge > alpha and edge < beta:
                            low, high = train._child_window_nb(alpha, edge, discount)
                            opp = _final_search_iter(
                                c_us, c_them, c_ep, depth - 1, low, high, discount,
                                W_h, b_h, W_hT, W_o, b_o,
                                tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                leaf_keys, leaf_vals, history,
                                control, moves_stack, tmp_feats, scratch_acc,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                                f_is_null, stats, node_tick,
                                tt_ge, use_pvs, use_hm, use_unstop, fast_mlp,
                            )
                            if opp < 0.0:
                                aborted = True
                                break
                            value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                            if alpha < value < beta:
                                low, high = train._child_window_nb(alpha, beta, discount)
                                opp = _final_search_iter(
                                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                                    W_h, b_h, W_hT, W_o, b_o,
                                    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                    leaf_keys, leaf_vals, history,
                                    control, moves_stack, tmp_feats, scratch_acc,
                                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                                    f_is_null, stats, node_tick,
                                    tt_ge, use_pvs, use_hm, use_unstop, fast_mlp,
                                )
                                if opp < 0.0:
                                    aborted = True
                                    break
                                value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                        else:
                            low, high = train._child_window_nb(alpha, beta, discount)
                            opp = _final_search_iter(
                                c_us, c_them, c_ep, depth - 1, low, high, discount,
                                W_h, b_h, W_hT, W_o, b_o,
                                tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                leaf_keys, leaf_vals, history,
                                control, moves_stack, tmp_feats, scratch_acc,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                                f_is_null, stats, node_tick,
                                tt_ge, use_pvs, use_hm, use_unstop, fast_mlp,
                            )
                            if opp < 0.0:
                                aborted = True
                                break
                            value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                    else:
                        low, high = train._child_window_nb(alpha, beta, discount)
                        opp = _final_search_iter(
                            c_us, c_them, c_ep, depth - 1, low, high, discount,
                            W_h, b_h, W_hT, W_o, b_o,
                            tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                            leaf_keys, leaf_vals, history,
                            control, moves_stack, tmp_feats, scratch_acc,
                            f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                            f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                            f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                            f_is_null, stats, node_tick,
                            tt_ge, use_pvs, use_hm, use_unstop, fast_mlp,
                        )
                        if opp < 0.0:
                            aborted = True
                            break
                        value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                    if value > _NEXTAFTER_1:
                        value = _NEXTAFTER_1
                if value > local_value:
                    local_value = value
                    local_best = k
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break
            if aborted:
                break
            if asp_alpha > 0.0 and local_value <= asp_alpha:
                delta *= 2.5
                asp_alpha = prev_value - delta
                if asp_alpha < 0.0 or delta > 0.4:
                    asp_alpha = 0.0
                continue
            if asp_beta < 1.0 and local_value >= asp_beta:
                delta *= 2.5
                asp_beta = prev_value + delta
                if asp_beta > 1.0 or delta > 0.4:
                    asp_beta = 1.0
                if local_best != 0:
                    for col in range(3):
                        tmp = moves_buf[0, col]
                        moves_buf[0, col] = moves_buf[local_best, col]
                        moves_buf[local_best, col] = tmp
                continue
            break
        if aborted:
            break
        best_from = moves_buf[local_best, 0]
        best_to = moves_buf[local_best, 1]
        best_flags = moves_buf[local_best, 2]
        best_val = local_value
        prev_value = local_value
        completed = np.int64(depth)
        if local_value >= 1.0 or depth >= remaining_bound:
            break
        if local_best != 0:
            for col in range(3):
                tmp = moves_buf[0, col]
                moves_buf[0, col] = moves_buf[local_best, col]
                moves_buf[local_best, col] = tmp
    return best_from, best_to, best_flags, best_val, completed


def make_final_tables():
    return {
        "tt_keys": np.zeros(1 << 19, dtype=np.uint64),
        "tt_depths": np.zeros(1 << 19, dtype=np.int8),
        "tt_flags": np.zeros(1 << 19, dtype=np.int8),
        "tt_values": np.zeros(1 << 19, dtype=np.float64),
        "tt_moves": np.full(1 << 19, -1, dtype=np.int32),
        "leaf_keys": np.zeros(1 << 20, dtype=np.uint64),
        "leaf_vals": np.zeros(1 << 20, dtype=np.float64),
        "history": np.zeros(4096, dtype=np.int32),
        "hint_keys": np.zeros(1 << 19, dtype=np.uint64),
        "hint_moves": np.full(1 << 19, -1, dtype=np.int32),
        "moves_stack": np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64),
        "tmp_feats": np.empty(84, dtype=np.float64),
        "scratch_acc": np.empty(32, dtype=np.float64),
        "control": np.zeros(1, dtype=np.float64),
        "stats": np.zeros(5, dtype=np.int64),
    }


def clear_final_tables(t):
    for k in ("tt_keys", "tt_depths", "tt_flags", "tt_values", "leaf_keys", "leaf_vals", "history", "hint_keys", "control", "stats"):
        t[k].fill(0)
    t["tt_moves"].fill(-1)
    t["hint_moves"].fill(-1)


def run_timed(cfg, us, them, ep, time_limit, discount, W_h, b_h, W_hT, W_o, b_o, t, clear=True, max_depth=1 << 16):
    if clear:
        clear_final_tables(t)
    else:
        t["control"].fill(0.0)
        t["stats"].fill(0)
    control = t["control"]
    done = threading.Event()
    watcher = None
    if time_limit is not None:
        deadline = time.monotonic() + time_limit
        def watch():
            while not done.is_set():
                if time.monotonic() >= deadline:
                    control[0] = 1.0
                    return
                done.wait(0.001)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    t0 = time.perf_counter()
    try:
        if cfg is None:
            fb, tb, fl, val, comp = bs.base_choose_play(
                _U64(us), _U64(them), _U64(ep), np.int64(max_depth), np.float64(discount),
                W_h, b_h, W_o, b_o,
                t["tt_keys"], t["tt_flags"], t["tt_values"], t["tt_moves"],
                t["hint_keys"], t["hint_moves"],
                control, t["moves_stack"], t["tmp_feats"], t["stats"],
            )
        else:
            fb, tb, fl, val, comp = final_choose_play(
                _U64(us), _U64(them), _U64(ep), np.int64(max_depth), np.float64(discount),
                W_h, b_h, W_hT, W_o, b_o,
                t["tt_keys"], t["tt_depths"], t["tt_flags"], t["tt_values"], t["tt_moves"],
                t["leaf_keys"], t["leaf_vals"], t["history"],
                control, t["moves_stack"], t["tmp_feats"], t["scratch_acc"], t["stats"],
                cfg["tt_ge"], cfg["use_pvs"], cfg["use_hm"], cfg["asp_delta"], cfg["use_unstop"], cfg["fast_mlp"],
            )
    finally:
        done.set()
        if watcher is not None:
            watcher.join(timeout=0.05)
    return (int(fb), int(tb), int(fl)), float(val), int(comp), time.perf_counter() - t0, t["stats"].copy()


def play_game(wg, bg, p_white, p_black, time_limit, discount, W_h, b_h, W_hT, W_o, b_o):
    clear_final_tables(p_white[2])
    clear_final_tables(p_black[2])
    us, them, ep = pr.initial_position(wg, bg)
    turn_white = True
    w_depths = []
    b_depths = []
    w_nodes = b_nodes = 0
    for ply in range(128):
        if us == 0 or not pr.has_legal_move(us, them, ep):
            return 0.5, ply, w_depths, b_depths, w_nodes, b_nodes
        name, cfg, tables = p_white if turn_white else p_black
        m, val, comp, dt, st = run_timed(
            cfg, us, them, ep, time_limit, discount, W_h, b_h, W_hT, W_o, b_o, tables, clear=False
        )
        if turn_white:
            w_depths.append(comp)
            w_nodes += int(st[0])
        else:
            b_depths.append(comp)
            b_nodes += int(st[0])
        if m[1] & pr.RANK_8:
            return (1.0 if turn_white else 0.0), ply + 1, w_depths, b_depths, w_nodes, b_nodes
        us, them, ep = pr.make_child(us, them, ep, m)
        turn_white = not turn_white
    return 0.5, 128, w_depths, b_depths, w_nodes, b_nodes


def main():
    model = ai.ValueNetwork.load(ROOT / "ai_model.json")
    positions = json.loads((OUT / "suite_48.json").read_text())
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_hT = np.ascontiguousarray(W_h.T)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    t_base = make_final_tables()
    t_opt = make_final_tables()

    cfg_exact_hm = dict(tt_ge=False, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=False, fast_mlp=False)
    cfg_pure_opt = dict(tt_ge=True,  use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=False, fast_mlp=False)
    cfg_opt_unstop = dict(tt_ge=True, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=True, fast_mlp=False)
    cfg_full = dict(tt_ge=True, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=True, fast_mlp=True)
    cfg_full_exact = dict(tt_ge=False, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=False, fast_mlp=True)

    candidates = [
        ("baseline", None),
        ("exact_hm", cfg_exact_hm),
        ("full_exact", cfg_full_exact),
        ("pure_opt", cfg_pure_opt),
        ("opt_unstop", cfg_opt_unstop),
        ("full_combo", cfg_full),
    ]

    # Warmup
    p0 = positions[0]
    for _, cfg in candidates:
        run_timed(cfg, p0["us"], p0["them"], p0["ep"], None, 0.98, W_h, b_h, W_hT, W_o, b_o, t_opt, max_depth=3)

    # 1. Fixed-depth d=8 check (48 pos) & d=9 (16 pos) for final hm+asp06 combo
    print("=== FINAL COMBO FIXED-DEPTH VERIFICATION (discount=0.98) ===")
    for depth, subset in [(8, positions), (9, positions[0::3][:16])]:
        print(f"\n--- Depth {depth} ({len(subset)} pos) ---")
        print(f"{'Variant':14s} {'Nodes':>10s} {'Ratio':>6s} {'Leaves':>9s} {'TimeMs':>8s} {'SpdUp':>6s} {'MNPS':>6s} {'ValErr':>8s} {'MvDiff':>6s}")
        ref_v = ref_m = None
        ref_n = ref_ms = 0
        for name, cfg in candidates:
            tot_n = tot_l = 0
            tot_dt = 0.0
            vals = []
            moves = []
            for p in subset:
                m, v, c, dt, st = run_timed(cfg, p["us"], p["them"], p["ep"], None, 0.98, W_h, b_h, W_hT, W_o, b_o, t_opt, max_depth=depth)
                tot_n += int(st[0]); tot_l += int(st[1]); tot_dt += dt
                vals.append(v); moves.append(m)
            ms = tot_dt * 1000.0
            mnps = tot_n / tot_dt / 1e6
            if name == "baseline":
                ref_v, ref_m, ref_n, ref_ms = vals, moves, tot_n, ms
            verr = max(abs(a - b) for a, b in zip(vals, ref_v))
            mdiff = sum(1 for a, b in zip(moves, ref_m) if a != b)
            print(f"{name:14s} {tot_n:10,d} {tot_n/ref_n:6.3f} {tot_l:9,d} {ms:8.1f} {ref_ms/ms:6.2f}x {mnps:5.2f} {verr:8.2e} {mdiff:6d}")

    # 2. Time-limited benchmark (0.10s and 0.25s on 24 positions)
    timed_pos = positions[0::2][:24]
    timed_results = {}
    for budget in (0.10, 0.25):
        print(f"\n=== TIME-LIMITED BENCHMARK: {budget:.2f}s/move ({len(timed_pos)} pos, disc=0.98) ===")
        print(f"{'Variant':14s} {'MeanD':>6s} {'MedD':>5s} {'Min':>4s} {'Max':>4s} {'MeanNodes':>11s} {'MNPS':>6s} {'EBF':>6s}")
        timed_results[str(budget)] = {}
        for name, cfg in [("baseline", None), ("pure_opt", cfg_pure_opt), ("opt_unstop", cfg_opt_unstop), ("full_combo", cfg_full)]:
            depths = []
            tot_n = 0
            tot_dt = 0.0
            ebfs = []
            for p in timed_pos:
                _, _, comp, dt, st = run_timed(cfg, p["us"], p["them"], p["ep"], budget, 0.98, W_h, b_h, W_hT, W_o, b_o, t_opt)
                depths.append(comp)
                n = int(st[0])
                tot_n += n
                tot_dt += dt
                if comp > 0 and n > 0:
                    ebfs.append(n ** (1.0 / comp))
            ds = sorted(depths)
            md = sum(depths) / len(depths)
            mnps = tot_n / tot_dt / 1e6
            mebf = sum(ebfs) / len(ebfs)
            print(f"{name:14s} {md:6.2f} {ds[len(ds)//2]:5d} {ds[0]:4d} {ds[-1]:4d} {tot_n/len(depths):11,.0f} {mnps:5.2f} {mebf:6.2f}")
            timed_results[str(budget)][name] = {
                "mean_depth": md, "med_depth": ds[len(ds)//2], "min_depth": ds[0], "max_depth": ds[-1],
                "mean_nodes": tot_n / len(depths), "mnps": mnps, "mean_ebf": mebf,
            }

    # 3. Balanced head-to-head matches (32 canonical openings x both colors = 64 games)
    h2h_results = {}
    matchups = [
        ("pure_opt_vs_base_0.05s", "pure_opt", cfg_pure_opt, 0.05),
        ("full_combo_vs_base_0.05s", "full_combo", cfg_full, 0.05),
    ]
    for label, cand_name, cand_cfg, budget in matchups:
        print(f"\n=== HEAD-TO-HEAD: {cand_name} vs baseline (64 games, {budget:.2f}s/move, disc=0.98) ===")
        wins = draws = losses = 0
        c_depths = []
        b_depths = []
        c_nodes = b_nodes = 0
        t0 = time.perf_counter()
        for wg, bg in ai.CANONICAL_GAP_PAIRS:
            ws, plies, wd, bd, wn, bn = play_game(wg, bg, (cand_name, cand_cfg, t_opt), ("baseline", None, t_base), budget, 0.98, W_h, b_h, W_hT, W_o, b_o)
            if ws == 1.0: wins += 1
            elif ws == 0.5: draws += 1
            else: losses += 1
            c_depths.extend(wd); b_depths.extend(bd); c_nodes += wn; b_nodes += bn

            ws, plies, wd, bd, wn, bn = play_game(wg, bg, ("baseline", None, t_base), (cand_name, cand_cfg, t_opt), budget, 0.98, W_h, b_h, W_hT, W_o, b_o)
            if ws == 0.0: wins += 1
            elif ws == 0.5: draws += 1
            else: losses += 1
            b_depths.extend(wd); c_depths.extend(bd); b_nodes += wn; c_nodes += bn
        dt = time.perf_counter() - t0
        n = wins + draws + losses
        score = wins + 0.5 * draws
        pct = score / n
        lo, hi = wilson_ci(score, n)
        elo = 0.0 if pct in (0.0, 1.0) else -400.0 * math.log10(1.0 / pct - 1.0)
        cmd = sum(c_depths) / max(1, len(c_depths))
        bmd = sum(b_depths) / max(1, len(b_depths))
        print(f"  +{wins} ={draws} -{losses}  score={score:.1f}/{n} ({pct*100:.1f}%)  95% CI=[{lo*100:.1f}%, {hi*100:.1f}%]  Elo={elo:+.0f}")
        print(f"  Avg depth: {cand_name}={cmd:.2f}  baseline={bmd:.2f}  (diff={cmd-bmd:+.2f} plies)  elapsed={dt:.1f}s")
        print(f"  Nodes: {cand_name}={c_nodes:,}  baseline={b_nodes:,}")
        h2h_results[label] = {
            "wins": wins, "draws": draws, "losses": losses, "games": n,
            "score_pct": pct * 100.0, "ci95_low": lo * 100.0, "ci95_high": hi * 100.0,
            "elo": elo, "cand_mean_depth": cmd, "base_mean_depth": bmd,
            "cand_nodes": c_nodes, "base_nodes": b_nodes, "elapsed_s": dt,
        }

    (OUT / "final_eval.json").write_text(json.dumps({"timed": timed_results, "h2h": h2h_results}, indent=2))
    print(f"\nSaved {OUT / 'final_eval.json'}")


if __name__ == "__main__":
    main()
