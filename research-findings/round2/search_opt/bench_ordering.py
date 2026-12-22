"""Focused ablation of move ordering (killers, history, malus, countermove, PVS, asp)."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path("/Users/manthan/Desktop/ai-pawn-race")
OUT = ROOT / "research-findings" / "round2" / "search_opt"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))

import numpy as np
from numba import njit
import ai
import train

assert ai._ensure_numba_play_helpers()

_U64 = np.uint64
_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_RANK_8 = np.uint64(0xFF << 56)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_STACK_DEPTH = 132


@njit(inline="always")
def _state_hash(us, them, ep):
    h = (
        us
        ^ (them * _U64(0x9E3779B97F4A7C15))
        ^ (ep * _U64(0xC2B2AE3D27D4EB4F))
    )
    h = train._mix64_nb(h)
    return _U64_1 if h == _U64_0 else h


@njit(inline="always")
def _mlp1_fast_buf(feats, W_hT, b_h, W_o, b_o, acc):
    h_dim = b_h.shape[0]
    in_dim = W_hT.shape[0]
    for j in range(h_dim):
        acc[j] = b_h[j]
    for i in range(in_dim):
        fi = feats[i]
        if fi != 0.0:
            for j in range(h_dim):
                acc[j] += fi * W_hT[i, j]
    logit = b_o
    for j in range(h_dim):
        logit += W_o[j] * math.tanh(acc[j])
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    ev = math.exp(logit)
    return ev / (1.0 + ev)


@njit(nogil=True)
def _ord_search_iter(
    root_us, root_them, root_ep, root_depth, root_alpha, root_beta,
    root_prev_idx, discount, W_hT, b_h, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals,
    killers, history, countermoves,
    moves_stack, scratch_feats, scratch_acc,
    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable,
    f_is_null, f_ply, f_prev_idx,
    stats,
    n_killers, use_hist, use_malus, use_cm, use_pvs, killers_before_caps,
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
    f_ply[0] = np.int64(1)
    f_prev_idx[0] = np.int64(root_prev_idx)
    sp = 0
    have_child = False
    child_value = 0.0
    while True:
        if not have_child:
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
            tt_move_code = np.int32(-1)
            tt_key = _U64_0
            tt_index = np.int64(0)
            if not immediate:
                tt_key = _state_hash(us, them, ep)
                bucket = np.int64(tt_key & tt_mask) << 1
                tt_index = bucket
                if depth > 0:
                    for slot in range(2):
                        idx = bucket + slot
                        if tt_keys[idx] == tt_key:
                            if tt_move_code < np.int32(0):
                                tt_move_code = tt_moves[idx]
                            if tt_depths[idx] == depth:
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
            if not immediate and depth <= 0:
                li = np.int64(tt_key & leaf_mask)
                if leaf_keys[li] == tt_key:
                    raw = leaf_vals[li]
                else:
                    stats[1] += 1
                    train._fill_features_nb(us, them, ep, scratch_feats)
                    raw = _mlp1_fast_buf(scratch_feats, W_hT, b_h, W_o, b_o, scratch_acc)
                    if raw < 1e-12:
                        raw = 1e-12
                    elif raw > _NEXTAFTER_1:
                        raw = _NEXTAFTER_1
                    leaf_keys[li] = tt_key
                    leaf_vals[li] = raw
                result = raw
                immediate = True
            if immediate:
                if sp == 0:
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
            if ordered_start < num_moves - 1 and (n_killers > 0 or use_hist or use_cm):
                if killers_before_caps:
                    q_start = ordered_start
                else:
                    q_start = ordered_start
                    while q_start < num_moves:
                        fl = moves_buf[q_start, 2]
                        tb = moves_buf[q_start, 1]
                        if (fl & _U64(5)) != _U64_0 or (tb & _RANK_8) != _U64_0:
                            q_start += 1
                        else:
                            break
                if q_start < num_moves - 1:
                    pos_ins = q_start
                    ply = f_ply[sp]
                    for kc in range(n_killers):
                        kcode = killers[ply, kc]
                        if kcode >= np.int32(0):
                            code = int(kcode)
                            kf = _U64_1 << _U64(code & 63)
                            kt = _U64_1 << _U64((code >> 6) & 63)
                            kfl = _U64((code >> 12) & 7)
                            for ri in range(pos_ins, num_moves):
                                if moves_buf[ri, 0] == kf and moves_buf[ri, 1] == kt and moves_buf[ri, 2] == kfl:
                                    if ri != pos_ins:
                                        for col in range(3):
                                            tmp = moves_buf[pos_ins, col]
                                            moves_buf[pos_ins, col] = moves_buf[ri, col]
                                            moves_buf[ri, col] = tmp
                                    pos_ins += 1
                                    break
                    if use_cm and pos_ins < num_moves - 1:
                        pidx = f_prev_idx[sp]
                        if pidx >= 0:
                            cmcode = countermoves[pidx]
                            if cmcode >= np.int32(0):
                                code = int(cmcode)
                                cf = _U64_1 << _U64(code & 63)
                                ct = _U64_1 << _U64((code >> 6) & 63)
                                cfl = _U64((code >> 12) & 7)
                                for ri in range(pos_ins, num_moves):
                                    if moves_buf[ri, 0] == cf and moves_buf[ri, 1] == ct and moves_buf[ri, 2] == cfl:
                                        if ri != pos_ins:
                                            for col in range(3):
                                                tmp = moves_buf[pos_ins, col]
                                                moves_buf[pos_ins, col] = moves_buf[ri, col]
                                                moves_buf[ri, col] = tmp
                                        pos_ins += 1
                                        break
                    if use_hist and pos_ins < num_moves - 1:
                        for i in range(pos_ins + 1, num_moves):
                            fbi = moves_buf[i, 0]
                            tbi = moves_buf[i, 1]
                            fli = moves_buf[i, 2]
                            si = history[(train._msb64(fbi) << 6) | train._msb64(tbi)]
                            j = i - 1
                            while j >= pos_ins:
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
            f_is_null[sp] = np.int8(0)
            from_bit = moves_buf[0, 0]
            to_bit = moves_buf[0, 1]
            flags = moves_buf[0, 2]
            c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, from_bit, to_bit, flags)
            low, high = train._child_window_nb(alpha, beta, discount)
            sp += 1
            f_us[sp] = c_us
            f_them[sp] = c_them
            f_ep[sp] = c_ep
            f_depth[sp] = depth - 1
            f_alpha[sp] = low
            f_beta[sp] = high
            f_ply[sp] = f_ply[sp - 1] + 1
            f_prev_idx[sp] = (train._msb64(from_bit) << 6) | train._msb64(to_bit)
            have_child = False
            continue
        us = f_us[sp]
        them = f_them[sp]
        ep = f_ep[sp]
        depth = f_depth[sp]
        alpha = f_alpha[sp]
        beta = f_beta[sp]
        k = f_move_idx[sp]
        moves_buf = moves_stack[sp + 1]
        from_bit = moves_buf[k, 0]
        to_bit = moves_buf[k, 1]
        flags = moves_buf[k, 2]
        value = 1.0 - child_value if is_undisc else half_gap + discount * (1.0 - child_value)
        if value > _NEXTAFTER_1:
            value = _NEXTAFTER_1
        if f_is_null[sp] != 0:
            f_is_null[sp] = np.int8(0)
            if alpha < value < beta:
                c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, from_bit, to_bit, flags)
                low, high = train._child_window_nb(alpha, beta, discount)
                sp += 1
                f_us[sp] = c_us
                f_them[sp] = c_them
                f_ep[sp] = c_ep
                f_depth[sp] = depth - 1
                f_alpha[sp] = low
                f_beta[sp] = high
                f_ply[sp] = f_ply[sp - 1] + 1
                f_prev_idx[sp] = (train._msb64(from_bit) << 6) | train._msb64(to_bit)
                have_child = False
                continue
        best = f_best[sp]
        if value > best:
            best = value
            f_best[sp] = best
            f_best_from[sp] = from_bit
            f_best_to[sp] = to_bit
            f_best_flags[sp] = flags
        if value > alpha:
            alpha = value
            f_alpha[sp] = alpha
        num_moves = f_num_moves[sp]
        next_idx = k + 1
        cutoff = alpha >= beta or best >= 1.0
        if cutoff or next_idx >= num_moves:
            if cutoff and (flags & _U64(5)) == _U64_0 and (to_bit & _RANK_8) == _U64_0:
                ply = f_ply[sp]
                kcode = train._encode_move_nb(from_bit, to_bit, flags)
                if n_killers == 1:
                    killers[ply, 0] = kcode
                elif n_killers >= 2:
                    if killers[ply, 0] != kcode:
                        killers[ply, 1] = killers[ply, 0]
                        killers[ply, 0] = kcode
                if use_cm:
                    pidx = f_prev_idx[sp]
                    if pidx >= 0:
                        countermoves[pidx] = kcode
                if use_hist:
                    bonus = depth * depth
                    hidx = (train._msb64(from_bit) << 6) | train._msb64(to_bit)
                    if use_malus:
                        history[hidx] += bonus - (history[hidx] * bonus) // 16384
                        for pi in range(k):
                            pfl = moves_buf[pi, 2]
                            ptb = moves_buf[pi, 1]
                            if (pfl & _U64(5)) == _U64_0 and (ptb & _RANK_8) == _U64_0:
                                pidx_m = (train._msb64(moves_buf[pi, 0]) << 6) | train._msb64(ptb)
                                history[pidx_m] += -bonus - (history[pidx_m] * bonus) // 16384
                    else:
                        history[hidx] += bonus
            if f_storable[sp] != 0:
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
                return best
            sp -= 1
            child_value = best
            have_child = True
            continue
        f_move_idx[sp] = next_idx
        from_bit = moves_buf[next_idx, 0]
        to_bit = moves_buf[next_idx, 1]
        flags = moves_buf[next_idx, 2]
        c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, from_bit, to_bit, flags)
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
        f_ply[sp] = f_ply[sp - 1] + 1
        f_prev_idx[sp] = (train._msb64(from_bit) << 6) | train._msb64(to_bit)
        have_child = False


@njit(nogil=True)
def ord_choose(
    us, them, ep, max_depth, discount, W_hT, b_h, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals, killers, history, countermoves,
    moves_stack, tmp_feats, scratch_acc, stats,
    n_killers, use_hist, use_malus, use_cm, use_pvs, killers_before_caps, asp_delta,
):
    moves_buf = moves_stack[0]
    num_moves = train._gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return _U64_0, _U64_0, _U64_0, 0.5
    best_from = moves_buf[0, 0]
    best_to = moves_buf[0, 1]
    best_flags = moves_buf[0, 2]
    best_val = 0.0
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
    f_is_null = np.empty(_STACK_DEPTH, dtype=np.int8)
    f_ply = np.empty(_STACK_DEPTH, dtype=np.int64)
    f_prev_idx = np.empty(_STACK_DEPTH, dtype=np.int64)
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
    remaining_bound = ai._NB_REMAINING_BOUND(us, them)
    prev_value = 0.5
    for depth in range(1, max_depth + 1):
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
        while True:
            alpha = asp_alpha
            beta = asp_beta
            local_best = 0
            local_value = -1.0
            for k in range(num_moves):
                fb = moves_buf[k, 0]
                tb = moves_buf[k, 1]
                fl = moves_buf[k, 2]
                if tb & _RANK_8:
                    value = 1.0
                else:
                    c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
                    pidx = (train._msb64(fb) << 6) | train._msb64(tb)
                    if use_pvs and k > 0:
                        edge = alpha + 1e-12
                        if edge > 1.0:
                            edge = 1.0
                        if edge > alpha and edge < beta:
                            low, high = train._child_window_nb(alpha, edge, discount)
                            opp = _ord_search_iter(
                                c_us, c_them, c_ep, depth - 1, low, high, pidx, discount,
                                W_hT, b_h, W_o, b_o,
                                tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                leaf_keys, leaf_vals, killers, history, countermoves,
                                moves_stack, tmp_feats, scratch_acc,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable,
                                f_is_null, f_ply, f_prev_idx, stats,
                                n_killers, use_hist, use_malus, use_cm, use_pvs, killers_before_caps,
                            )
                            value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                            if alpha < value < beta:
                                low, high = train._child_window_nb(alpha, beta, discount)
                                opp = _ord_search_iter(
                                    c_us, c_them, c_ep, depth - 1, low, high, pidx, discount,
                                    W_hT, b_h, W_o, b_o,
                                    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                    leaf_keys, leaf_vals, killers, history, countermoves,
                                    moves_stack, tmp_feats, scratch_acc,
                                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable,
                                    f_is_null, f_ply, f_prev_idx, stats,
                                    n_killers, use_hist, use_malus, use_cm, use_pvs, killers_before_caps,
                                )
                                value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                        else:
                            low, high = train._child_window_nb(alpha, beta, discount)
                            opp = _ord_search_iter(
                                c_us, c_them, c_ep, depth - 1, low, high, pidx, discount,
                                W_hT, b_h, W_o, b_o,
                                tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                leaf_keys, leaf_vals, killers, history, countermoves,
                                moves_stack, tmp_feats, scratch_acc,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable,
                                f_is_null, f_ply, f_prev_idx, stats,
                                n_killers, use_hist, use_malus, use_cm, use_pvs, killers_before_caps,
                            )
                            value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                    else:
                        low, high = train._child_window_nb(alpha, beta, discount)
                        opp = _ord_search_iter(
                            c_us, c_them, c_ep, depth - 1, low, high, pidx, discount,
                            W_hT, b_h, W_o, b_o,
                            tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                            leaf_keys, leaf_vals, killers, history, countermoves,
                            moves_stack, tmp_feats, scratch_acc,
                            f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                            f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                            f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable,
                            f_is_null, f_ply, f_prev_idx, stats,
                            n_killers, use_hist, use_malus, use_cm, use_pvs, killers_before_caps,
                        )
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
        best_from = moves_buf[local_best, 0]
        best_to = moves_buf[local_best, 1]
        best_flags = moves_buf[local_best, 2]
        best_val = local_value
        prev_value = local_value
        if local_value >= 1.0 or depth >= remaining_bound:
            break
        if local_best != 0:
            for col in range(3):
                tmp = moves_buf[0, col]
                moves_buf[0, col] = moves_buf[local_best, col]
                moves_buf[local_best, col] = tmp
    return best_from, best_to, best_flags, best_val


def main():
    model = ai.ValueNetwork.load(ROOT / "ai_model.json")
    positions = json.loads((OUT / "suite_48.json").read_text())
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_hT = np.ascontiguousarray(W_h.T)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)

    tt_size = 1 << 19
    tt_keys = np.zeros(tt_size, dtype=np.uint64)
    tt_depths = np.zeros(tt_size, dtype=np.int8)
    tt_flags = np.zeros(tt_size, dtype=np.int8)
    tt_values = np.zeros(tt_size, dtype=np.float64)
    tt_moves = np.full(tt_size, -1, dtype=np.int32)
    leaf_keys = np.zeros(1 << 20, dtype=np.uint64)
    leaf_vals = np.zeros(1 << 20, dtype=np.float64)
    killers = np.full((_STACK_DEPTH, 2), -1, dtype=np.int32)
    history = np.zeros(4096, dtype=np.int32)
    countermoves = np.full(4096, -1, dtype=np.int32)
    moves_stack = np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64)
    tmp_feats = np.empty(84, dtype=np.float64)
    scratch_acc = np.empty(32, dtype=np.float64)
    stats = np.zeros(2, dtype=np.int64)

    configs = [
        # (name, n_k, hist, malus, cm, pvs, k_before_caps, asp_delta)
        ("none_nopvs",      0, False, False, False, False, False, 0.0),
        ("none_pvs",        0, False, False, False, True,  False, 0.0),
        ("k1_pvs",          1, False, False, False, True,  False, 0.0),
        ("k2_pvs",          2, False, False, False, True,  False, 0.0),
        ("hist_only_pvs",   0, True,  False, False, True,  False, 0.0),
        ("hist_malus_pvs",  0, True,  True,  False, True,  False, 0.0),
        ("cm_only_pvs",     0, False, False, True,  True,  False, 0.0),
        ("k2_hist_nopvs",   2, True,  False, False, False, False, 0.0),
        ("k2_hist_pvs",     2, True,  False, False, True,  False, 0.0),
        ("k2_hmal_pvs",     2, True,  True,  False, True,  False, 0.0),
        ("k2_cm_hist_pvs",  2, True,  False, True,  True,  False, 0.0),
        ("k2_cm_hmal_pvs",  2, True,  True,  True,  True,  False, 0.0),
        ("k2_bcaps_h_pvs",  2, True,  False, False, True,  True,  0.0),
        ("k2_bcaps_cm_hm",  2, True,  True,  True,  True,  True,  0.0),
        ("k2_cm_h_asp015",  2, True,  False, True,  True,  False, 0.015),
        ("k2_cm_h_asp03",   2, True,  False, True,  True,  False, 0.03),
        ("k2_cm_h_asp06",   2, True,  False, True,  True,  False, 0.06),
        ("k2_bc_cm_h_a03",  2, True,  False, True,  True,  True,  0.03),
    ]

    # Warmup
    p0 = positions[0]
    ord_choose(
        _U64(p0["us"]), _U64(p0["them"]), _U64(p0["ep"]), np.int64(2), np.float64(0.98),
        W_hT, b_h, W_o, b_o, tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
        leaf_keys, leaf_vals, killers, history, countermoves,
        moves_stack, tmp_feats, scratch_acc, stats,
        2, True, True, True, True, False, 0.03,
    )

    print(f"=== ORDERING ABLATION (48 pos, depth=8, discount=0.98, leaf=1<<20, tt=2-tier 1<<19) ===")
    print(f"{'Config':16s} {'Nodes':>10s} {'Ratio':>6s} {'Leaves':>9s} {'TimeMs':>8s} {'MNPS':>6s} {'ValErr':>8s} {'MvDiff':>6s}")
    ref_vals = ref_moves = None
    ref_nodes = 0
    results = {}
    for name, nk, hist, malus, cm, pvs, kbc, asp in configs:
        tot_n = tot_l = 0
        tot_dt = 0.0
        vals = []
        moves = []
        for p in positions:
            tt_keys.fill(0); tt_depths.fill(0); tt_flags.fill(0); tt_values.fill(0.0); tt_moves.fill(-1)
            leaf_keys.fill(0); leaf_vals.fill(0.0)
            killers.fill(-1); history.fill(0); countermoves.fill(-1); stats.fill(0)
            t0 = time.perf_counter()
            fb, tb, fl, val = ord_choose(
                _U64(p["us"]), _U64(p["them"]), _U64(p["ep"]), np.int64(8), np.float64(0.98),
                W_hT, b_h, W_o, b_o, tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                leaf_keys, leaf_vals, killers, history, countermoves,
                moves_stack, tmp_feats, scratch_acc, stats,
                nk, hist, malus, cm, pvs, kbc, asp,
            )
            tot_dt += time.perf_counter() - t0
            tot_n += int(stats[0])
            tot_l += int(stats[1])
            vals.append(float(val))
            moves.append((int(fb), int(tb), int(fl)))
        if ref_vals is None:
            ref_vals, ref_moves, ref_nodes = vals, moves, tot_n
        verr = max(abs(a - b) for a, b in zip(vals, ref_vals))
        mdiff = sum(1 for a, b in zip(moves, ref_moves) if a != b)
        ms = tot_dt * 1000.0
        mnps = tot_n / tot_dt / 1e6
        ratio = tot_n / ref_nodes
        print(f"{name:16s} {tot_n:10,d} {ratio:6.3f} {tot_l:9,d} {ms:8.1f} {mnps:5.2f} {verr:8.2e} {mdiff:6d}")
        results[name] = {"nodes": tot_n, "ratio": ratio, "leaves": tot_l, "time_ms": ms, "mnps": mnps, "val_err": verr, "mv_diff": mdiff}

    (OUT / "ordering_ablation.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT / 'ordering_ablation.json'}")


if __name__ == "__main__":
    main()
