"""Fixed-depth and time-limited ablation benchmarks for Pawn Race Numba search."""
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
import pawnrace as pr
import ai
import train

assert ai._ensure_numba_play_helpers()

_U64 = np.uint64
_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_FULL = np.uint64(0xFFFFFFFFFFFFFFFF)
_RANK_2 = np.uint64(pr.RANK_2)
_RANK_6 = np.uint64(0xFF << 40)
_RANK_7 = np.uint64(pr.RANK_7)
_RANK_8 = np.uint64(pr.RANK_8)
_NOT_FILE_A = np.uint64(pr.NOT_FILE_A)
_NOT_FILE_H = np.uint64(pr.NOT_FILE_H)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_TT_SIZE = 1 << 19
_STACK_DEPTH = 132
_ABOVE = train._ABOVE_SAME_NP
_BELOW = train._BELOW_SAME_NP
_PASSED_AHEAD = train._PASSED_AHEAD_NP
_PASSED_BEHIND = train._PASSED_BEHIND_NP
_CONE = train._OWN_INTERCEPT_CONE_NP


@njit(inline="always")
def _mirror64(x):
    x = ((x & _U64(0x5555555555555555)) << _U64(1)) | (
        (x >> _U64(1)) & _U64(0x5555555555555555)
    )
    x = ((x & _U64(0x3333333333333333)) << _U64(2)) | (
        (x >> _U64(2)) & _U64(0x3333333333333333)
    )
    x = ((x & _U64(0x0F0F0F0F0F0F0F0F)) << _U64(4)) | (
        (x >> _U64(4)) & _U64(0x0F0F0F0F0F0F0F0F)
    )
    return x


@njit(inline="always")
def _canon_mirror(us, them, ep):
    mus = _mirror64(us)
    mthem = _mirror64(them)
    mep = _mirror64(ep)
    if mus < us or (mus == us and (mthem < them or (mthem == them and mep < ep))):
        return mus, mthem, mep, True
    return us, them, ep, False


@njit(inline="always")
def _mirror_move_code(code):
    # Flip file bits (lower 3 bits) of from_sq and to_sq
    from_sq = code & 63
    to_sq = (code >> 6) & 63
    flags = (code >> 12) & 7
    mfrom = from_sq ^ 7
    mto = to_sq ^ 7
    return np.int32(mfrom | (mto << 6) | (flags << 12))


@njit(inline="always")
def _state_hash(us, them, ep):
    h = (
        us
        ^ (them * _U64(0x9E3779B97F4A7C15))
        ^ (ep * _U64(0xC2B2AE3D27D4EB4F))
    )
    h = train._mix64_nb(h)
    if h == _U64_0:
        h = _U64_1
    return h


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


@njit(inline="always")
def _sound_d2_win_nb(us, them):
    cand = us & _RANK_6
    if cand == _U64_0:
        return False
    occupied = us | them
    empty = _FULL ^ occupied
    clear = cand & (empty >> _U64(8)) & (empty >> _U64(16))
    while clear:
        bit = clear & (_U64_0 - clear)
        clear ^= bit
        new_us = (us ^ bit) | (bit << _U64(8))
        c_us = train._flip64(them)
        c_them = train._flip64(new_us)
        if train._has_legal_move_nb(c_us, c_them, _U64_0) and not train._has_immediate_win_nb(c_us, c_them):
            return True
    return False


@njit(inline="always")
def _sound_multi_win_plies_nb(us, them):
    if _sound_d2_win_nb(us, them):
        return np.int64(3)
    occupied = us | them
    own_best = 99
    bits = us
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = train._msb64(bit)
        if not (occupied & _ABOVE[sq]) and not (them & _CONE[sq]):
            rank = sq >> 3
            dist = 7 - rank
            if rank == 1:
                dist -= 1
            if dist < own_best:
                own_best = dist
    if own_best == 99 or own_best <= 2:
        return np.int64(0)
    opp_lb = 99
    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = train._msb64(bit)
        rank = sq >> 3
        dist = rank
        if rank == 6:
            dist -= 1
        if dist < opp_lb:
            opp_lb = dist
    if own_best > opp_lb:
        return np.int64(0)
    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        qsq = train._msb64(bit)
        if not (occupied & _BELOW[qsq]) and not (us & _PASSED_BEHIND[qsq]):
            return np.int64(2 * own_best - 1)
    return np.int64(0)


@njit(inline="always")
def _gen_ordered_passer(us, them, ep, moves_buf):
    """Order: rank-7 captures, quiet promos, captures, EP, passed quiet pushes (high->low),
    other quiet pushes (high->low), doubles."""
    empty = _FULL ^ (us | them)
    count = 0
    rank7 = us & _RANK_7
    targets = ((rank7 & _NOT_FILE_A) << _U64(7)) & them
    while targets:
        to = targets & (_U64_0 - targets)
        targets ^= to
        moves_buf[count, 0] = to >> _U64(7)
        moves_buf[count, 1] = to
        moves_buf[count, 2] = _U64(1)
        count += 1
    targets = ((rank7 & _NOT_FILE_H) << _U64(9)) & them
    while targets:
        to = targets & (_U64_0 - targets)
        targets ^= to
        moves_buf[count, 0] = to >> _U64(9)
        moves_buf[count, 1] = to
        moves_buf[count, 2] = _U64(1)
        count += 1
    quiet_promos = (rank7 << _U64(8)) & empty
    while quiet_promos:
        to = _U64_1 << _U64(train._msb64(quiet_promos))
        quiet_promos ^= to
        moves_buf[count, 0] = to >> _U64(8)
        moves_buf[count, 1] = to
        moves_buf[count, 2] = _U64(0)
        count += 1
    rest = us & ~_RANK_7
    targets = ((rest & _NOT_FILE_A) << _U64(7)) & them
    while targets:
        to = targets & (_U64_0 - targets)
        targets ^= to
        moves_buf[count, 0] = to >> _U64(7)
        moves_buf[count, 1] = to
        moves_buf[count, 2] = _U64(1)
        count += 1
    targets = ((rest & _NOT_FILE_H) << _U64(9)) & them
    while targets:
        to = targets & (_U64_0 - targets)
        targets ^= to
        moves_buf[count, 0] = to >> _U64(9)
        moves_buf[count, 1] = to
        moves_buf[count, 2] = _U64(1)
        count += 1
    if ep:
        sources = (ep & _NOT_FILE_H) >> _U64(7)
        if sources & us:
            moves_buf[count, 0] = sources & (_U64_0 - sources)
            moves_buf[count, 1] = ep
            moves_buf[count, 2] = _U64(4)
            count += 1
        sources = (ep & _NOT_FILE_A) >> _U64(9)
        if sources & us:
            moves_buf[count, 0] = sources & (_U64_0 - sources)
            moves_buf[count, 1] = ep
            moves_buf[count, 2] = _U64(4)
            count += 1
    quiet = (rest << _U64(8)) & empty
    # Separate passed pawn pushes first (high rank down)
    non_passed_count = 0
    non_passed_fb = np.empty(16, dtype=np.uint64)
    non_passed_tb = np.empty(16, dtype=np.uint64)
    while quiet:
        sq = train._msb64(quiet)
        to = _U64_1 << _U64(sq)
        quiet ^= to
        fb = to >> _U64(8)
        if (them & _PASSED_AHEAD[sq]) == _U64_0:
            moves_buf[count, 0] = fb
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(0)
            count += 1
        else:
            non_passed_fb[non_passed_count] = fb
            non_passed_tb[non_passed_count] = to
            non_passed_count += 1
    for i in range(non_passed_count):
        moves_buf[count, 0] = non_passed_fb[i]
        moves_buf[count, 1] = non_passed_tb[i]
        moves_buf[count, 2] = _U64(0)
        count += 1
    doubles = (((us & _RANK_2) << _U64(8)) & empty) << _U64(8)
    doubles &= empty
    while doubles:
        to = doubles & (_U64_0 - doubles)
        doubles ^= to
        moves_buf[count, 0] = to >> _U64(16)
        moves_buf[count, 1] = to
        moves_buf[count, 2] = _U64(2)
        count += 1
    return count


# =========================================================================
# BASELINE (exact copy of ai._NB_SEARCH_ITER + _NB_CHOOSE_PLAY with stats)
# =========================================================================
@njit(nogil=True)
def _base_search_iter(
    root_us, root_them, root_ep, root_depth, root_alpha, root_beta,
    discount, W_h, b_h, W_o, b_o,
    tt_keys, tt_flags, tt_values, tt_moves,
    hint_keys, hint_moves, control,
    moves_stack, scratch_feats,
    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
    stats,
):
    mask = _U64(tt_keys.shape[0] - 1)
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
    f_us[0] = root_us
    f_them[0] = root_them
    f_ep[0] = root_ep
    f_depth[0] = root_depth
    f_alpha[0] = root_alpha
    f_beta[0] = root_beta
    sp = 0
    have_child = False
    child_value = 0.0
    while True:
        if control[0] != 0.0:
            return -1.0
        if not have_child:
            stats[0] += 1  # nodes
            us = f_us[sp]
            them = f_them[sp]
            ep = train._canonical_ep_nb(f_ep[sp], us)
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
            tt_key = train._tt_key_nb(us, them, ep, depth, discount)
            tt_index = np.int64(tt_key & mask)
            tt_move_code = np.int32(-1)
            if not immediate and tt_keys[tt_index] == tt_key:
                tt_move_code = tt_moves[tt_index]
                tt_flag = tt_flags[tt_index]
                tt_value = tt_values[tt_index]
                if tt_flag == np.int8(0):
                    result = tt_value
                    immediate = True
                    stats[2] += 1  # tt cutoffs
                elif tt_flag == np.int8(1):
                    if tt_value >= beta:
                        result = tt_value
                        immediate = True
                        stats[2] += 1
                    elif tt_value > alpha:
                        alpha = tt_value
                else:
                    if tt_value <= alpha:
                        result = tt_value
                        immediate = True
                        stats[2] += 1
                    elif tt_value < beta:
                        beta = tt_value
            hint_key = train._tt_key_nb(us, them, ep, 0, discount)
            hint_index = np.int64(hint_key & mask)
            hint_move_code = np.int32(-1)
            if not immediate and hint_keys[hint_index] == hint_key:
                hint_move_code = hint_moves[hint_index]
            proven_lb = 0.0
            if not immediate:
                win_plies = train._unstoppable_win_plies_nb(us, them)
                if win_plies == 1:
                    if discount == 1.0:
                        result = _NEXTAFTER_1
                        immediate = True
                    else:
                        exponent = win_plies - 1 if win_plies > 1 else 0
                        proven_lb = 0.5 * (1.0 + discount ** exponent)
                        if proven_lb >= beta:
                            result = proven_lb
                            immediate = True
                        elif proven_lb > alpha:
                            alpha = proven_lb
            if not immediate and depth <= 0:
                if not train._has_legal_move_nb(us, them, ep):
                    result = 0.5
                else:
                    stats[1] += 1  # leaves evaluated
                    train._fill_features_nb(us, them, ep, scratch_feats)
                    raw = ai._NB_MLP1_PREDICT(scratch_feats, W_h, b_h, W_o, b_o)
                    if raw < 1e-12:
                        raw = 1e-12
                    elif raw > _NEXTAFTER_1:
                        raw = _NEXTAFTER_1
                    if proven_lb > raw:
                        result = proven_lb
                    else:
                        if storable:
                            tt_keys[tt_index] = tt_key
                            tt_flags[tt_index] = np.int8(0)
                            tt_values[tt_index] = raw
                            tt_moves[tt_index] = np.int32(-1)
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
            move_code = tt_move_code
            if move_code < np.int32(0):
                move_code = hint_move_code
            if move_code >= np.int32(0):
                code = int(move_code)
                target_from = _U64_1 << _U64(code & 63)
                target_to = _U64_1 << _U64((code >> 6) & 63)
                target_flags = _U64((code >> 12) & 7)
                for reorder_idx in range(num_moves):
                    if (
                        moves_buf[reorder_idx, 0] == target_from
                        and moves_buf[reorder_idx, 1] == target_to
                        and moves_buf[reorder_idx, 2] == target_flags
                    ):
                        if reorder_idx != 0:
                            for col in range(3):
                                tmp = moves_buf[0, col]
                                moves_buf[0, col] = moves_buf[reorder_idx, col]
                                moves_buf[reorder_idx, col] = tmp
                        break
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
            have_child = False
            continue
        us = f_us[sp]
        them = f_them[sp]
        ep = train._canonical_ep_nb(f_ep[sp], us)
        depth = f_depth[sp]
        alpha = f_alpha[sp]
        beta = f_beta[sp]
        k = f_move_idx[sp]
        moves_buf = moves_stack[sp + 1]
        from_bit = moves_buf[k, 0]
        to_bit = moves_buf[k, 1]
        flags = moves_buf[k, 2]
        c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, from_bit, to_bit, flags)
        if child_value < 0.0:
            return -1.0
        if not train._has_legal_move_nb(c_us, c_them, c_ep):
            value = 0.5
        else:
            value = 1.0 - child_value if is_undisc else half_gap + discount * (1.0 - child_value)
            if value > _NEXTAFTER_1:
                value = _NEXTAFTER_1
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
        if alpha >= beta or best >= 1.0 or next_idx >= num_moves:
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
                tt_index = f_tt_index[sp]
                tt_keys[tt_index] = f_tt_key[sp]
                tt_flags[tt_index] = tt_flag
                tt_values[tt_index] = best
                move_code_out = train._encode_move_nb(f_best_from[sp], f_best_to[sp], f_best_flags[sp])
                tt_moves[tt_index] = move_code_out
                hint_key = train._tt_key_nb(us, them, ep, 0, discount)
                hint_index = np.int64(hint_key & mask)
                hint_keys[hint_index] = hint_key
                hint_moves[hint_index] = move_code_out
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
        low, high = train._child_window_nb(alpha, beta, discount)
        sp += 1
        f_us[sp] = c_us
        f_them[sp] = c_them
        f_ep[sp] = c_ep
        f_depth[sp] = depth - 1
        f_alpha[sp] = low
        f_beta[sp] = high
        have_child = False


@njit(nogil=True)
def base_choose_play(
    us, them, ep, max_depth, discount, W_h, b_h, W_o, b_o,
    tt_keys, tt_flags, tt_values, tt_moves, hint_keys, hint_moves,
    control, moves_stack, tmp_feats, stats,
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
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
    remaining_bound = ai._NB_REMAINING_BOUND(us, them)
    for depth in range(1, max_depth + 1):
        if control[0] != 0.0:
            break
        alpha = 0.0
        local_best = 0
        local_value = -1.0
        aborted = False
        for k in range(num_moves):
            if control[0] != 0.0:
                aborted = True
                break
            from_bit = moves_buf[k, 0]
            to_bit = moves_buf[k, 1]
            flags = moves_buf[k, 2]
            if to_bit & _RANK_8:
                value = 1.0
            else:
                c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, from_bit, to_bit, flags)
                low, high = train._child_window_nb(alpha, 1.0, discount)
                opponent = _base_search_iter(
                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                    W_h, b_h, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves, hint_keys, hint_moves,
                    control, moves_stack, tmp_feats,
                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                    stats,
                )
                if opponent < 0.0:
                    aborted = True
                    break
                if not train._has_legal_move_nb(c_us, c_them, c_ep):
                    value = 0.5
                else:
                    value = 1.0 - opponent if is_undisc else half_gap + discount * (1.0 - opponent)
                    if value > _NEXTAFTER_1:
                        value = _NEXTAFTER_1
            if value > local_value:
                local_value = value
                local_best = k
            if value > alpha:
                alpha = value
            if alpha >= 1.0:
                break
        if aborted:
            break
        best_from = moves_buf[local_best, 0]
        best_to = moves_buf[local_best, 1]
        best_flags = moves_buf[local_best, 2]
        best_val = local_value
        completed = np.int64(depth)
        if local_value >= 1.0 or depth >= remaining_bound:
            break
        if local_best != 0:
            for col in range(3):
                tmp = moves_buf[0, col]
                moves_buf[0, col] = moves_buf[local_best, col]
                moves_buf[local_best, col] = tmp
    return best_from, best_to, best_flags, best_val, completed


# =========================================================================
# PARAMETERIZED OPTIMIZED SEARCH ENGINE
# =========================================================================
# tt_mode:
#   0 = baseline direct-mapped with depth hashed into key + separate hint table
#   1 = depth-independent 1-tier (depth-preferred, keep move) + separate leaf cache
#   2 = depth-independent 2-tier bucket (slot 0 deep, slot 1 always) + separate leaf cache
# use_pvs: bool
# use_asp: bool (aspiration windows in iterative deepening)
# use_kh: bool (2 killers per ply + history heuristic)
# use_passer_order: bool (passed pawn pushes ahead of other quiet pushes)
# mirror_mode:
#   0 = off
#   1 = mirror move hints only (100% value-preserving!)
#   2 = mirror TT & leaf cache (NOT exact on non-symmetric MLP)
# unstop_mode:
#   0 = off (dead win_plies==1 removed)
#   1 = sound d=2 exact 3-ply check
#   2 = sound multi-ply (d=2 exact + d>=3 safe non-stalemate pawn bound)
# fast_mlp: bool (sparse-transposed W_hT)
@njit(nogil=True)
def _opt_search_iter(
    root_us, root_them, root_ep, root_depth, root_alpha, root_beta,
    discount, W_h, b_h, W_hT, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals,
    hint_keys, hint_moves,
    killers, history,
    control, moves_stack, scratch_feats, scratch_acc,
    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
    f_is_null, f_ply,
    stats, node_tick,
    tt_mode, use_pvs, use_kh, use_passer_order, mirror_mode, unstop_mode, fast_mlp,
):
    tt_mask = _U64(tt_keys.shape[0] - 1) if tt_mode < 2 else _U64((tt_keys.shape[0] >> 1) - 1)
    leaf_mask = _U64(leaf_keys.shape[0] - 1)
    hint_mask = _U64(hint_keys.shape[0] - 1)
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
            mirrored = False
            if not immediate:
                if mirror_mode == 2:
                    cus, cthem, cep, mirrored = _canon_mirror(us, them, ep)
                    base_key = _state_hash(cus, cthem, cep)
                else:
                    base_key = _state_hash(us, them, ep)
                if tt_mode == 0:
                    tt_key = train._mix64_nb(base_key ^ _U64(depth))
                    if tt_key == _U64_0:
                        tt_key = _U64_1
                    tt_index = np.int64(tt_key & tt_mask)
                    if tt_keys[tt_index] == tt_key:
                        tt_move_code = tt_moves[tt_index]
                        tt_flag = tt_flags[tt_index]
                        tt_value = tt_values[tt_index]
                        if tt_flag == np.int8(0):
                            result = tt_value
                            immediate = True
                            stats[2] += 1
                        elif tt_flag == np.int8(1):
                            if tt_value >= beta:
                                result = tt_value
                                immediate = True
                                stats[2] += 1
                            elif tt_value > alpha:
                                alpha = tt_value
                        else:
                            if tt_value <= alpha:
                                result = tt_value
                                immediate = True
                                stats[2] += 1
                            elif tt_value < beta:
                                beta = tt_value
                    if not immediate:
                        hi = np.int64(base_key & hint_mask)
                        if hint_keys[hi] == base_key:
                            tt_move_code = hint_moves[hi] if tt_move_code < np.int32(0) else tt_move_code
                elif tt_mode == 1:
                    tt_key = base_key
                    tt_index = np.int64(tt_key & tt_mask)
                    if depth > 0 and tt_keys[tt_index] == tt_key:
                        tt_move_code = tt_moves[tt_index]
                        if tt_depths[tt_index] == depth:
                            tt_flag = tt_flags[tt_index]
                            tt_value = tt_values[tt_index]
                            if tt_flag == np.int8(0):
                                result = tt_value
                                immediate = True
                                stats[2] += 1
                            elif tt_flag == np.int8(1):
                                if tt_value >= beta:
                                    result = tt_value
                                    immediate = True
                                    stats[2] += 1
                                elif tt_value > alpha:
                                    alpha = tt_value
                            else:
                                if tt_value <= alpha:
                                    result = tt_value
                                    immediate = True
                                    stats[2] += 1
                                elif tt_value < beta:
                                    beta = tt_value
                else:
                    # 2-tier bucket: slot 0 = depth-preferred, slot 1 = always-replace
                    tt_key = base_key
                    bucket = np.int64(tt_key & tt_mask) << 1
                    tt_index = bucket
                    if depth > 0:
                        for slot in range(2):
                            idx = bucket + slot
                            if tt_keys[idx] == tt_key:
                                if tt_move_code < np.int32(0):
                                    tt_move_code = tt_moves[idx]
                                if (tt_depths[idx] >= depth) if tt_mode == 3 else (tt_depths[idx] == depth):
                                    tt_flag = tt_flags[idx]
                                    tt_value = tt_values[idx]
                                    if tt_flag == np.int8(0):
                                        result = tt_value
                                        immediate = True
                                        stats[2] += 1
                                    elif tt_flag == np.int8(1):
                                        if tt_value >= beta:
                                            result = tt_value
                                            immediate = True
                                            stats[2] += 1
                                        elif tt_value > alpha:
                                            alpha = tt_value
                                    else:
                                        if tt_value <= alpha:
                                            result = tt_value
                                            immediate = True
                                            stats[2] += 1
                                        elif tt_value < beta:
                                            beta = tt_value
                                    break
                if mirror_mode == 2 and mirrored and tt_move_code >= np.int32(0):
                    tt_move_code = _mirror_move_code(tt_move_code)
                if mirror_mode == 1 and tt_move_code < np.int32(0) and not immediate:
                    cus, cthem, cep, mir = _canon_mirror(us, them, ep)
                    hk = _state_hash(cus, cthem, cep)
                    hi = np.int64(hk & hint_mask)
                    if hint_keys[hi] == hk:
                        mc = hint_moves[hi]
                        if mc >= np.int32(0):
                            tt_move_code = _mirror_move_code(mc) if mir else mc
            if not immediate and unstop_mode > 0:
                if unstop_mode == 1:
                    wp = np.int64(3) if _sound_d2_win_nb(us, them) else np.int64(0)
                else:
                    wp = _sound_multi_win_plies_nb(us, them)
                if wp > 0:
                    if is_undisc:
                        result = _NEXTAFTER_1
                        immediate = True
                    else:
                        pv = 0.5 * (1.0 + discount ** (wp - 1))
                        if pv > _NEXTAFTER_1:
                            pv = _NEXTAFTER_1
                        if wp == 3:
                            # Exact 3-ply win (since _has_immediate_win was False)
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
                # Separate leaf cache when tt_mode != 0
                if tt_mode != 0:
                    lk = tt_key
                    li = np.int64(lk & leaf_mask)
                    if leaf_keys[li] == lk:
                        raw = leaf_vals[li]
                        stats[3] += 1  # leaf cache hits
                    else:
                        stats[1] += 1
                        train._fill_features_nb(us, them, ep, scratch_feats)
                        if fast_mlp:
                            raw = _mlp1_fast_buf(scratch_feats, W_hT, b_h, W_o, b_o, scratch_acc)
                        else:
                            raw = ai._NB_MLP1_PREDICT(scratch_feats, W_h, b_h, W_o, b_o)
                        if raw < 1e-12:
                            raw = 1e-12
                        elif raw > _NEXTAFTER_1:
                            raw = _NEXTAFTER_1
                        leaf_keys[li] = lk
                        leaf_vals[li] = raw
                    result = proven_lb if proven_lb > raw else raw
                else:
                    stats[1] += 1
                    train._fill_features_nb(us, them, ep, scratch_feats)
                    if fast_mlp:
                        raw = _mlp1_fast_buf(scratch_feats, W_hT, b_h, W_o, b_o, scratch_acc)
                    else:
                        raw = ai._NB_MLP1_PREDICT(scratch_feats, W_h, b_h, W_o, b_o)
                    if raw < 1e-12:
                        raw = 1e-12
                    elif raw > _NEXTAFTER_1:
                        raw = _NEXTAFTER_1
                    if proven_lb > raw:
                        result = proven_lb
                    else:
                        if storable:
                            tt_keys[tt_index] = tt_key
                            tt_flags[tt_index] = np.int8(0)
                            tt_values[tt_index] = raw
                            tt_moves[tt_index] = np.int32(-1)
                        result = raw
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
            if use_passer_order:
                num_moves = _gen_ordered_passer(us, them, ep, moves_buf)
            else:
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
            # Move ordering: TT move first, then killers, then history on quiet/double moves
            ordered_start = 0
            if tt_move_code >= np.int32(0):
                code = int(tt_move_code)
                target_from = _U64_1 << _U64(code & 63)
                target_to = _U64_1 << _U64((code >> 6) & 63)
                target_flags = _U64((code >> 12) & 7)
                for ri in range(num_moves):
                    if (
                        moves_buf[ri, 0] == target_from
                        and moves_buf[ri, 1] == target_to
                        and moves_buf[ri, 2] == target_flags
                    ):
                        if ri != 0:
                            for col in range(3):
                                tmp = moves_buf[0, col]
                                moves_buf[0, col] = moves_buf[ri, col]
                                moves_buf[ri, col] = tmp
                        ordered_start = 1
                        break
            if use_kh and ordered_start < num_moves - 1:
                ply = f_ply[sp]
                k1 = killers[ply, 0]
                k2 = killers[ply, 1]
                # First place non-capture killer moves after captures (or right after TT move)
                # Keep rank-7 promos/captures in front; only reorder quiet/double block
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
                    for kc in range(2):
                        kcode = k1 if kc == 0 else k2
                        if kcode >= np.int32(0):
                            code = int(kcode)
                            kf = _U64_1 << _U64(code & 63)
                            kt = _U64_1 << _U64((code >> 6) & 63)
                            kfl = _U64((code >> 12) & 7)
                            for ri in range(pos_ins, num_moves):
                                if (
                                    moves_buf[ri, 0] == kf
                                    and moves_buf[ri, 1] == kt
                                    and moves_buf[ri, 2] == kfl
                                ):
                                    if ri != pos_ins:
                                        for col in range(3):
                                            tmp = moves_buf[pos_ins, col]
                                            moves_buf[pos_ins, col] = moves_buf[ri, col]
                                            moves_buf[ri, col] = tmp
                                    pos_ins += 1
                                    break
                    # Simple insertion sort by history score for remaining quiet moves
                    if pos_ins < num_moves - 1:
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
            f_proven_lb[sp] = proven_lb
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
            have_child = False
            continue
        # Child returned into frame sp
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
        from_bit = moves_buf[k, 0]
        to_bit = moves_buf[k, 1]
        flags = moves_buf[k, 2]
        # Convert child value (no redundant _apply_move or _has_legal_move!)
        # Wait: if child had NO legal moves, child ALREADY returned 0.5!
        # Let's double-check: when `us` plays a move leaving `c_us, c_them, c_ep` with NO legal moves,
        # in the child frame, if `c_us == 0` -> returns 0.5; if not has_legal_move -> returns 0.5!
        # With discount != 1.0, baseline returned 0.5 (NOT discounted 0.5! Wait: 0.5*(1-d) + d*(1-0.5) = 0.5!!).
        # EXACTLY 0.5!! `half_gap + discount * (1.0 - 0.5) == 0.5`!
        value = 1.0 - child_value if is_undisc else half_gap + discount * (1.0 - child_value)
        if value > _NEXTAFTER_1:
            value = _NEXTAFTER_1
        # PVS re-search check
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
                have_child = False
                stats[4] += 1  # pvs researches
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
            if cutoff and use_kh and (flags & _U64(5)) == _U64_0 and (to_bit & _RANK_8) == _U64_0:
                ply = f_ply[sp]
                kcode = train._encode_move_nb(from_bit, to_bit, flags)
                if killers[ply, 0] != kcode:
                    killers[ply, 1] = killers[ply, 0]
                    killers[ply, 0] = kcode
                hidx = (train._msb64(from_bit) << 6) | train._msb64(to_bit)
                history[hidx] += depth * depth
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
                if mirror_mode == 2:
                    _, _, _, mir = _canon_mirror(us, them, ep)
                    store_move = _mirror_move_code(move_code_out) if mir else move_code_out
                else:
                    store_move = move_code_out
                if tt_mode == 0:
                    tt_index = f_tt_index[sp]
                    tt_keys[tt_index] = tt_key
                    tt_flags[tt_index] = tt_flag
                    tt_values[tt_index] = best
                    tt_moves[tt_index] = store_move
                    bk = _state_hash(us, them, ep)
                    hi = np.int64(bk & hint_mask)
                    hint_keys[hi] = bk
                    hint_moves[hi] = store_move
                elif tt_mode == 1:
                    tt_index = f_tt_index[sp]
                    same_pos = tt_keys[tt_index] == tt_key
                    if (not same_pos) or depth >= tt_depths[tt_index] or (
                        depth == tt_depths[tt_index] and tt_flag == np.int8(0)
                    ):
                        tt_keys[tt_index] = tt_key
                        tt_depths[tt_index] = np.int8(depth)
                        tt_flags[tt_index] = tt_flag
                        tt_values[tt_index] = best
                        tt_moves[tt_index] = store_move
                else:
                    # 2-tier: slot 0 = depth-preferred, slot 1 = always-replace
                    bucket = f_tt_index[sp]
                    s0 = bucket
                    s1 = bucket + 1
                    d8 = np.int8(depth)
                    if tt_keys[s0] == tt_key:
                        if d8 > tt_depths[s0] or (d8 == tt_depths[s0] and (tt_flag == np.int8(0) or tt_flags[s0] != np.int8(0))):
                            tt_depths[s0] = d8
                            tt_flags[s0] = tt_flag
                            tt_values[s0] = best
                            tt_moves[s0] = store_move
                    elif tt_keys[s0] == _U64_0 or d8 >= tt_depths[s0]:
                        # Demote old slot 0 to slot 1
                        tt_keys[s1] = tt_keys[s0]
                        tt_depths[s1] = tt_depths[s0]
                        tt_flags[s1] = tt_flags[s0]
                        tt_values[s1] = tt_values[s0]
                        tt_moves[s1] = tt_moves[s0]
                        tt_keys[s0] = tt_key
                        tt_depths[s0] = d8
                        tt_flags[s0] = tt_flag
                        tt_values[s0] = best
                        tt_moves[s0] = store_move
                    else:
                        tt_keys[s1] = tt_key
                        tt_depths[s1] = d8
                        tt_flags[s1] = tt_flag
                        tt_values[s1] = best
                        tt_moves[s1] = store_move
                if mirror_mode == 1:
                    cus, cthem, cep, mir = _canon_mirror(us, them, ep)
                    hk = _state_hash(cus, cthem, cep)
                    hi = np.int64(hk & hint_mask)
                    hint_keys[hi] = hk
                    hint_moves[hi] = _mirror_move_code(move_code_out) if mir else move_code_out
            if sp == 0:
                node_tick[0] = ticks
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
        have_child = False


@njit(nogil=True)
def opt_choose_play(
    us, them, ep, max_depth, discount, W_h, b_h, W_hT, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals,
    hint_keys, hint_moves,
    killers, history,
    control, moves_stack, tmp_feats, scratch_acc, stats,
    tt_mode, use_pvs, use_asp, use_kh, use_passer_order, mirror_mode, unstop_mode, fast_mlp,
):
    moves_buf = moves_stack[0]
    if use_passer_order:
        num_moves = _gen_ordered_passer(us, them, ep, moves_buf)
    else:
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
    f_ply = np.empty(_STACK_DEPTH, dtype=np.int64)
    node_tick = np.zeros(1, dtype=np.int64)
    is_undisc = discount == 1.0
    half_gap = 0.5 * (1.0 - discount)
    remaining_bound = ai._NB_REMAINING_BOUND(us, them)
    prev_value = 0.5
    if use_kh:
        history[:] = history >> 1
    for depth in range(1, max_depth + 1):
        if control[0] != 0.0:
            break
        if use_asp and depth >= 3 and 0.0 < prev_value < 1.0:
            delta = 0.03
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
                from_bit = moves_buf[k, 0]
                to_bit = moves_buf[k, 1]
                flags = moves_buf[k, 2]
                if to_bit & _RANK_8:
                    value = 1.0
                else:
                    c_us, c_them, c_ep = train._apply_move_nb(us, them, ep, from_bit, to_bit, flags)
                    if use_pvs and k > 0:
                        edge = alpha + 1e-12
                        if edge > 1.0:
                            edge = 1.0
                        if edge > alpha and edge < beta:
                            low, high = train._child_window_nb(alpha, edge, discount)
                            opp = _opt_search_iter(
                                c_us, c_them, c_ep, depth - 1, low, high, discount,
                                W_h, b_h, W_hT, W_o, b_o,
                                tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                leaf_keys, leaf_vals, hint_keys, hint_moves, killers, history,
                                control, moves_stack, tmp_feats, scratch_acc,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                                f_is_null, f_ply, stats, node_tick,
                                tt_mode, use_pvs, use_kh, use_passer_order, mirror_mode, unstop_mode, fast_mlp,
                            )
                            if opp < 0.0:
                                aborted = True
                                break
                            value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                            if alpha < value < beta:
                                stats[4] += 1
                                low, high = train._child_window_nb(alpha, beta, discount)
                                opp = _opt_search_iter(
                                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                                    W_h, b_h, W_hT, W_o, b_o,
                                    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                    leaf_keys, leaf_vals, hint_keys, hint_moves, killers, history,
                                    control, moves_stack, tmp_feats, scratch_acc,
                                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                                    f_is_null, f_ply, stats, node_tick,
                                    tt_mode, use_pvs, use_kh, use_passer_order, mirror_mode, unstop_mode, fast_mlp,
                                )
                                if opp < 0.0:
                                    aborted = True
                                    break
                                value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                        else:
                            low, high = train._child_window_nb(alpha, beta, discount)
                            opp = _opt_search_iter(
                                c_us, c_them, c_ep, depth - 1, low, high, discount,
                                W_h, b_h, W_hT, W_o, b_o,
                                tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                                leaf_keys, leaf_vals, hint_keys, hint_moves, killers, history,
                                control, moves_stack, tmp_feats, scratch_acc,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                                f_is_null, f_ply, stats, node_tick,
                                tt_mode, use_pvs, use_kh, use_passer_order, mirror_mode, unstop_mode, fast_mlp,
                            )
                            if opp < 0.0:
                                aborted = True
                                break
                            value = 1.0 - opp if is_undisc else half_gap + discount * (1.0 - opp)
                    else:
                        low, high = train._child_window_nb(alpha, beta, discount)
                        opp = _opt_search_iter(
                            c_us, c_them, c_ep, depth - 1, low, high, discount,
                            W_h, b_h, W_hT, W_o, b_o,
                            tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                            leaf_keys, leaf_vals, hint_keys, hint_moves, killers, history,
                            control, moves_stack, tmp_feats, scratch_acc,
                            f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                            f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                            f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb,
                            f_is_null, f_ply, stats, node_tick,
                            tt_mode, use_pvs, use_kh, use_passer_order, mirror_mode, unstop_mode, fast_mlp,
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
                # Fail low
                delta *= 2.5
                asp_alpha = prev_value - delta
                if asp_alpha < 0.0 or delta > 0.4:
                    asp_alpha = 0.0
                continue
            if asp_beta < 1.0 and local_value >= asp_beta:
                # Fail high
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


def make_tables():
    return {
        "tt_keys": np.zeros(_TT_SIZE, dtype=np.uint64),
        "tt_depths": np.zeros(_TT_SIZE, dtype=np.int8),
        "tt_flags": np.zeros(_TT_SIZE, dtype=np.int8),
        "tt_values": np.zeros(_TT_SIZE, dtype=np.float64),
        "tt_moves": np.full(_TT_SIZE, -1, dtype=np.int32),
        "leaf_keys": np.zeros(_TT_SIZE, dtype=np.uint64),
        "leaf_vals": np.zeros(_TT_SIZE, dtype=np.float64),
        "hint_keys": np.zeros(_TT_SIZE, dtype=np.uint64),
        "hint_moves": np.full(_TT_SIZE, -1, dtype=np.int32),
        "killers": np.full((_STACK_DEPTH, 2), -1, dtype=np.int32),
        "history": np.zeros(4096, dtype=np.int32),
        "moves_stack": np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64),
        "tmp_feats": np.empty(84, dtype=np.float64),
        "scratch_acc": np.empty(32, dtype=np.float64),
        "control": np.zeros(1, dtype=np.float64),
        "stats": np.zeros(5, dtype=np.int64),
    }


def clear_tables(t):
    t["tt_keys"].fill(0)
    t["tt_depths"].fill(0)
    t["tt_flags"].fill(0)
    t["tt_values"].fill(0.0)
    t["tt_moves"].fill(-1)
    t["leaf_keys"].fill(0)
    t["leaf_vals"].fill(0.0)
    t["hint_keys"].fill(0)
    t["hint_moves"].fill(-1)
    t["killers"].fill(-1)
    t["history"].fill(0)
    t["control"].fill(0.0)
    t["stats"].fill(0)


VARIANTS = [
    # (name, cfg_dict, exact_check)
    ("baseline", None, True),
    ("v1_clean", dict(tt_mode=0, use_pvs=False, use_asp=False, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v2_tt1_leaf", dict(tt_mode=1, use_pvs=False, use_asp=False, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v3_tt2_leaf", dict(tt_mode=2, use_pvs=False, use_asp=False, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v3b_tt2_ge", dict(tt_mode=3, use_pvs=False, use_asp=False, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), False),
    ("v4_pvs", dict(tt_mode=2, use_pvs=True, use_asp=False, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v4b_pvs_ge", dict(tt_mode=3, use_pvs=True, use_asp=False, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), False),
    ("v5_pvs_asp", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=False, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v6_pvs_kh", dict(tt_mode=2, use_pvs=True, use_asp=False, use_kh=True, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v7_pvs_kh_asp", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v7b_ge_kh_asp", dict(tt_mode=3, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=False), False),
    ("v8_passer_ord", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=True, mirror_mode=0, unstop_mode=0, fast_mlp=False), True),
    ("v9_mirror_hint", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=1, unstop_mode=0, fast_mlp=False), True),
    ("v10_mirror_tt", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=2, unstop_mode=0, fast_mlp=False), False),
    ("v11_unstop_d2", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=0, unstop_mode=1, fast_mlp=False), False),
    ("v12_unstop_mul", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=0, unstop_mode=2, fast_mlp=False), False),
    ("v13_fast_mlp", dict(tt_mode=2, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=0, unstop_mode=0, fast_mlp=True), True),
    ("v14_best_combo", dict(tt_mode=3, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=1, unstop_mode=2, fast_mlp=True), False),
]


def run_one(name, cfg, us, them, ep, depth, discount, W_h, b_h, W_hT, W_o, b_o, t):
    clear_tables(t)
    t0 = time.perf_counter()
    if cfg is None:
        fb, tb, fl, val, comp = base_choose_play(
            _U64(us), _U64(them), _U64(ep), np.int64(depth), np.float64(discount),
            W_h, b_h, W_o, b_o,
            t["tt_keys"], t["tt_flags"], t["tt_values"], t["tt_moves"],
            t["hint_keys"], t["hint_moves"],
            t["control"], t["moves_stack"], t["tmp_feats"], t["stats"],
        )
    else:
        fb, tb, fl, val, comp = opt_choose_play(
            _U64(us), _U64(them), _U64(ep), np.int64(depth), np.float64(discount),
            W_h, b_h, W_hT, W_o, b_o,
            t["tt_keys"], t["tt_depths"], t["tt_flags"], t["tt_values"], t["tt_moves"],
            t["leaf_keys"], t["leaf_vals"], t["hint_keys"], t["hint_moves"],
            t["killers"], t["history"],
            t["control"], t["moves_stack"], t["tmp_feats"], t["scratch_acc"], t["stats"],
            cfg["tt_mode"], cfg["use_pvs"], cfg["use_asp"], cfg["use_kh"],
            cfg["use_passer_order"], cfg["mirror_mode"], cfg["unstop_mode"], cfg["fast_mlp"],
        )
    dt = time.perf_counter() - t0
    return (int(fb), int(tb), int(fl)), float(val), int(comp), dt, t["stats"].copy()


def main():
    model = ai.ValueNetwork.load(ROOT / "ai_model.json")
    positions = json.loads((OUT / "suite_48.json").read_text())
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_hT = np.ascontiguousarray(W_h.T)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    t = make_tables()

    # Warmup all kernels
    p0 = positions[0]
    for name, cfg, _ in VARIANTS:
        run_one(name, cfg, p0["us"], p0["them"], p0["ep"], 2, 0.98, W_h, b_h, W_hT, W_o, b_o, t)
    print("Warmup done.")

    # Quick check that base_choose_play matches real ai._NB_CHOOSE_PLAY
    real_backend = ai.NumbaPlayBackend(model, discount=0.98)
    mismatches_real = 0
    for p in positions[:12]:
        real_backend.tt_keys.fill(0)
        real_backend.hint_keys.fill(0)
        rm = real_backend.choose_move(p["us"], p["them"], p["ep"], max_depth=6, time_limit=None, stop_event=None)
        bm, bv, bc, _, _ = run_one("baseline", None, p["us"], p["them"], p["ep"], 6, 0.98, W_h, b_h, W_hT, W_o, b_o, t)
        if rm != bm:
            mismatches_real += 1
            print(f"REAL MISMATCH: real={rm} base={bm}")
    print(f"Verification vs actual ai.NumbaPlayBackend (12 pos, d=6, disc=0.98): {mismatches_real} mismatches")

    # Note: fix stalemate edge case check notice
    # Run fixed-depth benchmarks on suite_48 for d=6, 7, 8 (and 24 pos for d=9 to stay fast)
    all_results = {}
    for discount in (0.98, 1.0):
        print(f"\n================ DISCOUNT = {discount} ================")
        all_results[str(discount)] = {}
        for depth in (6, 7, 8):
            subset = positions
            print(f"\n--- Fixed Depth {depth} ({len(subset)} positions, discount={discount}) ---")
            print(f"{'Variant':16s} {'Nodes':>10s} {'Ratio':>6s} {'Leaves':>9s} {'LHit%':>6s} {'TTCut%':>6s} {'TimeMs':>8s} {'SpdUp':>6s} {'MNPS':>6s} {'ValErr':>8s} {'MvDiff':>6s}")
            base_ref = None
            base_nodes = 0
            base_ms = 0.0
            res_depth = {}
            for name, cfg, exact_check in VARIANTS:
                tot_nodes = 0
                tot_leaves = 0
                tot_lhit = 0
                tot_ttcut = 0
                tot_resch = 0
                tot_dt = 0.0
                vals = []
                moves = []
                for p in subset:
                    m, v, c, dt, st = run_one(name, cfg, p["us"], p["them"], p["ep"], depth, discount, W_h, b_h, W_hT, W_o, b_o, t)
                    tot_nodes += int(st[0])
                    tot_leaves += int(st[1])
                    tot_ttcut += int(st[2])
                    tot_lhit += int(st[3])
                    tot_resch += int(st[4])
                    tot_dt += dt
                    vals.append(v)
                    moves.append(m)
                ms = tot_dt * 1000.0
                mnps = (tot_nodes / tot_dt) / 1e6 if tot_dt > 0 else 0.0
                lhit_pct = 100.0 * tot_lhit / max(1, tot_lhit + tot_leaves)
                ttcut_pct = 100.0 * tot_ttcut / max(1, tot_nodes)
                if name == "baseline":
                    base_ref = (vals, moves)
                    base_nodes = tot_nodes
                    base_ms = ms
                max_err = max(abs(a - b) for a, b in zip(vals, base_ref[0]))
                mv_diff = sum(1 for a, b in zip(moves, base_ref[1]) if a != b)
                n_ratio = tot_nodes / max(1, base_nodes)
                spd = base_ms / max(1e-6, ms)
                print(
                    f"{name:16s} {tot_nodes:10,d} {n_ratio:6.3f} {tot_leaves:9,d} {lhit_pct:5.1f}% "
                    f"{ttcut_pct:5.1f}% {ms:8.1f} {spd:6.2f}x {mnps:5.2f} {max_err:8.2e} {mv_diff:6d}"
                )
                res_depth[name] = {
                    "nodes": tot_nodes, "leaves": tot_leaves, "leaf_hits": tot_lhit,
                    "tt_cutoffs": tot_ttcut, "pvs_researches": tot_resch,
                    "time_ms": ms, "mnps": mnps, "max_val_err": max_err,
                    "move_diffs": mv_diff, "node_ratio": n_ratio, "speedup": spd,
                }
            all_results[str(discount)][f"d{depth}"] = res_depth

        # Also depth 9 on 16 positions (4 per bucket) for key variants
        d9_pos = positions[0::3][:16]
        d9_vars = [v for v in VARIANTS if v[0] in ("baseline", "v1_clean", "v2_tt1_leaf", "v3_tt2_leaf", "v3b_tt2_ge", "v4_pvs", "v4b_pvs_ge", "v6_pvs_kh", "v7_pvs_kh_asp", "v7b_ge_kh_asp", "v9_mirror_hint", "v12_unstop_mul", "v13_fast_mlp", "v14_best_combo")]
        print(f"\n--- Fixed Depth 9 ({len(d9_pos)} positions, discount={discount}) ---")
        print(f"{'Variant':16s} {'Nodes':>10s} {'Ratio':>6s} {'Leaves':>9s} {'LHit%':>6s} {'TTCut%':>6s} {'TimeMs':>8s} {'SpdUp':>6s} {'MNPS':>6s} {'ValErr':>8s} {'MvDiff':>6s}")
        base_ref = None
        base_nodes = 0
        base_ms = 0.0
        res_d9 = {}
        for name, cfg, _ in d9_vars:
            tot_nodes = tot_leaves = tot_lhit = tot_ttcut = tot_resch = 0
            tot_dt = 0.0
            vals = []
            moves = []
            for p in d9_pos:
                m, v, c, dt, st = run_one(name, cfg, p["us"], p["them"], p["ep"], 9, discount, W_h, b_h, W_hT, W_o, b_o, t)
                tot_nodes += int(st[0])
                tot_leaves += int(st[1])
                tot_ttcut += int(st[2])
                tot_lhit += int(st[3])
                tot_resch += int(st[4])
                tot_dt += dt
                vals.append(v)
                moves.append(m)
            ms = tot_dt * 1000.0
            mnps = (tot_nodes / tot_dt) / 1e6 if tot_dt > 0 else 0.0
            lhit_pct = 100.0 * tot_lhit / max(1, tot_lhit + tot_leaves)
            ttcut_pct = 100.0 * tot_ttcut / max(1, tot_nodes)
            if name == "baseline":
                base_ref = (vals, moves)
                base_nodes = tot_nodes
                base_ms = ms
            max_err = max(abs(a - b) for a, b in zip(vals, base_ref[0]))
            mv_diff = sum(1 for a, b in zip(moves, base_ref[1]) if a != b)
            n_ratio = tot_nodes / max(1, base_nodes)
            spd = base_ms / max(1e-6, ms)
            print(
                f"{name:16s} {tot_nodes:10,d} {n_ratio:6.3f} {tot_leaves:9,d} {lhit_pct:5.1f}% "
                f"{ttcut_pct:5.1f}% {ms:8.1f} {spd:6.2f}x {mnps:5.2f} {max_err:8.2e} {mv_diff:6d}"
            )
            res_d9[name] = {
                "nodes": tot_nodes, "leaves": tot_leaves, "leaf_hits": tot_lhit,
                "tt_cutoffs": tot_ttcut, "pvs_researches": tot_resch,
                "time_ms": ms, "mnps": mnps, "max_val_err": max_err,
                "move_diffs": mv_diff, "node_ratio": n_ratio, "speedup": spd,
            }
        all_results[str(discount)]["d9"] = res_d9

    (OUT / "ablation_results.json").write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved {OUT / 'ablation_results.json'}")


if __name__ == "__main__":
    main()
