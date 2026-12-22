"""Tier 4 Round 0: Fast NEW-rule self-play + architecture/feature/target tournament.

Generates balanced NEW-rule games (no legal move / 0 pawns = draw 0.5) using
the fast 2-tier TT + PVS + history + sound unstoppable search, splits strictly
by game, trains 5 candidate models (including fine-tuned v4, fresh v4,
hybrid 180-input SCReLU 64/128, and pure 96-bit NNUE SCReLU 128), reports
held-out validation metrics (with & without mirror TTA), and runs balanced
128-game head-to-head matches vs shipped ai_model.json at fixed d6.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CACHE = OUT / "numba_cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(CACHE)
os.environ["NUMBA_NUM_THREADS"] = "8"
sys.path.insert(0, str(ROOT))

import numpy as np
from numba import njit, prange

import ai
import pawnrace as pr
import train

assert ai._ensure_numba_play_helpers()

_U64 = np.uint64
_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_RANK_8 = np.uint64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_FEATURE_DIM = ai.FEATURE_DIM
_TT_SIZE = 1 << 18
_LEAF_SIZE = 1 << 18
_STACK_DEPTH = 132

_GEN_ORDERED = train._gen_ordered_nb
_APPLY_MOVE = train._apply_move_nb
_HAS_LEGAL_MOVE = train._has_legal_move_nb
_FILL_FEATURES = train._fill_features_nb
_CANONICAL_EP = train._canonical_ep_nb
_HAS_IMMEDIATE_WIN = train._has_immediate_win_nb
_CHILD_WINDOW = train._child_window_nb
_ENCODE_MOVE = train._encode_move_nb
_MSB64 = train._msb64
_SPLITMIX64 = train._splitmix64
_RAND_FLOAT = train._rand_float
_STATE_HASH_NZ = ai._NB_STATE_HASH_NZ
_SOUND_MULTI_WIN_PLIES = ai._NB_SOUND_MULTI_WIN_PLIES
_MLP1_FAST = ai._NB_MLP1_PREDICT_FAST

_MIRROR_V4 = train._MIRROR_IDX.astype(np.int64)


def build_nnue_mirror_idx() -> np.ndarray:
    idx = []
    for base in (0, 48):
        for r in range(6):
            for f in range(8):
                idx.append(base + r * 8 + (7 - f))
    return np.asarray(idx, dtype=np.int64)


_MIRROR_NNUE = build_nnue_mirror_idx()
_MIRROR_COMB = np.concatenate([_MIRROR_NNUE, _MIRROR_V4 + 96]).astype(np.int64)


def extract_nnue_features(us: np.ndarray, them: np.ndarray) -> np.ndarray:
    shifts = np.arange(8, 56, dtype=np.uint64)
    out = np.empty((len(us), 96), dtype=np.float32)
    out[:, :48] = ((us[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    out[:, 48:96] = ((them[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    return out


# =====================================================================
# Fast Numba leaf predictors (f32 transposed) for SCReLU NNUE & Hybrid
# =====================================================================
@njit(inline="always", fastmath=True, cache=True)
def _screlu_nnue96_f32(us, them, W_hT, b_h, W_o, b_o, acc):
    h_dim = b_h.shape[0]
    for j in range(h_dim):
        acc[j] = b_h[j]
    bits = us & _U64(0x00FFFFFFFFFFFF00)
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        idx = _MSB64(bit) - 8
        for j in range(h_dim):
            acc[j] += W_hT[idx, j]
    bits = them & _U64(0x00FFFFFFFFFFFF00)
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        idx = _MSB64(bit) + 40
        for j in range(h_dim):
            acc[j] += W_hT[idx, j]
    logit = b_o
    for j in range(h_dim):
        x = acc[j]
        if x > 0.0:
            if x > 1.0:
                logit += W_o[j]
            else:
                logit += W_o[j] * (x * x)
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    ev = math.exp(logit)
    return ev / (1.0 + ev)


@njit(inline="always", fastmath=True, cache=True)
def _screlu_comb180_f32(us, them, ep, scratch_feats, W_hT, b_h, W_o, b_o, acc):
    h_dim = b_h.shape[0]
    for j in range(h_dim):
        acc[j] = b_h[j]
    bits = us & _U64(0x00FFFFFFFFFFFF00)
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        idx = _MSB64(bit) - 8
        for j in range(h_dim):
            acc[j] += W_hT[idx, j]
    bits = them & _U64(0x00FFFFFFFFFFFF00)
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        idx = _MSB64(bit) + 40
        for j in range(h_dim):
            acc[j] += W_hT[idx, j]
    _FILL_FEATURES(us, them, ep, scratch_feats)
    for i in range(84):
        fi = scratch_feats[i]
        if fi != 0.0:
            fi32 = np.float32(fi)
            row = 96 + i
            for j in range(h_dim):
                acc[j] += fi32 * W_hT[row, j]
    logit = b_o
    for j in range(h_dim):
        x = acc[j]
        if x > 0.0:
            if x > 1.0:
                logit += W_o[j]
            else:
                logit += W_o[j] * (x * x)
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    ev = math.exp(logit)
    return ev / (1.0 + ev)


@njit(inline="always", fastmath=True, cache=True)
def _leaf_eval_kind(kind, us, them, ep, scratch_feats, W_hT, b_h, W_o, b_o, acc):
    # kind: 0=v4_tanh_f64, 1=nnue96_screlu_f32, 2=comb180_screlu_f32
    if kind == 0:
        _FILL_FEATURES(us, them, ep, scratch_feats)
        return _MLP1_FAST(scratch_feats, W_hT, b_h, W_o, b_o, acc)
    if kind == 1:
        return _screlu_nnue96_f32(us, them, W_hT, b_h, W_o, b_o, acc)
    return _screlu_comb180_f32(us, them, ep, scratch_feats, W_hT, b_h, W_o, b_o, acc)


# =====================================================================
# Fast self-play & fixed-depth search kernel (2-tier TT + PVS + history)
# =====================================================================
@njit(nogil=True, cache=True)
def _fast_ab(
    root_us, root_them, root_ep, root_depth, root_alpha, root_beta,
    discount, kind, W_hT, b_h, W_o, b_o,
    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
    leaf_keys, leaf_vals, history,
    moves_stack, scratch_feats, scratch_acc,
    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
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
    while True:
        if not have_child:
            us = f_us[sp]
            them = f_them[sp]
            ep = _CANONICAL_EP(f_ep[sp], us)
            f_ep[sp] = ep
            depth = f_depth[sp]
            alpha = f_alpha[sp]
            beta = f_beta[sp]
            result = 0.0
            immediate = False
            if us == _U64_0 or not _HAS_LEGAL_MOVE(us, them, ep) or them == _U64_0:
                result = 0.5
                immediate = True
            elif beta <= 0.0:
                result = 0.0
                immediate = True
            elif alpha >= 1.0:
                result = 1.0
                immediate = True
            elif _HAS_IMMEDIATE_WIN(us, them):
                result = 1.0
                immediate = True
            alpha_orig = alpha
            beta_orig = beta
            storable = alpha_orig >= 0.0 and beta_orig <= 1.0 and alpha_orig < beta_orig
            tt_key = _U64_0
            tt_index = np.int64(0)
            tt_move_code = np.int32(-1)
            if not immediate:
                tt_key = _STATE_HASH_NZ(us, them, ep)
                bucket = np.int64(tt_key & tt_mask) << 1
                tt_index = bucket
                if depth > 0:
                    for slot in range(2):
                        idx = bucket + slot
                        if tt_keys[idx] == tt_key:
                            if tt_move_code < np.int32(0):
                                tt_move_code = tt_moves[idx]
                            if tt_depths[idx] >= depth:
                                tf = tt_flags[idx]
                                tv = tt_values[idx]
                                if tf == np.int8(0):
                                    result = tv
                                    immediate = True
                                elif tf == np.int8(1):
                                    if tv >= beta:
                                        result = tv
                                        immediate = True
                                    elif tv > alpha:
                                        alpha = tv
                                else:
                                    if tv <= alpha:
                                        result = tv
                                        immediate = True
                                    elif tv < beta:
                                        beta = tv
                                break
            proven_lb = 0.0
            if not immediate:
                wp = _SOUND_MULTI_WIN_PLIES(us, them)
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
                    raw = _leaf_eval_kind(
                        kind, us, them, ep, scratch_feats, W_hT, b_h, W_o, b_o, scratch_acc
                    )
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
                    return result
                sp -= 1
                child_value = result
                have_child = True
                continue
            mbuf = moves_stack[sp + 1]
            num = _GEN_ORDERED(us, them, ep, mbuf)
            if num == 0:
                if sp == 0:
                    return 0.5
                sp -= 1
                child_value = 0.5
                have_child = True
                continue
            ordered_start = 0
            if tt_move_code >= np.int32(0):
                code = int(tt_move_code)
                tf = _U64_1 << _U64(code & 63)
                tt = _U64_1 << _U64((code >> 6) & 63)
                tfl = _U64((code >> 12) & 7)
                for ri in range(num):
                    if mbuf[ri, 0] == tf and mbuf[ri, 1] == tt and mbuf[ri, 2] == tfl:
                        if ri != 0:
                            for col in range(3):
                                tmp = mbuf[0, col]
                                mbuf[0, col] = mbuf[ri, col]
                                mbuf[ri, col] = tmp
                        ordered_start = 1
                        break
            if ordered_start < num - 1:
                q_start = ordered_start
                while q_start < num:
                    if (mbuf[q_start, 2] & _U64(5)) != _U64_0 or (mbuf[q_start, 1] & _RANK_8) != _U64_0:
                        q_start += 1
                    else:
                        break
                if q_start < num - 1:
                    for i in range(q_start + 1, num):
                        fbi, tbi, fli = mbuf[i, 0], mbuf[i, 1], mbuf[i, 2]
                        si = history[(_MSB64(fbi) << 6) | _MSB64(tbi)]
                        j = i - 1
                        while j >= q_start:
                            sj = history[(_MSB64(mbuf[j, 0]) << 6) | _MSB64(mbuf[j, 1])]
                            if sj >= si:
                                break
                            mbuf[j + 1, 0] = mbuf[j, 0]
                            mbuf[j + 1, 1] = mbuf[j, 1]
                            mbuf[j + 1, 2] = mbuf[j, 2]
                            j -= 1
                        mbuf[j + 1, 0] = fbi
                        mbuf[j + 1, 1] = tbi
                        mbuf[j + 1, 2] = fli
            f_alpha[sp] = alpha
            f_beta[sp] = beta
            f_alpha_orig[sp] = alpha_orig
            f_beta_orig[sp] = beta_orig
            f_best[sp] = 0.0
            f_best_from[sp] = mbuf[0, 0]
            f_best_to[sp] = mbuf[0, 1]
            f_best_flags[sp] = mbuf[0, 2]
            f_num_moves[sp] = num
            f_move_idx[sp] = 0
            f_tt_key[sp] = tt_key
            f_tt_index[sp] = tt_index
            f_storable[sp] = storable
            f_proven_lb[sp] = proven_lb
            f_is_null[sp] = np.int8(0)
            c_us, c_them, c_ep = _APPLY_MOVE(us, them, ep, mbuf[0, 0], mbuf[0, 1], mbuf[0, 2])
            low, high = _CHILD_WINDOW(alpha, beta, discount)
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
        ep = f_ep[sp]
        depth = f_depth[sp]
        alpha = f_alpha[sp]
        beta = f_beta[sp]
        k = f_move_idx[sp]
        mbuf = moves_stack[sp + 1]
        fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
        if child_value == 0.5:
            value = 0.5
        else:
            value = 1.0 - child_value if is_undisc else half_gap + discount * (1.0 - child_value)
            if value > _NEXTAFTER_1:
                value = _NEXTAFTER_1
        if f_is_null[sp] != 0:
            f_is_null[sp] = np.int8(0)
            if alpha < value < beta:
                c_us, c_them, c_ep = _APPLY_MOVE(us, them, ep, fb, tb, fl)
                low, high = _CHILD_WINDOW(alpha, beta, discount)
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
        num = f_num_moves[sp]
        next_idx = k + 1
        cutoff = alpha >= beta or best >= 1.0
        if cutoff or next_idx >= num:
            if cutoff and (fl & _U64(5)) == _U64_0 and (tb & _RANK_8) == _U64_0:
                bonus = depth * depth
                if bonus > 4096:
                    bonus = 4096
                hidx = (_MSB64(fb) << 6) | _MSB64(tb)
                history[hidx] += bonus - (history[hidx] * bonus) // 16384
                for pi in range(k):
                    pfl = mbuf[pi, 2]
                    ptb = mbuf[pi, 1]
                    if (pfl & _U64(5)) == _U64_0 and (ptb & _RANK_8) == _U64_0:
                        pidx = (_MSB64(mbuf[pi, 0]) << 6) | _MSB64(ptb)
                        history[pidx] += -bonus - (history[pidx] * bonus) // 16384
            proof_clamped = False
            proven_lb = f_proven_lb[sp]
            if proven_lb > best:
                best = proven_lb
                proof_clamped = True
            if f_storable[sp] != 0 and not proof_clamped:
                ao = f_alpha_orig[sp]
                bo = f_beta_orig[sp]
                if best >= 1.0:
                    tf = np.int8(0)
                elif best <= ao:
                    tf = np.int8(2)
                elif best >= bo:
                    tf = np.int8(1)
                else:
                    tf = np.int8(0)
                mc = _ENCODE_MOVE(f_best_from[sp], f_best_to[sp], f_best_flags[sp])
                tk = f_tt_key[sp]
                s0 = f_tt_index[sp]
                s1 = s0 + 1
                d8 = np.int8(depth if depth <= 127 else 127)
                if tt_keys[s0] == tk:
                    if d8 > tt_depths[s0] or (d8 == tt_depths[s0] and (tf == np.int8(0) or tt_flags[s0] != np.int8(0))):
                        tt_depths[s0] = d8
                        tt_flags[s0] = tf
                        tt_values[s0] = best
                        tt_moves[s0] = mc
                elif tt_keys[s0] == _U64_0 or d8 >= tt_depths[s0]:
                    tt_keys[s1] = tt_keys[s0]
                    tt_depths[s1] = tt_depths[s0]
                    tt_flags[s1] = tt_flags[s0]
                    tt_values[s1] = tt_values[s0]
                    tt_moves[s1] = tt_moves[s0]
                    tt_keys[s0] = tk
                    tt_depths[s0] = d8
                    tt_flags[s0] = tf
                    tt_values[s0] = best
                    tt_moves[s0] = mc
                else:
                    tt_keys[s1] = tk
                    tt_depths[s1] = d8
                    tt_flags[s1] = tf
                    tt_values[s1] = best
                    tt_moves[s1] = mc
            if sp == 0:
                return best
            sp -= 1
            child_value = best
            have_child = True
            continue
        f_move_idx[sp] = next_idx
        fb, tb, fl = mbuf[next_idx, 0], mbuf[next_idx, 1], mbuf[next_idx, 2]
        c_us, c_them, c_ep = _APPLY_MOVE(us, them, ep, fb, tb, fl)
        edge = alpha + 1e-12
        if edge > 1.0:
            edge = 1.0
        if edge > alpha and edge < beta:
            low, high = _CHILD_WINDOW(alpha, edge, discount)
            f_is_null[sp] = np.int8(1)
        else:
            low, high = _CHILD_WINDOW(alpha, beta, discount)
            f_is_null[sp] = np.int8(0)
        sp += 1
        f_us[sp] = c_us
        f_them[sp] = c_them
        f_ep[sp] = c_ep
        f_depth[sp] = depth - 1
        f_alpha[sp] = low
        f_beta[sp] = high
        have_child = False


@njit(parallel=True)
def generate_games_parallel(
    seeds, white_files, black_files, search_depth, temp, temp_plies, max_plies,
    W_hT, b_h, W_o, b_o,
    out_us, out_them, out_ep, out_feats, out_search_val, out_counts, out_winners,
    n_threads,
):
    n_games = seeds.shape[0]
    for tid in prange(n_threads):
        tt_keys = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_depths = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_flags = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves = np.full(_TT_SIZE, -1, dtype=np.int32)
        leaf_keys = np.zeros(_LEAF_SIZE, dtype=np.uint64)
        leaf_vals = np.zeros(_LEAF_SIZE, dtype=np.float64)
        history = np.zeros(4096, dtype=np.int32)
        moves_stack = np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64)
        scratch_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
        scratch_acc = np.empty(b_h.shape[0], dtype=np.float64)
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
        move_scores = np.empty(64, dtype=np.float64)
        best_idx = np.empty(64, dtype=np.int64)

        local_i = 0
        for g in range(tid, n_games, n_threads):
            if local_i % 64 == 0:
                tt_keys.fill(_U64_0)
                history.fill(0)
            else:
                history >>= 1
            local_i += 1
            seed = seeds[g]
            us = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_files[g]))
            them = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_files[g]))
            ep = _U64_0
            turn_white = True
            winner_code = -1
            count = 0
            mbuf = moves_stack[0]
            for ply in range(max_plies):
                if us == _U64_0:
                    winner_code = -1
                    break
                ep_c = _CANONICAL_EP(ep, us)
                num = _GEN_ORDERED(us, them, ep_c, mbuf)
                if num == 0:
                    winner_code = -1
                    break
                out_us[g, ply] = us
                out_them[g, ply] = them
                out_ep[g, ply] = ep_c
                _FILL_FEATURES(us, them, ep_c, scratch_feats)
                for fi in range(_FEATURE_DIM):
                    out_feats[g, ply, fi] = np.float32(scratch_feats[fi])

                best_score = -1.0
                tie_count = 0
                promo_found = False
                for k in range(num):
                    fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                    if tb & _RANK_8:
                        sc = 1.0
                        promo_found = True
                    else:
                        cu, ct, ce = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                        opp = _fast_ab(
                            cu, ct, ce, search_depth - 1, 0.0, 1.0, 1.0, 0,
                            W_hT, b_h, W_o, b_o,
                            tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                            leaf_keys, leaf_vals, history,
                            moves_stack, scratch_feats, scratch_acc,
                            f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                            f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                            f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                        )
                        sc = 0.5 if opp == 0.5 else (1.0 - opp)
                        if sc > _NEXTAFTER_1:
                            sc = _NEXTAFTER_1
                    move_scores[k] = sc
                    if sc > best_score:
                        best_score = sc
                        best_idx[0] = k
                        tie_count = 1
                    elif sc == best_score:
                        best_idx[tie_count] = k
                        tie_count += 1
                out_search_val[g, ply] = np.float32(best_score)
                count = ply + 1
                if temp > 0.0 and ply < temp_plies and not promo_found and best_score < 1.0:
                    total_w = 0.0
                    for k in range(num):
                        w = math.exp((move_scores[k] - best_score) / temp)
                        move_scores[k] = w
                        total_w += w
                    seed, z = _SPLITMIX64(seed)
                    target = _RAND_FLOAT(z) * total_w
                    acc = 0.0
                    chosen = np.int64(num - 1)
                    for k in range(num):
                        acc += move_scores[k]
                        if acc >= target:
                            chosen = np.int64(k)
                            break
                else:
                    seed, z = _SPLITMIX64(seed)
                    chosen = best_idx[np.int64(z % _U64(tie_count))]
                fb, tb, fl = mbuf[chosen, 0], mbuf[chosen, 1], mbuf[chosen, 2]
                if tb & _RANK_8:
                    winner_code = 1 if turn_white else 0
                    break
                us, them, ep = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                if not _HAS_LEGAL_MOVE(us, them, ep):
                    winner_code = -1
                    break
                turn_white = not turn_white
            out_counts[g] = count
            out_winners[g] = winner_code


@njit(parallel=True)
def match_d6_parallel(
    white_files, black_files, depth, discount,
    kind_a, W_hT_a, b_h_a, W_o_a, b_o_a,
    kind_b, W_hT_b, b_h_b, W_o_b, b_o_b,
    n_threads,
):
    """Balanced match: 2 colors per gap pair. Returns (a_wins, draws, a_losses)."""
    n_pairs = white_files.shape[0]
    n_games = n_pairs * 2
    results = np.zeros(n_games, dtype=np.int8)
    for tid in prange(n_threads):
        tt_keys_a = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_depths_a = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_flags_a = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values_a = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves_a = np.full(_TT_SIZE, -1, dtype=np.int32)
        leaf_keys_a = np.zeros(_LEAF_SIZE, dtype=np.uint64)
        leaf_vals_a = np.zeros(_LEAF_SIZE, dtype=np.float64)
        hist_a = np.zeros(4096, dtype=np.int32)
        acc_a = np.empty(b_h_a.shape[0], dtype=W_hT_a.dtype)

        tt_keys_b = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_depths_b = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_flags_b = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values_b = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves_b = np.full(_TT_SIZE, -1, dtype=np.int32)
        leaf_keys_b = np.zeros(_LEAF_SIZE, dtype=np.uint64)
        leaf_vals_b = np.zeros(_LEAF_SIZE, dtype=np.float64)
        hist_b = np.zeros(4096, dtype=np.int32)
        acc_b = np.empty(b_h_b.shape[0], dtype=W_hT_b.dtype)

        moves_stack = np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64)
        scratch_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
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
        half_gap = 0.5 * (1.0 - discount)
        is_undisc = discount == 1.0
        mbuf = moves_stack[0]

        for gi in range(tid, n_games, n_threads):
            pi = gi >> 1
            a_is_white = (gi & 1) == 0
            tt_keys_a.fill(_U64_0)
            tt_keys_b.fill(_U64_0)
            hist_a.fill(0)
            hist_b.fill(0)
            us = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_files[pi]))
            them = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_files[pi]))
            ep = _U64_0
            turn_white = True
            res = np.int8(0)
            for _ply in range(160):
                if us == _U64_0:
                    res = np.int8(0)
                    break
                ep_c = _CANONICAL_EP(ep, us)
                num = _GEN_ORDERED(us, them, ep_c, mbuf)
                if num == 0:
                    res = np.int8(0)
                    break
                is_a = (turn_white == a_is_white)
                best_k = 0
                best_v = -1.0
                for k in range(num):
                    fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                    if tb & _RANK_8:
                        v = 1.0
                    else:
                        cu, ct, ce = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                        alpha_k = best_v if best_v > 0.0 else 0.0
                        low, high = _CHILD_WINDOW(alpha_k, 1.0, discount)
                        if is_a:
                            opp = _fast_ab(
                                cu, ct, ce, depth - 1, low, high, discount, kind_a,
                                W_hT_a, b_h_a, W_o_a, b_o_a,
                                tt_keys_a, tt_depths_a, tt_flags_a, tt_values_a, tt_moves_a,
                                leaf_keys_a, leaf_vals_a, hist_a,
                                moves_stack, scratch_feats, acc_a,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                            )
                        else:
                            opp = _fast_ab(
                                cu, ct, ce, depth - 1, low, high, discount, kind_b,
                                W_hT_b, b_h_b, W_o_b, b_o_b,
                                tt_keys_b, tt_depths_b, tt_flags_b, tt_values_b, tt_moves_b,
                                leaf_keys_b, leaf_vals_b, hist_b,
                                moves_stack, scratch_feats, acc_b,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                            )
                        if opp == 0.5:
                            v = 0.5
                        else:
                            v = (1.0 - opp) if is_undisc else (half_gap + discount * (1.0 - opp))
                            if v > _NEXTAFTER_1:
                                v = _NEXTAFTER_1
                    if v > best_v:
                        best_v = v
                        best_k = k
                    if best_v >= 1.0:
                        break
                fb, tb, fl = mbuf[best_k, 0], mbuf[best_k, 1], mbuf[best_k, 2]
                if tb & _RANK_8:
                    res = np.int8(1) if is_a else np.int8(-1)
                    break
                us, them, ep = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                turn_white = not turn_white
            results[gi] = res
    w = int(np.sum(results == 1))
    d = int(np.sum(results == 0))
    l = int(np.sum(results == -1))
    return w, d, l


# =====================================================================
# Fast NumPy AdamW trainer (tanh or SCReLU, ply weights, mirror aug, EMA)
# =====================================================================
def train_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray, ply_val: np.ndarray,
    mirror_idx: np.ndarray,
    *,
    h_dim: int,
    act: str,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_end: float,
    wd: float,
    ema_decay: float,
    seed: int,
    init_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    rng = np.random.default_rng(seed)
    n, in_dim = X_tr.shape
    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.float32)
    w_tr = np.asarray(w_tr, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_val_m = np.ascontiguousarray(X_val[:, mirror_idx])

    if init_params is not None:
        W_h, b_h, W_o, b_o = (a.astype(np.float32).copy() for a in init_params)
    else:
        scale = math.sqrt(2.0 / in_dim) if act == "screlu" else math.sqrt(1.0 / in_dim)
        W_h = (rng.standard_normal((in_dim, h_dim)) * scale).astype(np.float32)
        b_h = np.zeros(h_dim, dtype=np.float32)
        if act == "screlu":
            b_h += 0.25
        W_o = (rng.standard_normal(h_dim) * math.sqrt(1.0 / h_dim)).astype(np.float32)
        b_o = np.zeros(1, dtype=np.float32)

    params = [W_h, b_h, W_o, b_o]
    m_s = [np.zeros_like(p) for p in params]
    v_s = [np.zeros_like(p) for p in params]
    ema_p = [p.copy() for p in params]

    steps_per_epoch = (n + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    step = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def predict(X, P):
        z = X @ P[0] + P[1]
        if act == "screlu":
            c = np.clip(z, 0.0, 1.0)
            a = c * c
        else:
            a = np.tanh(z)
        logit = np.clip(a @ P[2] + P[3][0], -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logit))

    for ep_i in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            wb = w_tr[idx]
            # Random horizontal mirror aug (50%)
            flip = rng.random(len(idx)) < 0.5
            if np.any(flip):
                xb = xb.copy()
                xb[flip] = xb[flip][:, mirror_idx]
            bsz = float(np.sum(wb))
            z = xb @ W_h + b_h
            if act == "screlu":
                c = np.clip(z, 0.0, 1.0)
                a = c * c
                da = 2.0 * c * ((z > 0.0) & (z < 1.0))
            else:
                a = np.tanh(z)
                da = 1.0 - a * a
            logit = np.clip(a @ W_o + b_o[0], -30.0, 30.0)
            pred = 1.0 / (1.0 + np.exp(-logit))
            dlogit = ((pred - yb) * wb) / bsz
            g_Wo = a.T @ dlogit
            g_bo = np.array([np.sum(dlogit)], dtype=np.float32)
            dz = (dlogit[:, None] * W_o[None, :]) * da
            g_Wh = xb.T @ dz
            g_bh = np.sum(dz, axis=0)

            step += 1
            frac = step / max(1, total_steps)
            cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + math.cos(math.pi * frac))
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            grads = [g_Wh, g_bh, g_Wo, g_bo]
            for pi, (p, g) in enumerate(zip(params, grads)):
                m_s[pi] = beta1 * m_s[pi] + (1.0 - beta1) * g
                v_s[pi] = beta2 * v_s[pi] + (1.0 - beta2) * (g * g)
                m_hat = m_s[pi] / bc1
                v_hat = v_s[pi] / bc2
                if pi in (0, 2):
                    p *= (1.0 - cur_lr * wd)
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)
                ema_p[pi] = ema_decay * ema_p[pi] + (1.0 - ema_decay) * p

    use_p = ema_p
    p_val = predict(X_val, use_p)
    p_tta = 0.5 * (p_val + predict(X_val_m, use_p))

    def metrics(p, mask=None):
        pp = np.clip((p[mask] if mask is not None else p).astype(np.float64), 1e-7, 1.0 - 1e-7)
        yy = (y_val[mask] if mask is not None else y_val).astype(np.float64)
        bce = -float(np.mean(yy * np.log(pp) + (1.0 - yy) * np.log(1.0 - pp)))
        mse = float(np.mean((pp - yy) ** 2))
        dec = yy != 0.5
        err = float(np.mean((pp[dec] >= 0.5) != (yy[dec] > 0.5))) if np.any(dec) else 0.0
        return bce, mse, err

    m_early = ply_val <= 8
    e_bce, e_mse, e_err = metrics(p_val, m_early)
    et_bce, _, et_err = metrics(p_tta, m_early)
    a_bce, a_mse, a_err = metrics(p_val)
    at_bce, _, at_err = metrics(p_tta)

    out_w = {
        "W_hT": np.ascontiguousarray(use_p[0]),
        "b_h": np.ascontiguousarray(use_p[1]),
        "W_o": np.ascontiguousarray(use_p[2]),
        "b_o": float(use_p[3][0]),
    }
    stats = {
        "early_bce": e_bce, "early_mse": e_mse, "early_err": e_err,
        "early_tta_bce": et_bce, "early_tta_err": et_err,
        "all_bce": a_bce, "all_mse": a_mse, "all_err": a_err,
        "all_tta_bce": at_bce, "all_tta_err": at_err,
    }
    return out_w, stats


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = wins / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, c - h), min(1.0, c + h)


def main() -> None:
    t_all = time.monotonic()
    shipped = ai.ValueNetwork.load(ROOT / "ai_model.json")
    s_WhT = np.ascontiguousarray(np.asarray(shipped.hidden_weights, dtype=np.float64).T)
    s_bh = np.asarray(shipped.hidden_bias, dtype=np.float64)
    s_Wo = np.asarray(shipped.output_weights, dtype=np.float64)
    s_bo = float(shipped.output_bias)

    # 1. Generate 16,384 NEW-rule balanced d3 self-play games (256 x 64 gap pairs)
    n_games = 16384
    max_plies = 80
    files = list(range(8))
    pairs = [(w, b) for w in files for b in files]
    wf = np.array([pairs[i % 64][0] for i in range(n_games)], dtype=np.int64)
    bf = np.array([pairs[i % 64][1] for i in range(n_games)], dtype=np.int64)
    rng = np.random.default_rng(2026)
    seeds = rng.integers(1, 2**62, size=n_games, dtype=np.uint64)

    out_us = np.zeros((n_games, max_plies), dtype=np.uint64)
    out_them = np.zeros((n_games, max_plies), dtype=np.uint64)
    out_ep = np.zeros((n_games, max_plies), dtype=np.uint64)
    out_feats = np.zeros((n_games, max_plies, _FEATURE_DIM), dtype=np.float32)
    out_sv = np.zeros((n_games, max_plies), dtype=np.float32)
    out_counts = np.zeros(n_games, dtype=np.int64)
    out_winners = np.zeros(n_games, dtype=np.int8)

    t0 = time.monotonic()
    # Warm compile with 8 games
    generate_games_parallel(
        seeds[:8], wf[:8], bf[:8], 3, 0.08, 10, max_plies,
        s_WhT, s_bh, s_Wo, s_bo,
        out_us[:8], out_them[:8], out_ep[:8], out_feats[:8], out_sv[:8],
        out_counts[:8], out_winners[:8], 8,
    )
    t1 = time.monotonic()
    generate_games_parallel(
        seeds, wf, bf, 3, 0.08, 10, max_plies,
        s_WhT, s_bh, s_Wo, s_bo,
        out_us, out_them, out_ep, out_feats, out_sv,
        out_counts, out_winners, 8,
    )
    t2 = time.monotonic()
    nw = int(np.sum(out_winners == 1))
    nb = int(np.sum(out_winners == 0))
    nd = int(np.sum(out_winners == -1))
    total_pos = int(np.sum(out_counts))
    print(f"Generated {n_games} NEW-rule d3 games ({total_pos} pos) in {t2-t1:.1f}s (compile {t1-t0:.1f}s): W={nw} B={nb} D={nd} ({100*nd/n_games:.2f}% draws)", flush=True)

    # Flatten strictly by game (last 512 games = val, rest = train)
    def flatten(g_start, g_end):
        us_l, th_l, ep_l, f_l, y_l, p_l = [], [], [], [], [], []
        for g in range(g_start, g_end):
            c = int(out_counts[g])
            if c == 0:
                continue
            w = int(out_winners[g])
            us_l.append(out_us[g, :c])
            th_l.append(out_them[g, :c])
            ep_l.append(out_ep[g, :c])
            f_l.append(out_feats[g, :c])
            plies = np.arange(c, dtype=np.int16)
            p_l.append(plies)
            if w < 0:
                yy = np.full(c, 0.5, dtype=np.float32)
            else:
                turn_w = (plies & 1) == 0
                win_w = w == 1
                yy = np.where(turn_w == win_w, 1.0, 0.0).astype(np.float32)
            # Blend 70% game outcome + 30% d3 search value on plies 0..10 (reduces variance)
            sv = out_sv[g, :c]
            blended = np.where(plies <= 10, 0.7 * yy + 0.3 * sv, yy).astype(np.float32)
            y_l.append(blended if g_end < n_games else yy)
        return (
            np.concatenate(us_l), np.concatenate(th_l), np.concatenate(ep_l),
            np.concatenate(f_l), np.concatenate(y_l), np.concatenate(p_l),
        )

    n_val = 512
    tr_us, tr_th, tr_ep, tr_v4, tr_y, tr_ply = flatten(0, n_games - n_val)
    va_us, va_th, va_ep, va_v4, va_y, va_ply = flatten(n_games - n_val, n_games)
    tr_nnue = extract_nnue_features(tr_us, tr_th)
    va_nnue = extract_nnue_features(va_us, va_th)
    tr_comb = np.concatenate([tr_nnue, tr_v4], axis=1)
    va_comb = np.concatenate([va_nnue, va_v4], axis=1)
    tr_w = np.where(tr_ply <= 8, 3.0, 1.0).astype(np.float32)

    # Save dataset for Round 1 reuse
    np.savez_compressed(
        OUT / "round0_data.npz",
        tr_us=tr_us, tr_th=tr_th, tr_ep=tr_ep, tr_v4=tr_v4, tr_y=tr_y, tr_ply=tr_ply,
        va_us=va_us, va_th=va_th, va_ep=va_ep, va_v4=va_v4, va_y=va_y, va_ply=va_ply,
    )

    # Evaluate shipped ai_model.json baseline on val
    def eval_shipped():
        z = va_v4.astype(np.float64) @ s_WhT + s_bh
        a = np.tanh(z)
        lg = np.clip(a @ s_Wo + s_bo, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-lg))
        def m(mask=None):
            pp = np.clip(p[mask] if mask is not None else p, 1e-7, 1.0 - 1e-7)
            yy = (va_y[mask] if mask is not None else va_y).astype(np.float64)
            bce = -float(np.mean(yy * np.log(pp) + (1.0 - yy) * np.log(1.0 - pp)))
            dec = yy != 0.5
            err = float(np.mean((pp[dec] >= 0.5) != (yy[dec] > 0.5)))
            return bce, err
        eb, ee = m(va_ply <= 8)
        ab, ae = m()
        return {"early_bce": eb, "early_err": ee, "all_bce": ab, "all_err": ae}

    ship_stats = eval_shipped()
    print(f"SHIPPED val: ply0-8 BCE={ship_stats['early_bce']:.4f} err={100*ship_stats['early_err']:.2f}% | all BCE={ship_stats['all_bce']:.4f} err={100*ship_stats['all_err']:.2f}%", flush=True)

    # All 64 gap pairs for 128-game balanced d6 matches (64 x 2 colors)
    m_wf = np.array([w for w, _ in pairs], dtype=np.int64)
    m_bf = np.array([b for _, b in pairs], dtype=np.int64)

    # Warm up match_d6_parallel
    match_d6_parallel(
        m_wf[:1], m_bf[:1], 6, 0.98,
        0, s_WhT, s_bh, s_Wo, s_bo,
        0, s_WhT, s_bh, s_Wo, s_bo, 8,
    )

    configs = [
        ("v4_84_ft", 0, tr_v4, va_v4, _MIRROR_V4, 32, "tanh", 8, 5e-4, 1e-4, 2e-3, (s_WhT, s_bh, s_Wo, np.array([s_bo]))),
        ("v4_84_scratch", 0, tr_v4, va_v4, _MIRROR_V4, 32, "tanh", 12, 3e-3, 3e-4, 1e-3, None),
        ("comb180_64_screlu", 2, tr_comb, va_comb, _MIRROR_COMB, 64, "screlu", 12, 3e-3, 2e-4, 1e-3, None),
        ("comb180_128_screlu", 2, tr_comb, va_comb, _MIRROR_COMB, 128, "screlu", 12, 2.5e-3, 2e-4, 1e-3, None),
        ("nnue96_128_screlu", 1, tr_nnue, va_nnue, _MIRROR_NNUE, 128, "screlu", 16, 3e-3, 2e-4, 1e-3, None),
    ]

    summary = {"shipped": ship_stats, "n_games": n_games, "draws": nd, "candidates": {}}
    for name, kind, Xtr, Xva, midx, hdim, act, epochs, lr, lr_end, wd, init_p in configs:
        tt0 = time.monotonic()
        weights, stats = train_mlp(
            Xtr, tr_y, tr_w, Xva, va_y, va_ply, midx,
            h_dim=hdim, act=act, epochs=epochs, batch_size=256,
            lr=lr, lr_end=lr_end, wd=wd, ema_decay=0.999, seed=101,
            init_params=init_p,
        )
        tt1 = time.monotonic()
        dtype = np.float64 if kind == 0 else np.float32
        W_hT = np.ascontiguousarray(weights["W_hT"].astype(dtype))
        b_h = np.ascontiguousarray(weights["b_h"].astype(dtype))
        W_o = np.ascontiguousarray(weights["W_o"].astype(dtype))
        b_o = float(weights["b_o"])
        np.savez(OUT / f"r0_{name}.npz", W_hT=W_hT, b_h=b_h, W_o=W_o, b_o=np.array([b_o], dtype=dtype), kind=np.array([kind]))
        w, d, l = match_d6_parallel(
            m_wf, m_bf, 6, 0.98,
            kind, W_hT, b_h, W_o, b_o,
            0, s_WhT, s_bh, s_Wo, s_bo, 8,
        )
        tt2 = time.monotonic()
        n_m = w + d + l
        sc = (w + 0.5 * d) / n_m
        lo, hi = wilson_ci(w + 0.5 * d, n_m)
        stats["match_vs_shipped_d6"] = {"w": w, "d": d, "l": l, "score": sc, "ci": [lo, hi]}
        stats["train_s"] = tt1 - tt0
        stats["match_s"] = tt2 - tt1
        summary["candidates"][name] = stats
        print(
            f"{name:20s} | p0-8 BCE={stats['early_bce']:.4f} (TTA {stats['early_tta_bce']:.4f}) err={100*stats['early_err']:.2f}% "
            f"| all BCE={stats['all_bce']:.4f} | d6 vs c5: {w}-{d}-{l} ({100*sc:.1f}% [{100*lo:.1f},{100*hi:.1f}]) | tr={tt1-tt0:.1f}s m={tt2-tt1:.1f}s",
            flush=True,
        )

    (OUT / "round0_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Total Round 0 wall: {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
