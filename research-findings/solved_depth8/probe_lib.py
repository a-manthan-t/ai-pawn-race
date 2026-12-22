"""Scratch probe library for the solved-depth8 research question.

Read-only with respect to project source; imports ai.py, train.py and the
research-only 1-layer trainer from research-findings/scale_2k/.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).resolve().parent / "snapshot"
sys.path.insert(0, str(SNAPSHOT))

import ai
import pawnrace as pr
import train
import train_1layer as t1

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_TT_SIZE = train._TT_SIZE  # 1 << 19

_gen_ordered_nb = train._gen_ordered_nb
_gen_moves_nb = train._gen_moves_nb
_apply_move_nb = train._apply_move_nb
_has_legal_move_nb = train._has_legal_move_nb
_child_window_nb = train._child_window_nb
_fill_features_nb = train._fill_features_nb
_has_immediate_win_nb = train._has_immediate_win_nb
_tt_key_nb = train._tt_key_nb
_encode_move_nb = train._encode_move_nb
_mlp1_predict_buf_nb = t1._mlp1_predict_buf_nb
_search_fast_1l_nb = t1._search_fast_1l_nb
_search_fast_2l_nb = train._search_fast_nb
_mlp2_predict_buf_nb = train._mlp_predict_buf_nb


@njit
def root_search_1l_nb(
    us,
    them,
    ep,
    depth,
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
    tmp_feats,
    hint_code,
):
    """One alpha-beta root iteration (1-layer). Returns value, best move, code.

    Also returns the number of moves scanned (for policy-gap checks).
    """
    moves_buf = moves_stack[0]
    num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return 0.0, _U64_0, _U64_0, _U64_0, np.int32(-1), np.int64(0)
    if hint_code >= np.int32(0):
        code = int(hint_code)
        tf = _U64(1) << _U64(code & 63)
        tt = _U64(1) << _U64((code >> 6) & 63)
        tfl = _U64((code >> 12) & 7)
        for k in range(num_moves):
            if moves_buf[k, 0] == tf and moves_buf[k, 1] == tt and moves_buf[k, 2] == tfl:
                if k != 0:
                    for col in range(3):
                        tv = moves_buf[0, col]
                        moves_buf[0, col] = moves_buf[k, col]
                        moves_buf[k, col] = tv
                break
    alpha = 0.0
    local_best = 0
    local_value = -1.0
    best_from = moves_buf[0, 0]
    best_to = moves_buf[0, 1]
    best_flags = moves_buf[0, 2]
    for k in range(num_moves):
        from_bit = moves_buf[k, 0]
        to_bit = moves_buf[k, 1]
        flags = moves_buf[k, 2]
        if to_bit & _RANK_8:
            value = 1.0
        else:
            c_us, c_them, c_ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
            low, high = _child_window_nb(alpha, 1.0, discount)
            opp = _search_fast_1l_nb(
                c_us, c_them, c_ep, depth - 1, low, high, discount,
                W_h, b_h, W_o, b_o,
                tt_keys, tt_flags, tt_values, tt_moves,
                moves_stack, 1, tmp_feats,
            )
            if opp == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                value = 1.0
            else:
                if discount == 1.0:
                    value = 1.0 - opp
                else:
                    value = 0.5 * (1.0 - discount) + discount * (1.0 - opp)
                if value > _NEXTAFTER_1:
                    value = _NEXTAFTER_1
        if value > local_value:
            local_value = value
            local_best = k
            best_from = from_bit
            best_to = to_bit
            best_flags = flags
        if value > alpha:
            alpha = value
        if alpha >= 1.0:
            break
    return (
        local_value,
        best_from,
        best_to,
        best_flags,
        _encode_move_nb(best_from, best_to, best_flags),
        np.int64(num_moves),
    )


@njit
def root_search_2l_nb(
    us,
    them,
    ep,
    depth,
    discount,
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
    hint_code,
):
    moves_buf = moves_stack[0]
    num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return 0.0, _U64_0, _U64_0, _U64_0, np.int32(-1), np.int64(0)
    if hint_code >= np.int32(0):
        code = int(hint_code)
        tf = _U64(1) << _U64(code & 63)
        tt = _U64(1) << _U64((code >> 6) & 63)
        tfl = _U64((code >> 12) & 7)
        for k in range(num_moves):
            if moves_buf[k, 0] == tf and moves_buf[k, 1] == tt and moves_buf[k, 2] == tfl:
                if k != 0:
                    for col in range(3):
                        tv = moves_buf[0, col]
                        moves_buf[0, col] = moves_buf[k, col]
                        moves_buf[k, col] = tv
                break
    alpha = 0.0
    local_value = -1.0
    best_from = moves_buf[0, 0]
    best_to = moves_buf[0, 1]
    best_flags = moves_buf[0, 2]
    for k in range(num_moves):
        from_bit = moves_buf[k, 0]
        to_bit = moves_buf[k, 1]
        flags = moves_buf[k, 2]
        if to_bit & _RANK_8:
            value = 1.0
        else:
            c_us, c_them, c_ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
            low, high = _child_window_nb(alpha, 1.0, discount)
            opp = _search_fast_2l_nb(
                c_us, c_them, c_ep, depth - 1, low, high, discount,
                W_h, b_h, W_h2, b_h2, W_o, b_o,
                tt_keys, tt_flags, tt_values, tt_moves,
                moves_stack, 1, tmp_feats, scratch_h1,
            )
            if opp == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                value = 1.0
            else:
                if discount == 1.0:
                    value = 1.0 - opp
                else:
                    value = 0.5 * (1.0 - discount) + discount * (1.0 - opp)
                if value > _NEXTAFTER_1:
                    value = _NEXTAFTER_1
        if value > local_value:
            local_value = value
            best_from = from_bit
            best_to = to_bit
            best_flags = flags
        if value > alpha:
            alpha = value
        if alpha >= 1.0:
            break
    return (
        local_value,
        best_from,
        best_to,
        best_flags,
        _encode_move_nb(best_from, best_to, best_flags),
        np.int64(num_moves),
    )


class LoadedModel:
    """Array form of an ai model for direct use with the Numba kernels."""

    def __init__(self, path: str | Path):
        self.model = ai.ValueNetwork.load(path)
        self.is_2layer = isinstance(self.model, ai.ValueNetwork)
        m = self.model
        self.W_h = np.asarray(m.hidden_weights, dtype=np.float64)
        self.b_h = np.asarray(m.hidden_bias, dtype=np.float64)
        if self.is_2layer:
            self.W_h2 = np.asarray(m.hidden2_weights, dtype=np.float64)
            self.b_h2 = np.asarray(m.hidden2_bias, dtype=np.float64)
        else:
            self.W_h2 = np.zeros((1, 1), dtype=np.float64)
            self.b_h2 = np.zeros(1, dtype=np.float64)
        self.W_o = np.asarray(m.output_weights, dtype=np.float64)
        self.b_o = float(m.output_bias)
        self.scratch_h1 = np.empty(int(self.W_h.shape[0]), dtype=np.float64)


def alloc_tt(size: int = _TT_SIZE):
    return (
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.int8),
        np.zeros(size, dtype=np.float64),
        np.full(size, -1, dtype=np.int32),
    )


def reset_tt(tt):
    tt[0].fill(0)
    tt[1].fill(0)
    tt[2].fill(0.0)
    tt[3].fill(-1)


def root_search(
    lm: LoadedModel,
    state,
    depth: int,
    discount: float,
    tt,
    status: dict,
    hint_code: int = -1,
):
    """Run one fixed-depth root iteration and return (value, move) plus update
    status['hint'] and status['num_moves']. Keeps timing outside."""
    us, them, ep = state
    if lm.is_2layer:
        val, fb, tb, fl, code, nm = root_search_2l_nb(
            _U64(us), _U64(them), _U64(ep), np.int64(depth), np.float64(discount),
            lm.W_h, lm.b_h, lm.W_h2, lm.b_h2, lm.W_o, lm.b_o,
            tt[0], tt[1], tt[2], tt[3],
            status["moves_stack"], status["tmp_feats"], lm.scratch_h1,
            np.int32(hint_code),
        )
    else:
        val, fb, tb, fl, code, nm = root_search_1l_nb(
            _U64(us), _U64(them), _U64(ep), np.int64(depth), np.float64(discount),
            lm.W_h, lm.b_h, lm.W_o, lm.b_o,
            tt[0], tt[1], tt[2], tt[3],
            status["moves_stack"], status["tmp_feats"],
            np.int32(hint_code),
        )
    status["hint"] = int(code)
    status["num_moves"] = int(nm)
    return float(val), (int(fb), int(tb), int(fl))


def make_status(max_depth: int):
    return {
        "moves_stack": np.empty((max(2, max_depth + 2), 64, 3), dtype=np.uint64),
        "tmp_feats": np.empty(ai.FEATURE_DIM, dtype=np.float64),
        "hint": -1,
        "num_moves": 0,
    }


def initial_state(wi: int, bi: int):
    white = pr.RANK_2 & ~(1 << (8 + wi))
    black = pr.RANK_7 & ~(1 << (48 + bi))
    return white, black, 0


def advance(state, move):
    us, them, ep = state
    fb, tb, fl = move
    if tb & pr.RANK_8:
        return None
    new_us, new_them, new_ep = pr.make_child(us, them, ep, move)
    return new_us, new_them, new_ep


def is_terminal_win(state, move) -> bool:
    """True if move wins immediately by promotion or leaving no legal reply."""
    us, them, ep = state
    fb, tb, fl = move
    if tb & pr.RANK_8:
        return True
    child = pr.make_child(us, them, ep, move)
    return not pr.has_legal_move(*child)


# ---------------------------------------------------------------------------
# Parsing the gap list
# ---------------------------------------------------------------------------
CANON = ai.CANONICAL_GAP_PAIRS


def opening_list(n_games: int):
    """Balanced openings: canonical gap pairs mirrored + both colours.

    128 games = all 64 distinct (mirrored included) gap pairs x both colours.
    64 games = 32 canonical pairs x both colours.
    """
    files = pr.FILES
    out = []
    if n_games == 128:
        for wg, bg in CANON:
            wi, bi = files.index(wg), files.index(bg)
            for (mi, mj) in ((wi, bi), (7 - wi, 7 - bi)):
                out.append((mi, mj, 1))
                out.append((mi, mj, 0))
    elif n_games == 64:
        for wg, bg in CANON:
            wi, bi = files.index(wg), files.index(bg)
            out.append((wi, bi, 1))
            out.append((wi, bi, 0))
    else:
        raise ValueError("n_games must be 64 or 128")
    return out
