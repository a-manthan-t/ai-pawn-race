"""Scratch exact win/loss solver for Pawn Race (Numba, state-keyed TT).

Used only for research measurements; does not modify project source.
Reuses move generation, canonical EP handling, immediate-win and unstoppable
passer proofs from train.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).resolve().parent / "snapshot"
sys.path.insert(0, str(SNAPSHOT))

import pawnrace as pr
import train

_U64 = np.uint64
_U64_0 = _U64(0)
_RANK_8 = _U64(pr.RANK_8)
_canonical_ep_nb = train._canonical_ep_nb
_has_legal_move_nb = train._has_legal_move_nb
_has_immediate_win_nb = train._has_immediate_win_nb
_unstoppable_win_plies_nb = train._unstoppable_win_plies_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_encode_move_nb = train._encode_move_nb
_mix64_nb = train._mix64_nb


@njit
def _state_hash(us, them, ep):
    h = us ^ (them * _U64(0x9E3779B97F4A7C15)) ^ (ep * _U64(0xC2B2AE3D27D4EB4F))
    return _mix64_nb(h)


@njit
def _exact_win_nb(
    us,
    them,
    ep,
    tt_hash,
    tt_us,
    tt_them,
    tt_ep,
    tt_flag,
    tt_move,
    counter,
    use_unstoppable,
):
    counter[0] -= 1
    if counter[0] < 0:
        return -1
    if us == _U64_0:
        return 0
    ep = _canonical_ep_nb(ep, us)
    if them == _U64_0:
        return 1 if _has_legal_move_nb(us, them, ep) else 0
    if _has_immediate_win_nb(us, them):
        return 1
    if use_unstoppable and _unstoppable_win_plies_nb(us, them) != 0:
        return 1
    mask = tt_hash.shape[0] - 1
    key = _state_hash(us, them, ep)
    idx = key & _U64(mask)
    move_code = np.int32(-1)
    if tt_flag[idx] != np.int8(0):
        if tt_us[idx] == us and tt_them[idx] == them and tt_ep[idx] == ep:
            return 1 if tt_flag[idx] == np.int8(2) else 0
        move_code = tt_move[idx]
    moves = np.empty((64, 3), dtype=np.uint64)
    num = _gen_ordered_nb(us, them, ep, moves)
    if num == 0:
        tt_hash[idx] = key
        tt_us[idx] = us
        tt_them[idx] = them
        tt_ep[idx] = ep
        tt_flag[idx] = np.int8(1)
        tt_move[idx] = np.int32(-1)
        return 0
    if move_code >= np.int32(0):
        code = int(move_code)
        tf = _U64(1) << _U64(code & 63)
        tt = _U64(1) << _U64((code >> 6) & 63)
        tfl = _U64((code >> 12) & 7)
        for k in range(num):
            if moves[k, 0] == tf and moves[k, 1] == tt and moves[k, 2] == tfl:
                if k != 0:
                    for col in range(3):
                        tmp = moves[0, col]
                        moves[0, col] = moves[k, col]
                        moves[k, col] = tmp
                break
    for k in range(num):
        fb = moves[k, 0]
        tb = moves[k, 1]
        fl = moves[k, 2]
        if tb & _RANK_8:
            # Immediate promotion wins.
            tt_hash[idx] = key
            tt_us[idx] = us
            tt_them[idx] = them
            tt_ep[idx] = ep
            tt_flag[idx] = np.int8(2)
            tt_move[idx] = _encode_move_nb(fb, tb, fl)
            return 1
        c_us, c_them, c_ep = _apply_move_nb(us, them, ep, fb, tb, fl)
        if not _has_legal_move_nb(c_us, c_them, c_ep):
            tt_hash[idx] = key
            tt_us[idx] = us
            tt_them[idx] = them
            tt_ep[idx] = ep
            tt_flag[idx] = np.int8(2)
            tt_move[idx] = _encode_move_nb(fb, tb, fl)
            return 1
        child = _exact_win_nb(
            c_us,
            c_them,
            c_ep,
            tt_hash,
            tt_us,
            tt_them,
            tt_ep,
            tt_flag,
            tt_move,
            counter,
            use_unstoppable,
        )
        if child < 0:
            return -1
        if child == 0:
            tt_hash[idx] = key
            tt_us[idx] = us
            tt_them[idx] = them
            tt_ep[idx] = ep
            tt_flag[idx] = np.int8(2)
            tt_move[idx] = _encode_move_nb(fb, tb, fl)
            return 1
    tt_hash[idx] = key
    tt_us[idx] = us
    tt_them[idx] = them
    tt_ep[idx] = ep
    tt_flag[idx] = np.int8(1)
    tt_move[idx] = _encode_move_nb(moves[0, 0], moves[0, 1], moves[0, 2])
    return 0


def alloc_exact_tt(size: int = 1 << 20):
    return (
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.int8),
        np.full(size, -1, dtype=np.int32),
    )


def exact_win(
    state,
    *,
    tt=None,
    node_budget: int = 1_000_000,
    use_unstoppable: bool = True,
):
    """Return (result, nodes_used): 1 win, 0 loss, -1 budget exceeded."""
    if tt is None:
        tt = alloc_exact_tt()
    us, them, ep = state
    counter = np.zeros(1, dtype=np.int64)
    counter[0] = node_budget
    res = _exact_win_nb(
        _U64(us),
        _U64(them),
        _U64(ep),
        tt[0],
        tt[1],
        tt[2],
        tt[3],
        tt[4],
        tt[5],
        counter,
        use_unstoppable,
    )
    used = node_budget - int(counter[0])
    return int(res), used


def remaining_bound(us: int, them: int) -> int:
    """Sound upper bound on remaining plies before a promotion/no-move end."""
    b = 0
    x = us
    while x:
        bit = x & -x
        x ^= bit
        sq = bit.bit_length() - 1
        b += 7 - (sq >> 3)
    x = them
    while x:
        bit = x & -x
        x ^= bit
        sq = bit.bit_length() - 1
        b += sq >> 3
    return b


# ---------------------------------------------------------------------------
# Exact signed distance-to-terminal solver (research prototype)
# Positive +k: side to move wins in k plies; negative -k: loses in k plies.
# ---------------------------------------------------------------------------
_ABORT = 1000000


@njit
def _exact_dist_nb(
    us,
    them,
    ep,
    tt_hash,
    tt_us,
    tt_them,
    tt_ep,
    tt_flag,
    tt_dist,
    tt_move,
    counter,
):
    counter[0] -= 1
    if counter[0] < 0:
        return _ABORT
    if us == _U64(0):
        return -1
    ep = _canonical_ep_nb(ep, us)
    if them == _U64(0):
        return 1 if _has_legal_move_nb(us, them, ep) else -1
    if _has_immediate_win_nb(us, them):
        return 1
    mask = tt_hash.shape[0] - 1
    key = _state_hash(us, them, ep)
    idx = key & _U64(mask)
    move_code = np.int32(-1)
    if tt_flag[idx] != np.int8(0):
        if tt_us[idx] == us and tt_them[idx] == them and tt_ep[idx] == ep:
            return np.int64(tt_dist[idx])
        move_code = tt_move[idx]
    moves = np.empty((64, 3), dtype=np.uint64)
    num = _gen_ordered_nb(us, them, ep, moves)
    if num == 0:
        tt_hash[idx] = key
        tt_us[idx] = us
        tt_them[idx] = them
        tt_ep[idx] = ep
        tt_flag[idx] = np.int8(1)
        tt_dist[idx] = np.int16(-1)
        tt_move[idx] = np.int32(-1)
        return -1
    if move_code >= np.int32(0):
        code = int(move_code)
        tf = _U64(1) << _U64(code & 63)
        tt = _U64(1) << _U64((code >> 6) & 63)
        tfl = _U64((code >> 12) & 7)
        for k in range(num):
            if moves[k, 0] == tf and moves[k, 1] == tt and moves[k, 2] == tfl:
                if k != 0:
                    for col in range(3):
                        tmp = moves[0, col]
                        moves[0, col] = moves[k, col]
                        moves[k, col] = tmp
                break
    best_win = 0
    slowest_loss = 0
    best_win_move = -1
    slowest_loss_move = -1
    for k in range(num):
        fb = moves[k, 0]
        tb = moves[k, 1]
        fl = moves[k, 2]
        if tb & _RANK_8:
            # Immediate win in 1; minimal possible.
            tt_hash[idx] = key
            tt_us[idx] = us
            tt_them[idx] = them
            tt_ep[idx] = ep
            tt_flag[idx] = np.int8(1)
            tt_dist[idx] = np.int16(1)
            tt_move[idx] = _encode_move_nb(fb, tb, fl)
            return 1
        c_us, c_them, c_ep = _apply_move_nb(us, them, ep, fb, tb, fl)
        if not _has_legal_move_nb(c_us, c_them, c_ep):
            tt_hash[idx] = key
            tt_us[idx] = us
            tt_them[idx] = them
            tt_ep[idx] = ep
            tt_flag[idx] = np.int8(1)
            tt_dist[idx] = np.int16(1)
            tt_move[idx] = _encode_move_nb(fb, tb, fl)
            return 1
        child = _exact_dist_nb(
            c_us, c_them, c_ep,
            tt_hash, tt_us, tt_them, tt_ep, tt_flag, tt_dist, tt_move,
            counter,
        )
        if child == _ABORT:
            return _ABORT
        if child < 0:
            win_plies = -child + 1
            if best_win == 0 or win_plies < best_win:
                best_win = win_plies
                best_win_move = k
                if win_plies == 1:
                    break
        else:
            loss_plies = child + 1
            if loss_plies > slowest_loss:
                slowest_loss = loss_plies
                slowest_loss_move = k
    if best_win:
        k_best = best_win_move
        result = best_win
    else:
        k_best = slowest_loss_move if slowest_loss_move >= 0 else 0
        result = -slowest_loss
    tt_hash[idx] = key
    tt_us[idx] = us
    tt_them[idx] = them
    tt_ep[idx] = ep
    tt_flag[idx] = np.int8(1)
    tt_dist[idx] = np.int16(result)
    if k_best >= 0:
        tt_move[idx] = _encode_move_nb(moves[k_best, 0], moves[k_best, 1], moves[k_best, 2])
    else:
        tt_move[idx] = np.int32(-1)
    return result


def alloc_dist_tt(size: int = 1 << 20):
    return (
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.uint64),
        np.zeros(size, dtype=np.int8),
        np.zeros(size, dtype=np.int16),
        np.full(size, -1, dtype=np.int32),
    )


def exact_dist(state, *, tt=None, node_budget: int = 1_000_000):
    if tt is None:
        tt = alloc_dist_tt()
    us, them, ep = state
    counter = np.zeros(1, dtype=np.int64)
    counter[0] = node_budget
    res = _exact_dist_nb(
        _U64(us), _U64(them), _U64(ep),
        tt[0], tt[1], tt[2], tt[3], tt[4], tt[5], tt[6],
        counter,
    )
    used = node_budget - int(counter[0])
    if res == _ABORT:
        return -1, used
    return int(res), used


@njit
def _lookup_move_code(us, them, ep, tt_hash, tt_us, tt_them, tt_ep, tt_flag, tt_move):
    if us == _U64(0):
        return np.int32(-1)
    ep = _canonical_ep_nb(ep, us)
    key = _state_hash(us, them, ep)
    idx = key & _U64(tt_hash.shape[0] - 1)
    if tt_flag[idx] != np.int8(0):
        if tt_us[idx] == us and tt_them[idx] == them and tt_ep[idx] == ep:
            return tt_move[idx]
    return np.int32(-1)


def _decode_move_code(code: int):
    if code < 0:
        return None
    return (
        1 << (code & 63),
        1 << ((code >> 6) & 63),
        (code >> 12) & 7,
    )


def _unstoppable_move(us: int, them: int, ep: int):
    import ai as _ai
    occupied = us | them
    cones = _ai.OWN_INTERCEPT_CONE
    above = _ai.ABOVE_SAME_FILE
    own_best = 99
    best_sq = -1
    bits = us
    while bits:
        bit = bits & -bits
        bits ^= bit
        sq = bit.bit_length() - 1
        if not (occupied & above[sq]) and not (them & cones[sq]):
            rank = sq >> 3
            dist = 7 - rank - (1 if rank == 1 else 0)
            if dist < own_best:
                own_best = dist
                best_sq = sq
    if best_sq < 0:
        return None
    opp_lb = 99
    bits = them
    while bits:
        bit = bits & -bits
        bits ^= bit
        sq = bit.bit_length() - 1
        rank = sq >> 3
        dist = rank - (1 if rank == 6 else 0)
        if dist < opp_lb:
            opp_lb = dist
    if own_best > opp_lb:
        return None
    bit = 1 << best_sq
    rank = best_sq >> 3
    # Include the requested target first, then any legal move preserving win.
    if rank == 7:
        target = bit << 8
    elif rank == 1:
        target = bit << 16
    else:
        target = bit << 8
    for mv in pr.generate_moves(us, them, ep):
        if mv[0] == bit and mv[1] == target:
            return mv
    for mv in pr.generate_moves(us, them, ep):
        if mv[0] == bit and (mv[1] & pr.RANK_8):
            return mv
    return None


def exact_win_with_move(state, *, tt=None, node_budget: int = 1_000_000):
    """Return (result, nodes_used, move_or_None).

    result: 1 (side to move wins), 0 (loses), -1 (budget exceeded).
    move is a legal move consistent with the proof when available.
    """
    if tt is None:
        tt = alloc_exact_tt()
    us, them, ep = state
    res, used = exact_win(state, tt=tt, node_budget=node_budget, use_unstoppable=True)
    if res < 0:
        return res, used, None
    moves = pr.generate_moves(us, them, ep)
    if not moves:
        return res, used, None
    # Immediate promotion wins: choose first promoting move.
    immediate = [mv for mv in moves if mv[1] & pr.RANK_8]
    if immediate:
        return res, used, immediate[0]
    code = int(_lookup_move_code(
        _U64(us), _U64(them), _U64(ep),
        tt[0], tt[1], tt[2], tt[3], tt[4], tt[5],
    ))
    mv = _decode_move_code(code)
    if mv is not None and mv in moves:
        return res, used, mv
    if res == 1:
        mv = _unstoppable_move(us, them, ep)
        if mv is not None and mv in moves:
            return res, used, mv
    return res, used, None
