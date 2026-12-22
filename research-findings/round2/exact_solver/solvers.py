"""Fast exact W/L/D solver prototypes for Pawn Race (current draw rule).

All solvers implement the CURRENT rule in the working tree:
- First pawn reaching rank 8 wins (+1).
- Side to move with no pawns or no legal moves DRAWS (0).
- All moves leading to opponent win lose (-1).

Does NOT edit any project source files; imports helpers from ``ai`` and ``train``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure Numba cache stays under our research folder.
CACHE_DIR = Path(__file__).resolve().parent / "numba_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE_DIR))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np
from numba import njit

import ai
import pawnrace as pr
import train as _train

_U64 = np.uint64
_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_RANK_8 = np.uint64(pr.RANK_8)

# Ensure ai's numba helpers are initialized for baseline comparison.
ai._ensure_numba_play_helpers()

_GEN_ORDERED = _train._gen_ordered_nb
_APPLY_MOVE = _train._apply_move_nb
_HAS_LEGAL_MOVE = _train._has_legal_move_nb
_CANONICAL_EP = _train._canonical_ep_nb
_HAS_IMMEDIATE_WIN = _train._has_immediate_win_nb
_UNSTOPPABLE_WIN_PLIES = _train._unstoppable_win_plies_nb
_ENCODE_MOVE = _train._encode_move_nb
_MSB64 = _train._msb64
_MIX64 = _train._mix64_nb
_ABOVE_SAME_NP = _train._ABOVE_SAME_NP
_BELOW_SAME_NP = _train._BELOW_SAME_NP
_PASSED_BEHIND_NP = _train._PASSED_BEHIND_NP
_OWN_INTERCEPT_CONE_NP = _train._OWN_INTERCEPT_CONE_NP

# TT flags for W/L/D exact solvers:
# 0 = empty, 1 = LOSS (-1), 2 = WIN (+1), 3 = DRAW (0)
_FLAG_EMPTY = np.int8(0)
_FLAG_LOSS = np.int8(1)
_FLAG_WIN = np.int8(2)
_FLAG_DRAW = np.int8(3)

_INF_PN = np.int32(100_000_000)


@njit(inline="always", cache=True)
def _mirror_h(x):
    x = ((x >> _U64(1)) & _U64(0x5555555555555555)) | (
        (x & _U64(0x5555555555555555)) << _U64(1)
    )
    x = ((x >> _U64(2)) & _U64(0x3333333333333333)) | (
        (x & _U64(0x3333333333333333)) << _U64(2)
    )
    x = ((x >> _U64(4)) & _U64(0x0F0F0F0F0F0F0F0F)) | (
        (x & _U64(0x0F0F0F0F0F0F0F0F)) << _U64(4)
    )
    return x


@njit(inline="always", cache=True)
def _canon_state_h(us, them, ep):
    """Return canonical (us, them, ep, mirrored_flag)."""
    mus = _mirror_h(us)
    if mus < us:
        return mus, _mirror_h(them), _mirror_h(ep), True
    if mus == us:
        mthem = _mirror_h(them)
        if mthem < them:
            return mus, mthem, _mirror_h(ep), True
        if mthem == them:
            mep = _mirror_h(ep)
            if mep < ep:
                return mus, mthem, mep, True
    return us, them, ep, False


@njit(inline="always", cache=True)
def _mirror_move_code(code):
    if code < np.int32(0):
        return code
    f = int(code) & 63
    t = (int(code) >> 6) & 63
    fl = (int(code) >> 12) & 7
    mf = (f & 56) | (7 - (f & 7))
    mt = (t & 56) | (7 - (t & 7))
    return np.int32(mf | (mt << 6) | (fl << 12))


@njit(inline="always", cache=True)
def _state_hash(us, them, ep):
    h = (
        us
        ^ (them * _U64(0x9E3779B97F4A7C15))
        ^ (ep * _U64(0xC2B2AE3D27D4EB4F))
    )
    return _MIX64(h)


@njit(inline="always", cache=True)
def _state_hash_kind(us, them, ep, kind):
    h = (
        us
        ^ (them * _U64(0x9E3779B97F4A7C15))
        ^ (ep * _U64(0xC2B2AE3D27D4EB4F))
        ^ (_U64(kind) * _U64(0x165667B19E3779F9))
    )
    return _MIX64(h)


@njit(inline="always", cache=True)
def _stalemate_safe_unstoppable_win(us, them, ep):
    """Return True if ``us`` has a provably stalemate-safe unstoppable win.

    Sound under the CURRENT rule (no legal move = draw):
    1. Immediate win (1-move promotion): always sound.
    2. Unstoppable passer in 2 moves (rank 6, empty rank 7/8, no opp in cone,
       opp minimum moves to promote >= 2): sound iff opponent has at least one
       legal move after pushing the passer forward 1 square.
    3. Unstoppable passer in ``own_best >= 3`` moves: sound if opponent min
       moves >= ``own_best`` AND opponent has at least one free passer ``q``
       with no pawn directly below ``q``, no ``us`` pawn below ``q`` on same
       or adjacent files, and ``q``'s min moves >= ``own_best``.
    """
    if _HAS_IMMEDIATE_WIN(us, them):
        return True
    occupied = us | them
    own_best = 99
    best_sq = -1
    bits = us
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _MSB64(bit)
        if not (occupied & _ABOVE_SAME_NP[sq]) and not (
            them & _OWN_INTERCEPT_CONE_NP[sq]
        ):
            rank = sq >> 3
            dist = 7 - rank
            if rank == 1:
                dist -= 1
            if dist < own_best:
                own_best = dist
                best_sq = sq
    if own_best == 99:
        return False
    if own_best == 1:
        return True

    opp_lb = 99
    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _MSB64(bit)
        rank = sq >> 3
        dist = rank
        if rank == 6:
            dist -= 1
        if dist < opp_lb:
            opp_lb = dist
    if own_best > opp_lb:
        return False

    if own_best == 2:
        # Push passer from rank 5 (best_sq) to rank 6 (best_sq + 8).
        # Verify opponent cannot be stalemated on their single reply.
        fb = _U64_1 << _U64(best_sq)
        tb = _U64_1 << _U64(best_sq + 8)
        c_us, c_them, c_ep = _APPLY_MOVE(us, them, ep, fb, tb, _U64_0)
        return _HAS_LEGAL_MOVE(c_us, c_them, c_ep)

    # own_best >= 3: require a free opponent passer with min_moves >= own_best
    # that cannot block/capture itself or be touched by our passer push.
    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _MSB64(bit)
        rank = sq >> 3
        q_dist = rank
        if rank == 6:
            q_dist -= 1
        if q_dist >= own_best:
            if not (occupied & _BELOW_SAME_NP[sq]) and not (
                us & _PASSED_BEHIND_NP[sq]
            ):
                return True
    return False


@njit(inline="always", cache=True)
def _stalemate_safe_unstoppable_move(us, them, ep):
    """Return encoded move code of the stalemate-safe unstoppable passer."""
    if _HAS_IMMEDIATE_WIN(us, them):
        rank7 = us & _U64(0x00FF000000000000)
        empty = _U64(0xFFFFFFFFFFFFFFFF) ^ (us | them)
        left = ((rank7 & _U64(0xFEFEFEFEFEFEFEFE)) << _U64(7)) & them
        if left:
            tb = left & (_U64_0 - left)
            return _ENCODE_MOVE(tb >> _U64(7), tb, _U64(1))
        right = ((rank7 & _U64(0x7F7F7F7F7F7F7F7F)) << _U64(9)) & them
        if right:
            tb = right & (_U64_0 - right)
            return _ENCODE_MOVE(tb >> _U64(9), tb, _U64(1))
        quiet = (rank7 << _U64(8)) & empty
        if quiet:
            tb = quiet & (_U64_0 - quiet)
            return _ENCODE_MOVE(tb >> _U64(8), tb, _U64_0)
    occupied = us | them
    own_best = 99
    best_sq = -1
    bits = us
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _MSB64(bit)
        if not (occupied & _ABOVE_SAME_NP[sq]) and not (
            them & _OWN_INTERCEPT_CONE_NP[sq]
        ):
            rank = sq >> 3
            dist = 7 - rank
            if rank == 1:
                dist -= 1
            if dist < own_best:
                own_best = dist
                best_sq = sq
    if best_sq < 0:
        return np.int32(-1)
    rank = best_sq >> 3
    fb = _U64_1 << _U64(best_sq)
    if rank == 1:
        tb = _U64_1 << _U64(best_sq + 16)
        return _ENCODE_MOVE(fb, tb, _U64(2))
    tb = _U64_1 << _U64(best_sq + 8)
    return _ENCODE_MOVE(fb, tb, _U64_0)


# =========================================================================
# V1: Iterative W/L/D negamax (cache=True, no collision-hint bug, prealloc)
# =========================================================================
@njit(nogil=True, cache=True)
def solve_iter(
    root_us,
    root_them,
    root_ep,
    tt_us,
    tt_them,
    tt_ep,
    tt_flag,
    tt_move,
    node_budget,
    use_mirror,
    use_unstoppable_safe,
    moves_stack,
    # scratch stacks of size >= 128
    s_us,
    s_them,
    s_ep,
    s_cus,
    s_cthem,
    s_cep,
    s_mir,
    s_idx,
    s_num,
    s_k,
    s_has_draw,
    s_best_move,
    s_first_move,
):
    """Iterative exact W/L/D solver.

    Returns ``(result, nodes_used, best_move_code)`` where result is:
    ``1`` = win, ``0`` = draw, ``-1`` = loss, ``-2`` = budget exhausted.
    """
    nodes = np.int64(0)
    mask = _U64(tt_us.shape[0] - 1)
    sp = 0
    s_us[0] = root_us
    s_them[0] = root_them
    s_ep[0] = _CANONICAL_EP(root_ep, root_us)
    s_k[0] = -1  # unexpanded marker
    ret_val = np.int64(0)
    have_child = False
    root_move_code = np.int32(-1)

    while sp >= 0:
        if s_k[sp] == -1:
            # Entering node for the first time
            nodes += 1
            if nodes > node_budget:
                return np.int64(-2), nodes - 1, np.int32(-1)
            us = s_us[sp]
            them = s_them[sp]
            ep = s_ep[sp]
            if us == _U64_0 or not _HAS_LEGAL_MOVE(us, them, ep):
                ret_val = np.int64(0)
                if sp == 0:
                    return ret_val, nodes, np.int32(-1)
                sp -= 1
                have_child = True
                continue
            if _HAS_IMMEDIATE_WIN(us, them):
                if sp == 0:
                    mcode = _stalemate_safe_unstoppable_move(us, them, ep)
                    return np.int64(1), nodes, mcode
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue
            if use_unstoppable_safe and _stalemate_safe_unstoppable_win(
                us, them, ep
            ):
                if sp == 0:
                    mcode = _stalemate_safe_unstoppable_move(us, them, ep)
                    return np.int64(1), nodes, mcode
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue

            if use_mirror:
                cus, cthem, cep, mir = _canon_state_h(us, them, ep)
            else:
                cus, cthem, cep, mir = us, them, ep, False
            idx = np.int64(_state_hash(cus, cthem, cep) & mask)
            move_code = np.int32(-1)
            flag = tt_flag[idx]
            if flag != _FLAG_EMPTY:
                if (
                    tt_us[idx] == cus
                    and tt_them[idx] == cthem
                    and tt_ep[idx] == cep
                ):
                    if flag == _FLAG_WIN:
                        ret_val = np.int64(1)
                    elif flag == _FLAG_DRAW:
                        ret_val = np.int64(0)
                    else:
                        ret_val = np.int64(-1)
                    if sp == 0:
                        mc = tt_move[idx]
                        if mir and mc >= np.int32(0):
                            mc = _mirror_move_code(mc)
                        return ret_val, nodes, mc
                    sp -= 1
                    have_child = True
                    continue
                # DO NOT use colliding entry's move hint!

            mbuf = moves_stack[sp]
            num = _GEN_ORDERED(us, them, ep, mbuf)
            if num == 0:
                tt_us[idx] = cus
                tt_them[idx] = cthem
                tt_ep[idx] = cep
                tt_flag[idx] = _FLAG_DRAW
                tt_move[idx] = np.int32(-1)
                ret_val = np.int64(0)
                if sp == 0:
                    return ret_val, nodes, np.int32(-1)
                sp -= 1
                have_child = True
                continue

            s_cus[sp] = cus
            s_cthem[sp] = cthem
            s_cep[sp] = cep
            s_mir[sp] = np.int8(1 if mir else 0)
            s_idx[sp] = idx
            s_num[sp] = num
            s_k[sp] = 0
            s_has_draw[sp] = np.int8(0)
            s_best_move[sp] = np.int32(-1)
            s_first_move[sp] = _ENCODE_MOVE(mbuf[0, 0], mbuf[0, 1], mbuf[0, 2])
            have_child = False
        elif have_child:
            # Process return value from child s_k[sp] - 1
            k_done = s_k[sp] - 1
            if ret_val == -1:
                # Found winning move!
                mbuf = moves_stack[sp]
                win_mc = _ENCODE_MOVE(
                    mbuf[k_done, 0], mbuf[k_done, 1], mbuf[k_done, 2]
                )
                store_mc = (
                    _mirror_move_code(win_mc) if s_mir[sp] else win_mc
                )
                idx = s_idx[sp]
                tt_us[idx] = s_cus[sp]
                tt_them[idx] = s_cthem[sp]
                tt_ep[idx] = s_cep[sp]
                tt_flag[idx] = _FLAG_WIN
                tt_move[idx] = store_mc
                if sp == 0:
                    return np.int64(1), nodes, win_mc
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue
            elif ret_val == 0:
                if s_has_draw[sp] == 0:
                    s_has_draw[sp] = np.int8(1)
                    mbuf = moves_stack[sp]
                    s_best_move[sp] = _ENCODE_MOVE(
                        mbuf[k_done, 0], mbuf[k_done, 1], mbuf[k_done, 2]
                    )
            have_child = False

        # Advance to next move
        k = s_k[sp]
        num = s_num[sp]
        if k >= num:
            idx = s_idx[sp]
            tt_us[idx] = s_cus[sp]
            tt_them[idx] = s_cthem[sp]
            tt_ep[idx] = s_cep[sp]
            if s_has_draw[sp]:
                tt_flag[idx] = _FLAG_DRAW
                mc = s_best_move[sp]
                res = np.int64(0)
            else:
                tt_flag[idx] = _FLAG_LOSS
                mc = s_first_move[sp]
                res = np.int64(-1)
            tt_move[idx] = _mirror_move_code(mc) if s_mir[sp] else mc
            if sp == 0:
                return res, nodes, mc
            ret_val = res
            sp -= 1
            have_child = True
            continue

        mbuf = moves_stack[sp]
        fb = mbuf[k, 0]
        tb = mbuf[k, 1]
        fl = mbuf[k, 2]
        if tb & _RANK_8:
            win_mc = _ENCODE_MOVE(fb, tb, fl)
            store_mc = _mirror_move_code(win_mc) if s_mir[sp] else win_mc
            idx = s_idx[sp]
            tt_us[idx] = s_cus[sp]
            tt_them[idx] = s_cthem[sp]
            tt_ep[idx] = s_cep[sp]
            tt_flag[idx] = _FLAG_WIN
            tt_move[idx] = store_mc
            if sp == 0:
                return np.int64(1), nodes, win_mc
            ret_val = np.int64(1)
            sp -= 1
            have_child = True
            continue

        c_us, c_them, c_ep = _APPLY_MOVE(
            s_us[sp], s_them[sp], s_ep[sp], fb, tb, fl
        )
        s_k[sp] = k + 1
        sp += 1
        s_us[sp] = c_us
        s_them[sp] = c_them
        s_ep[sp] = _CANONICAL_EP(c_ep, c_us)
        s_k[sp] = -1

    return np.int64(0), nodes, root_move_code


# =========================================================================
# V3: Iterative W/L/D + 2-bucket TT + Mirror + Killer/History/Passed ordering
# =========================================================================
@njit(inline="always", cache=True)
def _order_moves_advanced(
    us, them, ep, mbuf, num, tt_mc, killer0, killer1, history, scores
):
    occupied = us | them
    t_from = _U64_0
    t_to = _U64_0
    t_fl = _U64_0
    has_tt = tt_mc >= np.int32(0)
    if has_tt:
        c = int(tt_mc)
        t_from = _U64_1 << _U64(c & 63)
        t_to = _U64_1 << _U64((c >> 6) & 63)
        t_fl = _U64((c >> 12) & 7)

    for k in range(num):
        fb = mbuf[k, 0]
        tb = mbuf[k, 1]
        fl = mbuf[k, 2]
        if tb & _RANK_8:
            sc = np.int32(1_000_000_000)
        elif has_tt and fb == t_from and tb == t_to and fl == t_fl:
            sc = np.int32(500_000_000)
        else:
            mc = _ENCODE_MOVE(fb, tb, fl)
            to_sq = _MSB64(tb)
            to_rank = to_sq >> 3
            from_sq = _MSB64(fb)
            # Detect passed pawn destination after move
            is_passer = not (them & _ABOVE_SAME_NP[to_sq]) and not (
                them & _OWN_INTERCEPT_CONE_NP[to_sq]
            )
            if fl & _U64(1):  # CAPTURE
                sc = np.int32(200_000 + to_rank * 4000)
                if is_passer:
                    sc += np.int32(150_000)
            elif fl & _U64(4):  # EN_PASSANT
                sc = np.int32(190_000 + to_rank * 4000)
                if is_passer:
                    sc += np.int32(150_000)
            elif is_passer:
                # Creating/pushing an unstoppable passer is king in Pawn Race!
                sc = np.int32(300_000 + to_rank * 12000)
            elif mc == killer0:
                sc = np.int32(120_000)
            elif mc == killer1:
                sc = np.int32(110_000)
            else:
                # Check if free ahead on same file (potential passer / race move)
                sc = history[from_sq * 64 + to_sq]
                if sc > 80_000:
                    sc = np.int32(80_000)
                if not (occupied & _ABOVE_SAME_NP[to_sq]):
                    sc += np.int32(20_000 + to_rank * 2500)
                else:
                    sc += np.int32(to_rank * 1000)
                if fl & _U64(2):  # DOUBLE push races faster!
                    sc += np.int32(4_000)
                # Bonus if destination cannot be captured immediately
                # (conservative: avoid hanging to enemy capture on adjacent file rank+1)
                if to_rank < 6:
                    threat_mask = np.uint64(0)
                    file_i = to_sq & 7
                    if file_i > 0:
                        threat_mask |= _U64_1 << _U64(to_sq + 7)
                    if file_i < 7:
                        threat_mask |= _U64_1 << _U64(to_sq + 9)
                    if not (them & threat_mask):
                        sc += np.int32(3_000)
        scores[k] = sc

    # Insertion sort (num is typically 4..20)
    for i in range(1, num):
        sc_i = scores[i]
        m0 = mbuf[i, 0]
        m1 = mbuf[i, 1]
        m2 = mbuf[i, 2]
        j = i - 1
        while j >= 0 and scores[j] < sc_i:
            scores[j + 1] = scores[j]
            mbuf[j + 1, 0] = mbuf[j, 0]
            mbuf[j + 1, 1] = mbuf[j, 1]
            mbuf[j + 1, 2] = mbuf[j, 2]
            j -= 1
        scores[j + 1] = sc_i
        mbuf[j + 1, 0] = m0
        mbuf[j + 1, 1] = m1
        mbuf[j + 1, 2] = m2


@njit(inline="always", cache=True)
def _tt2_store(
    tt_us, tt_them, tt_ep, tt_flag, tt_move, tt_work,
    b0, cus, cthem, cep, flag, move_code, work
):
    """2-bucket TT store: slot 0 = work-preferred, slot 1 = always-replace."""
    b1 = b0 + 1
    # Update in place if state already present
    if tt_flag[b0] != _FLAG_EMPTY and (
        tt_us[b0] == cus and tt_them[b0] == cthem and tt_ep[b0] == cep
    ):
        tt_flag[b0] = flag
        tt_move[b0] = move_code
        if work > tt_work[b0]:
            tt_work[b0] = work
        return
    if tt_flag[b1] != _FLAG_EMPTY and (
        tt_us[b1] == cus and tt_them[b1] == cthem and tt_ep[b1] == cep
    ):
        tt_flag[b1] = flag
        tt_move[b1] = move_code
        if work > tt_work[b1]:
            tt_work[b1] = work
        return
    # Empty slot first
    if tt_flag[b0] == _FLAG_EMPTY:
        slot = b0
    elif tt_flag[b1] == _FLAG_EMPTY:
        slot = b1
    elif work >= tt_work[b0]:
        # Demote old b0 into b1 and put bigger proof into b0
        tt_us[b1] = tt_us[b0]
        tt_them[b1] = tt_them[b0]
        tt_ep[b1] = tt_ep[b0]
        tt_flag[b1] = tt_flag[b0]
        tt_move[b1] = tt_move[b0]
        tt_work[b1] = tt_work[b0]
        slot = b0
    else:
        slot = b1
    tt_us[slot] = cus
    tt_them[slot] = cthem
    tt_ep[slot] = cep
    tt_flag[slot] = flag
    tt_move[slot] = move_code
    tt_work[slot] = work


@njit(nogil=True, cache=True)
def solve_iter_v3(
    root_us,
    root_them,
    root_ep,
    tt_us,
    tt_them,
    tt_ep,
    tt_flag,
    tt_move,
    tt_work,
    node_budget,
    use_mirror,
    use_unstoppable_safe,
    use_adv_order,
    moves_stack,
    scores_stack,
    killers,
    history,
    s_us,
    s_them,
    s_ep,
    s_cus,
    s_cthem,
    s_cep,
    s_mir,
    s_b0,
    s_entry_nodes,
    s_num,
    s_k,
    s_has_draw,
    s_best_move,
    s_first_move,
):
    """Iterative W/L/D with 2-bucket work-preferred TT + mirror + ordering."""
    nodes = np.int64(0)
    bucket_mask = _U64((tt_us.shape[0] >> 1) - 1)
    sp = 0
    s_us[0] = root_us
    s_them[0] = root_them
    s_ep[0] = _CANONICAL_EP(root_ep, root_us)
    s_k[0] = -1
    ret_val = np.int64(0)
    have_child = False

    while sp >= 0:
        if s_k[sp] == -1:
            nodes += 1
            if nodes > node_budget:
                return np.int64(-2), nodes - 1, np.int32(-1)
            us = s_us[sp]
            them = s_them[sp]
            ep = s_ep[sp]
            if us == _U64_0 or not _HAS_LEGAL_MOVE(us, them, ep):
                ret_val = np.int64(0)
                if sp == 0:
                    return ret_val, nodes, np.int32(-1)
                sp -= 1
                have_child = True
                continue
            if _HAS_IMMEDIATE_WIN(us, them):
                if sp == 0:
                    return (
                        np.int64(1),
                        nodes,
                        _stalemate_safe_unstoppable_move(us, them, ep),
                    )
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue
            if use_unstoppable_safe and _stalemate_safe_unstoppable_win(
                us, them, ep
            ):
                if sp == 0:
                    return (
                        np.int64(1),
                        nodes,
                        _stalemate_safe_unstoppable_move(us, them, ep),
                    )
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue

            if use_mirror:
                cus, cthem, cep, mir = _canon_state_h(us, them, ep)
            else:
                cus, cthem, cep, mir = us, them, ep, False
            b0 = np.int64(_state_hash(cus, cthem, cep) & bucket_mask) << 1
            b1 = b0 + 1
            hit_flag = _FLAG_EMPTY
            tt_mc = np.int32(-1)
            if tt_flag[b0] != _FLAG_EMPTY and (
                tt_us[b0] == cus and tt_them[b0] == cthem and tt_ep[b0] == cep
            ):
                hit_flag = tt_flag[b0]
                tt_mc = tt_move[b0]
            elif tt_flag[b1] != _FLAG_EMPTY and (
                tt_us[b1] == cus and tt_them[b1] == cthem and tt_ep[b1] == cep
            ):
                hit_flag = tt_flag[b1]
                tt_mc = tt_move[b1]
            if hit_flag != _FLAG_EMPTY:
                if hit_flag == _FLAG_WIN:
                    ret_val = np.int64(1)
                elif hit_flag == _FLAG_DRAW:
                    ret_val = np.int64(0)
                else:
                    ret_val = np.int64(-1)
                if sp == 0:
                    mc = _mirror_move_code(tt_mc) if (mir and tt_mc >= 0) else tt_mc
                    return ret_val, nodes, mc
                sp -= 1
                have_child = True
                continue

            mbuf = moves_stack[sp]
            num = _GEN_ORDERED(us, them, ep, mbuf)
            if num == 0:
                _tt2_store(
                    tt_us, tt_them, tt_ep, tt_flag, tt_move, tt_work,
                    b0, cus, cthem, cep, _FLAG_DRAW, np.int32(-1), np.uint32(1)
                )
                ret_val = np.int64(0)
                if sp == 0:
                    return ret_val, nodes, np.int32(-1)
                sp -= 1
                have_child = True
                continue

            if use_adv_order and num > 1:
                _order_moves_advanced(
                    us, them, ep, mbuf, num,
                    np.int32(-1),
                    killers[sp, 0], killers[sp, 1],
                    history, scores_stack[sp],
                )

            s_cus[sp] = cus
            s_cthem[sp] = cthem
            s_cep[sp] = cep
            s_mir[sp] = np.int8(1 if mir else 0)
            s_b0[sp] = b0
            s_entry_nodes[sp] = nodes
            s_num[sp] = num
            s_k[sp] = 0
            s_has_draw[sp] = np.int8(0)
            s_best_move[sp] = np.int32(-1)
            s_first_move[sp] = _ENCODE_MOVE(mbuf[0, 0], mbuf[0, 1], mbuf[0, 2])
            have_child = False
        elif have_child:
            k_done = s_k[sp] - 1
            if ret_val == -1:
                mbuf = moves_stack[sp]
                fb = mbuf[k_done, 0]
                tb = mbuf[k_done, 1]
                fl = mbuf[k_done, 2]
                win_mc = _ENCODE_MOVE(fb, tb, fl)
                if use_adv_order:
                    if killers[sp, 0] != win_mc:
                        killers[sp, 1] = killers[sp, 0]
                        killers[sp, 0] = win_mc
                    h_idx = _MSB64(fb) * 64 + _MSB64(tb)
                    h_val = history[h_idx] + np.int32(k_done * 8 + 16)
                    if h_val > np.int32(80_000):
                        h_val = np.int32(80_000)
                    history[h_idx] = h_val
                store_mc = _mirror_move_code(win_mc) if s_mir[sp] else win_mc
                w = np.uint32(min(nodes - s_entry_nodes[sp] + 1, 0xFFFFFFFF))
                _tt2_store(
                    tt_us, tt_them, tt_ep, tt_flag, tt_move, tt_work,
                    s_b0[sp], s_cus[sp], s_cthem[sp], s_cep[sp],
                    _FLAG_WIN, store_mc, w,
                )
                if sp == 0:
                    return np.int64(1), nodes, win_mc
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue
            elif ret_val == 0:
                if s_has_draw[sp] == 0:
                    s_has_draw[sp] = np.int8(1)
                    mbuf = moves_stack[sp]
                    s_best_move[sp] = _ENCODE_MOVE(
                        mbuf[k_done, 0], mbuf[k_done, 1], mbuf[k_done, 2]
                    )
            have_child = False

        k = s_k[sp]
        num = s_num[sp]
        if k >= num:
            if s_has_draw[sp]:
                flag = _FLAG_DRAW
                mc = s_best_move[sp]
                res = np.int64(0)
            else:
                flag = _FLAG_LOSS
                mc = s_first_move[sp]
                res = np.int64(-1)
            store_mc = _mirror_move_code(mc) if s_mir[sp] else mc
            w = np.uint32(min(nodes - s_entry_nodes[sp] + 1, 0xFFFFFFFF))
            _tt2_store(
                tt_us, tt_them, tt_ep, tt_flag, tt_move, tt_work,
                s_b0[sp], s_cus[sp], s_cthem[sp], s_cep[sp],
                flag, store_mc, w,
            )
            if sp == 0:
                return res, nodes, mc
            ret_val = res
            sp -= 1
            have_child = True
            continue

        mbuf = moves_stack[sp]
        fb = mbuf[k, 0]
        tb = mbuf[k, 1]
        fl = mbuf[k, 2]
        if tb & _RANK_8:
            win_mc = _ENCODE_MOVE(fb, tb, fl)
            store_mc = _mirror_move_code(win_mc) if s_mir[sp] else win_mc
            w = np.uint32(min(nodes - s_entry_nodes[sp] + 1, 0xFFFFFFFF))
            _tt2_store(
                tt_us, tt_them, tt_ep, tt_flag, tt_move, tt_work,
                s_b0[sp], s_cus[sp], s_cthem[sp], s_cep[sp],
                _FLAG_WIN, store_mc, w,
            )
            if sp == 0:
                return np.int64(1), nodes, win_mc
            ret_val = np.int64(1)
            sp -= 1
            have_child = True
            continue

        c_us, c_them, c_ep = _APPLY_MOVE(
            s_us[sp], s_them[sp], s_ep[sp], fb, tb, fl
        )
        s_k[sp] = k + 1
        sp += 1
        s_us[sp] = c_us
        s_them[sp] = c_them
        s_ep[sp] = _CANONICAL_EP(c_ep, c_us)
        s_k[sp] = -1

    return np.int64(0), nodes, np.int32(-1)


# =========================================================================
# V4: Iterative DF-PN (Depth-First Proof-Number Search) for 3-valued W/L/D
# =========================================================================
#
# Exact 3-valued DAG semantics:
#   kind == 0 (OR):  goal = side_to_move forces WIN (+1).
#                    pn=0 => WIN, dn=0 => NOT-WIN (draw or loss).
#                    pn = min_c(c.pn, kind=1), dn = sum_c(c.dn, kind=1)
#   kind == 1 (AND): goal = side_to_move forces LOSS (-1) (opponent wins).
#                    pn=0 => LOSS, dn=0 => NOT-LOSS (win or draw).
#                    pn = sum_c(c.pn, kind=0), dn = min_c(c.dn, kind=0)
# Terminals:
#   DRAW (no pawns / no legal move):
#     kind=0 -> (INF, 0)
#     kind=1 -> (INF, 0)
#   WIN (immediate win / stalemate-safe unstoppable):
#     kind=0 -> (0, INF)
#     kind=1 -> (INF, 0)
#
# Notice the cross-kind implications (exact!):
#   If (us,them,ep,0) has pn==0 (WIN),  then (us,them,ep,1) is (INF, 0) (NOT-LOSS).
#   If (us,them,ep,1) has pn==0 (LOSS), then (us,them,ep,0) is (INF, 0) (NOT-WIN).


@njit(inline="always", cache=True)
def _dfpn_tt_lookup(
    tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn,
    mask, cus, cthem, cep, kind, use_unstoppable_safe,
):
    """Return (pn, dn) for canonical state & kind."""
    if cus == _U64_0 or not _HAS_LEGAL_MOVE(cus, cthem, cep):
        return _INF_PN, np.int32(0)
    if _HAS_IMMEDIATE_WIN(cus, cthem) or (
        use_unstoppable_safe and _stalemate_safe_unstoppable_win(cus, cthem, cep)
    ):
        if kind == 0:
            return np.int32(0), _INF_PN
        return _INF_PN, np.int32(0)

    # Check exact entry for this kind
    b0 = np.int64(_state_hash_kind(cus, cthem, cep, kind) & mask) << 1
    b1 = b0 + 1
    if tt_kind[b0] == kind and (
        tt_us[b0] == cus and tt_them[b0] == cthem and tt_ep[b0] == cep
    ):
        return tt_pn[b0], tt_dn[b0]
    if tt_kind[b1] == kind and (
        tt_us[b1] == cus and tt_them[b1] == cthem and tt_ep[b1] == cep
    ):
        return tt_pn[b1], tt_dn[b1]

    # Check opposite kind for proven W/L cross-implication
    opp_kind = np.int8(1 - kind)
    ob0 = np.int64(_state_hash_kind(cus, cthem, cep, opp_kind) & mask) << 1
    ob1 = ob0 + 1
    if tt_kind[ob0] == opp_kind and (
        tt_us[ob0] == cus and tt_them[ob0] == cthem and tt_ep[ob0] == cep
    ):
        if tt_pn[ob0] == 0:
            return _INF_PN, np.int32(0)
    elif tt_kind[ob1] == opp_kind and (
        tt_us[ob1] == cus and tt_them[ob1] == cthem and tt_ep[ob1] == cep
    ):
        if tt_pn[ob1] == 0:
            return _INF_PN, np.int32(0)

    return np.int32(1), np.int32(1)


@njit(inline="always", cache=True)
def _dfpn_tt_store(
    tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn, tt_work,
    mask, cus, cthem, cep, kind, pn, dn, work,
):
    b0 = np.int64(_state_hash_kind(cus, cthem, cep, kind) & mask) << 1
    b1 = b0 + 1
    if tt_kind[b0] == kind and (
        tt_us[b0] == cus and tt_them[b0] == cthem and tt_ep[b0] == cep
    ):
        tt_pn[b0] = pn
        tt_dn[b0] = dn
        if work > tt_work[b0]:
            tt_work[b0] = work
        return
    if tt_kind[b1] == kind and (
        tt_us[b1] == cus and tt_them[b1] == cthem and tt_ep[b1] == cep
    ):
        tt_pn[b1] = pn
        tt_dn[b1] = dn
        if work > tt_work[b1]:
            tt_work[b1] = work
        return
    is_proven = (pn == 0) or (dn == 0)
    b0_proven = tt_kind[b0] >= 0 and (tt_pn[b0] == 0 or tt_dn[b0] == 0)
    if tt_kind[b0] < 0:
        slot = b0
    elif tt_kind[b1] < 0:
        slot = b1
    elif (is_proven and not b0_proven) or (
        is_proven == b0_proven and work >= tt_work[b0]
    ):
        # Demote b0 -> b1
        tt_us[b1] = tt_us[b0]
        tt_them[b1] = tt_them[b0]
        tt_ep[b1] = tt_ep[b0]
        tt_kind[b1] = tt_kind[b0]
        tt_pn[b1] = tt_pn[b0]
        tt_dn[b1] = tt_dn[b0]
        tt_work[b1] = tt_work[b0]
        slot = b0
    else:
        slot = b1
    tt_us[slot] = cus
    tt_them[slot] = cthem
    tt_ep[slot] = cep
    tt_kind[slot] = kind
    tt_pn[slot] = pn
    tt_dn[slot] = dn
    tt_work[slot] = work


@njit(inline="always", cache=True)
def _dfpn_sat_add(a, b):
    if a >= _INF_PN or b >= _INF_PN:
        return _INF_PN
    s = np.int64(a) + np.int64(b)
    if s >= np.int64(_INF_PN - 1):
        return np.int32(_INF_PN - 1)
    return np.int32(s)


@njit(inline="always", cache=True)
def _dfpn_eps_thresh(val, eps_num):
    """Return min(INF, val + max(1, (val * eps_num) >> 4)) for 1+eps trick."""
    if val >= _INF_PN:
        return _INF_PN
    add = (np.int64(val) * np.int64(eps_num)) >> 4
    if add < 1:
        add = 1
    out = np.int64(val) + add
    if out >= np.int64(_INF_PN):
        return _INF_PN
    return np.int32(out)


@njit(nogil=True, cache=True)
def dfpn_solve_kind(
    root_us,
    root_them,
    root_ep,
    root_kind,
    tt_us,
    tt_them,
    tt_ep,
    tt_kind,
    tt_pn,
    tt_dn,
    tt_work,
    node_budget,
    use_mirror,
    use_unstoppable_safe,
    eps_num,
    # preallocated stacks (>= 128)
    moves_stack,
    c_pn_stack,
    c_dn_stack,
    c_us_stack,
    c_them_stack,
    c_ep_stack,
    c_cus_stack,
    c_cthem_stack,
    c_cep_stack,
    s_us,
    s_them,
    s_ep,
    s_cus,
    s_cthem,
    s_cep,
    s_kind,
    s_th_pn,
    s_th_dn,
    s_num,
    s_best_idx,
    s_entry_nodes,
):
    """Iterative DF-PN solver (1+eps) for one predicate ``root_kind``.

    ``root_kind == 0``: prove WIN (pn=0) vs NOT-WIN (dn=0).
    ``root_kind == 1``: prove LOSS (pn=0) vs NOT-LOSS (dn=0).

    Returns ``(status, nodes, move_code)``:
      - ``status == 1``: proven (``pn == 0``)
      - ``status == 0``: disproven (``dn == 0``)
      - ``status == -2``: budget exhausted
    For ``root_kind == 0`` and status==1, ``move_code`` is a proven winning move.
    For ``root_kind == 1`` and status==0, ``move_code`` is a proven NOT-LOSS move.
    """
    mask = _U64((tt_us.shape[0] >> 1) - 1)
    nodes = np.int64(0)
    r_ep = _CANONICAL_EP(root_ep, root_us)

    # Fast terminal root check
    if root_us == _U64_0 or not _HAS_LEGAL_MOVE(root_us, root_them, r_ep):
        return np.int64(0), np.int64(1), np.int32(-1)
    if _HAS_IMMEDIATE_WIN(root_us, root_them) or (
        use_unstoppable_safe
        and _stalemate_safe_unstoppable_win(root_us, root_them, r_ep)
    ):
        if root_kind == 0:
            return (
                np.int64(1),
                np.int64(1),
                _stalemate_safe_unstoppable_move(root_us, root_them, r_ep),
            )
        return np.int64(0), np.int64(1), np.int32(-1)

    if use_mirror:
        rcus, rcthem, rcep, _ = _canon_state_h(root_us, root_them, r_ep)
    else:
        rcus, rcthem, rcep = root_us, root_them, r_ep

    # Check root TT first
    rpn, rdn = _dfpn_tt_lookup(
        tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn,
        mask, rcus, rcthem, rcep, np.int8(root_kind), use_unstoppable_safe,
    )
    if rpn == 0 or rdn == 0:
        # Still expand 1 ply to pick witness move if needed
        win_mc = np.int32(-1)
        mbuf = moves_stack[0]
        num = _GEN_ORDERED(root_us, root_them, r_ep, mbuf)
        ckind = np.int8(1 - root_kind)
        if root_kind == 0 and rpn == 0:
            for k in range(num):
                fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                if tb & _RANK_8:
                    win_mc = _ENCODE_MOVE(fb, tb, fl)
                    break
                cus, cthem, cep = _APPLY_MOVE(root_us, root_them, r_ep, fb, tb, fl)
                cep = _CANONICAL_EP(cep, cus)
                if use_mirror:
                    ccus, ccthem, ccep, _ = _canon_state_h(cus, cthem, cep)
                else:
                    ccus, ccthem, ccep = cus, cthem, cep
                cpn, _ = _dfpn_tt_lookup(
                    tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn,
                    mask, ccus, ccthem, ccep, ckind, use_unstoppable_safe,
                )
                if cpn == 0:
                    win_mc = _ENCODE_MOVE(fb, tb, fl)
                    break
            return np.int64(1), np.int64(1), win_mc
        if root_kind == 1 and rdn == 0:
            for k in range(num):
                fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                if tb & _RANK_8:
                    win_mc = _ENCODE_MOVE(fb, tb, fl)
                    break
                cus, cthem, cep = _APPLY_MOVE(root_us, root_them, r_ep, fb, tb, fl)
                cep = _CANONICAL_EP(cep, cus)
                if use_mirror:
                    ccus, ccthem, ccep, _ = _canon_state_h(cus, cthem, cep)
                else:
                    ccus, ccthem, ccep = cus, cthem, cep
                _, cdn = _dfpn_tt_lookup(
                    tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn,
                    mask, ccus, ccthem, ccep, ckind, use_unstoppable_safe,
                )
                if cdn == 0:
                    win_mc = _ENCODE_MOVE(fb, tb, fl)
                    break
            return np.int64(0), np.int64(1), win_mc
        return (
            np.int64(1) if rpn == 0 else np.int64(0),
            np.int64(1),
            np.int32(-1),
        )

    sp = 0
    s_us[0] = root_us
    s_them[0] = root_them
    s_ep[0] = r_ep
    s_cus[0] = rcus
    s_cthem[0] = rcthem
    s_cep[0] = rcep
    s_kind[0] = np.int8(root_kind)
    s_th_pn[0] = _INF_PN
    s_th_dn[0] = _INF_PN
    s_num[0] = -1  # needs expansion
    s_best_idx[0] = -1
    s_entry_nodes[0] = np.int64(0)

    while sp >= 0:
        if s_num[sp] == -1:
            # Expand node sp
            nodes += 1
            if nodes > node_budget:
                return np.int64(-2), nodes - 1, np.int32(-1)
            us = s_us[sp]
            them = s_them[sp]
            ep = s_ep[sp]
            kind = s_kind[sp]
            ckind = np.int8(1 - kind)
            mbuf = moves_stack[sp]
            num = _GEN_ORDERED(us, them, ep, mbuf)
            if num == 0:
                _dfpn_tt_store(
                    tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn, tt_work,
                    mask, s_cus[sp], s_cthem[sp], s_cep[sp], kind,
                    _INF_PN, np.int32(0), np.uint32(1),
                )
                if sp == 0:
                    return np.int64(0), nodes, np.int32(-1)
                sp -= 1
                # Update parent's child entry
                bi = s_best_idx[sp]
                c_pn_stack[sp, bi] = _INF_PN
                c_dn_stack[sp, bi] = np.int32(0)
                continue

            s_num[sp] = num
            s_entry_nodes[sp] = nodes
            for k in range(num):
                fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                if tb & _RANK_8:
                    # Immediate win for current side to move!
                    c_us_stack[sp, k] = _U64_0
                    c_them_stack[sp, k] = _U64_0
                    c_ep_stack[sp, k] = _U64_0
                    c_cus_stack[sp, k] = _U64_0
                    c_cthem_stack[sp, k] = _U64_0
                    c_cep_stack[sp, k] = _U64_0
                    if kind == 0:
                        c_pn_stack[sp, k] = np.int32(0)
                        c_dn_stack[sp, k] = _INF_PN
                    else:
                        c_pn_stack[sp, k] = _INF_PN
                        c_dn_stack[sp, k] = np.int32(0)
                    continue
                cus, cthem, cep = _APPLY_MOVE(us, them, ep, fb, tb, fl)
                cep = _CANONICAL_EP(cep, cus)
                c_us_stack[sp, k] = cus
                c_them_stack[sp, k] = cthem
                c_ep_stack[sp, k] = cep
                if use_mirror:
                    ccus, ccthem, ccep, _ = _canon_state_h(cus, cthem, cep)
                else:
                    ccus, ccthem, ccep = cus, cthem, cep
                c_cus_stack[sp, k] = ccus
                c_cthem_stack[sp, k] = ccthem
                c_cep_stack[sp, k] = ccep
                cpn, cdn = _dfpn_tt_lookup(
                    tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn,
                    mask, ccus, ccthem, ccep, ckind, use_unstoppable_safe,
                )
                c_pn_stack[sp, k] = cpn
                c_dn_stack[sp, k] = cdn

        # Aggregate children pn/dn for current node sp
        kind = s_kind[sp]
        num = s_num[sp]
        if kind == 0:
            # OR: pn = min(c_pn), dn = sum(c_dn)
            pn = _INF_PN
            pn2 = _INF_PN
            dn = np.int32(0)
            best_k = 0
            for k in range(num):
                cpn = c_pn_stack[sp, k]
                cdn = c_dn_stack[sp, k]
                dn = _dfpn_sat_add(dn, cdn)
                if cpn < pn:
                    pn2 = pn
                    pn = cpn
                    best_k = k
                elif cpn < pn2:
                    pn2 = cpn
        else:
            # AND: pn = sum(c_pn), dn = min(c_dn)
            dn = _INF_PN
            dn2 = _INF_PN
            pn = np.int32(0)
            best_k = 0
            for k in range(num):
                cpn = c_pn_stack[sp, k]
                cdn = c_dn_stack[sp, k]
                pn = _dfpn_sat_add(pn, cpn)
                if cdn < dn:
                    dn2 = dn
                    dn = cdn
                    best_k = k
                elif cdn < dn2:
                    dn2 = cdn

        # If proven/disproven or threshold exceeded, store and pop
        if pn == 0 or dn == 0 or pn >= s_th_pn[sp] or dn >= s_th_dn[sp]:
            work = np.uint32(min(nodes - s_entry_nodes[sp] + 1, 0xFFFFFFFF))
            _dfpn_tt_store(
                tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn, tt_work,
                mask, s_cus[sp], s_cthem[sp], s_cep[sp], kind,
                pn, dn, work,
            )
            if sp == 0:
                mc = np.int32(-1)
                if (root_kind == 0 and pn == 0) or (
                    root_kind == 1 and dn == 0
                ):
                    mbuf = moves_stack[0]
                    mc = _ENCODE_MOVE(
                        mbuf[best_k, 0], mbuf[best_k, 1], mbuf[best_k, 2]
                    )
                if pn == 0:
                    return np.int64(1), nodes, mc
                if dn == 0:
                    return np.int64(0), nodes, mc
                return np.int64(-2), nodes, np.int32(-1)
            sp -= 1
            bi = s_best_idx[sp]
            c_pn_stack[sp, bi] = pn
            c_dn_stack[sp, bi] = dn
            continue

        # Select most-proving child and descend
        s_best_idx[sp] = best_k
        if kind == 0:
            # child is AND (kind=1)
            # th_pn for child: parent dn budget minus other children's dn
            c_dn = c_dn_stack[sp, best_k]
            child_th_dn = s_th_dn[sp] - dn + c_dn
            if child_th_dn > _INF_PN:
                child_th_dn = _INF_PN
            # Wait: in OR, we want child's pn < min(th_pn, pn2 + 1)
            if eps_num > 0:
                p_lim = _dfpn_eps_thresh(pn2, eps_num)
            else:
                p_lim = _dfpn_sat_add(pn2, np.int32(1))
            child_th_pn = s_th_pn[sp] if s_th_pn[sp] < p_lim else p_lim
        else:
            # child is OR (kind=0)
            c_pn = c_pn_stack[sp, best_k]
            child_th_pn = s_th_pn[sp] - pn + c_pn
            if child_th_pn > _INF_PN:
                child_th_pn = _INF_PN
            if eps_num > 0:
                d_lim = _dfpn_eps_thresh(dn2, eps_num)
            else:
                d_lim = _dfpn_sat_add(dn2, np.int32(1))
            child_th_dn = s_th_dn[sp] if s_th_dn[sp] < d_lim else d_lim

        # Descend to child best_k
        n_sp = sp + 1
        if n_sp >= 127:
            return np.int64(-2), nodes, np.int32(-1)
        s_us[n_sp] = c_us_stack[sp, best_k]
        s_them[n_sp] = c_them_stack[sp, best_k]
        s_ep[n_sp] = c_ep_stack[sp, best_k]
        s_cus[n_sp] = c_cus_stack[sp, best_k]
        s_cthem[n_sp] = c_cthem_stack[sp, best_k]
        s_cep[n_sp] = c_cep_stack[sp, best_k]
        s_kind[n_sp] = np.int8(1 - kind)
        s_th_pn[n_sp] = child_th_pn
        s_th_dn[n_sp] = child_th_dn
        s_num[n_sp] = -1
        s_best_idx[n_sp] = -1
        sp = n_sp

    return np.int64(-2), nodes, np.int32(-1)


@njit(nogil=True, cache=True)
def dfpn_solve_wld(
    root_us,
    root_them,
    root_ep,
    tt_us,
    tt_them,
    tt_ep,
    tt_kind,
    tt_pn,
    tt_dn,
    tt_work,
    node_budget,
    use_mirror,
    use_unstoppable_safe,
    eps_num,
    moves_stack,
    c_pn_stack,
    c_dn_stack,
    c_us_stack,
    c_them_stack,
    c_ep_stack,
    c_cus_stack,
    c_cthem_stack,
    c_cep_stack,
    s_us,
    s_them,
    s_ep,
    s_cus,
    s_cthem,
    s_cep,
    s_kind,
    s_th_pn,
    s_th_dn,
    s_num,
    s_best_idx,
    s_entry_nodes,
):
    """Full 3-valued DF-PN solve: (result, nodes, move_code).

    Phase 1 tries to prove WIN (kind=0).
    If disproven (NOT-WIN), Phase 2 tries to prove DRAW vs LOSS (kind=1).
    Returns result: 1=WIN, 0=DRAW, -1=LOSS, -2=budget exhausted.
    """
    st1, n1, mc1 = dfpn_solve_kind(
        root_us, root_them, root_ep, np.int8(0),
        tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn, tt_work,
        node_budget, use_mirror, use_unstoppable_safe, eps_num,
        moves_stack, c_pn_stack, c_dn_stack,
        c_us_stack, c_them_stack, c_ep_stack,
        c_cus_stack, c_cthem_stack, c_cep_stack,
        s_us, s_them, s_ep, s_cus, s_cthem, s_cep,
        s_kind, s_th_pn, s_th_dn, s_num, s_best_idx, s_entry_nodes,
    )
    if st1 == 1:
        return np.int64(1), n1, mc1
    if st1 == -2:
        return np.int64(-2), n1, np.int32(-1)
    rem = node_budget - n1
    if rem <= 0:
        return np.int64(-2), n1, np.int32(-1)
    st2, n2, mc2 = dfpn_solve_kind(
        root_us, root_them, root_ep, np.int8(1),
        tt_us, tt_them, tt_ep, tt_kind, tt_pn, tt_dn, tt_work,
        rem, use_mirror, use_unstoppable_safe, eps_num,
        moves_stack, c_pn_stack, c_dn_stack,
        c_us_stack, c_them_stack, c_ep_stack,
        c_cus_stack, c_cthem_stack, c_cep_stack,
        s_us, s_them, s_ep, s_cus, s_cthem, s_cep,
        s_kind, s_th_pn, s_th_dn, s_num, s_best_idx, s_entry_nodes,
    )
    tot = n1 + n2
    if st2 == 1:
        return np.int64(-1), tot, np.int32(-1)
    if st2 == 0:
        return np.int64(0), tot, mc2
    return np.int64(-2), tot, np.int32(-1)


class SolverBuffers:
    """Reusable TT and scratch arrays for iterative solvers."""

    def __init__(self, tt_bits: int = 20):
        size = 1 << tt_bits
        self.tt_bits = tt_bits
        self.size = size
        # V1 arrays
        self.tt_us = np.zeros(size, dtype=np.uint64)
        self.tt_them = np.zeros(size, dtype=np.uint64)
        self.tt_ep = np.zeros(size, dtype=np.uint64)
        self.tt_flag = np.zeros(size, dtype=np.int8)
        self.tt_move = np.full(size, -1, dtype=np.int32)
        self.tt_work = np.zeros(size, dtype=np.uint32)
        # Baseline hash array (needed only for ai._NB_EXACT_WIN)
        self.tt_hash = np.zeros(size, dtype=np.uint64)
        # Scratch stacks
        max_d = 128
        self.moves_stack = np.empty((max_d, 64, 3), dtype=np.uint64)
        self.scores_stack = np.empty((max_d, 64), dtype=np.int32)
        self.killers = np.full((max_d, 2), -1, dtype=np.int32)
        self.history = np.zeros(64 * 64, dtype=np.int32)
        self.s_us = np.empty(max_d, dtype=np.uint64)
        self.s_them = np.empty(max_d, dtype=np.uint64)
        self.s_ep = np.empty(max_d, dtype=np.uint64)
        self.s_cus = np.empty(max_d, dtype=np.uint64)
        self.s_cthem = np.empty(max_d, dtype=np.uint64)
        self.s_cep = np.empty(max_d, dtype=np.uint64)
        self.s_mir = np.empty(max_d, dtype=np.int8)
        self.s_idx = np.empty(max_d, dtype=np.int64)
        self.s_b0 = np.empty(max_d, dtype=np.int64)
        self.s_entry_nodes = np.empty(max_d, dtype=np.int64)
        self.s_num = np.empty(max_d, dtype=np.int64)
        self.s_k = np.empty(max_d, dtype=np.int64)
        self.s_has_draw = np.empty(max_d, dtype=np.int8)
        self.s_best_move = np.empty(max_d, dtype=np.int32)
        self.s_first_move = np.empty(max_d, dtype=np.int32)
        # DF-PN extras
        self.tt_kind = np.full(size, -1, dtype=np.int8)
        self.tt_pn = np.zeros(size, dtype=np.int32)
        self.tt_dn = np.zeros(size, dtype=np.int32)
        self.c_pn_stack = np.empty((max_d, 64), dtype=np.int32)
        self.c_dn_stack = np.empty((max_d, 64), dtype=np.int32)
        self.c_us_stack = np.empty((max_d, 64), dtype=np.uint64)
        self.c_them_stack = np.empty((max_d, 64), dtype=np.uint64)
        self.c_ep_stack = np.empty((max_d, 64), dtype=np.uint64)
        self.c_cus_stack = np.empty((max_d, 64), dtype=np.uint64)
        self.c_cthem_stack = np.empty((max_d, 64), dtype=np.uint64)
        self.c_cep_stack = np.empty((max_d, 64), dtype=np.uint64)
        self.s_kind = np.empty(max_d, dtype=np.int8)
        self.s_th_pn = np.empty(max_d, dtype=np.int32)
        self.s_th_dn = np.empty(max_d, dtype=np.int32)
        self.s_best_idx = np.empty(max_d, dtype=np.int64)

    def clear_tt(self):
        self.tt_flag.fill(0)
        self.tt_move.fill(-1)
        self.tt_work.fill(0)
        self.tt_kind.fill(-1)
        self.killers.fill(-1)
        self.history.fill(0)

    def run_baseline(self, us: int, them: int, ep: int, budget: int):
        counter = np.array([budget], dtype=np.int64)
        ctrl = np.zeros(1, dtype=np.float64)
        res = int(
            ai._NB_EXACT_WIN(
                _U64(us), _U64(them), _U64(ep),
                self.tt_hash, self.tt_us, self.tt_them, self.tt_ep,
                self.tt_flag, self.tt_move,
                counter, True, ctrl,
            )
        )
        nodes = budget - int(counter[0]) if res != -2 else budget
        mc = int(
            ai._NB_LOOKUP_MOVE(
                _U64(us), _U64(them), _U64(ep),
                self.tt_hash, self.tt_us, self.tt_them, self.tt_ep,
                self.tt_flag, self.tt_move,
            )
        )
        return res, nodes, mc

    def run_v1(self, us: int, them: int, ep: int, budget: int,
               use_mirror: bool = False, use_unstoppable_safe: bool = False):
        res, nodes, mc = solve_iter(
            _U64(us), _U64(them), _U64(ep),
            self.tt_us, self.tt_them, self.tt_ep, self.tt_flag, self.tt_move,
            np.int64(budget), use_mirror, use_unstoppable_safe,
            self.moves_stack,
            self.s_us, self.s_them, self.s_ep,
            self.s_cus, self.s_cthem, self.s_cep,
            self.s_mir, self.s_idx, self.s_num, self.s_k,
            self.s_has_draw, self.s_best_move, self.s_first_move,
        )
        return int(res), int(nodes), int(mc)

    def run_v3(self, us: int, them: int, ep: int, budget: int,
               use_mirror: bool = True, use_unstoppable_safe: bool = True,
               use_adv_order: bool = True):
        res, nodes, mc = solve_iter_v3(
            _U64(us), _U64(them), _U64(ep),
            self.tt_us, self.tt_them, self.tt_ep, self.tt_flag, self.tt_move,
            self.tt_work, np.int64(budget),
            use_mirror, use_unstoppable_safe, use_adv_order,
            self.moves_stack, self.scores_stack, self.killers, self.history,
            self.s_us, self.s_them, self.s_ep,
            self.s_cus, self.s_cthem, self.s_cep,
            self.s_mir, self.s_b0, self.s_entry_nodes,
            self.s_num, self.s_k, self.s_has_draw,
            self.s_best_move, self.s_first_move,
        )
        return int(res), int(nodes), int(mc)

    def run_dfpn_win(self, us: int, them: int, ep: int, budget: int,
                     use_mirror: bool = True,
                     use_unstoppable_safe: bool = True,
                     eps_num: int = 1):
        st, nodes, mc = dfpn_solve_kind(
            _U64(us), _U64(them), _U64(ep), np.int8(0),
            self.tt_us, self.tt_them, self.tt_ep, self.tt_kind,
            self.tt_pn, self.tt_dn, self.tt_work,
            np.int64(budget), use_mirror, use_unstoppable_safe,
            np.int32(eps_num),
            self.moves_stack, self.c_pn_stack, self.c_dn_stack,
            self.c_us_stack, self.c_them_stack, self.c_ep_stack,
            self.c_cus_stack, self.c_cthem_stack, self.c_cep_stack,
            self.s_us, self.s_them, self.s_ep,
            self.s_cus, self.s_cthem, self.s_cep,
            self.s_kind, self.s_th_pn, self.s_th_dn,
            self.s_num, self.s_best_idx, self.s_entry_nodes,
        )
        # Map status: 1 -> WIN(1), 0 -> NOT-WIN(-3), -2 -> TIMEOUT(-2)
        if st == 1:
            return 1, int(nodes), int(mc)
        if st == 0:
            return -3, int(nodes), int(mc)
        return -2, int(nodes), -1

    def run_dfpn_wld(self, us: int, them: int, ep: int, budget: int,
                     use_mirror: bool = True,
                     use_unstoppable_safe: bool = True,
                     eps_num: int = 1):
        res, nodes, mc = dfpn_solve_wld(
            _U64(us), _U64(them), _U64(ep),
            self.tt_us, self.tt_them, self.tt_ep, self.tt_kind,
            self.tt_pn, self.tt_dn, self.tt_work,
            np.int64(budget), use_mirror, use_unstoppable_safe,
            np.int32(eps_num),
            self.moves_stack, self.c_pn_stack, self.c_dn_stack,
            self.c_us_stack, self.c_them_stack, self.c_ep_stack,
            self.c_cus_stack, self.c_cthem_stack, self.c_cep_stack,
            self.s_us, self.s_them, self.s_ep,
            self.s_cus, self.s_cthem, self.s_cep,
            self.s_kind, self.s_th_pn, self.s_th_dn,
            self.s_num, self.s_best_idx, self.s_entry_nodes,
        )
        return int(res), int(nodes), int(mc)


def decode_move(code: int) -> tuple[int, int, int] | None:
    if code < 0:
        return None
    return (1 << (code & 63), 1 << ((code >> 6) & 63), (code >> 12) & 7)
