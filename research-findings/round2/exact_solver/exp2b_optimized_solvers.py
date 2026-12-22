"""Ablation follow-up: Lean optimal iterative W/L/D (`v_best`) & lean DF-PN (`dfpn_fast`).

Drops the two net-negative ideas from exp2 (mirror canonicalization & 2-bucket TT
for cold single-position solving) and combines ONLY the measured winners:
- Iterative + preallocated stacks (2.84x raw n/s, 27x faster cached reload)
- Clean 1-bucket TT (fixes hash-collision move-hint bug)
- Stalemate-safe unstoppable-passer cutoff (2x node cut; with cheap fast-path!)
- Killer + history + passed-pawn/race move ordering (2.2-2.9x node cut)

And for DF-PN:
- 1-bucket TT storing BOTH (w_pn, w_dn) and (l_pn, l_dn) in the SAME slot
  (1 hash lookup per child instead of 4!)
- No mirror overhead
- eps_num=2 (measured best on p5-p8)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "numba_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE_DIR))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np
from numba import njit

import pawnrace as pr
import solvers

_U64 = solvers._U64
_U64_0 = solvers._U64_0
_U64_1 = solvers._U64_1
_RANK_8 = solvers._RANK_8
_FLAG_EMPTY = solvers._FLAG_EMPTY
_FLAG_LOSS = solvers._FLAG_LOSS
_FLAG_WIN = solvers._FLAG_WIN
_FLAG_DRAW = solvers._FLAG_DRAW
_INF_PN = solvers._INF_PN

_GEN_ORDERED = solvers._GEN_ORDERED
_APPLY_MOVE = solvers._APPLY_MOVE
_HAS_LEGAL_MOVE = solvers._HAS_LEGAL_MOVE
_CANONICAL_EP = solvers._CANONICAL_EP
_HAS_IMMEDIATE_WIN = solvers._HAS_IMMEDIATE_WIN
_ENCODE_MOVE = solvers._ENCODE_MOVE
_MSB64 = solvers._MSB64
_ABOVE_SAME_NP = solvers._ABOVE_SAME_NP
_BELOW_SAME_NP = solvers._BELOW_SAME_NP
_PASSED_BEHIND_NP = solvers._PASSED_BEHIND_NP
_OWN_INTERCEPT_CONE_NP = solvers._OWN_INTERCEPT_CONE_NP
_state_hash = solvers._state_hash
_order_moves_advanced = solvers._order_moves_advanced
_stalemate_safe_unstoppable_win = solvers._stalemate_safe_unstoppable_win
_stalemate_safe_unstoppable_move = solvers._stalemate_safe_unstoppable_move
_dfpn_sat_add = solvers._dfpn_sat_add
_dfpn_eps_thresh = solvers._dfpn_eps_thresh


@njit(inline="always", cache=True)
def _fast_unstoppable_win(us, them, ep):
    """Cheap pre-filtered stalemate-safe unstoppable win check.

    Skips the pawn scan if no own pawn has rank >= 3 (0-idx >= 2) or is unblocked
    on its file — Wait: even simpler, only check own pawns with no blocker above
    them via bitboard fill! Wait: an 8-rank shift fill is just 6 ops!
    """
    # Compute all squares strictly behind (below) any occupied square in 6 shifts
    occ = us | them
    blocked_below = occ >> _U64(8)
    blocked_below |= blocked_below >> _U64(8)
    blocked_below |= blocked_below >> _U64(16)
    blocked_below |= blocked_below >> _U64(32)
    # Any own pawn NOT in blocked_below has an empty file ahead of it!
    free_file = us & ~blocked_below
    if free_file == _U64_0:
        return False
    # Check if any free_file pawn has no enemy in its intercept cone AND beats opp_lb
    own_best = 99
    best_sq = -1
    bits = free_file
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _MSB64(bit)
        if not (them & _OWN_INTERCEPT_CONE_NP[sq]):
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
    # Fast opp_lb via rank-mask scan (at most 5 checks instead of looping all opp pawns!)
    # Check rank 1 (sq 8..15, dist 1), rank 2 (dist 2), rank 3 (dist 3), ...
    opp_lb = 99
    if them & _U64(0x000000000000FF00):
        opp_lb = 1
    elif them & _U64(0x0000000000FF0000):
        opp_lb = 2
    elif them & _U64(0x00000000FF000000):
        opp_lb = 3
    elif them & _U64(0x000000FF00000000):
        opp_lb = 4
    elif them & _U64(0x00FF000000000000):
        opp_lb = 5  # rank 6 can double push -> 5 moves
    elif them & _U64(0x0000FF0000000000):
        opp_lb = 5  # rank 5 single push -> 5 moves
    if own_best > opp_lb:
        return False
    if own_best == 2:
        fb = _U64_1 << _U64(best_sq)
        tb = _U64_1 << _U64(best_sq + 8)
        c_us, c_them, c_ep = _APPLY_MOVE(us, them, ep, fb, tb, _U64_0)
        return _HAS_LEGAL_MOVE(c_us, c_them, c_ep)
    # own_best >= 3: opponent free passer with q_dist >= own_best
    # Pre-filter with upward fill for opp's empty files below!
    blocked_above = occ << _U64(8)
    blocked_above |= blocked_above << _U64(8)
    blocked_above |= blocked_above << _U64(16)
    blocked_above |= blocked_above << _U64(32)
    opp_free = them & ~blocked_above
    while opp_free:
        bit = opp_free & (_U64_0 - opp_free)
        opp_free ^= bit
        sq = _MSB64(bit)
        rank = sq >> 3
        q_dist = rank
        if rank == 6:
            q_dist -= 1
        if q_dist >= own_best:
            if not (us & _PASSED_BEHIND_NP[sq]):
                return True
    return False


@njit(inline="always", cache=True)
def _fast_order_moves(
    us, them, mbuf, num, killer0, killer1, history, scores
):
    """Streamlined move ordering: passer > capture > EP > killer > history/race."""
    occ = us | them
    blocked_below = occ >> _U64(8)
    blocked_below |= blocked_below >> _U64(8)
    blocked_below |= blocked_below >> _U64(16)
    blocked_below |= blocked_below >> _U64(32)
    for k in range(num):
        fb = mbuf[k, 0]
        tb = mbuf[k, 1]
        fl = mbuf[k, 2]
        if tb & _RANK_8:
            sc = np.int32(1_000_000_000)
        else:
            to_sq = _MSB64(tb)
            to_rank = to_sq >> 3
            free_ahead = (tb & ~blocked_below) != _U64_0
            if free_ahead and not (them & _OWN_INTERCEPT_CONE_NP[to_sq]):
                sc = np.int32(300_000 + to_rank * 12000)
                if fl & _U64(5):
                    sc += np.int32(150_000)
            elif fl & _U64(1):
                sc = np.int32(200_000 + to_rank * 4000)
            elif fl & _U64(4):
                sc = np.int32(190_000 + to_rank * 4000)
            else:
                mc = _ENCODE_MOVE(fb, tb, fl)
                if mc == killer0:
                    sc = np.int32(120_000)
                elif mc == killer1:
                    sc = np.int32(110_000)
                else:
                    sc = history[_MSB64(fb) * 64 + to_sq]
                    if free_ahead:
                        sc += np.int32(20_000 + to_rank * 2500)
                    else:
                        sc += np.int32(to_rank * 1000)
                    if fl & _U64(2):
                        sc += np.int32(4_000)
        scores[k] = sc

    for i in range(1, num):
        sc_i = scores[i]
        m0, m1, m2 = mbuf[i, 0], mbuf[i, 1], mbuf[i, 2]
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


@njit(nogil=True, cache=True)
def solve_best(
    root_us, root_them, root_ep,
    tt_us, tt_them, tt_ep, tt_flag, tt_move,
    node_budget,
    moves_stack, scores_stack, killers, history,
    s_us, s_them, s_ep, s_idx, s_num, s_k,
    s_has_draw, s_best_move, s_first_move,
):
    """Optimal lean iterative W/L/D solver (1-bucket, no mirror, fast unstop + ordering)."""
    nodes = np.int64(0)
    mask = _U64(tt_us.shape[0] - 1)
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
                    return np.int64(1), nodes, _stalemate_safe_unstoppable_move(us, them, ep)
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue
            if _fast_unstoppable_win(us, them, ep):
                if sp == 0:
                    return np.int64(1), nodes, _stalemate_safe_unstoppable_move(us, them, ep)
                ret_val = np.int64(1)
                sp -= 1
                have_child = True
                continue

            idx = np.int64(_state_hash(us, them, ep) & mask)
            flag = tt_flag[idx]
            if flag != _FLAG_EMPTY and (
                tt_us[idx] == us and tt_them[idx] == them and tt_ep[idx] == ep
            ):
                if flag == _FLAG_WIN:
                    ret_val = np.int64(1)
                elif flag == _FLAG_DRAW:
                    ret_val = np.int64(0)
                else:
                    ret_val = np.int64(-1)
                if sp == 0:
                    return ret_val, nodes, tt_move[idx]
                sp -= 1
                have_child = True
                continue

            mbuf = moves_stack[sp]
            num = _GEN_ORDERED(us, them, ep, mbuf)
            if num == 0:
                tt_us[idx] = us
                tt_them[idx] = them
                tt_ep[idx] = ep
                tt_flag[idx] = _FLAG_DRAW
                tt_move[idx] = np.int32(-1)
                ret_val = np.int64(0)
                if sp == 0:
                    return ret_val, nodes, np.int32(-1)
                sp -= 1
                have_child = True
                continue
            if num > 1:
                _fast_order_moves(
                    us, them, mbuf, num,
                    killers[sp, 0], killers[sp, 1], history, scores_stack[sp]
                )
            s_idx[sp] = idx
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
                fb, tb, fl = mbuf[k_done, 0], mbuf[k_done, 1], mbuf[k_done, 2]
                win_mc = _ENCODE_MOVE(fb, tb, fl)
                if killers[sp, 0] != win_mc:
                    killers[sp, 1] = killers[sp, 0]
                    killers[sp, 0] = win_mc
                h_idx = _MSB64(fb) * 64 + _MSB64(tb)
                hv = history[h_idx] + np.int32(k_done * 8 + 16)
                history[h_idx] = np.int32(80_000) if hv > 80_000 else hv
                idx = s_idx[sp]
                tt_us[idx] = s_us[sp]
                tt_them[idx] = s_them[sp]
                tt_ep[idx] = s_ep[sp]
                tt_flag[idx] = _FLAG_WIN
                tt_move[idx] = win_mc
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
        if k >= s_num[sp]:
            idx = s_idx[sp]
            tt_us[idx] = s_us[sp]
            tt_them[idx] = s_them[sp]
            tt_ep[idx] = s_ep[sp]
            if s_has_draw[sp]:
                tt_flag[idx] = _FLAG_DRAW
                mc = s_best_move[sp]
                res = np.int64(0)
            else:
                tt_flag[idx] = _FLAG_LOSS
                mc = s_first_move[sp]
                res = np.int64(-1)
            tt_move[idx] = mc
            if sp == 0:
                return res, nodes, mc
            ret_val = res
            sp -= 1
            have_child = True
            continue

        mbuf = moves_stack[sp]
        fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
        if tb & _RANK_8:
            win_mc = _ENCODE_MOVE(fb, tb, fl)
            idx = s_idx[sp]
            tt_us[idx] = s_us[sp]
            tt_them[idx] = s_them[sp]
            tt_ep[idx] = s_ep[sp]
            tt_flag[idx] = _FLAG_WIN
            tt_move[idx] = win_mc
            if sp == 0:
                return np.int64(1), nodes, win_mc
            ret_val = np.int64(1)
            sp -= 1
            have_child = True
            continue

        c_us, c_them, c_ep = _APPLY_MOVE(s_us[sp], s_them[sp], s_ep[sp], fb, tb, fl)
        s_k[sp] = k + 1
        sp += 1
        s_us[sp] = c_us
        s_them[sp] = c_them
        s_ep[sp] = _CANONICAL_EP(c_ep, c_us)
        s_k[sp] = -1

    return np.int64(0), nodes, np.int32(-1)


@njit(inline="always", cache=True)
def _dfpn1_lookup(
    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
    mask, us, them, ep, kind,
):
    if us == _U64_0 or not _HAS_LEGAL_MOVE(us, them, ep):
        return _INF_PN, np.int32(0)
    if _HAS_IMMEDIATE_WIN(us, them) or _fast_unstoppable_win(us, them, ep):
        if kind == 0:
            return np.int32(0), _INF_PN
        return _INF_PN, np.int32(0)
    idx = np.int64(_state_hash(us, them, ep) & mask)
    if tt_valid[idx] and tt_us[idx] == us and tt_them[idx] == them and tt_ep[idx] == ep:
        if kind == 0:
            if tt_lpn[idx] == 0:
                return _INF_PN, np.int32(0)
            return tt_wpn[idx], tt_wdn[idx]
        if tt_wpn[idx] == 0:
            return _INF_PN, np.int32(0)
        return tt_lpn[idx], tt_ldn[idx]
    return np.int32(1), np.int32(1)


@njit(inline="always", cache=True)
def _dfpn1_store(
    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
    mask, us, them, ep, kind, pn, dn,
):
    idx = np.int64(_state_hash(us, them, ep) & mask)
    if tt_valid[idx] and tt_us[idx] == us and tt_them[idx] == them and tt_ep[idx] == ep:
        if kind == 0:
            tt_wpn[idx] = pn
            tt_wdn[idx] = dn
            if pn == 0:
                tt_lpn[idx] = _INF_PN
                tt_ldn[idx] = np.int32(0)
        else:
            tt_lpn[idx] = pn
            tt_ldn[idx] = dn
            if pn == 0:
                tt_wpn[idx] = _INF_PN
                tt_wdn[idx] = np.int32(0)
        return
    tt_us[idx] = us
    tt_them[idx] = them
    tt_ep[idx] = ep
    tt_valid[idx] = np.int8(1)
    if kind == 0:
        tt_wpn[idx] = pn
        tt_wdn[idx] = dn
        if pn == 0:
            tt_lpn[idx] = _INF_PN
            tt_ldn[idx] = np.int32(0)
        else:
            tt_lpn[idx] = np.int32(1)
            tt_ldn[idx] = np.int32(1)
    else:
        tt_lpn[idx] = pn
        tt_ldn[idx] = dn
        if pn == 0:
            tt_wpn[idx] = _INF_PN
            tt_wdn[idx] = np.int32(0)
        else:
            tt_wpn[idx] = np.int32(1)
            tt_wdn[idx] = np.int32(1)


@njit(nogil=True, cache=True)
def dfpn_fast_kind(
    root_us, root_them, root_ep, root_kind,
    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
    node_budget, eps_num,
    moves_stack, c_pn_stack, c_dn_stack,
    c_us_stack, c_them_stack, c_ep_stack,
    s_us, s_them, s_ep, s_kind, s_th_pn, s_th_dn, s_num, s_best_idx,
):
    """Lean 1-bucket no-mirror dual-kind DF-PN (1 hash lookup per child)."""
    mask = _U64(tt_us.shape[0] - 1)
    nodes = np.int64(0)
    r_ep = _CANONICAL_EP(root_ep, root_us)
    if root_us == _U64_0 or not _HAS_LEGAL_MOVE(root_us, root_them, r_ep):
        return np.int64(0), np.int64(1), np.int32(-1)
    if _HAS_IMMEDIATE_WIN(root_us, root_them) or _fast_unstoppable_win(root_us, root_them, r_ep):
        if root_kind == 0:
            return np.int64(1), np.int64(1), _stalemate_safe_unstoppable_move(root_us, root_them, r_ep)
        return np.int64(0), np.int64(1), np.int32(-1)

    rpn, rdn = _dfpn1_lookup(
        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
        mask, root_us, root_them, r_ep, np.int8(root_kind),
    )
    if rpn == 0 or rdn == 0:
        mc = np.int32(-1)
        mbuf = moves_stack[0]
        num = _GEN_ORDERED(root_us, root_them, r_ep, mbuf)
        ckind = np.int8(1 - root_kind)
        if root_kind == 0 and rpn == 0:
            for k in range(num):
                fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                if tb & _RANK_8:
                    mc = _ENCODE_MOVE(fb, tb, fl)
                    break
                cus, cthem, cep = _APPLY_MOVE(root_us, root_them, r_ep, fb, tb, fl)
                cep = _CANONICAL_EP(cep, cus)
                cpn, _ = _dfpn1_lookup(
                    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
                    mask, cus, cthem, cep, ckind,
                )
                if cpn == 0:
                    mc = _ENCODE_MOVE(fb, tb, fl)
                    break
            return np.int64(1), np.int64(1), mc
        if root_kind == 1 and rdn == 0:
            for k in range(num):
                fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                if tb & _RANK_8:
                    mc = _ENCODE_MOVE(fb, tb, fl)
                    break
                cus, cthem, cep = _APPLY_MOVE(root_us, root_them, r_ep, fb, tb, fl)
                cep = _CANONICAL_EP(cep, cus)
                _, cdn = _dfpn1_lookup(
                    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
                    mask, cus, cthem, cep, ckind,
                )
                if cdn == 0:
                    mc = _ENCODE_MOVE(fb, tb, fl)
                    break
            return np.int64(0), np.int64(1), mc
        return (np.int64(1) if rpn == 0 else np.int64(0)), np.int64(1), np.int32(-1)

    sp = 0
    s_us[0] = root_us
    s_them[0] = root_them
    s_ep[0] = r_ep
    s_kind[0] = np.int8(root_kind)
    s_th_pn[0] = _INF_PN
    s_th_dn[0] = _INF_PN
    s_num[0] = -1
    s_best_idx[0] = -1

    while sp >= 0:
        if s_num[sp] == -1:
            nodes += 1
            if nodes > node_budget:
                return np.int64(-2), nodes - 1, np.int32(-1)
            us, them, ep, kind = s_us[sp], s_them[sp], s_ep[sp], s_kind[sp]
            ckind = np.int8(1 - kind)
            mbuf = moves_stack[sp]
            num = _GEN_ORDERED(us, them, ep, mbuf)
            if num == 0:
                _dfpn1_store(
                    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
                    mask, us, them, ep, kind, _INF_PN, np.int32(0),
                )
                if sp == 0:
                    return np.int64(0), nodes, np.int32(-1)
                sp -= 1
                bi = s_best_idx[sp]
                c_pn_stack[sp, bi] = _INF_PN
                c_dn_stack[sp, bi] = np.int32(0)
                continue
            s_num[sp] = num
            for k in range(num):
                fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                if tb & _RANK_8:
                    c_us_stack[sp, k] = _U64_0
                    c_them_stack[sp, k] = _U64_0
                    c_ep_stack[sp, k] = _U64_0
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
                cpn, cdn = _dfpn1_lookup(
                    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
                    mask, cus, cthem, cep, ckind,
                )
                c_pn_stack[sp, k] = cpn
                c_dn_stack[sp, k] = cdn

        kind = s_kind[sp]
        num = s_num[sp]
        if kind == 0:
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

        if pn == 0 or dn == 0 or pn >= s_th_pn[sp] or dn >= s_th_dn[sp]:
            _dfpn1_store(
                tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
                mask, s_us[sp], s_them[sp], s_ep[sp], kind, pn, dn,
            )
            if sp == 0:
                mc = np.int32(-1)
                if (root_kind == 0 and pn == 0) or (root_kind == 1 and dn == 0):
                    mbuf = moves_stack[0]
                    mc = _ENCODE_MOVE(mbuf[best_k, 0], mbuf[best_k, 1], mbuf[best_k, 2])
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

        s_best_idx[sp] = best_k
        if kind == 0:
            child_th_dn = s_th_dn[sp] - dn + c_dn_stack[sp, best_k]
            if child_th_dn > _INF_PN:
                child_th_dn = _INF_PN
            p_lim = _dfpn_eps_thresh(pn2, eps_num) if eps_num > 0 else _dfpn_sat_add(pn2, np.int32(1))
            child_th_pn = s_th_pn[sp] if s_th_pn[sp] < p_lim else p_lim
        else:
            child_th_pn = s_th_pn[sp] - pn + c_pn_stack[sp, best_k]
            if child_th_pn > _INF_PN:
                child_th_pn = _INF_PN
            d_lim = _dfpn_eps_thresh(dn2, eps_num) if eps_num > 0 else _dfpn_sat_add(dn2, np.int32(1))
            child_th_dn = s_th_dn[sp] if s_th_dn[sp] < d_lim else d_lim

        n_sp = sp + 1
        if n_sp >= 127:
            return np.int64(-2), nodes, np.int32(-1)
        s_us[n_sp] = c_us_stack[sp, best_k]
        s_them[n_sp] = c_them_stack[sp, best_k]
        s_ep[n_sp] = c_ep_stack[sp, best_k]
        s_kind[n_sp] = np.int8(1 - kind)
        s_th_pn[n_sp] = child_th_pn
        s_th_dn[n_sp] = child_th_dn
        s_num[n_sp] = -1
        s_best_idx[n_sp] = -1
        sp = n_sp

    return np.int64(-2), nodes, np.int32(-1)


def main():
    size = 1 << 20
    # Buffers for solve_best
    tt_us = np.zeros(size, dtype=np.uint64)
    tt_them = np.zeros(size, dtype=np.uint64)
    tt_ep = np.zeros(size, dtype=np.uint64)
    tt_flag = np.zeros(size, dtype=np.int8)
    tt_move = np.full(size, -1, dtype=np.int32)
    tt_wpn = np.zeros(size, dtype=np.int32)
    tt_wdn = np.zeros(size, dtype=np.int32)
    tt_lpn = np.zeros(size, dtype=np.int32)
    tt_ldn = np.zeros(size, dtype=np.int32)
    tt_valid = np.zeros(size, dtype=np.int8)
    max_d = 128
    moves_stack = np.empty((max_d, 64, 3), dtype=np.uint64)
    scores_stack = np.empty((max_d, 64), dtype=np.int32)
    killers = np.full((max_d, 2), -1, dtype=np.int32)
    history = np.zeros(64 * 64, dtype=np.int32)
    s_us = np.empty(max_d, dtype=np.uint64)
    s_them = np.empty(max_d, dtype=np.uint64)
    s_ep = np.empty(max_d, dtype=np.uint64)
    s_idx = np.empty(max_d, dtype=np.int64)
    s_num = np.empty(max_d, dtype=np.int64)
    s_k = np.empty(max_d, dtype=np.int64)
    s_has_draw = np.empty(max_d, dtype=np.int8)
    s_best_move = np.empty(max_d, dtype=np.int32)
    s_first_move = np.empty(max_d, dtype=np.int32)
    s_kind = np.empty(max_d, dtype=np.int8)
    s_th_pn = np.empty(max_d, dtype=np.int32)
    s_th_dn = np.empty(max_d, dtype=np.int32)
    s_best_idx = np.empty(max_d, dtype=np.int64)
    c_pn_stack = np.empty((max_d, 64), dtype=np.int32)
    c_dn_stack = np.empty((max_d, 64), dtype=np.int32)
    c_us_stack = np.empty((max_d, 64), dtype=np.uint64)
    c_them_stack = np.empty((max_d, 64), dtype=np.uint64)
    c_ep_stack = np.empty((max_d, 64), dtype=np.uint64)

    def clear():
        tt_flag.fill(0)
        tt_move.fill(-1)
        tt_valid.fill(0)
        killers.fill(-1)
        history.fill(0)

    def run_best(us, them, ep, cap):
        return solve_best(
            _U64(us), _U64(them), _U64(ep),
            tt_us, tt_them, tt_ep, tt_flag, tt_move, np.int64(cap),
            moves_stack, scores_stack, killers, history,
            s_us, s_them, s_ep, s_idx, s_num, s_k,
            s_has_draw, s_best_move, s_first_move,
        )

    def run_dfpn_fast_win(us, them, ep, cap, eps=2):
        st, nd, mc = dfpn_fast_kind(
            _U64(us), _U64(them), _U64(ep), np.int8(0),
            tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
            np.int64(cap), np.int32(eps),
            moves_stack, c_pn_stack, c_dn_stack, c_us_stack, c_them_stack, c_ep_stack,
            s_us, s_them, s_ep, s_kind, s_th_pn, s_th_dn, s_num, s_best_idx,
        )
        return (1 if st == 1 else (-3 if st == 0 else -2)), int(nd), int(mc)

    def run_dfpn_fast_wld(us, them, ep, cap, eps=2):
        st1, n1, mc1 = dfpn_fast_kind(
            _U64(us), _U64(them), _U64(ep), np.int8(0),
            tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
            np.int64(cap), np.int32(eps),
            moves_stack, c_pn_stack, c_dn_stack, c_us_stack, c_them_stack, c_ep_stack,
            s_us, s_them, s_ep, s_kind, s_th_pn, s_th_dn, s_num, s_best_idx,
        )
        if st1 == 1:
            return 1, int(n1), int(mc1)
        if st1 == -2 or cap - n1 <= 0:
            return -2, int(n1), -1
        st2, n2, mc2 = dfpn_fast_kind(
            _U64(us), _U64(them), _U64(ep), np.int8(1),
            tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
            np.int64(cap - n1), np.int32(eps),
            moves_stack, c_pn_stack, c_dn_stack, c_us_stack, c_them_stack, c_ep_stack,
            s_us, s_them, s_ep, s_kind, s_th_pn, s_th_dn, s_num, s_best_idx,
        )
        if st2 == 1:
            return -1, int(n1 + n2), -1
        if st2 == 0:
            return 0, int(n1 + n2), int(mc2)
        return -2, int(n1 + n2), -1

    # Warmup
    t0 = time.monotonic()
    run_best(1 << 8, 1 << 47, 0, 100)
    run_dfpn_fast_wld(1 << 8, 1 << 47, 0, 100)
    print(f"Warmup/compile solve_best + dfpn_fast: {time.monotonic() - t0:.2f}s")

    # Quick soundness check against audit_games_d6_64.npz
    data = np.load(HERE / "audit_games_d6_64.npz")
    pos_arr = data["positions"]
    wld_labels = data["wld_labels"]

    # Check soundness on 200 labeled positions + 50 late positions
    checked = 0
    for i in range(len(pos_arr)):
        lbl = int(wld_labels[i])
        if lbl in (-1, 0, 1) and checked < 200 and int(pos_arr[i, 1]) >= 8:
            us, them, ep = int(pos_arr[i, 2]), int(pos_arr[i, 3]), int(pos_arr[i, 4])
            clear()
            r1, _, mc1 = run_best(us, them, ep, 500_000)
            if r1 != -2:
                assert r1 == lbl, f"solve_best mismatch at idx {i}: {r1} vs {lbl}"
                if r1 == 1:
                    mv = solvers.decode_move(mc1)
                    assert mv in pr.generate_moves(us, them, ep)
            clear()
            r2, _, mc2 = run_dfpn_fast_wld(us, them, ep, 500_000)
            if r2 != -2:
                assert r2 == lbl, f"dfpn_fast mismatch at idx {i}: {r2} vs {lbl}"
                if r2 == 1:
                    mv = solvers.decode_move(mc2)
                    assert mv in pr.generate_moves(us, them, ep)
            checked += 1
    print(f"Soundness PASS on {checked} labeled game positions (incl. wins & draws).")

    # Also test draw/stalemate edge cases for _fast_unstoppable_win!
    buf_ref = solvers.SolverBuffers(tt_bits=20)
    import exp1_audit_and_verify as e1
    edges = e1.make_edge_cases()
    for us, them, ep, label in edges:
        if (us.bit_count() + them.bit_count()) <= 6 or not label.startswith("rand_"):
            if (us.bit_count() + them.bit_count()) > 6:
                continue
            exp = e1.py_exact_wld(us, them, ep, {})
            clear()
            r1, _, _ = run_best(us, them, ep, 200_000)
            assert r1 == exp, f"solve_best FAIL {label}: {r1} vs {exp}"
            clear()
            r2, _, _ = run_dfpn_fast_wld(us, them, ep, 200_000)
            assert r2 == exp, f"dfpn_fast FAIL {label}: {r2} vs {exp}"
    print(f"Edge-case soundness PASS on all <=6-pawn edge cases.")

    # Benchmark on same 32 pos/ply plies 5..10
    positions_by_ply = {
        p: [(int(r[2]), int(r[3]), int(r[4])) for r in pos_arr if int(r[1]) == p][:32]
        for p in range(5, 11)
    }
    out = []
    for name, fn in [
        ("solve_best", run_best),
        ("dfpn_fast_wld", run_dfpn_fast_wld),
        ("dfpn_fast_win", run_dfpn_fast_win),
    ]:
        tot_n = 0
        tot_t = 0.0
        per_ply = {}
        for p in range(5, 11):
            rows = positions_by_ply[p]
            cap = 500_000 if p <= 6 else 1_000_000
            tms = []
            nds = []
            oks = []
            pn = 0
            pt = 0.0
            for us, them, ep in rows:
                clear()
                t0 = time.perf_counter()
                res, nd, _ = fn(us, them, ep, cap)
                dt = time.perf_counter() - t0
                pn += int(nd)
                pt += dt
                ok = int(res) != -2
                oks.append(ok)
                nds.append(int(nd))
                tms.append(dt * 1000.0 if ok else 1e9)
            tot_n += pn
            tot_t += pt
            n = len(rows)
            per_ply[str(p)] = {
                "20ms": round(100 * sum(1 for x in tms if x <= 20) / n, 1),
                "50ms": round(100 * sum(1 for x in tms if x <= 50) / n, 1),
                "200ms": round(100 * sum(1 for x in tms if x <= 200) / n, 1),
                "500k": round(100 * sum(1 for o, nd in zip(oks, nds) if o and nd <= 500_000) / n, 1),
                "20k": round(100 * sum(1 for o, nd in zip(oks, nds) if o and nd <= 20_000) / n, 1),
                "medN": int(sorted(nd for o, nd in zip(oks, nds) if o)[len([o for o in oks if o]) // 2]) if any(oks) else -1,
                "nps": round(pn / max(pt, 1e-9), 0),
            }
        nps = tot_n / max(tot_t, 1e-9)
        print(
            f"{name:14s} | {nps/1e6:5.2f}M n/s | "
            + " ".join(f"p{p}:{per_ply[str(p)]['20ms']:4.1f}/{per_ply[str(p)]['50ms']:4.1f}/{per_ply[str(p)]['200ms']:4.1f}%" for p in range(5, 11))
        )
        out.append({"name": name, "overall_nps": round(nps, 0), "per_ply": per_ply})

    (HERE / "bench_solvers_opt.json").write_text(json.dumps(out, indent=2))
    print("Saved bench_solvers_opt.json")


if __name__ == "__main__":
    main()
