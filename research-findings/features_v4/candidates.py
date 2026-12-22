"""Candidate extra features for Pawn Race value network (read-only research).

Appends mirror-invariant scalar aggregates after the existing 77 features.
Both a pure-Python reference and a Numba kernel are provided so parity and
incremental extraction cost can be measured.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import ai
import pawnrace as pr
import train

_FULL = pr.FULL
_NOT_A = pr.NOT_FILE_A
_NOT_H = pr.NOT_FILE_H
_RANK_1 = 0xFF
_RANK_2 = pr.RANK_2
_RANK_3 = 0xFF << 16
_RANK_5 = 0xFF << 32
_RANK_6 = 0xFF << 40
_RANK_7 = pr.RANK_7
_RANK_8 = pr.RANK_8

CANDIDATE_NAMES = [
    "own_second_max",              # 77
    "opp_second_max",              # 78
    "own_two_away",                # 79
    "opp_two_away",                # 80
    "own_headon_locks",            # 81
    "opp_headon_locks",            # 82
    "own_blocked_by_own",          # 83
    "opp_blocked_by_own",          # 84
    "own_immobile",                # 85
    "opp_immobile",                # 86
    "own_passed_supported",        # 87
    "opp_passed_supported",        # 88
    "own_passed_progress_sum",     # 89
    "opp_passed_progress_sum",     # 90
    "own_passed_clean",            # 91
    "opp_passed_clean",            # 92
    "own_best_attacked_progress",  # 93
    "opp_best_attacked_progress",  # 94
    "own_clear_race_wins",         # 95
    "own_unstoppable",             # 96
    "opp_unstoppable",             # 97
    "ep_moves",                    # 98
    "own_adjacent_pairs",          # 99
    "opp_adjacent_pairs",          # 100
]
N_CANDIDATES = len(CANDIDATE_NAMES)
FEATURE_DIM_V4 = 77 + N_CANDIDATES


def candidate_features(us: int, them: int, ep: int) -> tuple[float, ...]:
    """Reference pure-Python implementation mirroring existing feature style."""
    ep_canonical = ai._canonical_ep(us, them, ep)
    occupied = us | them
    occ_down = occupied >> 8
    occ_up = (occupied << 8) & _FULL
    own_attacks = ((us & _NOT_H) << 9) | ((us & _NOT_A) << 7)
    opp_attacks = ((them & _NOT_A) >> 9) | ((them & _NOT_H) >> 7)
    own_files = 0
    opp_files = 0
    for f, fm in enumerate(ai._FILE_MASKS):
        if us & fm:
            own_files |= 1 << f
        if them & fm:
            opp_files |= 1 << f

    own_prog = ai.OWN_PROGRESS
    opp_prog = ai.OPP_PROGRESS
    own_passed_ahead = ai.PASSED_AHEAD
    opp_passed_behind = ai.PASSED_BEHIND
    above_same = ai.ABOVE_SAME_FILE
    below_same = ai.BELOW_SAME_FILE

    own_max1 = own_max2 = 0
    opp_max1 = opp_max2 = 0
    own_passed_mask = 0
    opp_passed_mask = 0
    own_passed_progress = 0
    opp_passed_progress = 0
    own_passed_clean = 0
    opp_passed_clean = 0
    own_race_min = 8
    opp_race_min = 8
    own_best_attacked = 0
    opp_best_attacked = 0

    own_attacked_mask = us & opp_attacks
    opp_attacked_mask = them & own_attacks

    bits = us
    while bits:
        bit = bits & -bits
        bits ^= bit
        sq = bit.bit_length() - 1
        p = own_prog[sq]
        if p > own_max1:
            own_max2 = own_max1
            own_max1 = p
        elif p > own_max2:
            own_max2 = p
        passed = not (them & own_passed_ahead[sq])
        if passed:
            own_passed_mask |= bit
            own_passed_progress += p
            if not (occupied & above_same[sq]):
                own_passed_clean += 1
        if not (occupied & above_same[sq]):
            rank = sq >> 3
            dist = 7 - rank - (1 if rank == 1 else 0)
            if dist < own_race_min:
                own_race_min = dist
        if bit & own_attacked_mask and p > own_best_attacked:
            own_best_attacked = p

    bits = them
    while bits:
        bit = bits & -bits
        bits ^= bit
        sq = bit.bit_length() - 1
        p = opp_prog[sq]
        if p > opp_max1:
            opp_max2 = opp_max1
            opp_max1 = p
        elif p > opp_max2:
            opp_max2 = p
        passed = not (us & opp_passed_behind[sq])
        if passed:
            opp_passed_mask |= bit
            opp_passed_progress += p
            if not (occupied & below_same[sq]):
                opp_passed_clean += 1
        if not (occupied & below_same[sq]):
            rank = sq >> 3
            dist = rank - (1 if rank == 6 else 0)
            if dist < opp_race_min:
                opp_race_min = dist
        if bit & opp_attacked_mask and p > opp_best_attacked:
            opp_best_attacked = p

    own_supported = (own_passed_mask & us & own_attacks).bit_count()
    opp_supported = (opp_passed_mask & them & opp_attacks).bit_count()
    own_headon = (us & (them >> 8)).bit_count()
    opp_headon = (them & ((us << 8) & _FULL)).bit_count()
    own_blocked_own = (us & (us >> 8)).bit_count()
    opp_blocked_own = (them & ((them << 8) & _FULL)).bit_count()

    ep_sources = 0
    ep_moves = 0
    if ep_canonical:
        ep_sources = (
            ((ep_canonical & _NOT_H) >> 7) | ((ep_canonical & _NOT_A) >> 9)
        )
        ep_moves = (ep_sources & us).bit_count()
    own_capture_sources = (
        ((them & _NOT_A) >> 9)
        | ((them & _NOT_H) >> 7)
        | (ep_sources & us)
    )
    opp_capture_sources = (
        (((us & _NOT_A) << 7) | ((us & _NOT_H) << 9)) & _FULL
    )
    own_immobile = ((us & occ_down) & ~own_capture_sources).bit_count()
    opp_immobile = ((them & occ_up) & ~opp_capture_sources).bit_count()

    own_adj_pairs = 0
    opp_adj_pairs = 0
    for f in range(7):
        if (own_files >> f) & 1 and (own_files >> (f + 1)) & 1:
            own_adj_pairs += 1
        if (opp_files >> f) & 1 and (opp_files >> (f + 1)) & 1:
            opp_adj_pairs += 1

    own_clear_wins = 1.0 if (own_race_min <= opp_race_min and own_race_min < 8) else 0.0
    own_unstop = 1.0 if ai._unstoppable_win_plies(us, them) > 0 else 0.0
    opp_unstop = (
        1.0
        if ai._unstoppable_win_plies(pr.flip(them), pr.flip(us)) > 0
        else 0.0
    )

    inv_6 = 1.0 / 6.0
    inv_7 = 1.0 / 7.0
    inv_42 = 1.0 / 42.0
    return (
        own_max2 * inv_6,                  # 77
        opp_max2 * inv_6,                  # 78
        (us & _RANK_6).bit_count() * inv_7,  # 79 (own rank index 5)
        (them & _RANK_3).bit_count() * inv_7,  # 80 (opp rank index 2)
        own_headon * inv_7,                # 81
        opp_headon * inv_7,                # 82
        own_blocked_own * inv_7,           # 83
        opp_blocked_own * inv_7,           # 84
        own_immobile * inv_7,              # 85
        opp_immobile * inv_7,              # 86
        own_supported * inv_7,             # 87
        opp_supported * inv_7,             # 88
        own_passed_progress * inv_42,      # 89
        opp_passed_progress * inv_42,      # 90
        own_passed_clean * inv_7,          # 91
        opp_passed_clean * inv_7,          # 92
        own_best_attacked * inv_6,         # 93
        opp_best_attacked * inv_6,         # 94
        own_clear_wins,                    # 95
        own_unstop,                        # 96
        opp_unstop,                        # 97
        ep_moves * 0.5,                    # 98
        own_adj_pairs * inv_7,             # 99
        opp_adj_pairs * inv_7,             # 100
    )


_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_FULL_NB = _U64(pr.FULL)
_NOT_A_NB = _U64(pr.NOT_FILE_A)
_NOT_H_NB = _U64(pr.NOT_FILE_H)
_RANK_1_NB = _U64(_RANK_1)
_RANK_2_NB = _U64(_RANK_2)
_RANK_3_NB = _U64(_RANK_3)
_RANK_6_NB = _U64(_RANK_6)
_PASSED_AHEAD_NP = np.array(ai.PASSED_AHEAD, dtype=np.uint64)
_PASSED_BEHIND_NP = np.array(ai.PASSED_BEHIND, dtype=np.uint64)
_ABOVE_SAME_NP = np.array(ai.ABOVE_SAME_FILE, dtype=np.uint64)
_BELOW_SAME_NP = np.array(ai.BELOW_SAME_FILE, dtype=np.uint64)
_OWN_PROGRESS_NP = np.array(ai.OWN_PROGRESS, dtype=np.int64)
_OPP_PROGRESS_NP = np.array(ai.OPP_PROGRESS, dtype=np.int64)
_INTERCEPT_CONE_NP = np.array(ai.OWN_INTERCEPT_CONE, dtype=np.uint64)

_msb64 = train._msb64
_popcount64 = train._popcount64
_flip64 = train._flip64
_canonical_ep_nb = train._canonical_ep_nb


@njit(inline="always", cache=True)
def _unstoppable_nb(own, opp):
    occupied = own | opp
    best = np.int64(99)
    bits = own
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _msb64(bit)
        if (occupied & _ABOVE_SAME_NP[sq]) == _U64_0 and (
            opp & _INTERCEPT_CONE_NP[sq]
        ) == _U64_0:
            rank = sq >> 3
            dist = 7 - rank - (1 if rank == 1 else 0)
            if dist < best:
                best = dist
    if best == 99:
        return False
    opp_lb = np.int64(99)
    bits = opp
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _msb64(bit)
        rank = sq >> 3
        dist = rank - (1 if rank == 6 else 0)
        if dist < opp_lb:
            opp_lb = dist
    return best <= opp_lb


@njit(cache=True)
def _fill_candidates_nb(us, them, ep, out):
    ep_c = _canonical_ep_nb(ep, us)
    occupied = us | them
    occ_down = occupied >> _U64(8)
    occ_up = (occupied << _U64(8)) & _FULL_NB
    own_attacks = ((us & _NOT_H_NB) << _U64(9)) | (
        (us & _NOT_A_NB) << _U64(7)
    )
    opp_attacks = ((them & _NOT_A_NB) >> _U64(9)) | (
        (them & _NOT_H_NB) >> _U64(7)
    )
    own_files = _U64_0
    opp_files = _U64_0
    file_bit = _U64(1)
    file_mask_base = _U64(pr.FILE_A)
    for f in range(8):
        fm = file_mask_base << _U64(f)
        if us & fm:
            own_files |= file_bit
        if them & fm:
            opp_files |= file_bit
        file_bit <<= _U64(1)

    own_max1 = np.int64(0)
    own_max2 = np.int64(0)
    opp_max1 = np.int64(0)
    opp_max2 = np.int64(0)
    own_passed_mask = _U64_0
    opp_passed_mask = _U64_0
    own_passed_progress = np.int64(0)
    opp_passed_progress = np.int64(0)
    own_passed_clean = np.int64(0)
    opp_passed_clean = np.int64(0)
    own_race_min = np.int64(8)
    opp_race_min = np.int64(8)
    own_best_attacked = np.int64(0)
    opp_best_attacked = np.int64(0)
    own_attacked_mask = us & opp_attacks
    opp_attacked_mask = them & own_attacks

    bits = us
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _msb64(bit)
        p = _OWN_PROGRESS_NP[sq]
        if p > own_max1:
            own_max2 = own_max1
            own_max1 = p
        elif p > own_max2:
            own_max2 = p
        passed = (them & _PASSED_AHEAD_NP[sq]) == _U64_0
        if passed:
            own_passed_mask |= bit
            own_passed_progress += p
            if (occupied & _ABOVE_SAME_NP[sq]) == _U64_0:
                own_passed_clean += 1
        if (occupied & _ABOVE_SAME_NP[sq]) == _U64_0:
            rank = sq >> 3
            dist = 7 - rank - (1 if rank == 1 else 0)
            if dist < own_race_min:
                own_race_min = dist
        if (bit & own_attacked_mask) != _U64_0 and p > own_best_attacked:
            own_best_attacked = p

    bits = them
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = _msb64(bit)
        p = _OPP_PROGRESS_NP[sq]
        if p > opp_max1:
            opp_max2 = opp_max1
            opp_max1 = p
        elif p > opp_max2:
            opp_max2 = p
        passed = (us & _PASSED_BEHIND_NP[sq]) == _U64_0
        if passed:
            opp_passed_mask |= bit
            opp_passed_progress += p
            if (occupied & _BELOW_SAME_NP[sq]) == _U64_0:
                opp_passed_clean += 1
        if (occupied & _BELOW_SAME_NP[sq]) == _U64_0:
            rank = sq >> 3
            dist = rank - (1 if rank == 6 else 0)
            if dist < opp_race_min:
                opp_race_min = dist
        if (bit & opp_attacked_mask) != _U64_0 and p > opp_best_attacked:
            opp_best_attacked = p

    own_supported = _popcount64(own_passed_mask & us & own_attacks)
    opp_supported = _popcount64(opp_passed_mask & them & opp_attacks)
    own_headon = _popcount64(us & (them >> _U64(8)))
    opp_headon = _popcount64(them & ((us << _U64(8)) & _FULL_NB))
    own_blocked_own = _popcount64(us & (us >> _U64(8)))
    opp_blocked_own = _popcount64(them & ((them << _U64(8)) & _FULL_NB))

    ep_sources = _U64_0
    ep_moves = np.int64(0)
    if ep_c != _U64_0:
        ep_sources = ((ep_c & _NOT_H_NB) >> _U64(7)) | (
            (ep_c & _NOT_A_NB) >> _U64(9)
        )
        ep_moves = _popcount64(ep_sources & us)
    own_capture_sources = (
        ((them & _NOT_A_NB) >> _U64(9))
        | ((them & _NOT_H_NB) >> _U64(7))
        | (ep_sources & us)
    )
    opp_capture_sources = (
        ((us & _NOT_A_NB) << _U64(7)) | ((us & _NOT_H_NB) << _U64(9))
    ) & _FULL_NB
    own_immobile = _popcount64((us & occ_down) & ~own_capture_sources)
    opp_immobile = _popcount64((them & occ_up) & ~opp_capture_sources)

    own_adj = np.int64(0)
    opp_adj = np.int64(0)
    for f in range(7):
        if ((own_files >> _U64(f)) & _U64_1) and (
            (own_files >> _U64(f + 1)) & _U64_1
        ):
            own_adj += 1
        if ((opp_files >> _U64(f)) & _U64_1) and (
            (opp_files >> _U64(f + 1)) & _U64_1
        ):
            opp_adj += 1

    own_clear_wins = (
        1.0
        if (own_race_min <= opp_race_min and own_race_min < 8)
        else 0.0
    )
    own_unstop = 1.0 if _unstoppable_nb(us, them) else 0.0
    opp_unstop = 1.0 if _unstoppable_nb(_flip64(them), _flip64(us)) else 0.0

    inv_6 = 1.0 / 6.0
    inv_7 = 1.0 / 7.0
    inv_42 = 1.0 / 42.0
    out[0] = own_max2 * inv_6
    out[1] = opp_max2 * inv_6
    out[2] = _popcount64(us & _RANK_6_NB) * inv_7
    out[3] = _popcount64(them & _RANK_3_NB) * inv_7
    out[4] = own_headon * inv_7
    out[5] = opp_headon * inv_7
    out[6] = own_blocked_own * inv_7
    out[7] = opp_blocked_own * inv_7
    out[8] = own_immobile * inv_7
    out[9] = opp_immobile * inv_7
    out[10] = own_supported * inv_7
    out[11] = opp_supported * inv_7
    out[12] = own_passed_progress * inv_42
    out[13] = opp_passed_progress * inv_42
    out[14] = own_passed_clean * inv_7
    out[15] = opp_passed_clean * inv_7
    out[16] = own_best_attacked * inv_6
    out[17] = opp_best_attacked * inv_6
    out[18] = own_clear_wins
    out[19] = own_unstop
    out[20] = opp_unstop
    out[21] = ep_moves * 0.5
    out[22] = own_adj * inv_7
    out[23] = opp_adj * inv_7


@njit(cache=True)
def _fill_base_nb_direct(us, them, ep, out):
    train._fill_features_nb(us, them, ep, out)
    tmp = np.empty(24, dtype=np.float64)
    _fill_candidates_nb(us, them, ep, tmp)
    for i in range(24):
        out[77 + i] = tmp[i]
