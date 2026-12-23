"""Pawn Race value-network engine and gameplay search.

The model is a tiny MLP (version 3 with two hidden layers or version 2 with
one) that maps a normalised position (``us``, ``them``, ``ep``) to the
probability that the side to move wins, in ``[0, 1]``.  Move selection uses
an iterative-deepening alpha-beta search without a depth cap at play time
(bounded by the move time limit) with principal-variation search, a per-game
transposition table, a move time limit, background pondering on the
opponent's turn, and the network as the leaf evaluator; with
``search_depth=1`` it evaluates every legal successor position and picks the
one with the highest win probability for the mover.  When NumPy/Numba are
installed, gameplay uses the built-in Numba-accelerated backend with the
same persistent tables and cancellation.

When playing Black, the AI also chooses the starting position from the 32
canonical gap pairs with mirror averaging and a shared transposition table.
Self-play training lives in :mod:`train`.

Command-line usage::

    python3 ai.py play W --model ai_model.json
    python3 ai.py play B --model ai_model.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import pawnrace as pr

DEFAULT_MODEL_PATH = Path(__file__).with_name("ai_model.json")
DEFAULT_HIDDEN_DIM = 32
FEATURE_DIM = 84
NNUE_FEATURE_DIM = 96
HYBRID_FEATURE_DIM = NNUE_FEATURE_DIM + FEATURE_DIM
DEFAULT_SEARCH_DEPTH: int | None = None
DEFAULT_GAP_SEARCH_DEPTH = 7
DEFAULT_SEARCH_THREADS = max(1, (os.cpu_count() or 2) // 2 - 1)
DEFAULT_WIN_DELAY_PENALTY = 0.02
DEFAULT_MOVE_TIME_LIMIT = 3.0
DEFAULT_PONDER_MAX_DEPTH: int | None = None

Features = tuple[float, ...]

_FILE_MASKS = tuple(pr.FILE_A << file for file in range(8))
_OWN_PROGRESS = tuple(max(0, (square >> 3) - 1) for square in range(64))
_OPP_PROGRESS = tuple(max(0, 6 - (square >> 3)) for square in range(64))


def _build_passed_masks() -> tuple[tuple[int, ...], tuple[int, ...]]:
    ahead: list[int] = []
    behind: list[int] = []
    for square in range(64):
        file = square & 7
        rank = square >> 3
        ahead_mask = 0
        behind_mask = 0
        for next_file in range(max(0, file - 1), min(7, file + 1) + 1):
            for next_rank in range(rank + 1, 8):
                ahead_mask |= 1 << (next_rank * 8 + next_file)
            for next_rank in range(rank):
                behind_mask |= 1 << (next_rank * 8 + next_file)
        ahead.append(ahead_mask)
        behind.append(behind_mask)
    return tuple(ahead), tuple(behind)


def _canonical_ep(us: int, them: int, ep: int) -> int:
    """Return ``ep`` only when the side to move can legally capture on it."""
    if not ep:
        return 0
    sources = ((ep & pr.NOT_FILE_H) >> 7) | ((ep & pr.NOT_FILE_A) >> 9)
    return ep if (sources & us) else 0


_PASSED_AHEAD, _PASSED_BEHIND = _build_passed_masks()
_ABOVE_SAME_FILE: list[int] = []
_BELOW_SAME_FILE: list[int] = []
for _square in range(64):
    _file = _square & 7
    _rank = _square >> 3
    _fmask = _FILE_MASKS[_file]
    _ABOVE_SAME_FILE.append(
        _fmask & pr.FULL & ~((1 << (8 * (_rank + 1))) - 1)
    )
    _BELOW_SAME_FILE.append(_fmask & ((1 << (8 * _rank)) - 1))
_ABOVE_SAME_FILE_T = tuple(_ABOVE_SAME_FILE)
_BELOW_SAME_FILE_T = tuple(_BELOW_SAME_FILE)

PASSED_AHEAD = _PASSED_AHEAD
PASSED_BEHIND = _PASSED_BEHIND
ABOVE_SAME_FILE = _ABOVE_SAME_FILE_T
BELOW_SAME_FILE = _BELOW_SAME_FILE_T
OWN_PROGRESS = _OWN_PROGRESS
OPP_PROGRESS = _OPP_PROGRESS


_INV_6 = 1.0 / 6.0
_INV_7 = 1.0 / 7.0
_INV_8 = 1.0 / 8.0
_INV_15 = 1.0 / 15.0
_INV_42 = 1.0 / 42.0
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
MODEL_VERSION = 3
ONE_LAYER_MODEL_VERSION = 2
HYBRID_MODEL_VERSION = 4
SPARSE_MODEL_VERSION = 5
SPARSE_V6_MODEL_VERSION = 6
MAX_DIMENSION = 1024

SPARSE_BOARD_OFFSET = 0
SPARSE_PASSED_OFFSET = 96
SPARSE_MATERIAL_OFFSET = 192
SPARSE_TACTICAL_OFFSET = 207
SPARSE_RACE_OFFSET = 255
SPARSE_PAIR_OFFSET = 317
SPARSE_PAIRWISE_DIM = 168 + 160 + 140 + 140
SPARSE_FEATURE_DIM = SPARSE_PAIR_OFFSET + SPARSE_PAIRWISE_DIM
SPARSE_FILEREL_OFFSET = SPARSE_FEATURE_DIM
SPARSE_FILEREL_DIM = 64
SPARSE_V6_FEATURE_DIM = SPARSE_FILEREL_OFFSET + SPARSE_FILEREL_DIM
SPARSE_PHASE_BUCKETS = 4
SPARSE_MAX_ACTIVE = 256
SPARSE_QUANT_QA_MAX = 255
SPARSE_QUANT_QB_MAX = 255


def _sparse_i16_acc_is_safe(
    w_pair_i16: Any,
    b_i16: Any,
    half: int,
    qa: int = SPARSE_QUANT_QA_MAX,
) -> bool:
    """Return True if int16 packed accumulation cannot overflow.

    Assumes ``w_pair_i16`` has shape ``(SPARSE_FEATURE_DIM, 2 * half)`` (v5) or
    ``(SPARSE_V6_FEATURE_DIM, 2 * half)`` (v6) and ``b_i16`` has shape
    ``(half,)``, and bounds legal Pawn Race positions (at most 7 pawns per
    side on ranks 2–7, at most 14 passed pawns, one active feature per
    material/tactical/race one-hot group, at most 42 active ``pair608``
    features, and at most 8 ``filerel64`` features for v6). Also checks
    ``0 <= qa <= 32767``; every intermediate accumulator or 4-row partial sum
    stays within ``[-neg_bound, +pos_bound]``.
    """
    if qa < 0 or qa > 32767:
        return False
    w = _np.asarray(w_pair_i16, dtype=_np.int64)
    b = _np.asarray(b_i16, dtype=_np.int64)
    b_pair = _np.concatenate([b, b])
    pos = _np.maximum(w, 0)
    neg = _np.maximum(-w, 0)

    def _top_k_sum(arr: Any, k: int) -> Any:
        if arr.shape[0] <= k:
            return _np.sum(arr, axis=0)
        return _np.sum(_np.partition(arr, -k, axis=0)[-k:], axis=0)

    def _group_max(arr: Any, start: int, end: int) -> Any:
        return _np.max(arr[start:end], axis=0)

    m0 = SPARSE_MATERIAL_OFFSET
    t0 = SPARSE_TACTICAL_OFFSET
    r0 = SPARSE_RACE_OFFSET
    groups = (
        (m0, t0),
        (t0, t0 + 8),
        (t0 + 8, t0 + 16),
        (t0 + 16, t0 + 24),
        (t0 + 24, t0 + 32),
        (t0 + 32, t0 + 40),
        (t0 + 40, r0),
        (r0, r0 + 8),
        (r0 + 8, r0 + 16),
        (r0 + 16, r0 + 31),
        (r0 + 31, r0 + 39),
        (r0 + 39, r0 + 47),
        (r0 + 47, SPARSE_PAIR_OFFSET),
    )
    own_board_end = SPARSE_BOARD_OFFSET + 48
    extra_start = SPARSE_PASSED_OFFSET
    pos_bound = (
        _np.maximum(b_pair, 0)
        + _top_k_sum(pos[SPARSE_BOARD_OFFSET:own_board_end], 7)
        + _top_k_sum(pos[own_board_end:extra_start], 7)
        + _top_k_sum(pos[extra_start:m0], 14)
        + _top_k_sum(pos[SPARSE_PAIR_OFFSET:SPARSE_FILEREL_OFFSET], 42)
    )
    neg_bound = (
        _np.maximum(-b_pair, 0)
        + _top_k_sum(neg[SPARSE_BOARD_OFFSET:own_board_end], 7)
        + _top_k_sum(neg[own_board_end:extra_start], 7)
        + _top_k_sum(neg[extra_start:m0], 14)
        + _top_k_sum(neg[SPARSE_PAIR_OFFSET:SPARSE_FILEREL_OFFSET], 42)
    )
    if w.shape[0] > SPARSE_FILEREL_OFFSET:
        # At most 8 mutually exclusive per-file relation features (one per file).
        pos_bound = pos_bound + _top_k_sum(pos[SPARSE_FILEREL_OFFSET:], 8)
        neg_bound = neg_bound + _top_k_sum(neg[SPARSE_FILEREL_OFFSET:], 8)
    for start, end in groups:
        pos_bound = pos_bound + _group_max(pos, start, end)
        neg_bound = neg_bound + _group_max(neg, start, end)
    # Every subset sum of active weights (including board_acc and any 4-row
    # partial sum (w0 + w1) + (w2 + w3)) lies in [-neg_bound, +pos_bound], so
    # bounding both totals by 32767 guarantees no int16 overflow at any step.
    return (
        int(_np.max(pos_bound)) <= 32767
        and int(_np.max(neg_bound)) <= 32767
        and half * 2 == w.shape[1]
    )


def _sparse_quant_scales(
    input_weights: Sequence[Sequence[float]],
    hidden_bias: Sequence[float],
    output_weights: Sequence[Sequence[float]],
) -> tuple[int, int, float]:
    """Return integer int16 scales for sparse-v5 weights.

    Hidden weights/bias share ``qa``; bucket output weights use ``qb``. The
    default maxima (255, 255) keep quantization error negligible on trained
    models while fitting comfortably in int16; the scale is reduced
    automatically if a model contains unusually large weights.
    """
    max_w = 0.0
    for row in input_weights:
        for value in row:
            av = abs(float(value))
            if av > max_w:
                max_w = av
    for value in hidden_bias:
        av = abs(float(value))
        if av > max_w:
            max_w = av
    max_o = 0.0
    for row in output_weights:
        for value in row:
            av = abs(float(value))
            if av > max_o:
                max_o = av
    if max_w > 32760.0 or max_o > 32760.0:
        raise ValueError("sparse model weights exceed int16 quantization range")
    if max_w <= 32760.0 / SPARSE_QUANT_QA_MAX:
        qa = SPARSE_QUANT_QA_MAX
    else:
        qa = max(1, int(32760.0 / max_w))
    if max_o <= 32760.0 / SPARSE_QUANT_QB_MAX:
        qb = SPARSE_QUANT_QB_MAX
    else:
        qb = max(1, int(32760.0 / max_o))
    return qa, qb, 1.0 / float(qa * qa * qb)


def _build_sparse_mirror_index() -> tuple[int, ...]:
    """Return the horizontal-mirror permutation for sparse feature ids."""
    mirror = [-1] * SPARSE_FEATURE_DIM
    for i in range(SPARSE_PASSED_OFFSET):
        base = 0 if i < 48 else 48
        rel = i - base
        row, file = divmod(rel, 8)
        mirror[i] = base + row * 8 + (7 - file)
    for i in range(SPARSE_PASSED_OFFSET, SPARSE_MATERIAL_OFFSET):
        base = (
            SPARSE_PASSED_OFFSET
            if i < SPARSE_PASSED_OFFSET + 48
            else SPARSE_PASSED_OFFSET + 48
        )
        rel = i - base
        row, file = divmod(rel, 8)
        mirror[i] = base + row * 8 + (7 - file)
    for i in range(SPARSE_MATERIAL_OFFSET, SPARSE_PAIR_OFFSET):
        mirror[i] = i
    pair = SPARSE_PAIR_OFFSET
    for file in range(7):
        mfile = 6 - file
        for rank in range(6):
            for cfg in range(4):
                a, b = divmod(cfg, 2)
                mirror[pair + (file * 6 + rank) * 4 + cfg] = (
                    pair + (mfile * 6 + rank) * 4 + (b * 2 + a)
                )
    for file in range(8):
        mfile = 7 - file
        for rank in range(5):
            for cfg in range(4):
                mirror[pair + 168 + (file * 5 + rank) * 4 + cfg] = (
                    pair + 168 + (mfile * 5 + rank) * 4 + cfg
                )
    for file in range(7):
        mfile = 6 - file
        for rank in range(5):
            for cfg in range(4):
                mirror[pair + 328 + (file * 5 + rank) * 4 + cfg] = (
                    pair + 468 + (mfile * 5 + rank) * 4 + cfg
                )
                mirror[pair + 468 + (file * 5 + rank) * 4 + cfg] = (
                    pair + 328 + (mfile * 5 + rank) * 4 + cfg
                )
    if any(m < 0 for m in mirror) or any(mirror[m] != i for i, m in enumerate(mirror)):
        raise AssertionError("sparse mirror index must be an involution")
    return tuple(mirror)


SPARSE_MIRROR_INDEX = _build_sparse_mirror_index()


def position_features(us: int, them: int, ep: int) -> Features:
    """Encode a normalised position as a fixed-length feature vector.

    ``us`` is the side to move moving toward rank 8 and ``them`` is the
    opponent moving toward rank 1.  The vector combines per-file pawn
    presence and advancement with material, progress, passed-pawn, promotion
    threat, en passant, and tactical indicators (capturable, hanging,
    blocked, and advanceable pawns, promotion-ready pawns, and race distance).
    """
    ep = _canonical_ep(us, them, ep)
    occupied = us | them
    not_file_a = pr.NOT_FILE_A
    not_file_h = pr.NOT_FILE_H
    full = pr.FULL
    rank_2 = pr.RANK_2
    rank_7 = pr.RANK_7
    own_prog_tbl = _OWN_PROGRESS
    opp_prog_tbl = _OPP_PROGRESS
    inv_6 = _INV_6
    inv_7 = _INV_7
    inv_8 = _INV_8
    inv_15 = _INV_15
    inv_42 = _INV_42

    features = [0.0] * FEATURE_DIM
    own_files = 0
    opp_files = 0
    own_stacked = 0
    opp_stacked = 0
    idx = 0
    file_bit = 1
    for file_mask in _FILE_MASKS:
        own_file = us & file_mask
        opp_file = them & file_mask
        if own_file:
            own_files |= file_bit
            if own_file & (own_file - 1):
                own_stacked += 1
            features[idx] = 1.0
            features[idx + 2] = own_prog_tbl[own_file.bit_length() - 1] * inv_6
        if opp_file:
            opp_files |= file_bit
            if opp_file & (opp_file - 1):
                opp_stacked += 1
            features[idx + 1] = 1.0
            features[idx + 3] = (
                opp_prog_tbl[(opp_file & -opp_file).bit_length() - 1] * inv_6
            )
        idx += 4
        file_bit <<= 1

    own_isolated = (
        own_files & ~((own_files << 1) | (own_files >> 1))
    ).bit_count()
    opp_isolated = (
        opp_files & ~((opp_files << 1) | (opp_files >> 1))
    ).bit_count()

    own_count = us.bit_count()
    opp_count = them.bit_count()
    own_progress = 0
    opp_progress = 0
    own_passed = 0
    opp_passed = 0
    own_max = 0
    opp_max = 0
    own_max2 = 0
    opp_max2 = 0
    own_race_min = 8
    opp_race_min = 8
    own_passed_min = 8
    opp_passed_min = 8
    own_passed_clean = 0
    opp_passed_clean = 0
    own_best_attacked = 0
    opp_best_attacked = 0
    own_attacks = ((us & not_file_h) << 9) | ((us & not_file_a) << 7)
    opp_attacks = ((them & not_file_a) >> 9) | ((them & not_file_h) >> 7)
    own_attacked = us & opp_attacks
    opp_attacked = them & own_attacks

    passed_ahead = _PASSED_AHEAD
    passed_behind = _PASSED_BEHIND
    above_same = _ABOVE_SAME_FILE_T
    below_same = _BELOW_SAME_FILE_T

    bits = us
    while bits:
        bit = bits & -bits
        bits ^= bit
        square = bit.bit_length() - 1
        progress = own_prog_tbl[square]
        own_progress += progress
        if progress > own_max:
            own_max2 = own_max
            own_max = progress
        elif progress > own_max2:
            own_max2 = progress
        passed = not (them & passed_ahead[square])
        if passed:
            own_passed += 1
        if bit & own_attacked and progress > own_best_attacked:
            own_best_attacked = progress
        if not (occupied & above_same[square]):
            rank = square >> 3
            distance = 7 - rank
            if rank == 1:
                distance -= 1
            if distance < own_race_min:
                own_race_min = distance
            if passed:
                own_passed_clean += 1
                if distance < own_passed_min:
                    own_passed_min = distance

    bits = them
    while bits:
        bit = bits & -bits
        bits ^= bit
        square = bit.bit_length() - 1
        progress = opp_prog_tbl[square]
        opp_progress += progress
        if progress > opp_max:
            opp_max2 = opp_max
            opp_max = progress
        elif progress > opp_max2:
            opp_max2 = progress
        passed = not (us & passed_behind[square])
        if passed:
            opp_passed += 1
        if bit & opp_attacked and progress > opp_best_attacked:
            opp_best_attacked = progress
        if not (occupied & below_same[square]):
            rank = square >> 3
            distance = rank
            if rank == 6:
                distance -= 1
            if distance < opp_race_min:
                opp_race_min = distance
            if passed:
                opp_passed_clean += 1
                if distance < opp_passed_min:
                    opp_passed_min = distance

    occ_down = occupied >> 8
    occ_up = (occupied << 8) & full
    occ_down2 = occupied >> 16
    occ_up2 = (occupied << 16) & full

    own_capturable = own_attacks & them
    opp_capturable = opp_attacks & us
    own_adv = us & ~occ_down
    opp_adv = them & ~occ_up
    own_adv_c = own_adv.bit_count()
    opp_adv_c = opp_adv.bit_count()
    own_double = (us & rank_2 & ~occ_down & ~occ_down2).bit_count()
    opp_double = (them & rank_7 & ~occ_up & ~occ_up2).bit_count()
    own_race = (own_max + (1 if own_max == 0 and own_double else 0)) * inv_6
    opp_race = (opp_max + (1 if opp_max == 0 and opp_double else 0)) * inv_6
    own_capture_moves = (
        (((us & not_file_a) << 7) & them).bit_count()
        + (((us & not_file_h) << 9) & them).bit_count()
    )
    opp_capture_moves = (
        (((them & not_file_a) >> 9) & us).bit_count()
        + (((them & not_file_h) >> 7) & us).bit_count()
    )
    ep_flag = 0.0
    ep_moves = 0
    if ep:
        # `ep` is already canonicalised, so at least one EP capture is legal.
        ep_flag = 1.0
        ep_moves = (
            (((ep & not_file_h) >> 7) & us).bit_count()
            + (((ep & not_file_a) >> 9) & us).bit_count()
        )
    own_mobility = own_adv_c + own_double + own_capture_moves + ep_moves
    opp_mobility = opp_adv_c + opp_double + opp_capture_moves
    own_wins_race = (
        1.0
        if own_passed_min <= opp_passed_min and own_passed_min < 8
        else 0.0
    )
    own_clear_race_wins = (
        1.0
        if own_race_min <= opp_race_min and own_race_min < 8
        else 0.0
    )
    opp_capture_sources = (
        ((us & not_file_a) << 7) | ((us & not_file_h) << 9)
    ) & full
    opp_immobile = ((them & occ_up) & ~opp_capture_sources).bit_count()
    own_unstoppable = (
        1.0 if _unstoppable_win_plies(us, them) > 0 else 0.0
    )
    opp_unstoppable = (
        1.0
        if _unstoppable_win_plies(pr.flip(them), pr.flip(us)) > 0
        else 0.0
    )

    features[32] = own_count * inv_7
    features[33] = opp_count * inv_7
    features[34] = (own_count - opp_count) * inv_7
    features[35] = own_progress * inv_42
    features[36] = opp_progress * inv_42
    features[37] = (own_progress - opp_progress) * inv_42
    features[38] = own_max * inv_6
    features[39] = opp_max * inv_6
    features[40] = own_passed * inv_7
    features[41] = opp_passed * inv_7
    features[42] = (us & rank_7).bit_count() * inv_7
    features[43] = (them & rank_2).bit_count() * inv_7
    features[44] = ep_flag
    features[45] = own_capturable.bit_count() * inv_7
    features[46] = opp_capturable.bit_count() * inv_7
    features[47] = (opp_capturable & ~own_attacks).bit_count() * inv_7
    features[48] = (own_capturable & ~opp_attacks).bit_count() * inv_7
    features[49] = (us & occ_down).bit_count() * inv_7
    features[50] = (them & occ_up).bit_count() * inv_7
    features[51] = own_adv_c * inv_7
    features[52] = opp_adv_c * inv_7
    features[53] = own_unstoppable
    features[54] = opp_unstoppable
    features[55] = own_best_attacked * inv_6
    features[56] = own_race
    features[57] = opp_race
    features[58] = (opp_capturable & own_attacks).bit_count() * inv_7
    features[59] = (own_capturable & opp_attacks).bit_count() * inv_7
    features[60] = (us & own_attacks).bit_count() * inv_7
    features[61] = (them & opp_attacks).bit_count() * inv_7
    features[62] = own_double * inv_7
    features[63] = opp_double * inv_7
    features[64] = own_race_min * inv_7
    features[65] = opp_race_min * inv_7
    features[66] = (opp_race_min - own_race_min) * inv_7
    features[67] = own_wins_race
    features[68] = own_passed_min * inv_7
    features[69] = opp_passed_min * inv_7
    features[70] = (opp_passed_min - own_passed_min) * inv_7
    features[71] = own_mobility * inv_15
    features[72] = opp_mobility * inv_15
    features[73] = own_stacked * inv_8
    features[74] = opp_stacked * inv_8
    features[75] = own_isolated * inv_8
    features[76] = opp_isolated * inv_8
    features[77] = own_max2 * inv_6
    features[78] = opp_max2 * inv_6
    features[79] = (them & (0xFF << 16)).bit_count() * inv_7
    features[80] = own_clear_race_wins
    features[81] = own_passed_clean * inv_7
    features[82] = opp_immobile * inv_7
    features[83] = opp_best_attacked * inv_6
    return tuple(features)


def position_features_hybrid(us: int, them: int, ep: int) -> Features:
    """Encode a position as 96 binary pawn-square bits plus the 84 v4 features."""
    nnue = [0.0] * NNUE_FEATURE_DIM
    bits = (us >> 8) & 0xFFFFFFFFFFFF
    while bits:
        lsb = bits & -bits
        bits ^= lsb
        nnue[lsb.bit_length() - 1] = 1.0
    bits = (them >> 8) & 0xFFFFFFFFFFFF
    while bits:
        lsb = bits & -bits
        bits ^= lsb
        nnue[48 + lsb.bit_length() - 1] = 1.0
    return tuple(nnue) + position_features(us, them, ep)


def sparse_feature_indices(
    us: int, them: int, ep: int
) -> tuple[int, ...]:
    """Return active feature ids for the sparse-only version-5 model.

    The encoding is 100% binary and horizontal-mirror closed: 96 board
    squares, 96 passed-pawn squares, 15 material-difference buckets, 48
    tactical count buckets, 62 race-distance buckets, and 608 exact two-pawn
    interaction patterns. ``ep`` is accepted for the common feature-function
    interface; the sparse encoding is static and does not depend on it.
    """
    del ep
    indices: list[int] = []
    occ = us | them
    own_att = ((us & pr.NOT_FILE_H) << 9) | ((us & pr.NOT_FILE_A) << 7)
    opp_att = ((them & pr.NOT_FILE_A) >> 9) | ((them & pr.NOT_FILE_H) >> 7)
    own_race = 7
    opp_race = 7
    own_passed_race = 7
    opp_passed_race = 7
    board_mask = 0xFFFFFFFFFFFF
    bits = (us >> 8) & board_mask
    while bits:
        lsb = bits & -bits
        bits ^= lsb
        rel = lsb.bit_length() - 1
        sq = rel + 8
        indices.append(SPARSE_BOARD_OFFSET + rel)
        passed = (them & _PASSED_AHEAD[sq]) == 0
        if passed:
            indices.append(SPARSE_PASSED_OFFSET + rel)
        if (occ & _ABOVE_SAME_FILE_T[sq]) == 0:
            rank = sq >> 3
            dist = 7 - rank - (1 if rank == 1 else 0)
            if dist < own_race:
                own_race = dist
            if passed and dist < own_passed_race:
                own_passed_race = dist
    bits = (them >> 8) & board_mask
    while bits:
        lsb = bits & -bits
        bits ^= lsb
        rel = lsb.bit_length() - 1
        sq = rel + 8
        indices.append(SPARSE_BOARD_OFFSET + 48 + rel)
        passed = (us & _PASSED_BEHIND[sq]) == 0
        if passed:
            indices.append(SPARSE_PASSED_OFFSET + 48 + rel)
        if (occ & _BELOW_SAME_FILE_T[sq]) == 0:
            rank = sq >> 3
            dist = rank - (1 if rank == 6 else 0)
            if dist < opp_race:
                opp_race = dist
            if passed and dist < opp_passed_race:
                opp_passed_race = dist

    diff = us.bit_count() - them.bit_count()
    material = max(0, min(14, diff + 7))
    indices.append(SPARSE_MATERIAL_OFFSET + material)

    own_blocked = min(7, (us & (occ >> 8)).bit_count())
    opp_blocked = min(7, (them & ((occ << 8) & pr.FULL)).bit_count())
    own_capturable = opp_att & us
    opp_capturable = own_att & them
    own_cap_count = min(7, own_capturable.bit_count())
    opp_cap_count = min(7, opp_capturable.bit_count())
    own_hang_count = min(7, (own_capturable & ~own_att).bit_count())
    opp_hang_count = min(7, (opp_capturable & ~opp_att).bit_count())
    tac_counts = (
        own_blocked,
        opp_blocked,
        own_cap_count,
        opp_cap_count,
        own_hang_count,
        opp_hang_count,
    )
    for group, count in enumerate(tac_counts):
        indices.append(SPARSE_TACTICAL_OFFSET + group * 8 + count)

    race_diff = max(0, min(14, opp_race - own_race + 7))
    passed_race_diff = max(
        0, min(14, opp_passed_race - own_passed_race + 7)
    )
    indices.extend(
        (
            SPARSE_RACE_OFFSET + own_race,
            SPARSE_RACE_OFFSET + 8 + opp_race,
            SPARSE_RACE_OFFSET + 16 + race_diff,
            SPARSE_RACE_OFFSET + 31 + own_passed_race,
            SPARSE_RACE_OFFSET + 39 + opp_passed_race,
            SPARSE_RACE_OFFSET + 47 + passed_race_diff,
        )
    )

    pair = SPARSE_PAIR_OFFSET
    for rank in range(6):
        shift = (rank + 1) * 8
        u_row = (us >> shift) & 0xFF
        t_row = (them >> shift) & 0xFF
        occ_row = u_row | t_row
        if occ_row == 0:
            continue
        for file in range(7):
            if ((occ_row >> file) & 3) == 3:
                a = (t_row >> file) & 1
                b = (t_row >> (file + 1)) & 1
                indices.append(
                    pair + (file * 6 + rank) * 4 + (a * 2 + b)
                )
    for rank in range(5):
        u0 = (us >> ((rank + 1) * 8)) & 0xFF
        t0 = (them >> ((rank + 1) * 8)) & 0xFF
        u1 = (us >> ((rank + 2) * 8)) & 0xFF
        t1 = (them >> ((rank + 2) * 8)) & 0xFF
        occ0 = u0 | t0
        occ1 = u1 | t1
        both = occ0 & occ1
        if both:
            for file in range(8):
                if (both >> file) & 1:
                    a = (t0 >> file) & 1
                    b = (t1 >> file) & 1
                    indices.append(
                        pair
                        + 168
                        + (file * 5 + rank) * 4
                        + (a * 2 + b)
                    )
        if occ0 and occ1:
            for file in range(7):
                if ((occ0 >> file) & 1) and (
                    (occ1 >> (file + 1)) & 1
                ):
                    a = (t0 >> file) & 1
                    b = (t1 >> (file + 1)) & 1
                    indices.append(
                        pair
                        + 328
                        + (file * 5 + rank) * 4
                        + (a * 2 + b)
                    )
                if ((occ0 >> (file + 1)) & 1) and (
                    (occ1 >> file) & 1
                ):
                    a = (t0 >> (file + 1)) & 1
                    b = (t1 >> file) & 1
                    indices.append(
                        pair
                        + 468
                        + (file * 5 + rank) * 4
                        + (a * 2 + b)
                    )
    return tuple(indices)


def _build_sparse_v6_mirror_index() -> tuple[int, ...]:
    """Return the horizontal-mirror permutation for sparse-v6 feature ids."""
    mirror = list(SPARSE_MIRROR_INDEX) + [0] * SPARSE_FILEREL_DIM
    for file in range(8):
        for state in range(8):
            mirror[SPARSE_FILEREL_OFFSET + file * 8 + state] = (
                SPARSE_FILEREL_OFFSET + (7 - file) * 8 + state
            )
    return tuple(mirror)


SPARSE_V6_MIRROR_INDEX = _build_sparse_v6_mirror_index()


def sparse_v6_feature_indices(us: int, them: int, ep: int) -> tuple[int, ...]:
    """Return active sparse-v6 feature ids (925 v5 ids + 8 filerel64 ids)."""
    indices = list(sparse_feature_indices(us, them, ep))
    mid_mask = 0x00FFFFFFFFFFFF00
    u = us & mid_mask
    t = them & mid_mask
    file_a = 0x0101010101010101
    for file in range(8):
        fm = file_a << file
        uf = u & fm
        tf = t & fm
        if uf == 0 and tf == 0:
            st = 0
        elif tf == 0:
            st = 1
        elif uf == 0:
            st = 2
        elif (u & (t >> 8) & fm) != 0:
            st = 6  # ram
        elif (uf & (uf - 1)) != 0:
            st = 7  # own stacked with opp on file
        else:
            u_front = (uf.bit_length() - 1) >> 3
            t_front = ((tf & -tf).bit_length() - 1) >> 3
            up = u_front - 1
            tp = 6 - t_front
            if up > tp:
                st = 3
            elif up == tp:
                st = 4
            else:
                st = 5
        indices.append(SPARSE_FILEREL_OFFSET + file * 8 + st)
    return tuple(indices)


def position_features_sparse_v6(
    us: int, them: int, ep: int
) -> Features:
    """Encode a position as a dense 989-entry sparse-version-6 feature row."""
    features = [0.0] * SPARSE_V6_FEATURE_DIM
    for index in sparse_v6_feature_indices(us, them, ep):
        features[index] = 1.0
    return tuple(features)


def position_features_sparse(
    us: int, them: int, ep: int
) -> Features:
    """Encode a position as a dense 925-entry sparse-version-5 feature row."""
    features = [0.0] * SPARSE_FEATURE_DIM
    for index in sparse_feature_indices(us, them, ep):
        features[index] = 1.0
    return tuple(features)


def _position_features_for(
    model: Model, us: int, them: int, ep: int
) -> Features:
    if isinstance(model, SparsePairwiseNetwork):
        return position_features_sparse_v6(us, them, ep)
    if isinstance(model, SparseSCReLUNetwork):
        return position_features_sparse(us, them, ep)
    if isinstance(model, HybridSCReLUNetwork):
        return position_features_hybrid(us, them, ep)
    return position_features(us, them, ep)


def _sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


sigmoid = _sigmoid
_DEFAULT_SIGMOID = sigmoid


def _as_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return value


def _as_float(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


as_float = _as_float


def _as_vector(value: object, name: str) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return [
        _as_float(item, f"{name}[{index}]")
        for index, item in enumerate(value)
    ]


def _as_matrix(value: object, name: str) -> list[list[float]]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return [
        _as_vector(row, f"{name}[{index}]")
        for index, row in enumerate(value)
    ]


@dataclass
class ValueNetwork:
    """A two-hidden-layer MLP predicting side-to-move win probability."""

    input_dim: int
    hidden_dim: int
    hidden_weights: list[list[float]]
    hidden_bias: list[float]
    hidden2_weights: list[list[float]]
    hidden2_bias: list[float]
    output_weights: list[float]
    output_bias: float

    @classmethod
    def create(
        cls,
        *,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        seed: int | None = None,
    ) -> ValueNetwork:
        """Create a randomly initialised network.

        Raises:
            ValueError: If ``input_dim`` or ``hidden_dim`` is not positive.
        """
        input_dim = _as_int(input_dim, "input_dim")
        hidden_dim = _as_int(hidden_dim, "hidden_dim")
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if input_dim > MAX_DIMENSION or hidden_dim > MAX_DIMENSION:
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        rng = random.Random(seed)
        try:
            hidden_limit = math.sqrt(6.0 / (input_dim + hidden_dim))
            hidden2_limit = math.sqrt(6.0 / (2 * hidden_dim))
            output_limit = math.sqrt(6.0 / (hidden_dim + 1))
        except OverflowError as exc:
            raise ValueError(
                "input_dim and hidden_dim are too large"
            ) from exc
        return cls(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_weights=[
                [
                    rng.uniform(-hidden_limit, hidden_limit)
                    for _ in range(input_dim)
                ]
                for _ in range(hidden_dim)
            ],
            hidden_bias=[0.0] * hidden_dim,
            output_weights=[
                rng.uniform(-output_limit, output_limit)
                for _ in range(hidden_dim)
            ],
            hidden2_weights=[
                [
                    rng.uniform(-hidden2_limit, hidden2_limit)
                    for _ in range(hidden_dim)
                ]
                for _ in range(hidden_dim)
            ],
            hidden2_bias=[0.0] * hidden_dim,
            output_bias=0.0,
        )

    def _validate(self) -> None:
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if (
            self.input_dim > MAX_DIMENSION
            or self.hidden_dim > MAX_DIMENSION
        ):
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        if len(self.hidden_weights) != self.hidden_dim:
            raise ValueError("hidden_weights has the wrong number of rows")
        if any(len(row) != self.input_dim for row in self.hidden_weights):
            raise ValueError("hidden_weights has the wrong row width")
        if len(self.hidden_bias) != self.hidden_dim:
            raise ValueError("hidden_bias has the wrong length")
        if len(self.hidden2_weights) != self.hidden_dim:
            raise ValueError(
                "hidden2_weights has the wrong number of rows"
            )
        if any(
            len(row) != self.hidden_dim for row in self.hidden2_weights
        ):
            raise ValueError("hidden2_weights has the wrong row width")
        if len(self.hidden2_bias) != self.hidden_dim:
            raise ValueError("hidden2_bias has the wrong length")
        if len(self.output_weights) != self.hidden_dim:
            raise ValueError("output_weights has the wrong length")
        if any(
            not math.isfinite(weight)
            for row in self.hidden_weights
            for weight in row
        ) or any(
            not math.isfinite(weight)
            for row in self.hidden2_weights
            for weight in row
        ) or any(
            not math.isfinite(value)
            for value in (
                *self.hidden_bias,
                *self.hidden2_bias,
                *self.output_weights,
                self.output_bias,
            )
        ):
            raise ValueError("model weights must be finite")

    def _pack_inference(self) -> _PackedWeights:
        """Build an immutable packed tuple view for fast leaf inference."""
        layer1 = tuple(
            (tuple(row), bias)
            for row, bias in zip(
                self.hidden_weights, self.hidden_bias, strict=True
            )
        )
        layer2 = tuple(
            (tuple(row), bias, out_w)
            for row, bias, out_w in zip(
                self.hidden2_weights,
                self.hidden2_bias,
                self.output_weights,
                strict=True,
            )
        )
        return layer1, layer2, self.output_bias

    def _predict_packed(
        self,
        features: tuple[float, ...],
        packed: _PackedWeights,
    ) -> float:
        layer1, layer2, output_bias = packed
        tanh = math.tanh
        sumprod = math.sumprod
        hidden1 = [
            tanh(bias + sumprod(row, features))
            for row, bias in layer1
        ]
        logit = output_bias
        for row, bias, out_w in layer2:
            logit += out_w * tanh(bias + sumprod(row, hidden1))
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp = math.exp(logit)
        return exp / (1.0 + exp)

    def forward_layers(
        self, features: Sequence[float]
    ) -> tuple[list[float], list[float], float]:
        """Return both hidden layers and the output logit."""
        hidden1 = [
            math.tanh(bias + math.sumprod(row, features))
            for row, bias in zip(
                self.hidden_weights, self.hidden_bias, strict=True
            )
        ]
        hidden2 = [
            math.tanh(bias + math.sumprod(row, hidden1))
            for row, bias in zip(
                self.hidden2_weights, self.hidden2_bias, strict=True
            )
        ]
        logit = self.output_bias + math.sumprod(
            self.output_weights, hidden2
        )
        return hidden1, hidden2, logit

    def forward(
        self, features: Sequence[float]
    ) -> tuple[list[float], float]:
        """Return the final hidden activations and output logit."""
        _, hidden2, logit = self.forward_layers(features)
        return hidden2, logit

    _forward = forward

    def predict(self, features: Sequence[float]) -> float:
        """Return the estimated probability that the side to move wins.

        Raises:
            ValueError: If ``features`` has length other than
                ``self.input_dim``.
        """
        if len(features) != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} features, got {len(features)}"
            )
        _, _, logit = self.forward_layers(features)
        return sigmoid(logit)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable copy of the network weights."""
        return {
            "version": MODEL_VERSION,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "hidden_weights": [row[:] for row in self.hidden_weights],
            "hidden_bias": list(self.hidden_bias),
            "hidden2_weights": [
                row[:] for row in self.hidden2_weights
            ],
            "hidden2_bias": list(self.hidden2_bias),
            "output_weights": list(self.output_weights),
            "output_bias": self.output_bias,
        }

    @classmethod
    def from_dict(
        cls, data: object
    ) -> (
        ValueNetwork
        | OneLayerValueNetwork
        | HybridSCReLUNetwork
        | SparseSCReLUNetwork
        | SparsePairwiseNetwork
    ):
        """Build a network from the dictionary produced by :meth:`to_dict`.

        Version-2 dictionaries are dispatched to :class:`OneLayerValueNetwork`,
        version-4 dictionaries to :class:`HybridSCReLUNetwork`, version-5
        dictionaries to :class:`SparseSCReLUNetwork`, and version-6
        dictionaries to :class:`SparsePairwiseNetwork`.

        Raises:
            ValueError: If required fields are missing or malformed.
        """
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        try:
            version = _as_int(data["version"], "version")
        except KeyError as exc:
            raise ValueError("missing model field: version") from exc
        if version == ONE_LAYER_MODEL_VERSION:
            if cls is not ValueNetwork:
                raise ValueError("unsupported model version")
            return OneLayerValueNetwork.from_dict(data)
        if version == HYBRID_MODEL_VERSION:
            if cls is not ValueNetwork:
                raise ValueError("unsupported model version")
            return HybridSCReLUNetwork.from_dict(data)
        if version == SPARSE_MODEL_VERSION:
            if cls is not ValueNetwork:
                raise ValueError("unsupported model version")
            return SparseSCReLUNetwork.from_dict(data)
        if version == SPARSE_V6_MODEL_VERSION:
            if cls is not ValueNetwork:
                raise ValueError("unsupported model version")
            return SparsePairwiseNetwork.from_dict(data)
        if version != MODEL_VERSION:
            raise ValueError("unsupported model version")
        try:
            model = cls(
                input_dim=_as_int(data["input_dim"], "input_dim"),
                hidden_dim=_as_int(data["hidden_dim"], "hidden_dim"),
                hidden_weights=_as_matrix(
                    data["hidden_weights"], "hidden_weights"
                ),
                hidden_bias=_as_vector(data["hidden_bias"], "hidden_bias"),
                hidden2_weights=_as_matrix(
                    data["hidden2_weights"], "hidden2_weights"
                ),
                hidden2_bias=_as_vector(
                    data["hidden2_bias"], "hidden2_bias"
                ),
                output_weights=_as_vector(
                    data["output_weights"], "output_weights"
                ),
                output_bias=_as_float(data["output_bias"], "output_bias"),
            )
        except KeyError as exc:
            raise ValueError(f"missing model field: {exc.args[0]}") from exc
        model._validate()
        return model

    def save(self, path: str | Path) -> None:
        """Write the network weights to ``path`` as compact JSON.

        Raises:
            ValueError: If the model contains non-finite weights.
            OSError: If the target cannot be written or replaced.
        """
        self._validate()
        target = Path(path)
        payload = json.dumps(self.to_dict(), separators=(",", ":"))
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(payload)
            os.replace(temp_path, target)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def load(
        cls, path: str | Path
    ) -> (
        ValueNetwork
        | OneLayerValueNetwork
        | HybridSCReLUNetwork
        | SparseSCReLUNetwork
        | SparsePairwiseNetwork
    ):
        """Load a network previously written by :meth:`save`.

        Version-2, version-3, version-4, version-5, and version-6 files are
        accepted.

        Raises:
            ValueError: If the JSON is malformed or the feature width does
                not match the model version.
            OSError: If the file cannot be read.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("model file must contain a JSON object")
        model = cls.from_dict(data)
        if isinstance(model, SparsePairwiseNetwork):
            expected_dim = SPARSE_V6_FEATURE_DIM
        elif isinstance(model, SparseSCReLUNetwork):
            expected_dim = SPARSE_FEATURE_DIM
        elif isinstance(model, HybridSCReLUNetwork):
            expected_dim = HYBRID_FEATURE_DIM
        else:
            expected_dim = FEATURE_DIM
        if model.input_dim != expected_dim:
            raise ValueError(
                f"model expects {model.input_dim} features, "
                f"expected {expected_dim}"
            )
        return model


@dataclass
class OneLayerValueNetwork:
    """A one-hidden-layer MLP predicting side-to-move win probability."""

    input_dim: int
    hidden_dim: int
    hidden_weights: list[list[float]]
    hidden_bias: list[float]
    output_weights: list[float]
    output_bias: float

    @classmethod
    def create(
        cls,
        *,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        seed: int | None = None,
    ) -> OneLayerValueNetwork:
        """Create a randomly initialised one-hidden-layer network."""
        input_dim = _as_int(input_dim, "input_dim")
        hidden_dim = _as_int(hidden_dim, "hidden_dim")
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if input_dim > MAX_DIMENSION or hidden_dim > MAX_DIMENSION:
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        rng = random.Random(seed)
        hidden_limit = math.sqrt(6.0 / (input_dim + hidden_dim))
        output_limit = math.sqrt(6.0 / (hidden_dim + 1))
        return cls(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_weights=[
                [
                    rng.uniform(-hidden_limit, hidden_limit)
                    for _ in range(input_dim)
                ]
                for _ in range(hidden_dim)
            ],
            hidden_bias=[0.0] * hidden_dim,
            output_weights=[
                rng.uniform(-output_limit, output_limit)
                for _ in range(hidden_dim)
            ],
            output_bias=0.0,
        )

    def _validate(self) -> None:
        if (
            isinstance(self.input_dim, bool)
            or not isinstance(self.input_dim, int)
            or isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
        ):
            raise ValueError("input_dim and hidden_dim must be integers")
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if (
            self.input_dim > MAX_DIMENSION
            or self.hidden_dim > MAX_DIMENSION
        ):
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        if len(self.hidden_weights) != self.hidden_dim:
            raise ValueError("hidden_weights has the wrong number of rows")
        if any(len(row) != self.input_dim for row in self.hidden_weights):
            raise ValueError("hidden_weights has the wrong row width")
        if len(self.hidden_bias) != self.hidden_dim:
            raise ValueError("hidden_bias has the wrong length")
        if len(self.output_weights) != self.hidden_dim:
            raise ValueError("output_weights has the wrong length")
        for row in self.hidden_weights:
            for weight in row:
                _as_float(weight, "hidden_weights")
        for value in self.hidden_bias:
            _as_float(value, "hidden_bias")
        for value in self.output_weights:
            _as_float(value, "output_weights")
        _as_float(self.output_bias, "output_bias")

    def _pack_inference(
        self,
    ) -> tuple[tuple[tuple[tuple[float, ...], float, float], ...], float]:
        """Build an immutable packed tuple view for fast leaf inference."""
        layer1 = tuple(
            (tuple(row), bias, out_w)
            for row, bias, out_w in zip(
                self.hidden_weights,
                self.hidden_bias,
                self.output_weights,
                strict=True,
            )
        )
        return layer1, self.output_bias

    def _predict_packed(
        self,
        features: tuple[float, ...],
        packed: tuple[
            tuple[tuple[tuple[float, ...], float, float], ...], float
        ],
    ) -> float:
        layer1, output_bias = packed
        tanh = math.tanh
        sumprod = math.sumprod
        logit = output_bias
        for row, bias, out_w in layer1:
            logit += out_w * tanh(bias + sumprod(row, features))
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_val = math.exp(logit)
        return exp_val / (1.0 + exp_val)

    def forward(
        self, features: Sequence[float]
    ) -> tuple[list[float], float]:
        """Return hidden activations and the output logit."""
        hidden = [
            math.tanh(bias + math.sumprod(row, features))
            for row, bias in zip(
                self.hidden_weights, self.hidden_bias, strict=True
            )
        ]
        logit = self.output_bias + math.sumprod(self.output_weights, hidden)
        return hidden, logit

    _forward = forward

    def predict(self, features: Sequence[float]) -> float:
        """Return the estimated probability that the side to move wins."""
        if len(features) != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} features, got {len(features)}"
            )
        _, logit = self.forward(features)
        return sigmoid(logit)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable copy of the network weights."""
        return {
            "version": ONE_LAYER_MODEL_VERSION,
            "layers": 1,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "hidden_weights": [row[:] for row in self.hidden_weights],
            "hidden_bias": list(self.hidden_bias),
            "output_weights": list(self.output_weights),
            "output_bias": self.output_bias,
        }

    @classmethod
    def from_dict(cls, data: object) -> OneLayerValueNetwork:
        """Build a one-layer network from the dictionary produced by :meth:`to_dict`.

        Raises:
            ValueError: If required fields are missing or malformed.
        """
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        try:
            version = _as_int(data["version"], "version")
        except KeyError as exc:
            raise ValueError("missing model field: version") from exc
        if version != ONE_LAYER_MODEL_VERSION:
            raise ValueError("unsupported model version")
        layers = data.get("layers", 1)
        if (
            isinstance(layers, bool)
            or not isinstance(layers, int)
            or layers != 1
        ):
            raise ValueError("unsupported model version")
        try:
            model = cls(
                input_dim=_as_int(data["input_dim"], "input_dim"),
                hidden_dim=_as_int(data["hidden_dim"], "hidden_dim"),
                hidden_weights=_as_matrix(
                    data["hidden_weights"], "hidden_weights"
                ),
                hidden_bias=_as_vector(data["hidden_bias"], "hidden_bias"),
                output_weights=_as_vector(
                    data["output_weights"], "output_weights"
                ),
                output_bias=_as_float(data["output_bias"], "output_bias"),
            )
        except KeyError as exc:
            raise ValueError(f"missing model field: {exc.args[0]}") from exc
        model._validate()
        return model

    def save(self, path: str | Path) -> None:
        """Write the network weights to ``path`` as compact JSON."""
        self._validate()
        target = Path(path)
        payload = json.dumps(self.to_dict(), separators=(",", ":"))
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(payload)
            os.replace(temp_path, target)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> OneLayerValueNetwork:
        """Load a one-layer network previously written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("model file must contain a JSON object")
        model = cls.from_dict(data)
        if model.input_dim != FEATURE_DIM:
            raise ValueError(
                f"model expects {model.input_dim} features, "
                f"expected {FEATURE_DIM}"
            )
        return model


@dataclass
class HybridSCReLUNetwork:
    """One-hidden-layer SCReLU network on 96 pawn-square + 84 v4 features."""

    input_dim: int
    hidden_dim: int
    hidden_weights: list[list[float]]
    hidden_bias: list[float]
    output_weights: list[float]
    output_bias: float

    @classmethod
    def create(
        cls,
        *,
        input_dim: int = HYBRID_FEATURE_DIM,
        hidden_dim: int = 128,
        seed: int | None = None,
    ) -> HybridSCReLUNetwork:
        """Create a randomly initialised hybrid SCReLU network."""
        input_dim = _as_int(input_dim, "input_dim")
        hidden_dim = _as_int(hidden_dim, "hidden_dim")
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if input_dim > MAX_DIMENSION or hidden_dim > MAX_DIMENSION:
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        rng = random.Random(seed)
        hidden_limit = math.sqrt(2.0 / input_dim)
        output_limit = math.sqrt(1.0 / hidden_dim)
        return cls(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_weights=[
                [rng.gauss(0.0, hidden_limit) for _ in range(input_dim)]
                for _ in range(hidden_dim)
            ],
            hidden_bias=[0.25] * hidden_dim,
            output_weights=[
                rng.gauss(0.0, output_limit) for _ in range(hidden_dim)
            ],
            output_bias=0.0,
        )

    def _validate(self) -> None:
        if (
            isinstance(self.input_dim, bool)
            or not isinstance(self.input_dim, int)
            or isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
        ):
            raise ValueError("input_dim and hidden_dim must be integers")
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if (
            self.input_dim > MAX_DIMENSION
            or self.hidden_dim > MAX_DIMENSION
        ):
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        if len(self.hidden_weights) != self.hidden_dim:
            raise ValueError("hidden_weights has the wrong number of rows")
        if any(len(row) != self.input_dim for row in self.hidden_weights):
            raise ValueError("hidden_weights has the wrong row width")
        if len(self.hidden_bias) != self.hidden_dim:
            raise ValueError("hidden_bias has the wrong length")
        if len(self.output_weights) != self.hidden_dim:
            raise ValueError("output_weights has the wrong length")
        for row in self.hidden_weights:
            for weight in row:
                _as_float(weight, "hidden_weights")
        for value in self.hidden_bias:
            _as_float(value, "hidden_bias")
        for value in self.output_weights:
            _as_float(value, "output_weights")
        _as_float(self.output_bias, "output_bias")

    def _pack_inference(
        self,
    ) -> tuple[tuple[tuple[tuple[float, ...], float, float], ...], float]:
        layer1 = tuple(
            (tuple(row), bias, out_w)
            for row, bias, out_w in zip(
                self.hidden_weights,
                self.hidden_bias,
                self.output_weights,
                strict=True,
            )
        )
        return layer1, self.output_bias

    def _predict_packed(
        self,
        features: tuple[float, ...],
        packed: tuple[
            tuple[tuple[tuple[float, ...], float, float], ...], float
        ],
    ) -> float:
        layer1, output_bias = packed
        sumprod = math.sumprod
        logit = output_bias
        for row, bias, out_w in layer1:
            x = bias + sumprod(row, features)
            if x > 0.0:
                logit += out_w if x >= 1.0 else out_w * (x * x)
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_val = math.exp(logit)
        return exp_val / (1.0 + exp_val)

    def forward(
        self, features: Sequence[float]
    ) -> tuple[list[float], float]:
        """Return hidden SCReLU activations and the output logit."""
        hidden: list[float] = []
        for row, bias in zip(
            self.hidden_weights, self.hidden_bias, strict=True
        ):
            x = bias + math.sumprod(row, features)
            if x <= 0.0:
                hidden.append(0.0)
            elif x >= 1.0:
                hidden.append(1.0)
            else:
                hidden.append(x * x)
        logit = self.output_bias + math.sumprod(self.output_weights, hidden)
        return hidden, logit

    _forward = forward

    def predict(self, features: Sequence[float]) -> float:
        """Return the estimated win probability for the side to move."""
        if len(features) != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} features, got {len(features)}"
            )
        _, logit = self.forward(features)
        return sigmoid(logit)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable copy of the network weights."""
        return {
            "version": HYBRID_MODEL_VERSION,
            "layers": 1,
            "activation": "screlu",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "hidden_weights": [row[:] for row in self.hidden_weights],
            "hidden_bias": list(self.hidden_bias),
            "output_weights": list(self.output_weights),
            "output_bias": self.output_bias,
        }

    @classmethod
    def from_dict(cls, data: object) -> HybridSCReLUNetwork:
        """Build a hybrid SCReLU network from a version-4 dictionary."""
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        try:
            version = _as_int(data["version"], "version")
        except KeyError as exc:
            raise ValueError("missing model field: version") from exc
        if version != HYBRID_MODEL_VERSION:
            raise ValueError("unsupported model version")
        if "layers" not in data:
            raise ValueError("missing model field: layers")
        layers = data["layers"]
        if (
            isinstance(layers, bool)
            or not isinstance(layers, int)
            or layers != 1
        ):
            raise ValueError("unsupported model version")
        if "activation" not in data:
            raise ValueError("missing model field: activation")
        act = data["activation"]
        if act != "screlu":
            raise ValueError("unsupported model activation")
        try:
            model = cls(
                input_dim=_as_int(data["input_dim"], "input_dim"),
                hidden_dim=_as_int(data["hidden_dim"], "hidden_dim"),
                hidden_weights=_as_matrix(
                    data["hidden_weights"], "hidden_weights"
                ),
                hidden_bias=_as_vector(data["hidden_bias"], "hidden_bias"),
                output_weights=_as_vector(
                    data["output_weights"], "output_weights"
                ),
                output_bias=_as_float(data["output_bias"], "output_bias"),
            )
        except KeyError as exc:
            raise ValueError(f"missing model field: {exc.args[0]}") from exc
        model._validate()
        return model

    def save(self, path: str | Path) -> None:
        """Write the network weights to ``path`` as compact JSON."""
        self._validate()
        target = Path(path)
        payload = json.dumps(self.to_dict(), separators=(",", ":"))
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(payload)
            os.replace(temp_path, target)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> HybridSCReLUNetwork:
        """Load a version-4 hybrid SCReLU network."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("model file must contain a JSON object")
        model = cls.from_dict(data)
        if model.input_dim != HYBRID_FEATURE_DIM:
            raise ValueError(
                f"model expects {model.input_dim} features, "
                f"expected {HYBRID_FEATURE_DIM}"
            )
        return model


@dataclass
class SparseSCReLUNetwork:
    """Mirror-symmetric one-hidden-layer SCReLU network on sparse features.

    ``input_dim`` is the dense sparse-version-5 feature width
    (:data:`SPARSE_FEATURE_DIM`), while only the few active ids are touched at
    inference. ``hidden_dim`` is the effective symmetric SCReLU width; the
    stored input weights have ``hidden_dim // 2`` columns and are evaluated on
    both the position and its horizontal mirror, summing the two SCReLU
    activations before a phase-bucketed linear output head.
    """

    input_dim: int
    hidden_dim: int
    input_weights: list[list[float]]
    hidden_bias: list[float]
    output_weights: list[list[float]]
    output_bias: list[float]

    @property
    def half_hidden(self) -> int:
        """Return the number of unique symmetric hidden columns."""
        return self.hidden_dim // 2

    @classmethod
    def create(
        cls,
        *,
        input_dim: int = SPARSE_FEATURE_DIM,
        hidden_dim: int = 128,
        seed: int | None = None,
    ) -> SparseSCReLUNetwork:
        """Create a randomly initialised sparse-only symmetric network."""
        input_dim = _as_int(input_dim, "input_dim")
        hidden_dim = _as_int(hidden_dim, "hidden_dim")
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if input_dim != SPARSE_FEATURE_DIM:
            raise ValueError(
                f"sparse model expects {SPARSE_FEATURE_DIM} features"
            )
        if input_dim > MAX_DIMENSION or hidden_dim > MAX_DIMENSION:
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        if hidden_dim % 2:
            raise ValueError("hidden_dim must be even for mirror symmetry")
        rng = random.Random(seed)
        half = hidden_dim // 2
        input_limit = math.sqrt(2.0 / input_dim)
        output_limit = math.sqrt(1.0 / hidden_dim)
        return cls(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            input_weights=[
                [rng.gauss(0.0, input_limit) for _ in range(half)]
                for _ in range(input_dim)
            ],
            hidden_bias=[0.25] * half,
            output_weights=[
                [
                    rng.gauss(0.0, output_limit) for _ in range(half)
                ]
                for _ in range(SPARSE_PHASE_BUCKETS)
            ],
            output_bias=[0.0] * SPARSE_PHASE_BUCKETS,
        )

    def _validate(self) -> None:
        if (
            isinstance(self.input_dim, bool)
            or not isinstance(self.input_dim, int)
            or isinstance(self.hidden_dim, bool)
            or not isinstance(self.hidden_dim, int)
        ):
            raise ValueError("input_dim and hidden_dim must be integers")
        if self.input_dim <= 0 or self.hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        if self.input_dim != SPARSE_FEATURE_DIM:
            raise ValueError(
                f"sparse model expects {SPARSE_FEATURE_DIM} features"
            )
        if (
            self.input_dim > MAX_DIMENSION
            or self.hidden_dim > MAX_DIMENSION
        ):
            raise ValueError(
                f"input_dim and hidden_dim must be <= {MAX_DIMENSION}"
            )
        if self.hidden_dim % 2:
            raise ValueError("hidden_dim must be even for mirror symmetry")
        half = self.hidden_dim // 2
        if len(self.input_weights) != self.input_dim:
            raise ValueError("input_weights has the wrong number of rows")
        if any(len(row) != half for row in self.input_weights):
            raise ValueError("input_weights has the wrong row width")
        if len(self.hidden_bias) != half:
            raise ValueError("hidden_bias has the wrong length")
        if len(self.output_weights) != SPARSE_PHASE_BUCKETS:
            raise ValueError(
                "output_weights has the wrong number of phase buckets"
            )
        if any(len(row) != half for row in self.output_weights):
            raise ValueError("output_weights has the wrong row width")
        if len(self.output_bias) != SPARSE_PHASE_BUCKETS:
            raise ValueError(
                "output_bias has the wrong number of phase buckets"
            )
        for row in self.input_weights:
            for weight in row:
                if abs(_as_float(weight, "input_weights")) > 32760.0:
                    raise ValueError(
                        "sparse model weights exceed int16 quantization range"
                    )
        for value in self.hidden_bias:
            if abs(_as_float(value, "hidden_bias")) > 32760.0:
                raise ValueError(
                    "sparse model weights exceed int16 quantization range"
                )
        for row in self.output_weights:
            for weight in row:
                if abs(_as_float(weight, "output_weights")) > 32760.0:
                    raise ValueError(
                        "sparse model weights exceed int16 quantization range"
                    )
        for value in self.output_bias:
            _as_float(value, "output_bias")

    def _pack_inference(self) -> tuple[object, ...]:
        qa, qb, scale = _sparse_quant_scales(
            self.input_weights, self.hidden_bias, self.output_weights
        )
        input_weights = tuple(
            tuple(int(round(value * qa)) for value in row)
            for row in self.input_weights
        )
        hidden_bias = tuple(
            int(round(value * qa)) for value in self.hidden_bias
        )
        output_weights = tuple(
            tuple(int(round(value * qb)) for value in row)
            for row in self.output_weights
        )
        return (
            qa,
            qb,
            scale,
            input_weights,
            hidden_bias,
            output_weights,
            tuple(self.output_bias),
        )

    @staticmethod
    def _phase_bucket(features: Sequence[float]) -> int:
        pawns = int(round(sum(features[:SPARSE_PASSED_OFFSET])))
        if pawns <= 8:
            return 0
        if pawns <= 10:
            return 1
        if pawns <= 12:
            return 2
        return 3

    def _forward_packed(
        self,
        features: Sequence[float],
        packed: tuple[object, ...],
    ) -> tuple[list[float], float]:
        (
            qa,
            _qb,
            scale,
            input_weights,
            hidden_bias,
            output_weights,
            output_bias,
        ) = packed
        qa_i = int(qa)
        half = len(hidden_bias)  # type: ignore[arg-type]
        acc_u = list(hidden_bias)  # type: ignore[arg-type]
        acc_v = list(hidden_bias)  # type: ignore[arg-type]
        for i, value in enumerate(features):
            if value == 0.0:
                continue
            iv = int(round(value))
            if iv == 0:
                continue
            row = input_weights[i]  # type: ignore[index]
            mirror_row = input_weights[SPARSE_MIRROR_INDEX[i]]  # type: ignore[index]
            if iv == 1:
                for j in range(half):
                    acc_u[j] += row[j]
                    acc_v[j] += mirror_row[j]
            else:
                for j in range(half):
                    acc_u[j] += iv * row[j]
                    acc_v[j] += iv * mirror_row[j]
        hidden = [0.0] * half
        for j in range(half):
            xu = acc_u[j]
            if xu < 0:
                xu = 0
            elif xu > qa_i:
                xu = qa_i
            xv = acc_v[j]
            if xv < 0:
                xv = 0
            elif xv > qa_i:
                xv = qa_i
            hidden[j] = (xu * xu + xv * xv) / float(qa_i * qa_i)
        bucket = self._phase_bucket(features)
        row = output_weights[bucket]  # type: ignore[index]
        total = 0
        for j in range(half):
            xu = acc_u[j]
            if xu < 0:
                xu = 0
            elif xu > qa_i:
                xu = qa_i
            xv = acc_v[j]
            if xv < 0:
                xv = 0
            elif xv > qa_i:
                xv = qa_i
            total += int(row[j]) * (xu * xu + xv * xv)
        logit = float(output_bias[bucket]) + float(total) * float(scale)
        return hidden, logit

    def _predict_packed(
        self,
        features: tuple[float, ...],
        packed: tuple[object, ...],
    ) -> float:
        _, logit = self._forward_packed(features, packed)
        return sigmoid(logit)

    def forward(
        self, features: Sequence[float]
    ) -> tuple[list[float], float]:
        """Return summed symmetric SCReLU activations and output logit."""
        if len(features) != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} features, got {len(features)}"
            )
        return self._forward_packed(features, self._pack_inference())

    def predict(self, features: Sequence[float]) -> float:
        """Return the side-to-move win probability."""
        _, logit = self.forward(features)
        return sigmoid(logit)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable copy of the sparse network."""
        return {
            "version": SPARSE_MODEL_VERSION,
            "layers": 1,
            "activation": "screlu",
            "feature_encoding": "sparse_binary_925",
            "symmetry": "horizontal_mirror",
            "phase_buckets": SPARSE_PHASE_BUCKETS,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "input_weights": [row[:] for row in self.input_weights],
            "hidden_bias": list(self.hidden_bias),
            "output_weights": [row[:] for row in self.output_weights],
            "output_bias": list(self.output_bias),
        }

    @classmethod
    def from_dict(cls, data: object) -> SparseSCReLUNetwork:
        """Build a sparse network from a version-5 dictionary."""
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        try:
            version = _as_int(data["version"], "version")
        except KeyError as exc:
            raise ValueError("missing model field: version") from exc
        if version != SPARSE_MODEL_VERSION:
            raise ValueError("unsupported model version")
        if "layers" not in data or _as_int(data["layers"], "layers") != 1:
            raise ValueError("unsupported model version")
        if data.get("activation") != "screlu":
            raise ValueError("unsupported model activation")
        if data.get("feature_encoding") != "sparse_binary_925":
            raise ValueError("unsupported sparse feature encoding")
        if data.get("symmetry") != "horizontal_mirror":
            raise ValueError("unsupported sparse model symmetry")
        if (
            "phase_buckets" not in data
            or _as_int(data["phase_buckets"], "phase_buckets")
            != SPARSE_PHASE_BUCKETS
        ):
            raise ValueError("unsupported sparse phase bucket count")
        try:
            model = cls(
                input_dim=_as_int(data["input_dim"], "input_dim"),
                hidden_dim=_as_int(data["hidden_dim"], "hidden_dim"),
                input_weights=_as_matrix(
                    data["input_weights"], "input_weights"
                ),
                hidden_bias=_as_vector(data["hidden_bias"], "hidden_bias"),
                output_weights=_as_matrix(
                    data["output_weights"], "output_weights"
                ),
                output_bias=_as_vector(data["output_bias"], "output_bias"),
            )
        except KeyError as exc:
            raise ValueError(f"missing model field: {exc.args[0]}") from exc
        model._validate()
        return model

    def save(self, path: str | Path) -> None:
        """Write the sparse network weights to ``path`` as compact JSON."""
        self._validate()
        target = Path(path)
        payload = json.dumps(self.to_dict(), separators=(",", ":"))
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                handle.write(payload)
            os.replace(temp_path, target)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> SparseSCReLUNetwork:
        """Load a version-5 sparse-only symmetric SCReLU network."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("model file must contain a JSON object")
        model = cls.from_dict(data)
        if model.input_dim != SPARSE_FEATURE_DIM:
            raise ValueError(
                f"model expects {model.input_dim} features, "
                f"expected {SPARSE_FEATURE_DIM}"
            )
        return model


@dataclass
class SparsePairwiseNetwork:
    """Sparse-only symmetric Pairwise-SCReLU value network (version 6).

    Encodes 989 sparse binary features (the 925 version-5 features plus 64
    mutually exclusive per-file relation features ``filerel64``). Exact
    horizontal-mirror weight sharing uses half-width hidden weights
    (``hidden_dim // 2`` columns) and Stockfish-style pairwise SCReLU
    activation (``clamp(a, 0, qa) * clamp(b, 0, qa)``) with a single output
    head. Inference is int16-quantized on load.
    """

    input_dim: int
    hidden_dim: int
    input_weights: list[list[float]]
    hidden_bias: list[float]
    output_weights: list[float]
    output_bias: float

    def __post_init__(self) -> None:
        self._validate()
        self._pack_inference()

    @property
    def half_hidden(self) -> int:
        """Return half the effective mirror-symmetric hidden width."""
        return self.hidden_dim // 2

    @property
    def pair_dim(self) -> int:
        """Return the number of pairwise-SCReLU output features per half."""
        return self.half_hidden // 2

    def _validate(self) -> None:
        if (
            self.input_dim != SPARSE_V6_FEATURE_DIM
            or self.hidden_dim < 4
            or self.hidden_dim % 4 != 0
            or self.hidden_dim > MAX_DIMENSION
        ):
            raise ValueError("invalid SparsePairwiseNetwork dimensions")
        half = self.half_hidden
        pdim = self.pair_dim
        if len(self.input_weights) != self.input_dim or any(
            len(row) != half for row in self.input_weights
        ):
            raise ValueError("input_weights shape does not match dimensions")
        if len(self.hidden_bias) != half:
            raise ValueError("hidden_bias length does not match half_hidden")
        if len(self.output_weights) != pdim:
            raise ValueError("output_weights length does not match pair_dim")
        for row in self.input_weights:
            for value in row:
                _as_float(value, "input_weights")
        for value in self.hidden_bias:
            _as_float(value, "hidden_bias")
        for value in self.output_weights:
            _as_float(value, "output_weights")
        _as_float(self.output_bias, "output_bias")

    def _pack_inference(self) -> None:
        qa, qb, qscale = _sparse_quant_scales(
            self.input_weights, self.hidden_bias, [self.output_weights]
        )
        wi = tuple(
            tuple(int(round(float(x) * qa)) for x in row)
            for row in self.input_weights
        )
        bi = tuple(int(round(float(x) * qa)) for x in self.hidden_bias)
        wo = tuple(int(round(float(x) * qb)) for x in self.output_weights)
        self._qa = qa
        self._qb = qb
        self._qscale = qscale
        self._wi = wi
        self._bi = bi
        self._wo = wo
        self._bo = float(self.output_bias)

    def _predict_packed(self, features: Sequence[float]) -> float:
        if len(features) != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} features, got {len(features)}"
            )
        half = self.half_hidden
        pdim = self.pair_dim
        qa = self._qa
        wi = self._wi
        mirror = SPARSE_V6_MIRROR_INDEX
        zu = list(self._bi)
        zv = list(self._bi)
        for idx, val in enumerate(features):
            if val:
                ru = wi[idx]
                rv = wi[mirror[idx]]
                for j in range(half):
                    zu[j] += ru[j]
                    zv[j] += rv[j]
        total = 0
        wo = self._wo
        for j in range(pdim):
            j2 = j + pdim
            u0 = 0 if zu[j] < 0 else (qa if zu[j] > qa else zu[j])
            u1 = 0 if zu[j2] < 0 else (qa if zu[j2] > qa else zu[j2])
            v0 = 0 if zv[j] < 0 else (qa if zv[j] > qa else zv[j])
            v1 = 0 if zv[j2] < 0 else (qa if zv[j2] > qa else zv[j2])
            total += wo[j] * (u0 * u1 + v0 * v1)
        return sigmoid(self._bo + total * self._qscale)

    def forward(self, features: Sequence[float]) -> float:
        """Return the predicted side-to-move win probability for ``features``."""
        return self._predict_packed(features)

    def predict(self, features: Sequence[float]) -> float:
        """Return the predicted side-to-move win probability for ``features``."""
        return self._predict_packed(features)

    def to_dict(self) -> dict[str, object]:
        """Serialize the network to a JSON-compatible dictionary."""
        self._validate()
        return {
            "version": SPARSE_V6_MODEL_VERSION,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "input_weights": [list(row) for row in self.input_weights],
            "hidden_bias": list(self.hidden_bias),
            "output_weights": list(self.output_weights),
            "output_bias": float(self.output_bias),
        }

    def save(self, path: str | Path) -> None:
        """Atomically write the network as compact JSON to ``path``."""
        target = Path(path)
        payload = json.dumps(self.to_dict(), separators=(",", ":"))
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                temp_path = Path(tmp.name)
                tmp.write(payload)
            os.replace(temp_path, target)
            temp_path = None
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @classmethod
    def from_dict(cls, data: object) -> SparsePairwiseNetwork:
        """Construct a version-6 network from a dictionary from :meth:`to_dict`."""
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        try:
            version = _as_int(data["version"], "version")
        except KeyError as exc:
            raise ValueError("missing model field: version") from exc
        if version != SPARSE_V6_MODEL_VERSION:
            raise ValueError("unsupported model version")
        try:
            return cls(
                input_dim=_as_int(data["input_dim"], "input_dim"),
                hidden_dim=_as_int(data["hidden_dim"], "hidden_dim"),
                input_weights=_as_matrix(
                    data["input_weights"], "input_weights"
                ),
                hidden_bias=_as_vector(data["hidden_bias"], "hidden_bias"),
                output_weights=_as_vector(
                    data["output_weights"], "output_weights"
                ),
                output_bias=_as_float(
                    data["output_bias"], "output_bias"
                ),
            )
        except KeyError as exc:
            raise ValueError(f"missing model field: {exc.args[0]}") from exc

    @classmethod
    def load(cls, path: str | Path) -> SparsePairwiseNetwork:
        """Load a version-6 network previously written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("model file must contain a JSON object")
        model = cls.from_dict(data)
        if model.input_dim != SPARSE_V6_FEATURE_DIM:
            raise ValueError(
                f"model expects {model.input_dim} features, "
                f"expected {SPARSE_V6_FEATURE_DIM}"
            )
        return model


Model = (
    ValueNetwork
    | OneLayerValueNetwork
    | HybridSCReLUNetwork
    | SparseSCReLUNetwork
    | SparsePairwiseNetwork
)


def _model_value(
    model: Model,
    us: int,
    them: int,
    ep: int,
) -> float:
    return model.predict(_position_features_for(model, us, them, ep))


_DEFAULT_MODEL_PREDICT = ValueNetwork.predict
_DEFAULT_MODEL_FORWARD = ValueNetwork.forward
_DEFAULT_MODEL_FORWARD_LAYERS = ValueNetwork.forward_layers
_DEFAULT_MODEL_PREDICT_PACKED = ValueNetwork._predict_packed
_DEFAULT_MODEL_PACK_INFERENCE = ValueNetwork._pack_inference
_DEFAULT_ONE_LAYER_PREDICT = OneLayerValueNetwork.predict
_DEFAULT_ONE_LAYER_FORWARD = OneLayerValueNetwork.forward
_DEFAULT_ONE_LAYER_PREDICT_PACKED = OneLayerValueNetwork._predict_packed
_DEFAULT_ONE_LAYER_PACK_INFERENCE = OneLayerValueNetwork._pack_inference
_DEFAULT_HYBRID_PREDICT = HybridSCReLUNetwork.predict
_DEFAULT_HYBRID_FORWARD = HybridSCReLUNetwork.forward
_DEFAULT_HYBRID_PREDICT_PACKED = HybridSCReLUNetwork._predict_packed
_DEFAULT_HYBRID_PACK_INFERENCE = HybridSCReLUNetwork._pack_inference
_DEFAULT_SPARSE_PREDICT = SparseSCReLUNetwork.predict
_DEFAULT_SPARSE_FORWARD = SparseSCReLUNetwork.forward
_DEFAULT_SPARSE_PREDICT_PACKED = SparseSCReLUNetwork._predict_packed
_DEFAULT_SPARSE_PACK_INFERENCE = SparseSCReLUNetwork._pack_inference
_DEFAULT_SPARSE_V6_PREDICT = SparsePairwiseNetwork.predict
_DEFAULT_SPARSE_V6_FORWARD = SparsePairwiseNetwork.forward
_DEFAULT_SPARSE_V6_PREDICT_PACKED = SparsePairwiseNetwork._predict_packed
_DEFAULT_SPARSE_V6_PACK_INFERENCE = SparsePairwiseNetwork._pack_inference
_DEFAULT_MODEL_VALUE = _model_value


def packed_inference_ok(
    model: Model,
) -> bool:
    """Return whether packed inference respects all model seams."""
    if type(model) is ValueNetwork:
        if (
            ValueNetwork.predict is not _DEFAULT_MODEL_PREDICT
            or ValueNetwork.forward is not _DEFAULT_MODEL_FORWARD
            or ValueNetwork.forward_layers
            is not _DEFAULT_MODEL_FORWARD_LAYERS
            or ValueNetwork._predict_packed
            is not _DEFAULT_MODEL_PREDICT_PACKED
            or ValueNetwork._pack_inference
            is not _DEFAULT_MODEL_PACK_INFERENCE
        ):
            return False
        method_names = (
            "predict",
            "forward",
            "forward_layers",
            "_predict_packed",
            "_pack_inference",
        )
    elif type(model) is OneLayerValueNetwork:
        if (
            OneLayerValueNetwork.predict is not _DEFAULT_ONE_LAYER_PREDICT
            or OneLayerValueNetwork.forward
            is not _DEFAULT_ONE_LAYER_FORWARD
            or OneLayerValueNetwork._predict_packed
            is not _DEFAULT_ONE_LAYER_PREDICT_PACKED
            or OneLayerValueNetwork._pack_inference
            is not _DEFAULT_ONE_LAYER_PACK_INFERENCE
        ):
            return False
        method_names = (
            "predict",
            "forward",
            "_predict_packed",
            "_pack_inference",
        )
    elif type(model) is HybridSCReLUNetwork:
        if (
            HybridSCReLUNetwork.predict is not _DEFAULT_HYBRID_PREDICT
            or HybridSCReLUNetwork.forward is not _DEFAULT_HYBRID_FORWARD
            or HybridSCReLUNetwork._predict_packed
            is not _DEFAULT_HYBRID_PREDICT_PACKED
            or HybridSCReLUNetwork._pack_inference
            is not _DEFAULT_HYBRID_PACK_INFERENCE
        ):
            return False
        method_names = (
            "predict",
            "forward",
            "_predict_packed",
            "_pack_inference",
        )
    elif type(model) is SparseSCReLUNetwork:
        if (
            SparseSCReLUNetwork.predict is not _DEFAULT_SPARSE_PREDICT
            or SparseSCReLUNetwork.forward is not _DEFAULT_SPARSE_FORWARD
            or SparseSCReLUNetwork._predict_packed
            is not _DEFAULT_SPARSE_PREDICT_PACKED
            or SparseSCReLUNetwork._pack_inference
            is not _DEFAULT_SPARSE_PACK_INFERENCE
        ):
            return False
        method_names = (
            "predict",
            "forward",
            "_predict_packed",
            "_pack_inference",
        )
    elif type(model) is SparsePairwiseNetwork:
        if (
            SparsePairwiseNetwork.predict is not _DEFAULT_SPARSE_V6_PREDICT
            or SparsePairwiseNetwork.forward is not _DEFAULT_SPARSE_V6_FORWARD
            or SparsePairwiseNetwork._predict_packed
            is not _DEFAULT_SPARSE_V6_PREDICT_PACKED
            or SparsePairwiseNetwork._pack_inference
            is not _DEFAULT_SPARSE_V6_PACK_INFERENCE
        ):
            return False
        method_names = (
            "predict",
            "forward",
            "_predict_packed",
            "_pack_inference",
        )
    else:
        return False
    if any(name in getattr(model, "__dict__", {}) for name in method_names):
        return False
    if _model_value is not _DEFAULT_MODEL_VALUE:
        return False
    if sigmoid is not _DEFAULT_SIGMOID:
        return False
    if evaluate_position is not _DEFAULT_EVALUATE_POSITION:
        return False
    if _unstoppable_win_plies is not _DEFAULT_UNSTOPPABLE_WIN_PLIES:
        return False
    return True


_predict_packed_ok = packed_inference_ok
model_value = _model_value


def evaluate_position(
    model: Model, us: int, them: int, ep: int
) -> float:
    """Return the estimated win probability in ``[0, 1]`` for the side to move.

    A side to move with no pawns or no legal move is a draw (``0.5``).
    If the opponent has no pawns, only an immediate promotion wins; otherwise
    the game ends in a draw on the opponent's empty turn.
    """
    if us == 0 or not pr.has_legal_move(us, them, ep):
        return 0.5
    if them == 0:
        return 1.0 if _has_immediate_win(us, them) else 0.5
    return _model_value(model, us, them, ep)


_DEFAULT_EVALUATE_POSITION = evaluate_position


def _score_legal_move(
    model: Model,
    us: int,
    them: int,
    ep: int,
    move: pr.Move,
    discount: float = 1.0,
) -> float:
    if move[1] & pr.RANK_8:
        return 1.0
    child = pr.make_child(us, them, ep, move)
    if not pr.has_legal_move(*child):
        return 0.5
    score = _discounted_value(_model_value(model, *child), discount)
    # Keep non-terminal scores strictly below 1.0 so a saturated model
    # cannot tie with an immediate win.
    return min(score, _NEXTAFTER_1)


def score_move(
    model: Model,
    us: int,
    them: int,
    ep: int,
    move: pr.Move,
) -> float:
    """Return the mover's one-ply win probability after playing ``move``.

    Raises:
        ValueError: If ``move`` is not legal in this position.
    """
    if move not in pr.generate_moves(us, them, ep):
        raise ValueError(f"illegal move: {move!r}")
    return _score_legal_move(model, us, them, ep, move)


def score_moves(
    model: Model, us: int, them: int, ep: int
) -> list[tuple[pr.Move, float]]:
    """Score every legal move by its one-ply estimated win probability."""
    moves = pr.generate_moves(us, them, ep)
    return [
        (move, _score_legal_move(model, us, them, ep, move))
        for move in moves
    ]


def _validate_search_depth(search_depth: object) -> None:
    if (
        not isinstance(search_depth, int)
        or isinstance(search_depth, bool)
        or search_depth <= 0
    ):
        raise ValueError("search_depth must be a positive integer")


def _validate_epsilon(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("epsilon must be a number between 0 and 1")
    try:
        valid = math.isfinite(value) and 0.0 <= value <= 1.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("epsilon must be between 0 and 1")


def _validate_win_delay_penalty(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "win_delay_penalty must be a number in [0, 1)"
        )
    try:
        valid = math.isfinite(value) and 0.0 <= value < 1.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("win_delay_penalty must be in [0, 1)")


def _validate_time_limit(value: object) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("time_limit must be a positive number or None")
    try:
        valid = math.isfinite(value) and value > 0.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("time_limit must be a positive number or None")


def _validate_numba_backend(
    model: Model, discount: float, numba_backend: object | None
) -> None:
    if numba_backend is None:
        return
    backend_discount = getattr(numba_backend, "discount", None)
    if isinstance(backend_discount, bool):
        raise ValueError("numba_backend discount must be a finite number")
    if isinstance(backend_discount, (int, float)):
        try:
            bd = float(backend_discount)
        except OverflowError as exc:
            raise ValueError(
                "numba_backend discount must be a finite number"
            ) from exc
        if not math.isfinite(bd):
            raise ValueError(
                "numba_backend discount must be a finite number"
            )
        if abs(bd - discount) > 1e-12:
            raise ValueError(
                "numba_backend discount does not match win_delay_penalty"
            )
    backend_model = getattr(numba_backend, "model", None)
    if isinstance(
        backend_model,
        (
            ValueNetwork,
            OneLayerValueNetwork,
            HybridSCReLUNetwork,
            SparseSCReLUNetwork,
            SparsePairwiseNetwork,
        ),
    ) and backend_model is not model:
        raise ValueError("numba_backend was built for a different model")


def _validate_optional_search_depth(value: object) -> None:
    if value is not None:
        _validate_search_depth(value)


validate_search_depth = _validate_search_depth
validate_epsilon = _validate_epsilon
validate_win_delay_penalty = _validate_win_delay_penalty
validate_time_limit = _validate_time_limit


def _discounted_value(opponent_value: float, discount: float) -> float:
    """Map opponent value to mover value with a per-ply win-delay discount."""
    if discount == 1.0:
        return 1.0 - opponent_value
    return 0.5 * (1.0 - discount) + discount * (1.0 - opponent_value)


def _child_window(
    alpha: float, beta: float, discount: float
) -> tuple[float, float]:
    if discount == 1.0:
        low = 1.0 - beta
        high = 1.0 - alpha
    else:
        pivot = 0.5 * (1.0 + discount)
        low = (pivot - beta) / discount
        high = (pivot - alpha) / discount
    if low < 0.0:
        low = 0.0
    elif low > 1.0:
        low = 1.0
    if high < low:
        high = low
    elif high > 1.0:
        high = 1.0
    return low, high


def _move_value_from_opponent(
    opponent: float,
    c_us: int,
    c_them: int,
    c_ep: int,
    discount: float,
) -> float:
    if not pr.has_legal_move(c_us, c_them, c_ep):
        return 0.5
    if discount == 1.0:
        return 1.0 - opponent
    return 0.5 * (1.0 - discount) + discount * (1.0 - opponent)


def _gen_ordered(us: int, them: int, ep: int) -> list[pr.Move]:
    """Generate legal moves in alpha-beta search order.

    Order is rank-7 captures, quiet promotion pushes, other captures, en
    passant, quiet pushes from the highest rank down, then double pushes.
    This avoids sorting tuples in the hottest search path.
    """
    empty = pr.FULL ^ (us | them)
    moves: list[pr.Move] = []
    append = moves.append
    rank7 = us & pr.RANK_7
    targets = ((rank7 & pr.NOT_FILE_A) << 7) & them
    while targets:
        to = targets & -targets
        targets ^= to
        append((to >> 7, to, pr.CAPTURE))
    targets = ((rank7 & pr.NOT_FILE_H) << 9) & them
    while targets:
        to = targets & -targets
        targets ^= to
        append((to >> 9, to, pr.CAPTURE))
    quiet_promos = (rank7 << 8) & empty
    while quiet_promos:
        to = 1 << (quiet_promos.bit_length() - 1)
        quiet_promos ^= to
        append((to >> 8, to, pr.QUIET))
    rest = us & ~pr.RANK_7
    targets = ((rest & pr.NOT_FILE_A) << 7) & them
    while targets:
        to = targets & -targets
        targets ^= to
        append((to >> 7, to, pr.CAPTURE))
    targets = ((rest & pr.NOT_FILE_H) << 9) & them
    while targets:
        to = targets & -targets
        targets ^= to
        append((to >> 9, to, pr.CAPTURE))
    if ep:
        sources = (ep & pr.NOT_FILE_H) >> 7
        if sources & us:
            append((sources & -sources, ep, pr.EN_PASSANT))
        sources = (ep & pr.NOT_FILE_A) >> 9
        if sources & us:
            append((sources & -sources, ep, pr.EN_PASSANT))
    quiet = (rest << 8) & empty
    while quiet:
        to = 1 << (quiet.bit_length() - 1)
        quiet ^= to
        append((to >> 8, to, pr.QUIET))
    doubles = (((us & pr.RANK_2) << 8) & empty) << 8
    doubles &= empty
    while doubles:
        to = doubles & -doubles
        doubles ^= to
        append((to >> 16, to, pr.DOUBLE))
    return moves


_TT_EXACT, _TT_LOWER, _TT_UPPER = 0, 1, 2
_TT_MAX_ENTRIES = 250_000
EXACT_ENDGAME_MAX_PAWNS = 4
EXACT_GATE_MIN_PLY = 5
EXACT_GATE_NODE_BUDGET = 500_000
EXACT_GATE_FAST_BUDGET = 50_000
EXACT_GATE_CHILD_BUDGET = 100_000
EXACT_GATE_DFPN_EPS_NUM = 2
_NB_LEAF_CACHE_SIZE = 1 << 20
_NB_EXACT_TT_SIZE = 1 << 20
_NB_DFPN_INF = 100_000_000
_PackedWeights = tuple[
    tuple[tuple[tuple[float, ...], float], ...],
    tuple[tuple[tuple[float, ...], float, float], ...],
    float,
] | tuple[
    tuple[tuple[tuple[float, ...], float, float], ...],
    float,
]
_TTKey = tuple[int, int, int, int, float, bool]
_TTEntry = tuple[int, float, pr.Move | None]
_TTTable = dict[_TTKey, _TTEntry]
_TTHints = dict[tuple[int, int, int], pr.Move]
_LeafMemo = dict[tuple[int, int, int], float]


class _SearchAborted(Exception):
    """Raised inside search when a deadline or cancellation fires."""


class _SearchControl:
    """Per-search deadline and cancellation checks shared by recursion."""

    __slots__ = ("deadline", "stop_event", "_ticks", "_next_check")

    def __init__(
        self,
        *,
        deadline: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.deadline = deadline
        self.stop_event = stop_event
        self._ticks = 0
        self._next_check = 1

    def check(self) -> None:
        if (
            self.stop_event is not None
            and self.stop_event.is_set()
        ):
            raise _SearchAborted
        if (
            self.deadline is not None
            and time.monotonic() >= self.deadline
        ):
            raise _SearchAborted

    def tick(self) -> None:
        self._ticks += 1
        if self._ticks < self._next_check:
            return
        self._next_check += 64
        self.check()


def _trim_mapping(table: dict) -> None:
    """Evict the oldest quarter of a bounded mapping."""
    drop = max(1, _TT_MAX_ENTRIES // 4)
    for key in list(islice(table, drop)):
        del table[key]


def _tt_store(tt: _TTTable, key: _TTKey, entry: _TTEntry) -> None:
    """Insert ``entry`` into ``tt``, evicting oldest entries at the cap."""
    if len(tt) >= _TT_MAX_ENTRIES and key not in tt:
        _trim_mapping(tt)
    tt[key] = entry


def _memo_store(
    memo: _LeafMemo, key: tuple[int, int, int], value: float
) -> None:
    """Insert ``value`` into the leaf memo, bounding its size."""
    if len(memo) >= _TT_MAX_ENTRIES and key not in memo:
        _trim_mapping(memo)
    memo[key] = value


def _exact_endgame_plies(
    us: int,
    them: int,
    ep: int,
    memo: dict[tuple[int, int, int], int],
    *,
    control: _SearchControl | None = None,
) -> int:
    """Return signed exact distance to win/loss in plies for small endgames.

    Positive ``+k`` means the side to move forces a win in ``k`` plies;
    negative ``-k`` means forced loss in ``k`` plies; ``0`` means a draw
    (including reaching a position with no legal moves).  Pawn Race is a
    finite acyclic DAG, so memoised search always terminates.
    """
    if control is not None:
        control.tick()
    if us == 0:
        return 0
    ep = _canonical_ep(us, them, ep)
    if not pr.has_legal_move(us, them, ep):
        return 0
    if _has_immediate_win(us, them):
        return 1
    key = (us, them, ep)
    cached = memo.get(key)
    if cached is not None:
        return cached
    moves = _gen_ordered(us, them, ep)
    if not moves:
        memo[key] = 0
        return 0
    best_win = 0
    slowest_loss = 0
    has_draw = False
    flip = pr.flip
    capture_flag = pr.CAPTURE
    ep_flag = pr.EN_PASSANT
    double_flag = pr.DOUBLE
    for from_bit, to_bit, flags in moves:
        new_us = (us ^ from_bit) | to_bit
        if flags & capture_flag:
            new_them = them ^ to_bit
        elif flags & ep_flag:
            new_them = them ^ (to_bit >> 8)
        else:
            new_them = them
        c_us = flip(new_them)
        c_them = flip(new_us)
        c_ep = (to_bit << 16) if (flags & double_flag) else 0
        if not pr.has_legal_move(c_us, c_them, c_ep):
            has_draw = True
            continue
        child_res = _exact_endgame_plies(
            c_us, c_them, c_ep, memo, control=control
        )
        if child_res > 0:
            loss_plies = child_res + 1
            if loss_plies > slowest_loss:
                slowest_loss = loss_plies
        elif child_res < 0:
            win_plies = -child_res + 1
            if best_win == 0 or win_plies < best_win:
                best_win = win_plies
        else:
            has_draw = True
    if best_win:
        result = best_win
    elif has_draw:
        result = 0
    else:
        result = -slowest_loss
    memo[key] = result
    return result


def _choose_exact_endgame_move(
    us: int,
    them: int,
    ep: int,
    moves: Sequence[pr.Move],
    *,
    rng: random.Random | None,
    control: _SearchControl | None = None,
) -> pr.Move:
    memo: dict[tuple[int, int, int], int] = {}
    best_key: tuple[int, int] | None = None
    best_moves: list[pr.Move] = []
    for move in moves:
        if control is not None:
            control.check()
        if move[1] & pr.RANK_8:
            score_key = (2, -1)
        else:
            child = pr.make_child(us, them, ep, move)
            if not pr.has_legal_move(*child):
                score_key = (1, 0)
            else:
                child_res = _exact_endgame_plies(
                    *child, memo, control=control
                )
                if child_res < 0:
                    # Prefer fastest forced win: (-win_plies) larger is faster.
                    score_key = (2, child_res - 1)
                elif child_res > 0:
                    # Prefer slowest forced loss: (loss_plies) larger is slower.
                    score_key = (0, child_res + 1)
                else:
                    score_key = (1, 0)
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_moves = [move]
        elif score_key == best_key:
            best_moves.append(move)
    if rng is None:
        return best_moves[0]
    return rng.choice(best_moves)


def _build_intercept_cones() -> tuple[int, ...]:
    """Build conservative capture-cone masks for unstoppable-passer proofs.

    Entry ``sq`` holds every square from which an enemy pawn moving toward
    rank 1 could ever reach the same or adjacent file strictly ahead of ``sq``
    (even with unlimited diagonal capture bridges).
    """
    cones: list[int] = []
    for sq in range(64):
        file_idx, rank_idx = sq & 7, sq >> 3
        mask = 0
        for esq in range(64):
            ef, er = esq & 7, esq >> 3
            need_er = rank_idx + 1 + max(0, abs(ef - file_idx) - 1)
            if er >= need_er:
                mask |= 1 << esq
        cones.append(mask)
    return tuple(cones)


_OWN_INTERCEPT_CONE = _build_intercept_cones()
OWN_INTERCEPT_CONE = _OWN_INTERCEPT_CONE


def _unstoppable_win_plies(us: int, them: int) -> int:
    """Return geometric plies for an unstoppable passer to promote.

    Returns ``0`` when no pawn of ``us`` is provably unstoppable or when an
    enemy pawn's minimum promotion distance is faster.  Only ``1`` (an
    immediate promotion) is a proven win under the no-legal-move draw rule;
    longer values are used as network features because an opponent can run
    out of legal moves before the promotion.
    """
    occupied = us | them
    above = _ABOVE_SAME_FILE_T
    cones = _OWN_INTERCEPT_CONE
    own_best = 99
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
    if own_best == 99:
        return 0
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
    if own_best <= opp_lb:
        return 2 * own_best - 1
    return 0


def _remaining_play_bound(us: int, them: int) -> int:
    """Return a sound upper bound on remaining plies before promotion/end."""
    total = 0
    bits = us
    while bits:
        bit = bits & -bits
        bits ^= bit
        total += 7 - ((bit.bit_length() - 1) >> 3)
    bits = them
    while bits:
        bit = bits & -bits
        bits ^= bit
        total += (bit.bit_length() - 1) >> 3
    return total


remaining_play_bound = _remaining_play_bound


def _unstoppable_winning_move(
    us: int, them: int, ep: int
) -> pr.Move | None:
    """Return an immediate promotion move for an unstoppable passer."""
    occupied = us | them
    cones = _OWN_INTERCEPT_CONE
    above = _ABOVE_SAME_FILE_T
    own_best = 99
    best_sq = -1
    bits = us
    while bits:
        bit = bits & -bits
        bits ^= bit
        square = bit.bit_length() - 1
        if not (occupied & above[square]) and not (them & cones[square]):
            rank = square >> 3
            dist = 7 - rank - (1 if rank == 1 else 0)
            if dist < own_best:
                own_best = dist
                best_sq = square
    if best_sq < 0 or own_best > 1:
        return None
    opp_lb = 99
    bits = them
    while bits:
        bit = bits & -bits
        bits ^= bit
        square = bit.bit_length() - 1
        rank = square >> 3
        dist = rank - (1 if rank == 6 else 0)
        if dist < opp_lb:
            opp_lb = dist
    if own_best > opp_lb:
        return None
    bit = 1 << best_sq
    rank = best_sq >> 3
    target = (bit << 16) if rank == 1 else (bit << 8)
    moves = pr.generate_moves(us, them, ep)
    for move in moves:
        if move[0] == bit and move[1] == target:
            return move
    for move in moves:
        if move[0] == bit and (move[1] & pr.RANK_8):
            return move
    return None


_DEFAULT_UNSTOPPABLE_WIN_PLIES = _unstoppable_win_plies


def _build_canonical_gap_pairs() -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    files = pr.FILES
    for wi, wg in enumerate(files):
        for bi, bg in enumerate(files):
            key = min((wg, bg), (files[7 - wi], files[7 - bi]))
            if key not in seen:
                seen.add(key)
                pairs.append(key)
    return tuple(pairs)


_CANONICAL_GAP_PAIRS = _build_canonical_gap_pairs()
CANONICAL_GAP_PAIRS = _CANONICAL_GAP_PAIRS


def _has_immediate_win(us: int, them: int) -> bool:
    """Return True if ``us`` can promote legally in one ply."""
    rank7 = us & pr.RANK_7
    if not rank7:
        return False
    occupied = us | them
    if ((rank7 << 8) & ~occupied) & pr.RANK_8:
        return True
    return bool(
        (((rank7 & pr.NOT_FILE_A) << 7) & them)
        or (((rank7 & pr.NOT_FILE_H) << 9) & them)
    )


def _search_core(
    model: Model,
    packed: _PackedWeights | None,
    us: int,
    them: int,
    ep: int,
    depth: int,
    alpha: float,
    beta: float,
    memo: dict[tuple[int, int, int], float] | None,
    discount: float,
    tt: _TTTable | None,
    pvs: bool,
    hints: _TTHints | None,
    *,
    use_unstoppable: bool = False,
    control: _SearchControl | None = None,
) -> float:
    if control is not None:
        control.tick()
    if us == 0:
        return 0.5
    ep = _canonical_ep(us, them, ep)
    if not pr.has_legal_move(us, them, ep):
        return 0.5
    if beta <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return 1.0
    state_key = (us, them, ep)
    tt_key = (us, them, ep, depth, discount, use_unstoppable)
    alpha_orig = alpha
    beta_orig = beta
    storable = 0.0 <= alpha_orig < beta_orig <= 1.0
    tt_move: pr.Move | None = None
    old_entry = tt.get(tt_key) if tt is not None else None
    if old_entry is not None:
        flag, cached, old_move = old_entry
        if old_move is not None:
            tt_move = old_move
        if flag == _TT_EXACT:
            return cached
        if flag == _TT_LOWER:
            if cached >= beta:
                return cached
            if cached > alpha:
                alpha = cached
        else:
            if cached <= alpha:
                return cached
            if cached < beta:
                beta = cached
    if tt_move is None and hints is not None:
        tt_move = hints.get(state_key)
    if _has_immediate_win(us, them):
        if tt is not None and storable:
            if old_entry is None or old_entry[0] != _TT_EXACT:
                _tt_store(tt, tt_key, (_TT_EXACT, 1.0, None))
        return 1.0
    if them == 0:
        if tt is not None and storable:
            if old_entry is None or old_entry[0] != _TT_EXACT:
                _tt_store(tt, tt_key, (_TT_EXACT, 0.5, None))
        return 0.5
    proven_lb = 0.0
    if use_unstoppable:
        win_plies = _unstoppable_win_plies(us, them)
        if win_plies == 1:
            if discount == 1.0:
                proven_value = _NEXTAFTER_1
                if tt is not None and storable:
                    if old_entry is None or old_entry[0] != _TT_EXACT:
                        _tt_store(
                            tt, tt_key, (_TT_EXACT, proven_value, None)
                        )
                return proven_value
            exponent = win_plies - 1 if win_plies > 1 else 0
            proven_lb = 0.5 * (1.0 + discount**exponent)
            if proven_lb >= beta:
                return proven_lb
            if proven_lb > alpha:
                alpha = proven_lb
    if depth <= 0:
        if memo is not None:
            cached_leaf = memo.get(state_key)
            if cached_leaf is not None:
                if proven_lb > cached_leaf:
                    return proven_lb
                return cached_leaf
        if not pr.has_legal_move(us, them, ep):
            return 0.5
        if packed is None:
            raw_value = _model_value(model, us, them, ep)
        else:
            raw_value = model._predict_packed(
                _position_features_for(model, us, them, ep), packed
            )
        raw_value = min(max(raw_value, 1e-12), _NEXTAFTER_1)
        if memo is not None:
            _memo_store(memo, state_key, raw_value)
        if proven_lb > raw_value:
            return proven_lb
        if tt is not None and storable:
            if old_entry is None or old_entry[0] != _TT_EXACT:
                _tt_store(tt, tt_key, (_TT_EXACT, raw_value, None))
        return raw_value
    moves = _gen_ordered(us, them, ep)
    if not moves:
        if tt is not None and storable:
            if old_entry is None or old_entry[0] != _TT_EXACT:
                _tt_store(tt, tt_key, (_TT_EXACT, 0.5, None))
        return 0.5
    if tt_move is not None:
        for index, cand in enumerate(moves):
            if cand == tt_move:
                if index:
                    moves[0], moves[index] = moves[index], moves[0]
                break
    best = 0.0
    best_move = moves[0]
    first = True
    flip = pr.flip
    capture_flag = pr.CAPTURE
    ep_flag = pr.EN_PASSANT
    double_flag = pr.DOUBLE
    next_depth = depth - 1

    for move in moves:
        from_bit, to_bit, flags = move
        new_us = (us ^ from_bit) | to_bit
        if flags & capture_flag:
            new_them = them ^ to_bit
        elif flags & ep_flag:
            new_them = them ^ (to_bit >> 8)
        else:
            new_them = them
        c_us = flip(new_them)
        c_them = flip(new_us)
        # Double pushes always land on rank 4 (bits 24..31); flipping rank 3
        # to rank 6 is simply shifting the destination left by 16 bits.
        c_ep = (to_bit << 16) if (flags & double_flag) else 0

        if first or not pvs:
            low, high = _child_window(alpha, beta, discount)
            opp = _search_core(
                model, packed, c_us, c_them, c_ep, next_depth,
                low, high, memo, discount, tt, pvs, hints,
                use_unstoppable=use_unstoppable, control=control,
            )
            value = _move_value_from_opponent(opp, c_us, c_them, c_ep, discount)
            first = False
        else:
            edge = min(alpha + 1e-12, 1.0)
            if edge <= alpha:
                low, high = _child_window(alpha, beta, discount)
                opp = _search_core(
                    model, packed, c_us, c_them, c_ep, next_depth,
                    low, high, memo, discount, tt, pvs, hints,
                    use_unstoppable=use_unstoppable, control=control,
                )
                value = _move_value_from_opponent(
                    opp, c_us, c_them, c_ep, discount
                )
            else:
                low, high = _child_window(alpha, edge, discount)
                opp = _search_core(
                    model, packed, c_us, c_them, c_ep, next_depth,
                    low, high, memo, discount, tt, pvs, hints,
                    use_unstoppable=use_unstoppable, control=control,
                )
                value = _move_value_from_opponent(
                    opp, c_us, c_them, c_ep, discount
                )
                if alpha < value < beta:
                    low, high = _child_window(alpha, beta, discount)
                    opp = _search_core(
                        model, packed, c_us, c_them, c_ep, next_depth,
                        low, high, memo, discount, tt, pvs, hints,
                        use_unstoppable=use_unstoppable, control=control,
                    )
                    value = _move_value_from_opponent(
                        opp, c_us, c_them, c_ep, discount
                    )
        if value > best:
            best = value
            best_move = move
        if value > alpha:
            alpha = value
        if alpha >= beta or best >= 1.0:
            break
    proof_clamped = False
    if proven_lb > best:
        best = proven_lb
        proof_clamped = True
    if best >= 1.0:
        flag = _TT_EXACT
    elif best <= alpha_orig:
        flag = _TT_UPPER
    elif best >= beta_orig:
        flag = _TT_LOWER
    else:
        flag = _TT_EXACT
    if tt is not None and storable and not proof_clamped:
        if old_entry is None or (
            old_entry[0] != _TT_EXACT and flag == _TT_EXACT
        ):
            _tt_store(tt, tt_key, (flag, best, best_move))
        if hints is not None:
            if len(hints) >= _TT_MAX_ENTRIES and state_key not in hints:
                _trim_mapping(hints)
            hints[state_key] = best_move
    return best


def _search_value(
    model: Model,
    us: int,
    them: int,
    ep: int,
    depth: int,
    alpha: float,
    beta: float,
    memo: dict[tuple[int, int, int], float] | None = None,
    discount: float = 1.0,
    tt: _TTTable | None = None,
    pvs: bool = True,
    hints: _TTHints | None = None,
    *,
    use_unstoppable: bool = True,
    control: _SearchControl | None = None,
) -> float:
    """Return the side-to-move win probability via alpha-beta search.

    ``alpha`` and ``beta`` bound the side-to-move value; the result is exact
    inside the window and a fail-soft bound otherwise.  ``memo`` caches leaf
    evaluations, ``discount`` is the per-ply win-delay multiplier, ``tt``
    stores depth, bound flag, value, and a best-move hint per state (bounds
    are only reused at the same depth; the move hint is reused at any depth),
    ``pvs`` enables principal-variation search.  ``use_unstoppable`` is
    retained for API/transposition-key compatibility; no multi-ply passer
    floor is assumed because no-legal-move positions are draws.
    """
    packed = (
        model._pack_inference()
        if packed_inference_ok(model)
        else None
    )
    return _search_core(
        model,
        packed,
        us,
        them,
        ep,
        depth,
        alpha,
        beta,
        memo,
        discount,
        tt,
        pvs,
        hints,
        use_unstoppable=use_unstoppable,
        control=control,
    )


def _search_child(
    model: Model,
    child: tuple[int, int, int],
    depth: int,
    alpha: float,
    beta: float,
    memo: dict[tuple[int, int, int], float] | None,
    discount: float,
    tt: _TTTable | None = None,
    hints: _TTHints | None = None,
) -> float:
    low, high = _child_window(alpha, beta, discount)
    return _search_value(
        model, *child, depth, low, high, memo, discount, tt, True, hints
    )


def _search_move_value(
    model: Model,
    us: int,
    them: int,
    ep: int,
    move: pr.Move,
    depth: int,
    alpha: float = 0.0,
    beta: float = 1.0,
    memo: dict[tuple[int, int, int], float] | None = None,
    discount: float = 1.0,
    tt: _TTTable | None = None,
    hints: _TTHints | None = None,
) -> float:
    """Return the mover's win probability after legal ``move`` at ``depth``.

    ``move`` must be legal in the position.  ``alpha`` and ``beta`` bound the
    mover's value as in :func:`_search_value`; the result is exact inside the
    window and a bound otherwise.  Non-terminal values are capped below 1.0.
    ``memo`` is passed through to the leaf transposition cache, ``tt`` and
    ``hints`` are the shared transposition-table and move-hint dictionaries,
    and ``discount`` applies the per-ply win-delay penalty.
    """
    if move[1] & pr.RANK_8:
        return 1.0
    child = pr.make_child(us, them, ep, move)
    if not pr.has_legal_move(*child):
        return 0.5
    opponent = _search_child(
        model, child, depth - 1, alpha, beta, memo, discount, tt, hints
    )
    score = _discounted_value(opponent, discount)
    # Keep non-terminal scores strictly below 1.0 so a saturated model
    # cannot tie with an immediate win.
    return min(score, _NEXTAFTER_1)


def choose_move(
    model: Model,
    us: int,
    them: int,
    ep: int,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int | None = DEFAULT_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    exact_endgame: bool = False,
    tt: _TTTable | None = None,
    hints: _TTHints | None = None,
    memo: _LeafMemo | None = None,
    time_limit: float | None = DEFAULT_MOVE_TIME_LIMIT,
    stop_event: threading.Event | None = None,
    numba_backend: object | None = None,
    exact_win_budget: int = 0,
) -> pr.Move:
    """Pick the legal move with the highest estimated win probability.

    With ``search_depth=1`` every legal successor is scored directly by the
    value network.  Deeper settings run iterative-deepening negamax
    alpha-beta with PVS and a transposition table over the same network:
    each value is the mover's expected score (win ``1.0``, no-legal-move
    draw ``0.5``, loss ``0.0``), terminal wins score ``1.0``, and leaves are
    evaluated with the network.
    ``win_delay_penalty`` discounts values by ``1 - win_delay_penalty`` per
    ply so faster wins score higher.  When ``exact_endgame`` is true and
    ``search_depth > 1``, positions with at most ``EXACT_ENDGAME_MAX_PAWNS``
    pawns are solved exactly for fastest win / slowest loss.  With probability
    ``epsilon`` a random legal move is played instead, for exploration during
    self-play.  Ties are broken randomly when ``rng`` is supplied.  With
    ``rng=None`` and ``epsilon == 0`` the first highest-scoring move is
    returned; with ``epsilon > 0`` an unseeded RNG is created for exploration
    and tie-breaking.

    ``tt``, ``hints`` and ``memo`` may be supplied to reuse search tables
    across moves of a game (the model and ``win_delay_penalty`` must remain
    fixed while they are shared).  ``search_depth=None`` (the default) runs
    iterative deepening without a depth cap until ``time_limit`` expires or
    ``stop_event`` is set.  ``time_limit`` bounds the search in seconds:
    iterative deepening stops before starting or finishing a depth past the
    deadline and returns the best move from the last completed depth
    (default :data:`DEFAULT_MOVE_TIME_LIMIT`).  ``stop_event`` cancels the
    search cooperatively when set.  The ``time_limit`` and ``stop_event``
    options apply to the deeper search path; one-ply evaluation returns
    immediately without checking them.  ``numba_backend`` optionally routes a
    deterministic deeper search through :class:`NumbaPlayBackend`
    (the Numba backend owns its own persistent tables, so supplied ``tt``,
    ``hints`` and ``memo`` are used only on the pure-Python path).
    ``exact_win_budget`` (non-negative integer, default 0) asks the Numba
    backend to attempt a bounded exact win/loss proof before search and play
    a proven winning move when found; it obeys the same ``time_limit`` and
    ``stop_event`` cancellation as search and is a no-op on the pure-Python
    path.  Callers using a very large budget should supply ``time_limit`` or
    ``stop_event`` so the proof remains cancellable.  ``numba_backend.last_exact_move``
    records whether the gate fired.

    Raises:
        ValueError: If ``epsilon`` is outside ``[0, 1]``, ``search_depth``
            is neither None nor a positive integer, ``win_delay_penalty`` is
            outside ``[0, 1)``, ``time_limit`` is not a positive number or
            None, unbounded search has neither a time limit nor a stop event,
            ``exact_win_budget`` is not a non-negative integer, or no legal
            move exists in the position.
    """
    _validate_epsilon(epsilon)
    _validate_optional_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
    _validate_time_limit(time_limit)
    if (
        isinstance(exact_win_budget, bool)
        or not isinstance(exact_win_budget, int)
        or exact_win_budget < 0
    ):
        raise ValueError(
            "exact_win_budget must be a non-negative integer"
        )
    if search_depth is None and time_limit is None and stop_event is None:
        raise ValueError(
            "unbounded search requires time_limit or stop_event"
        )
    if numba_backend is not None:
        try:
            numba_backend.last_exact_move = False
        except Exception:
            pass
    discount = 1.0 - win_delay_penalty
    if (
        numba_backend is not None
        and rng is None
        and epsilon == 0.0
        and search_depth != 1
        and packed_inference_ok(model)
        and not (
            exact_endgame
            and us.bit_count() + them.bit_count()
            <= EXACT_ENDGAME_MAX_PAWNS
        )
    ):
        _validate_numba_backend(model, discount, numba_backend)
        return numba_backend.choose_move(  # type: ignore[attr-defined]
            us,
            them,
            ep,
            max_depth=search_depth,
            time_limit=time_limit,
            stop_event=stop_event,
            exact_win_budget=exact_win_budget,
        )
    if search_depth == 1:
        moves = pr.generate_moves(us, them, ep)
        if not moves:
            raise ValueError("no legal moves available")
        if epsilon > 0.0:
            rng = random.Random() if rng is None else rng
            if rng.random() < epsilon:
                return rng.choice(moves)
        if packed_inference_ok(model):
            packed = model._pack_inference()
            scored = [
                (
                    move,
                    1.0
                    if move[1] & pr.RANK_8
                    else _score_child_packed(
                        model, packed, us, them, ep, move, discount
                    ),
                )
                for move in moves
            ]
        else:
            scored = [
                (move, _score_legal_move(model, us, them, ep, move, discount))
                for move in moves
            ]
        best_score = max(score for _, score in scored)
        best_moves = [move for move, score in scored if score == best_score]
        if rng is None:
            return best_moves[0]
        return rng.choice(best_moves)
    else:
        ordered = _gen_ordered(us, them, ep)
        if not ordered:
            raise ValueError("no legal moves available")
        if epsilon > 0.0:
            rng = random.Random() if rng is None else rng
            if rng.random() < epsilon:
                return rng.choice(ordered)
        control: _SearchControl | None = None
        if time_limit is not None or stop_event is not None:
            deadline = (
                time.monotonic() + time_limit
                if time_limit is not None
                else None
            )
            control = _SearchControl(
                deadline=deadline, stop_event=stop_event
            )
        if (
            exact_endgame
            and us.bit_count() + them.bit_count() <= EXACT_ENDGAME_MAX_PAWNS
        ):
            try:
                return _choose_exact_endgame_move(
                    us, them, ep, ordered, rng=rng, control=control
                )
            except _SearchAborted:
                return ordered[0]
        packed = (
            model._pack_inference()
            if packed_inference_ok(model)
            else None
        )
        if tt is None:
            tt = {}
        if hints is None:
            hints = {}
        if memo is None:
            memo = {}
        best_move = ordered[0]
        best_value = -1.0
        remaining_bound = _remaining_play_bound(us, them)
        depth = 0
        while search_depth is None or depth < search_depth:
            depth += 1
            if control is not None:
                try:
                    control.check()
                except _SearchAborted:
                    break
            if best_move != ordered[0]:
                for index, cand in enumerate(ordered):
                    if cand == best_move:
                        ordered[0], ordered[index] = ordered[index], ordered[0]
                        break
            alpha = 0.0
            local_best = ordered[0]
            local_value = -1.0
            scored = []
            try:
                for move in ordered:
                    if control is not None:
                        control.check()
                    if move[1] & pr.RANK_8:
                        value = 1.0
                    else:
                        child = pr.make_child(us, them, ep, move)
                        if rng is None:
                            low, high = _child_window(alpha, 1.0, discount)
                        else:
                            # Keep exact ties inside the search window while
                            # pruning strictly worse root moves.
                            tie_alpha = max(0.0, local_value - 1e-12)
                            low, high = _child_window(
                                tie_alpha, 1.0, discount
                            )
                        opponent = _search_core(
                            model,
                            packed,
                            *child,
                            depth - 1,
                            low,
                            high,
                            memo,
                            discount,
                            tt,
                            True,
                            hints,
                            use_unstoppable=True,
                            control=control,
                        )
                        if not pr.has_legal_move(*child):
                            value = 0.5
                        else:
                            value = _discounted_value(opponent, discount)
                            value = min(value, _NEXTAFTER_1)
                    scored.append((move, value))
                    if value > local_value:
                        local_value = value
                        local_best = move
                    if value > alpha:
                        alpha = value
                    if rng is None and alpha >= 1.0:
                        break
            except _SearchAborted:
                break
            if rng is None:
                best_move = local_best
                best_value = local_value
            else:
                best_value = max(score for _, score in scored)
                best_moves = [
                    move for move, score in scored if score == best_value
                ]
                best_move = rng.choice(best_moves)
            if best_value >= 1.0 or depth >= remaining_bound:
                break
        return best_move


def _score_child_packed(
    model: Model,
    packed: _PackedWeights,
    us: int,
    them: int,
    ep: int,
    move: pr.Move,
    discount: float,
) -> float:
    child = pr.make_child(us, them, ep, move)
    if not pr.has_legal_move(*child):
        return 0.5
    score = _discounted_value(
        model._predict_packed(_position_features_for(model, *child), packed),
        discount,
    )
    return min(score, _NEXTAFTER_1)


def _run_ponder_search(
    model: Model,
    state: tuple[int, int, int],
    event: threading.Event,
    search_depth: int | None,
    win_delay_penalty: float,
    exact_endgame: bool,
    tt: _TTTable,
    hints: _TTHints,
    memo: _LeafMemo,
    numba_backend: object | None,
    table_lock: threading.Lock,
) -> None:
    """Run one cancellable background search without retaining the chooser."""
    try:
        with table_lock:
            choose_move(
                model,
                *state,
                rng=None,
                epsilon=0.0,
                search_depth=search_depth,
                win_delay_penalty=win_delay_penalty,
                exact_endgame=exact_endgame,
                tt=tt,
                hints=hints,
                memo=memo,
                time_limit=None,
                stop_event=event,
                numba_backend=numba_backend,
            )
    except _SearchAborted:
        pass
    except Exception:
        traceback.print_exc(file=sys.stderr)


try:
    import numpy as _np
    from numba import njit as _njit, prange as _prange
except Exception:  # pragma: no cover - optional acceleration
    _np = None  # type: ignore[assignment]
    _njit = None  # type: ignore
    _prange = None  # type: ignore[assignment]

_NB_U64 = None
_NB_U64_0 = None
_NB_U64_1 = None
_NB_FULL = None
_NB_RANK_6 = None
_NB_RANK_7 = None
_NB_RANK_8 = None
_NB_TT_SIZE = 0
_NB_PLAY_STACK_DEPTH = 160
_NB_QS_MAX_DEPTH = 4
_NB_LMR_MIN_DEPTH = 3
_NB_LMR_MIN_MOVE_IDX = 3
_NB_RFP_D1 = 0.25
_NB_RFP_D2 = 0.50
_NB_FP_D1 = 0.25
_NB_UNBOUNDED_DEPTH = 1 << 20
_NB_FEATURE_DIM = FEATURE_DIM
_NB_GEN_ORDERED = None
_NB_APPLY_MOVE = None
_NB_HAS_LEGAL_MOVE = None
_NB_FILL_FEATURES = None
_NB_CANONICAL_EP = None
_NB_HAS_IMMEDIATE_WIN = None
_NB_UNSTOPPABLE_WIN_PLIES = None
_NB_CHILD_WINDOW = None
_NB_TT_KEY = None
_NB_ENCODE_MOVE = None
_NB_MLP2_PREDICT = None
_NB_MSB64 = None
_NB_MIX64 = None
_NB_FLIP64 = None
_NB_ABOVE_SAME = None
_NB_BELOW_SAME = None
_NB_PASSED_BEHIND = None
_NB_OWN_INTERCEPT_CONE = None
_NB_POPCOUNT64 = None
_NB_NOT_FILE_A = None
_NB_NOT_FILE_H = None
_NB_SPARSE_PASSED_AHEAD = None
_NB_SPARSE_PASSED_BEHIND = None
_NB_SPARSE_ABOVE_SAME = None
_NB_SPARSE_BELOW_SAME = None
_NB_SPARSE_MIRROR_IDX = None
_NB_HELPERS_READY = False
_NB_EXACT_COMPILE_LOCK = threading.Lock()
_NB_EXACT_COMPILED = False


def _ensure_numba_play_helpers() -> bool:
    """Lazily bind the validated Numba helpers from :mod:`train`."""
    global _NB_U64, _NB_U64_0, _NB_U64_1, _NB_FULL, _NB_RANK_6, _NB_RANK_7, _NB_RANK_8
    global _NB_TT_SIZE, _NB_GEN_ORDERED, _NB_APPLY_MOVE, _NB_HAS_LEGAL_MOVE
    global _NB_FILL_FEATURES, _NB_CANONICAL_EP, _NB_HAS_IMMEDIATE_WIN
    global _NB_UNSTOPPABLE_WIN_PLIES, _NB_CHILD_WINDOW, _NB_TT_KEY
    global _NB_ENCODE_MOVE, _NB_MLP2_PREDICT, _NB_MSB64, _NB_MIX64, _NB_FLIP64
    global _NB_ABOVE_SAME, _NB_BELOW_SAME, _NB_PASSED_BEHIND
    global _NB_OWN_INTERCEPT_CONE, _NB_POPCOUNT64
    global _NB_NOT_FILE_A, _NB_NOT_FILE_H
    global _NB_SPARSE_PASSED_AHEAD, _NB_SPARSE_PASSED_BEHIND
    global _NB_SPARSE_ABOVE_SAME, _NB_SPARSE_BELOW_SAME
    global _NB_SPARSE_MIRROR_IDX
    global _NB_HELPERS_READY
    if _NB_HELPERS_READY:
        return True
    if _njit is None or _np is None:
        return False
    try:
        import train as _train
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return False
    if not getattr(_train, "_HAS_NUMBA", False):
        return False
    try:
        _NB_U64 = _train._U64
        _NB_U64_0 = _train._U64_0
        _NB_U64_1 = _train._U64_1
        _NB_FULL = _NB_U64(0xFFFFFFFFFFFFFFFF)
        _NB_RANK_6 = _NB_U64(0xFF << 40)
        _NB_RANK_7 = _NB_U64(0xFF << 48)
        _NB_RANK_8 = _train._RANK_8
        _NB_TT_SIZE = _train._TT_SIZE
        _NB_GEN_ORDERED = _train._gen_ordered_nb
        _NB_APPLY_MOVE = _train._apply_move_nb
        _NB_HAS_LEGAL_MOVE = _train._has_legal_move_nb
        _NB_FILL_FEATURES = _train._fill_features_nb
        _NB_CANONICAL_EP = _train._canonical_ep_nb
        _NB_HAS_IMMEDIATE_WIN = _train._has_immediate_win_nb
        _NB_UNSTOPPABLE_WIN_PLIES = _train._unstoppable_win_plies_nb
        _NB_CHILD_WINDOW = _train._child_window_nb
        _NB_TT_KEY = _train._tt_key_nb
        _NB_ENCODE_MOVE = _train._encode_move_nb
        _NB_MLP2_PREDICT = _train._mlp_predict_buf_nb
        _NB_MSB64 = _train._msb64
        _NB_MIX64 = _train._mix64_nb
        _NB_FLIP64 = _train._flip64
        _NB_ABOVE_SAME = _np.array(_ABOVE_SAME_FILE_T, dtype=_np.uint64)
        _NB_BELOW_SAME = _np.array(_BELOW_SAME_FILE_T, dtype=_np.uint64)
        _NB_PASSED_BEHIND = _np.array(_PASSED_BEHIND, dtype=_np.uint64)
        _NB_OWN_INTERCEPT_CONE = _np.array(
            _OWN_INTERCEPT_CONE, dtype=_np.uint64
        )
        _NB_POPCOUNT64 = _train._popcount64
        _NB_NOT_FILE_A = _train._U64(pr.NOT_FILE_A)
        _NB_NOT_FILE_H = _train._U64(pr.NOT_FILE_H)
        _NB_SPARSE_PASSED_AHEAD = _np.array(
            _PASSED_AHEAD, dtype=_np.uint64
        )
        _NB_SPARSE_PASSED_BEHIND = _np.array(
            _PASSED_BEHIND, dtype=_np.uint64
        )
        _NB_SPARSE_ABOVE_SAME = _np.array(
            _ABOVE_SAME_FILE_T, dtype=_np.uint64
        )
        _NB_SPARSE_BELOW_SAME = _np.array(
            _BELOW_SAME_FILE_T, dtype=_np.uint64
        )
        _NB_SPARSE_MIRROR_IDX = _np.array(
            SPARSE_MIRROR_INDEX, dtype=_np.int32
        )
    except AttributeError:
        traceback.print_exc(file=sys.stderr)
        return False
    _NB_HELPERS_READY = True
    return True


if _njit is not None:
    _NB_EXACT_FLAG_EMPTY = _np.int8(0)
    _NB_EXACT_FLAG_LOSS = _np.int8(1)
    _NB_EXACT_FLAG_WIN = _np.int8(2)
    _NB_EXACT_FLAG_DRAW = _np.int8(3)
    _NB_INF_PN = _np.int32(_NB_DFPN_INF)

    @_njit(fastmath=True, cache=True)
    def _NB_MLP1_PREDICT(feats, W_h, b_h, W_o, b_o):
        h_dim = W_h.shape[0]
        in_dim = W_h.shape[1]
        logit = b_o
        for j in range(h_dim):
            total = b_h[j]
            for i in range(in_dim):
                total += W_h[j, i] * feats[i]
            logit += W_o[j] * math.tanh(total)
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_val = math.exp(logit)
        return exp_val / (1.0 + exp_val)

    @_njit(inline="always", fastmath=True, cache=True)
    def _NB_MLP1_PREDICT_FAST(feats, W_hT, b_h, W_o, b_o, acc):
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
        exp_val = math.exp(logit)
        return exp_val / (1.0 + exp_val)

    @_njit(inline="always", fastmath=True, cache=True)
    def _NB_ACC_INIT(us, them, W_hT_f32, b_h_f32, acc_us_0, acc_opp_0):
        h_dim = b_h_f32.shape[0]
        for j in range(h_dim):
            acc_us_0[j] = b_h_f32[j]
            acc_opp_0[j] = b_h_f32[j]
        bits = us & _NB_U64(0x00FFFFFFFFFFFF00)
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            r_us = sq - 8
            r_opp = (sq ^ 56) + 40
            for j in range(h_dim):
                acc_us_0[j] += W_hT_f32[r_us, j]
                acc_opp_0[j] += W_hT_f32[r_opp, j]
        bits = them & _NB_U64(0x00FFFFFFFFFFFF00)
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            r_us = sq + 40
            r_opp = (sq ^ 56) - 8
            for j in range(h_dim):
                acc_us_0[j] += W_hT_f32[r_us, j]
                acc_opp_0[j] += W_hT_f32[r_opp, j]

    @_njit(inline="always", fastmath=True, cache=True)
    def _NB_ACC_UPDATE(
        sp, from_bit, to_bit, flags, W_hT_f32, acc_us, acc_opp
    ):
        h_dim = acc_us.shape[1]
        fsq = _NB_MSB64(from_bit)
        tsq = _NB_MSB64(to_bit)
        # Child's us = parent's opp; parent's moving us pawn is in child's them slice.
        # Child's opp = parent's us; parent's moving us pawn stays in child's opp(us) slice.
        fu = fsq - 8
        tu = tsq - 8
        ft = (fsq ^ 56) + 40
        tt = (tsq ^ 56) + 40
        sp1 = sp + 1
        if flags & _NB_U64(5):
            cap_sq = tsq - 8 if (flags & _NB_U64(4)) else tsq
            cu = (cap_sq ^ 56) - 8
            ct = cap_sq + 40
            if to_bit & _NB_RANK_8:
                for j in range(h_dim):
                    acc_us[sp1, j] = (
                        acc_opp[sp, j] - W_hT_f32[ft, j] - W_hT_f32[cu, j]
                    )
                    acc_opp[sp1, j] = (
                        acc_us[sp, j] - W_hT_f32[fu, j] - W_hT_f32[ct, j]
                    )
            else:
                for j in range(h_dim):
                    acc_us[sp1, j] = (
                        acc_opp[sp, j]
                        - W_hT_f32[ft, j]
                        + W_hT_f32[tt, j]
                        - W_hT_f32[cu, j]
                    )
                    acc_opp[sp1, j] = (
                        acc_us[sp, j]
                        - W_hT_f32[fu, j]
                        + W_hT_f32[tu, j]
                        - W_hT_f32[ct, j]
                    )
        else:
            if to_bit & _NB_RANK_8:
                for j in range(h_dim):
                    acc_us[sp1, j] = acc_opp[sp, j] - W_hT_f32[ft, j]
                    acc_opp[sp1, j] = acc_us[sp, j] - W_hT_f32[fu, j]
            else:
                for j in range(h_dim):
                    acc_us[sp1, j] = (
                        acc_opp[sp, j] - W_hT_f32[ft, j] + W_hT_f32[tt, j]
                    )
                    acc_opp[sp1, j] = (
                        acc_us[sp, j] - W_hT_f32[fu, j] + W_hT_f32[tu, j]
                    )

    @_njit(inline="always", fastmath=True, cache=True)
    def _NB_HYBRID_SCRELU_FROM_ACC(
        acc_row, feats, W_hT_f32, W_o_f32, b_o, scratch_acc_f32
    ):
        h_dim = scratch_acc_f32.shape[0]
        z = _np.float32(0.0)
        one = _np.float32(1.0)
        for j in range(h_dim):
            scratch_acc_f32[j] = acc_row[j]
        for i in range(84):
            fi = feats[i]
            if fi != 0.0:
                fi32 = _np.float32(fi)
                row = 96 + i
                for j in range(h_dim):
                    scratch_acc_f32[j] += fi32 * W_hT_f32[row, j]
        logit = _np.float32(b_o)
        for j in range(h_dim):
            x = min(max(scratch_acc_f32[j], z), one)
            logit += W_o_f32[j] * (x * x)
        logit64 = float(logit)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(inline="always", fastmath=True, cache=True)
    def _NB_HYBRID_SCRELU_FROM_ACC_FAST(
        acc_row,
        feats,
        W_v4_f32,
        W_o_f32,
        b_o_f32,
        scratch_acc_f32,
        nz_idx,
        nz_val,
    ):
        h_dim = scratch_acc_f32.shape[0]
        z = _np.float32(0.0)
        one = _np.float32(1.0)
        nnz = 0
        for i in range(84):
            fi = feats[i]
            if fi != 0.0:
                nz_idx[nnz] = i
                nz_val[nnz] = _np.float32(fi)
                nnz += 1
        for j in range(h_dim):
            scratch_acc_f32[j] = acc_row[j]
        t = 0
        while t + 7 < nnz:
            r0 = nz_idx[t]
            v0 = nz_val[t]
            r1 = nz_idx[t + 1]
            v1 = nz_val[t + 1]
            r2 = nz_idx[t + 2]
            v2 = nz_val[t + 2]
            r3 = nz_idx[t + 3]
            v3 = nz_val[t + 3]
            r4 = nz_idx[t + 4]
            v4 = nz_val[t + 4]
            r5 = nz_idx[t + 5]
            v5 = nz_val[t + 5]
            r6 = nz_idx[t + 6]
            v6 = nz_val[t + 6]
            r7 = nz_idx[t + 7]
            v7 = nz_val[t + 7]
            for j in range(h_dim):
                scratch_acc_f32[j] += (
                    (v0 * W_v4_f32[r0, j] + v1 * W_v4_f32[r1, j])
                    + (v2 * W_v4_f32[r2, j] + v3 * W_v4_f32[r3, j])
                ) + (
                    (v4 * W_v4_f32[r4, j] + v5 * W_v4_f32[r5, j])
                    + (v6 * W_v4_f32[r6, j] + v7 * W_v4_f32[r7, j])
                )
            t += 8
        while t < nnz:
            r0 = nz_idx[t]
            v0 = nz_val[t]
            for j in range(h_dim):
                scratch_acc_f32[j] += v0 * W_v4_f32[r0, j]
            t += 1
        logit = b_o_f32
        for j in range(h_dim):
            x = min(max(scratch_acc_f32[j], z), one)
            logit += W_o_f32[j] * (x * x)
        logit64 = float(logit)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(cache=True)
    def _NB_SPARSE_ACTIVE_IMPL(us, them, out_idx, include_board):
        """Fill ``out_idx`` with active sparse feature ids and return count."""
        nnz = 0
        occ = us | them
        own_att = (
            ((us & _NB_NOT_FILE_H) << _NB_U64(9))
            | ((us & _NB_NOT_FILE_A) << _NB_U64(7))
        )
        opp_att = (
            ((them & _NB_NOT_FILE_A) >> _NB_U64(9))
            | ((them & _NB_NOT_FILE_H) >> _NB_U64(7))
        )
        own_race = 7
        opp_race = 7
        own_passed_race = 7
        opp_passed_race = 7
        bits = us & _NB_U64(0x00FFFFFFFFFFFF00)
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            rel = sq - 8
            if include_board:
                out_idx[nnz] = rel
                nnz += 1
            passed = (them & _NB_SPARSE_PASSED_AHEAD[sq]) == _NB_U64_0
            if passed:
                out_idx[nnz] = SPARSE_PASSED_OFFSET + rel
                nnz += 1
            if (occ & _NB_SPARSE_ABOVE_SAME[sq]) == _NB_U64_0:
                rank = sq >> 3
                dist = 7 - rank - (1 if rank == 1 else 0)
                if dist < own_race:
                    own_race = dist
                if passed and dist < own_passed_race:
                    own_passed_race = dist
        bits = them & _NB_U64(0x00FFFFFFFFFFFF00)
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            rel = sq - 8
            if include_board:
                out_idx[nnz] = SPARSE_BOARD_OFFSET + 48 + rel
                nnz += 1
            passed = (us & _NB_SPARSE_PASSED_BEHIND[sq]) == _NB_U64_0
            if passed:
                out_idx[nnz] = SPARSE_PASSED_OFFSET + 48 + rel
                nnz += 1
            if (occ & _NB_SPARSE_BELOW_SAME[sq]) == _NB_U64_0:
                rank = sq >> 3
                dist = rank - (1 if rank == 6 else 0)
                if dist < opp_race:
                    opp_race = dist
                if passed and dist < opp_passed_race:
                    opp_passed_race = dist

        diff = int(_NB_POPCOUNT64(us)) - int(_NB_POPCOUNT64(them))
        material = diff + 7
        if material < 0:
            material = 0
        elif material > 14:
            material = 14
        out_idx[nnz] = SPARSE_MATERIAL_OFFSET + material
        nnz += 1

        own_blocked = int(_NB_POPCOUNT64(us & (occ >> _NB_U64(8))))
        opp_blocked = int(
            _NB_POPCOUNT64(them & ((occ << _NB_U64(8)) & _NB_FULL))
        )
        own_capturable = opp_att & us
        opp_capturable = own_att & them
        own_cap_count = int(_NB_POPCOUNT64(own_capturable))
        opp_cap_count = int(_NB_POPCOUNT64(opp_capturable))
        own_hang_count = int(
            _NB_POPCOUNT64(own_capturable & ~own_att)
        )
        opp_hang_count = int(
            _NB_POPCOUNT64(opp_capturable & ~opp_att)
        )
        if own_blocked > 7:
            own_blocked = 7
        if opp_blocked > 7:
            opp_blocked = 7
        if own_cap_count > 7:
            own_cap_count = 7
        if opp_cap_count > 7:
            opp_cap_count = 7
        if own_hang_count > 7:
            own_hang_count = 7
        if opp_hang_count > 7:
            opp_hang_count = 7
        tac_base = SPARSE_TACTICAL_OFFSET
        out_idx[nnz] = tac_base + own_blocked
        nnz += 1
        out_idx[nnz] = tac_base + 8 + opp_blocked
        nnz += 1
        out_idx[nnz] = tac_base + 16 + own_cap_count
        nnz += 1
        out_idx[nnz] = tac_base + 24 + opp_cap_count
        nnz += 1
        out_idx[nnz] = tac_base + 32 + own_hang_count
        nnz += 1
        out_idx[nnz] = tac_base + 40 + opp_hang_count
        nnz += 1

        race_diff = opp_race - own_race + 7
        if race_diff < 0:
            race_diff = 0
        elif race_diff > 14:
            race_diff = 14
        passed_race_diff = opp_passed_race - own_passed_race + 7
        if passed_race_diff < 0:
            passed_race_diff = 0
        elif passed_race_diff > 14:
            passed_race_diff = 14
        race_base = SPARSE_RACE_OFFSET
        out_idx[nnz] = race_base + own_race
        nnz += 1
        out_idx[nnz] = race_base + 8 + opp_race
        nnz += 1
        out_idx[nnz] = race_base + 16 + race_diff
        nnz += 1
        out_idx[nnz] = race_base + 31 + own_passed_race
        nnz += 1
        out_idx[nnz] = race_base + 39 + opp_passed_race
        nnz += 1
        out_idx[nnz] = race_base + 47 + passed_race_diff
        nnz += 1

        # Bitboard-masked pair608 extraction avoids nested rank*file scanning.
        mid = occ & _NB_U64(0x00FFFFFFFFFFFF00)
        pair = SPARSE_PAIR_OFFSET
        m_h = mid & ((mid & _NB_NOT_FILE_A) >> _NB_U64(1))
        while m_h:
            bit = m_h & (_NB_U64_0 - m_h)
            m_h ^= bit
            sq = _NB_MSB64(bit)
            rank = (sq >> 3) - 1
            file = sq & 7
            a = int((them >> _NB_U64(sq)) & _NB_U64(1))
            b = int((them >> _NB_U64(sq + 1)) & _NB_U64(1))
            out_idx[nnz] = pair + (file * 6 + rank) * 4 + a * 2 + b
            nnz += 1
        m_v = mid & (mid >> _NB_U64(8)) & _NB_U64(0x0000FFFFFFFFFF00)
        while m_v:
            bit = m_v & (_NB_U64_0 - m_v)
            m_v ^= bit
            sq = _NB_MSB64(bit)
            rank = (sq >> 3) - 1
            file = sq & 7
            a = int((them >> _NB_U64(sq)) & _NB_U64(1))
            b = int((them >> _NB_U64(sq + 8)) & _NB_U64(1))
            out_idx[nnz] = pair + 168 + (file * 5 + rank) * 4 + a * 2 + b
            nnz += 1
        m_ur = (
            mid
            & ((mid & _NB_NOT_FILE_A) >> _NB_U64(9))
            & _NB_U64(0x0000FFFFFFFFFF00)
        )
        while m_ur:
            bit = m_ur & (_NB_U64_0 - m_ur)
            m_ur ^= bit
            sq = _NB_MSB64(bit)
            rank = (sq >> 3) - 1
            file = sq & 7
            a = int((them >> _NB_U64(sq)) & _NB_U64(1))
            b = int((them >> _NB_U64(sq + 9)) & _NB_U64(1))
            out_idx[nnz] = pair + 328 + (file * 5 + rank) * 4 + a * 2 + b
            nnz += 1
        m_ul = (
            (mid & _NB_NOT_FILE_A)
            & ((mid & _NB_NOT_FILE_H) >> _NB_U64(7))
            & _NB_U64(0x0000FFFFFFFFFF00)
        )
        while m_ul:
            bit = m_ul & (_NB_U64_0 - m_ul)
            m_ul ^= bit
            sq = _NB_MSB64(bit)
            rank = (sq >> 3) - 1
            file = (sq & 7) - 1
            a = int((them >> _NB_U64(sq)) & _NB_U64(1))
            b = int((them >> _NB_U64(sq + 7)) & _NB_U64(1))
            out_idx[nnz] = pair + 468 + (file * 5 + rank) * 4 + a * 2 + b
            nnz += 1
        return nnz

    @_njit(cache=True)
    def _NB_SPARSE_ACTIVE_INDICES(us, them, out_idx):
        return _NB_SPARSE_ACTIVE_IMPL(us, them, out_idx, True)

    @_njit(cache=True)
    def _NB_SPARSE_EXTRA_INDICES(us, them, out_idx):
        return _NB_SPARSE_ACTIVE_IMPL(us, them, out_idx, False)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU_INC(
        us,
        them,
        W_sparse_f32,
        W_sparse_mirror_f32,
        Wo_sparse_f32,
        bo_sparse_f32,
        active_idx,
        board_u,
        board_v,
        acc_u,
        acc_v,
    ):
        """Evaluate sparse model with incremental board accumulators."""
        p = W_sparse_f32.shape[1]
        z = _np.float32(0.0)
        one = _np.float32(1.0)
        for j in range(p):
            acc_u[j] = board_u[j]
            acc_v[j] = board_v[j]
        nnz = _NB_SPARSE_EXTRA_INDICES(us, them, active_idx)
        for t in range(nnz):
            r = active_idx[t]
            for j in range(p):
                acc_u[j] += W_sparse_f32[r, j]
                acc_v[j] += W_sparse_mirror_f32[r, j]
        pawns = int(
            _NB_POPCOUNT64((us | them) & _NB_U64(0x00FFFFFFFFFFFF00))
        )
        if pawns <= 8:
            bucket = 0
        elif pawns <= 10:
            bucket = 1
        elif pawns <= 12:
            bucket = 2
        else:
            bucket = 3
        logit = bo_sparse_f32[bucket]
        for j in range(p):
            xu = min(max(acc_u[j], z), one)
            xv = min(max(acc_v[j], z), one)
            logit += Wo_sparse_f32[bucket, j] * (xu * xu + xv * xv)
        logit64 = float(logit)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU_INC_PACKED_I16(
        us,
        them,
        W_pair_i16,
        Wo_pair_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_uv_i16,
    ):
        """Packed int16-accumulator sparse leaf with 4-row unrolling."""
        half = board_u.shape[0]
        p2 = half * 2
        qa16 = _np.int16(sparse_qa)
        zero16 = _np.int16(0)
        for j in range(half):
            acc_uv_i16[j] = _np.int16(board_u[j])
            acc_uv_i16[half + j] = _np.int16(board_v[j])
        nnz = _NB_SPARSE_EXTRA_INDICES(us, them, active_idx)
        t = 0
        while t + 3 < nnz:
            r0 = active_idx[t]
            r1 = active_idx[t + 1]
            r2 = active_idx[t + 2]
            r3 = active_idx[t + 3]
            for j in range(p2):
                acc_uv_i16[j] = acc_uv_i16[j] + (
                    (W_pair_i16[r0, j] + W_pair_i16[r1, j])
                    + (W_pair_i16[r2, j] + W_pair_i16[r3, j])
                )
            t += 4
        while t < nnz:
            r = active_idx[t]
            for j in range(p2):
                acc_uv_i16[j] = acc_uv_i16[j] + W_pair_i16[r, j]
            t += 1
        pawns = int(
            _NB_POPCOUNT64((us | them) & _NB_U64(0x00FFFFFFFFFFFF00))
        )
        if pawns <= 8:
            bucket = 0
        elif pawns <= 10:
            bucket = 1
        elif pawns <= 12:
            bucket = 2
        else:
            bucket = 3
        total = _np.int64(0)
        for j in range(p2):
            x = acc_uv_i16[j]
            if x < zero16:
                x = zero16
            elif x > qa16:
                x = qa16
            xi = _np.int32(x)
            total += _np.int64(_np.int32(Wo_pair_i16[bucket, j]) * (xi * xi))
        logit64 = float(bo_f32[bucket]) + float(total) * float(sparse_scale)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU_INC_PACKED_I32(
        us,
        them,
        W_pair_i16,
        Wo_pair_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_uv_i32,
    ):
        """Packed int32-accumulator sparse leaf fallback with 4-row unroll."""
        half = board_u.shape[0]
        p2 = half * 2
        qa = _np.int32(sparse_qa)
        zero = _np.int32(0)
        for j in range(half):
            acc_uv_i32[j] = _np.int32(board_u[j])
            acc_uv_i32[half + j] = _np.int32(board_v[j])
        nnz = _NB_SPARSE_EXTRA_INDICES(us, them, active_idx)
        t = 0
        while t + 3 < nnz:
            r0 = active_idx[t]
            r1 = active_idx[t + 1]
            r2 = active_idx[t + 2]
            r3 = active_idx[t + 3]
            for j in range(p2):
                acc_uv_i32[j] += (
                    (_np.int32(W_pair_i16[r0, j]) + _np.int32(W_pair_i16[r1, j]))
                    + (_np.int32(W_pair_i16[r2, j]) + _np.int32(W_pair_i16[r3, j]))
                )
            t += 4
        while t < nnz:
            r = active_idx[t]
            for j in range(p2):
                acc_uv_i32[j] += _np.int32(W_pair_i16[r, j])
            t += 1
        pawns = int(
            _NB_POPCOUNT64((us | them) & _NB_U64(0x00FFFFFFFFFFFF00))
        )
        if pawns <= 8:
            bucket = 0
        elif pawns <= 10:
            bucket = 1
        elif pawns <= 12:
            bucket = 2
        else:
            bucket = 3
        total = _np.int64(0)
        for j in range(p2):
            x = acc_uv_i32[j]
            if x < zero:
                x = zero
            elif x > qa:
                x = qa
            total += _np.int64(_np.int32(Wo_pair_i16[bucket, j]) * (x * x))
        logit64 = float(bo_f32[bucket]) + float(total) * float(sparse_scale)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_APPEND_FILEREL64(us, them, out_idx, nnz):
        """Append 8 mutually exclusive per-file relation ids (925..988)."""
        # Gather ranks 2..7 of file 0 (bits 8,16,24,32,40,48) into bits 0..5.
        file_a = _NB_U64(0x0001010101010100)
        col_magic = _NB_U64(0x0004081020408000)
        for file in range(8):
            uf = (us >> _NB_U64(file)) & file_a
            tf = (them >> _NB_U64(file)) & file_a
            if uf == _NB_U64_0 and tf == _NB_U64_0:
                st = 0
            elif tf == _NB_U64_0:
                st = 1
            elif uf == _NB_U64_0:
                st = 2
            elif (uf & (tf >> _NB_U64(8))) != _NB_U64_0:
                st = 6
            elif (uf & (uf - _NB_U64(1))) != _NB_U64_0:
                st = 7
            else:
                u_col = int((uf * col_magic) >> _NB_U64(58))
                t_col = int((tf * col_magic) >> _NB_U64(58))
                # u_col has exactly one bit set; find its index 0..5 (up).
                up = 0
                if u_col >= 8:
                    u_col >>= 3
                    up = 3
                if u_col >= 4:
                    up += 2
                elif u_col >= 2:
                    up += 1
                # t_col is nonzero; find lowest set bit 0..5 (tp = 5 - lsb).
                lsb = t_col & -t_col
                lo = 0
                if lsb >= 8:
                    lsb >>= 3
                    lo = 3
                if lsb >= 4:
                    lo += 2
                elif lsb >= 2:
                    lo += 1
                tp = 5 - lo
                if up > tp:
                    st = 3
                elif up == tp:
                    st = 4
                else:
                    st = 5
            out_idx[nnz] = SPARSE_FILEREL_OFFSET + file * 8 + st
            nnz += 1
        return nnz

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_V6_PAIRWISE_INC_PACKED_I16(
        us,
        them,
        W_pair_i16,
        Wo_pair_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_uv_i16,
    ):
        """Packed int16-accumulator sparse-v6 Pairwise-SCReLU leaf eval."""
        half = board_u.shape[0]
        p2 = half * 2
        pdim = half // 2
        qa16 = _np.int16(sparse_qa)
        zero16 = _np.int16(0)
        for j in range(half):
            acc_uv_i16[j] = _np.int16(board_u[j])
            acc_uv_i16[half + j] = _np.int16(board_v[j])
        nnz = _NB_SPARSE_EXTRA_INDICES(us, them, active_idx)
        nnz = _NB_APPEND_FILEREL64(us, them, active_idx, nnz)
        t = 0
        while t + 3 < nnz:
            r0 = active_idx[t]
            r1 = active_idx[t + 1]
            r2 = active_idx[t + 2]
            r3 = active_idx[t + 3]
            for j in range(p2):
                acc_uv_i16[j] = acc_uv_i16[j] + (
                    (W_pair_i16[r0, j] + W_pair_i16[r1, j])
                    + (W_pair_i16[r2, j] + W_pair_i16[r3, j])
                )
            t += 4
        while t < nnz:
            r = active_idx[t]
            for j in range(p2):
                acc_uv_i16[j] = acc_uv_i16[j] + W_pair_i16[r, j]
            t += 1
        total = _np.int64(0)
        for j in range(pdim):
            j2 = j + pdim
            u0 = acc_uv_i16[j]
            if u0 < zero16:
                u0 = zero16
            elif u0 > qa16:
                u0 = qa16
            u1 = acc_uv_i16[j2]
            if u1 < zero16:
                u1 = zero16
            elif u1 > qa16:
                u1 = qa16
            v0 = acc_uv_i16[half + j]
            if v0 < zero16:
                v0 = zero16
            elif v0 > qa16:
                v0 = qa16
            v1 = acc_uv_i16[half + j2]
            if v1 < zero16:
                v1 = zero16
            elif v1 > qa16:
                v1 = qa16
            iu0 = _np.int64(u0)
            iu1 = _np.int64(u1)
            iv0 = _np.int64(v0)
            iv1 = _np.int64(v1)
            total += _np.int64(Wo_pair_i16[0, j]) * (iu0 * iu1 + iv0 * iv1)
        logit64 = float(bo_f32[0]) + float(total) * float(sparse_scale)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_V6_PAIRWISE_INC_PACKED_I32(
        us,
        them,
        W_pair_i16,
        Wo_pair_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_uv_i32,
    ):
        """Packed int32-accumulator sparse-v6 Pairwise-SCReLU fallback."""
        half = board_u.shape[0]
        p2 = half * 2
        pdim = half // 2
        qa = _np.int32(sparse_qa)
        zero = _np.int32(0)
        for j in range(half):
            acc_uv_i32[j] = _np.int32(board_u[j])
            acc_uv_i32[half + j] = _np.int32(board_v[j])
        nnz = _NB_SPARSE_EXTRA_INDICES(us, them, active_idx)
        nnz = _NB_APPEND_FILEREL64(us, them, active_idx, nnz)
        t = 0
        while t + 3 < nnz:
            r0 = active_idx[t]
            r1 = active_idx[t + 1]
            r2 = active_idx[t + 2]
            r3 = active_idx[t + 3]
            for j in range(p2):
                acc_uv_i32[j] += (
                    (_np.int32(W_pair_i16[r0, j]) + _np.int32(W_pair_i16[r1, j]))
                    + (_np.int32(W_pair_i16[r2, j]) + _np.int32(W_pair_i16[r3, j]))
                )
            t += 4
        while t < nnz:
            r = active_idx[t]
            for j in range(p2):
                acc_uv_i32[j] += _np.int32(W_pair_i16[r, j])
            t += 1
        total = _np.int64(0)
        for j in range(pdim):
            j2 = j + pdim
            u0 = acc_uv_i32[j]
            if u0 < zero:
                u0 = zero
            elif u0 > qa:
                u0 = qa
            u1 = acc_uv_i32[j2]
            if u1 < zero:
                u1 = zero
            elif u1 > qa:
                u1 = qa
            v0 = acc_uv_i32[half + j]
            if v0 < zero:
                v0 = zero
            elif v0 > qa:
                v0 = qa
            v1 = acc_uv_i32[half + j2]
            if v1 < zero:
                v1 = zero
            elif v1 > qa:
                v1 = qa
            total += _np.int64(Wo_pair_i16[0, j]) * (
                _np.int64(u0) * _np.int64(u1) + _np.int64(v0) * _np.int64(v1)
            )
        logit64 = float(bo_f32[0]) + float(total) * float(sparse_scale)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_V6_PAIRWISE_INC_PACKED(
        us,
        them,
        W_pair_i16,
        Wo_pair_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_uv_i16,
        acc_uv_i32,
        use_i16_acc,
    ):
        """Dispatch packed sparse-v6 leaf eval to guarded int16 or int32."""
        if use_i16_acc:
            return _NB_SPARSE_V6_PAIRWISE_INC_PACKED_I16(
                us, them, W_pair_i16, Wo_pair_i16, bo_f32,
                sparse_qa, sparse_scale, active_idx,
                board_u, board_v, acc_uv_i16,
            )
        return _NB_SPARSE_V6_PAIRWISE_INC_PACKED_I32(
            us, them, W_pair_i16, Wo_pair_i16, bo_f32,
            sparse_qa, sparse_scale, active_idx,
            board_u, board_v, acc_uv_i32,
        )

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU_INC_PACKED(
        us,
        them,
        W_pair_i16,
        Wo_pair_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_uv_i16,
        acc_uv_i32,
        use_i16_acc,
    ):
        """Dispatch packed sparse leaf eval to the guarded int16 or int32 path."""
        if use_i16_acc:
            return _NB_SPARSE_SCRELU_INC_PACKED_I16(
                us, them, W_pair_i16, Wo_pair_i16, bo_f32,
                sparse_qa, sparse_scale, active_idx,
                board_u, board_v, acc_uv_i16,
            )
        return _NB_SPARSE_SCRELU_INC_PACKED_I32(
            us, them, W_pair_i16, Wo_pair_i16, bo_f32,
            sparse_qa, sparse_scale, active_idx,
            board_u, board_v, acc_uv_i32,
        )

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU_INC_Q16(
        us,
        them,
        W_i16,
        W_mirror_i16,
        Wo_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        active_idx,
        board_u,
        board_v,
        acc_u_i32,
        acc_v_i32,
    ):
        """Quantized int16 sparse leaf with incremental board accumulators."""
        p = W_i16.shape[1]
        qa = _np.int32(sparse_qa)
        for j in range(p):
            acc_u_i32[j] = _np.int32(board_u[j])
            acc_v_i32[j] = _np.int32(board_v[j])
        nnz = _NB_SPARSE_EXTRA_INDICES(us, them, active_idx)
        for t in range(nnz):
            r = active_idx[t]
            for j in range(p):
                acc_u_i32[j] += _np.int32(W_i16[r, j])
                acc_v_i32[j] += _np.int32(W_mirror_i16[r, j])
        pawns = int(
            _NB_POPCOUNT64((us | them) & _NB_U64(0x00FFFFFFFFFFFF00))
        )
        if pawns <= 8:
            bucket = 0
        elif pawns <= 10:
            bucket = 1
        elif pawns <= 12:
            bucket = 2
        else:
            bucket = 3
        total = _np.int64(0)
        for j in range(p):
            xu = acc_u_i32[j]
            if xu < 0:
                xu = _np.int32(0)
            elif xu > qa:
                xu = qa
            xv = acc_v_i32[j]
            if xv < 0:
                xv = _np.int32(0)
            elif xv > qa:
                xv = qa
            total += _np.int64(Wo_i16[bucket, j]) * (
                _np.int64(xu) * _np.int64(xu)
                + _np.int64(xv) * _np.int64(xv)
            )
        logit64 = float(bo_f32[bucket]) + float(total) * float(sparse_scale)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU_Q16(
        us,
        them,
        W_i16,
        b_i16,
        Wo_i16,
        bo_f32,
        sparse_qa,
        sparse_scale,
        sparse_mirror_idx,
        active_idx,
        acc_u_i32,
        acc_v_i32,
    ):
        """Full quantized int16 sparse leaf evaluation (from scratch)."""
        p = W_i16.shape[1]
        qa = _np.int32(sparse_qa)
        for j in range(p):
            acc_u_i32[j] = _np.int32(b_i16[j])
            acc_v_i32[j] = _np.int32(b_i16[j])
        nnz = _NB_SPARSE_ACTIVE_INDICES(us, them, active_idx)
        for t in range(nnz):
            r = active_idx[t]
            rm = sparse_mirror_idx[r]
            for j in range(p):
                acc_u_i32[j] += _np.int32(W_i16[r, j])
                acc_v_i32[j] += _np.int32(W_i16[rm, j])
        pawns = int(
            _NB_POPCOUNT64((us | them) & _NB_U64(0x00FFFFFFFFFFFF00))
        )
        if pawns <= 8:
            bucket = 0
        elif pawns <= 10:
            bucket = 1
        elif pawns <= 12:
            bucket = 2
        else:
            bucket = 3
        total = _np.int64(0)
        for j in range(p):
            xu = acc_u_i32[j]
            if xu < 0:
                xu = _np.int32(0)
            elif xu > qa:
                xu = qa
            xv = acc_v_i32[j]
            if xv < 0:
                xv = _np.int32(0)
            elif xv > qa:
                xv = qa
            total += _np.int64(Wo_i16[bucket, j]) * (
                _np.int64(xu) * _np.int64(xu)
                + _np.int64(xv) * _np.int64(xv)
            )
        logit64 = float(bo_f32[bucket]) + float(total) * float(sparse_scale)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(fastmath=True, cache=True)
    def _NB_SPARSE_SCRELU(
        us,
        them,
        W_sparse_f32,
        b_sparse_f32,
        Wo_sparse_f32,
        bo_sparse_f32,
        sparse_mirror_idx,
        active_idx,
        acc_u,
        acc_v,
    ):
        """Evaluate the sparse-only symmetric SCReLU model at a position."""
        p = b_sparse_f32.shape[0]
        z = _np.float32(0.0)
        one = _np.float32(1.0)
        for j in range(p):
            acc_u[j] = b_sparse_f32[j]
            acc_v[j] = b_sparse_f32[j]
        nnz = _NB_SPARSE_ACTIVE_INDICES(us, them, active_idx)
        for t in range(nnz):
            r = active_idx[t]
            rm = sparse_mirror_idx[r]
            for j in range(p):
                acc_u[j] += W_sparse_f32[r, j]
                acc_v[j] += W_sparse_f32[rm, j]
        pawns = int(
            _NB_POPCOUNT64((us | them) & _NB_U64(0x00FFFFFFFFFFFF00))
        )
        if pawns <= 8:
            bucket = 0
        elif pawns <= 10:
            bucket = 1
        elif pawns <= 12:
            bucket = 2
        else:
            bucket = 3
        logit = bo_sparse_f32[bucket]
        for j in range(p):
            xu = min(max(acc_u[j], z), one)
            xv = min(max(acc_v[j], z), one)
            logit += Wo_sparse_f32[bucket, j] * (xu * xu + xv * xv)
        logit64 = float(logit)
        if logit64 >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit64))
        exp_val = math.exp(logit64)
        return exp_val / (1.0 + exp_val)

    @_njit(inline="always", fastmath=True, cache=True)
    def _NB_HYBRID_SCRELU_PREDICT(
        us, them, feats, W_hT_f32, b_h_f32, W_o_f32, b_o, acc_f32
    ):
        h_dim = b_h_f32.shape[0]
        for j in range(h_dim):
            acc_f32[j] = b_h_f32[j]
        bits = us & _NB_U64(0x00FFFFFFFFFFFF00)
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            idx = _NB_MSB64(bit) - 8
            for j in range(h_dim):
                acc_f32[j] += W_hT_f32[idx, j]
        bits = them & _NB_U64(0x00FFFFFFFFFFFF00)
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            idx = _NB_MSB64(bit) + 40
            for j in range(h_dim):
                acc_f32[j] += W_hT_f32[idx, j]
        for i in range(84):
            fi = feats[i]
            if fi != 0.0:
                fi32 = _np.float32(fi)
                row = 96 + i
                for j in range(h_dim):
                    acc_f32[j] += fi32 * W_hT_f32[row, j]
        logit = b_o
        for j in range(h_dim):
            x = acc_f32[j]
            if x > 0.0:
                if x > 1.0:
                    logit += W_o_f32[j]
                else:
                    logit += W_o_f32[j] * (x * x)
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_val = math.exp(logit)
        return exp_val / (1.0 + exp_val)

    @_njit(nogil=True, cache=True)
    def _NB_REMAINING_BOUND(us, them):
        total = _np.int64(0)
        bits = us
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            total += 7 - (sq >> 3)
        bits = them
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            total += sq >> 3
        return total

    @_njit(inline="always", nogil=True, cache=True)
    def _NB_STATE_HASH(us, them, ep):
        h = (
            us
            ^ (them * _NB_U64(0x9E3779B97F4A7C15))
            ^ (ep * _NB_U64(0xC2B2AE3D27D4EB4F))
        )
        return _NB_MIX64(h)

    @_njit(inline="always", nogil=True, cache=True)
    def _NB_STATE_HASH_NZ(us, them, ep):
        h = _NB_STATE_HASH(us, them, ep)
        return _NB_U64_1 if h == _NB_U64_0 else h

    @_njit(inline="always", cache=True)
    def _NB_SOUND_D2_WIN(us, them):
        """Return True iff ``us`` has a forced 3-ply rank-6 promotion win.

        Sound under the draw rule: single push leaves rank 7/8 clear, does not
        create EP, leaves opponent a legal move, and gives opponent no
        immediate promotion.
        """
        cand = us & _NB_RANK_6
        if cand == _NB_U64_0:
            return False
        empty = _NB_FULL ^ (us | them)
        clear = cand & (empty >> _NB_U64(8)) & (empty >> _NB_U64(16))
        while clear:
            bit = clear & (_NB_U64_0 - clear)
            clear ^= bit
            new_us = (us ^ bit) | (bit << _NB_U64(8))
            c_us = _NB_FLIP64(them)
            c_them = _NB_FLIP64(new_us)
            if _NB_HAS_LEGAL_MOVE(
                c_us, c_them, _NB_U64_0
            ) and not _NB_HAS_IMMEDIATE_WIN(c_us, c_them):
                return True
        return False

    @_njit(inline="always", cache=True)
    def _NB_SOUND_MULTI_WIN_PLIES(us, them):
        """Return a sound upper bound on winning plies (``3`` is exact).

        For ``win_plies >= 5`` the returned count is an upper bound on plies
        to promotion, so ``0.5 * (1 + discount ** (win_plies - 1))`` is a
        sound lower bound on the discounted score.  Returns ``0`` when no
        stalemate-safe unstoppable win is proven under the draw rule.
        """
        if _NB_SOUND_D2_WIN(us, them):
            return _np.int64(3)
        occupied = us | them
        own_best = 99
        bits = us
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            if not (occupied & _NB_ABOVE_SAME[sq]) and not (
                them & _NB_OWN_INTERCEPT_CONE[sq]
            ):
                rank = sq >> 3
                dist = 7 - rank
                if rank == 1:
                    dist -= 1
                if dist < own_best:
                    own_best = dist
        if own_best == 99 or own_best <= 2:
            return _np.int64(0)
        opp_lb = 99
        bits = them
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            rank = sq >> 3
            dist = rank
            if rank == 6:
                dist -= 1
            if dist < opp_lb:
                opp_lb = dist
        if own_best > opp_lb:
            return _np.int64(0)
        bits = them
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            qsq = _NB_MSB64(bit)
            if not (occupied & _NB_BELOW_SAME[qsq]) and not (
                us & _NB_PASSED_BEHIND[qsq]
            ):
                return _np.int64(2 * own_best - 1)
        return _np.int64(0)

    @_njit(inline="always", cache=True)
    def _NB_FAST_UNSTOPPABLE_WIN(us, them, ep):
        """Bitboard-prefiltered stalemate-safe unstoppable win check."""
        occ = us | them
        blocked_below = occ >> _NB_U64(8)
        blocked_below |= blocked_below >> _NB_U64(8)
        blocked_below |= blocked_below >> _NB_U64(16)
        blocked_below |= blocked_below >> _NB_U64(32)
        free_file = us & ~blocked_below
        if free_file == _NB_U64_0:
            return False
        if _NB_SOUND_D2_WIN(us, them):
            return True
        own_best = 99
        bits = free_file
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            if not (them & _NB_OWN_INTERCEPT_CONE[sq]):
                rank = sq >> 3
                dist = 7 - rank
                if rank == 1:
                    dist -= 1
                if dist < own_best:
                    own_best = dist
        if own_best == 99:
            return False
        if own_best == 1:
            return True
        if own_best == 2:
            return False
        opp_lb = 99
        if them & _NB_U64(0x000000000000FF00):
            opp_lb = 1
        elif them & _NB_U64(0x0000000000FF0000):
            opp_lb = 2
        elif them & _NB_U64(0x00000000FF000000):
            opp_lb = 3
        elif them & _NB_U64(0x000000FF00000000):
            opp_lb = 4
        elif them & _NB_U64(0x00FF000000000000):
            opp_lb = 5
        elif them & _NB_U64(0x0000FF0000000000):
            opp_lb = 5
        if own_best > opp_lb:
            return False
        blocked_above = occ << _NB_U64(8)
        blocked_above |= blocked_above << _NB_U64(8)
        blocked_above |= blocked_above << _NB_U64(16)
        blocked_above |= blocked_above << _NB_U64(32)
        opp_free = them & ~blocked_above
        while opp_free:
            bit = opp_free & (_NB_U64_0 - opp_free)
            opp_free ^= bit
            sq = _NB_MSB64(bit)
            rank = sq >> 3
            q_dist = rank
            if rank == 6:
                q_dist -= 1
            if q_dist >= own_best and not (us & _NB_PASSED_BEHIND[sq]):
                return True
        return False

    @_njit(inline="always", cache=True)
    def _NB_FAST_UNSTOPPABLE_MOVE(us, them, ep):
        """Return encoded move code for a proven stalemate-safe win."""
        if _NB_HAS_IMMEDIATE_WIN(us, them):
            rank7 = us & _NB_U64(0x00FF000000000000)
            empty = _NB_FULL ^ (us | them)
            left = ((rank7 & _NB_U64(0xFEFEFEFEFEFEFEFE)) << _NB_U64(7)) & them
            if left:
                tb = left & (_NB_U64_0 - left)
                return _NB_ENCODE_MOVE(tb >> _NB_U64(7), tb, _NB_U64(1))
            right = (
                (rank7 & _NB_U64(0x7F7F7F7F7F7F7F7F)) << _NB_U64(9)
            ) & them
            if right:
                tb = right & (_NB_U64_0 - right)
                return _NB_ENCODE_MOVE(tb >> _NB_U64(9), tb, _NB_U64(1))
            quiet = (rank7 << _NB_U64(8)) & empty
            if quiet:
                tb = quiet & (_NB_U64_0 - quiet)
                return _NB_ENCODE_MOVE(tb >> _NB_U64(8), tb, _NB_U64_0)
        cand = us & _NB_RANK_6
        if cand != _NB_U64_0:
            empty = _NB_FULL ^ (us | them)
            clear = cand & (empty >> _NB_U64(8)) & (empty >> _NB_U64(16))
            while clear:
                bit = clear & (_NB_U64_0 - clear)
                clear ^= bit
                new_us = (us ^ bit) | (bit << _NB_U64(8))
                c_us = _NB_FLIP64(them)
                c_them = _NB_FLIP64(new_us)
                if _NB_HAS_LEGAL_MOVE(
                    c_us, c_them, _NB_U64_0
                ) and not _NB_HAS_IMMEDIATE_WIN(c_us, c_them):
                    return _NB_ENCODE_MOVE(bit, bit << _NB_U64(8), _NB_U64_0)
        occupied = us | them
        own_best = 99
        best_sq = -1
        bits = us
        while bits:
            bit = bits & (_NB_U64_0 - bits)
            bits ^= bit
            sq = _NB_MSB64(bit)
            if not (occupied & _NB_ABOVE_SAME[sq]) and not (
                them & _NB_OWN_INTERCEPT_CONE[sq]
            ):
                rank = sq >> 3
                dist = 7 - rank
                if rank == 1:
                    dist -= 1
                if dist < own_best:
                    own_best = dist
                    best_sq = sq
        if best_sq < 0:
            return _np.int32(-1)
        rank = best_sq >> 3
        fb = _NB_U64_1 << _NB_U64(best_sq)
        if rank == 1:
            return _NB_ENCODE_MOVE(fb, _NB_U64_1 << _NB_U64(best_sq + 16), _NB_U64(2))
        return _NB_ENCODE_MOVE(fb, _NB_U64_1 << _NB_U64(best_sq + 8), _NB_U64_0)

    @_njit(inline="always", cache=True)
    def _NB_FAST_ORDER_MOVES(
        us, them, mbuf, num, killer0, killer1, history, scores
    ):
        """Order solver moves: passer > capture > EP > killer > history/race."""
        occ = us | them
        blocked_below = occ >> _NB_U64(8)
        blocked_below |= blocked_below >> _NB_U64(8)
        blocked_below |= blocked_below >> _NB_U64(16)
        blocked_below |= blocked_below >> _NB_U64(32)
        for k in range(num):
            fb = mbuf[k, 0]
            tb = mbuf[k, 1]
            fl = mbuf[k, 2]
            if tb & _NB_RANK_8:
                sc = _np.int32(1_000_000_000)
            else:
                to_sq = _NB_MSB64(tb)
                to_rank = to_sq >> 3
                free_ahead = (tb & ~blocked_below) != _NB_U64_0
                if free_ahead and not (them & _NB_OWN_INTERCEPT_CONE[to_sq]):
                    sc = _np.int32(300_000 + to_rank * 12000)
                    if fl & _NB_U64(5):
                        sc += _np.int32(150_000)
                elif fl & _NB_U64(1):
                    sc = _np.int32(200_000 + to_rank * 4000)
                elif fl & _NB_U64(4):
                    sc = _np.int32(190_000 + to_rank * 4000)
                else:
                    mc = _NB_ENCODE_MOVE(fb, tb, fl)
                    if mc == killer0:
                        sc = _np.int32(120_000)
                    elif mc == killer1:
                        sc = _np.int32(110_000)
                    else:
                        sc = history[_NB_MSB64(fb) * 64 + to_sq]
                        if free_ahead:
                            sc += _np.int32(20_000 + to_rank * 2500)
                        else:
                            sc += _np.int32(to_rank * 1000)
                        if fl & _NB_U64(2):
                            sc += _np.int32(4_000)
            scores[k] = sc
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

    @_njit(nogil=True, cache=True)
    def _NB_SOLVE_ITER(
        root_us,
        root_them,
        root_ep,
        tt_us,
        tt_them,
        tt_ep,
        tt_flag,
        tt_move,
        node_budget,
        control,
        moves_stack,
        scores_stack,
        killers,
        history,
        s_us,
        s_them,
        s_ep,
        s_idx,
        s_num,
        s_k,
        s_has_draw,
        s_best_move,
        s_first_move,
    ):
        """Iterative cached exact W/L/D solver.

        Returns ``(result, nodes_used, move_code)`` with ``1`` = win,
        ``0`` = draw, ``-1`` = loss, ``-2`` = budget exhausted or cancelled.
        """
        nodes = _np.int64(0)
        mask = _NB_U64(tt_us.shape[0] - 1)
        sp = 0
        s_us[0] = root_us
        s_them[0] = root_them
        s_ep[0] = _NB_CANONICAL_EP(root_ep, root_us)
        s_k[0] = -1
        ret_val = _np.int64(0)
        have_child = False

        while sp >= 0:
            if s_k[sp] == -1:
                if (nodes & 1023) == 0 and control[0] != 0.0:
                    return _np.int64(-2), nodes, _np.int32(-1)
                nodes += 1
                if nodes > node_budget:
                    return _np.int64(-2), nodes - 1, _np.int32(-1)
                us = s_us[sp]
                them = s_them[sp]
                ep = s_ep[sp]
                if us == _NB_U64_0 or not _NB_HAS_LEGAL_MOVE(us, them, ep):
                    ret_val = _np.int64(0)
                    if sp == 0:
                        return ret_val, nodes, _np.int32(-1)
                    sp -= 1
                    have_child = True
                    continue
                if _NB_HAS_IMMEDIATE_WIN(us, them) or _NB_FAST_UNSTOPPABLE_WIN(
                    us, them, ep
                ):
                    if sp == 0:
                        return (
                            _np.int64(1),
                            nodes,
                            _NB_FAST_UNSTOPPABLE_MOVE(us, them, ep),
                        )
                    ret_val = _np.int64(1)
                    sp -= 1
                    have_child = True
                    continue
                idx = _np.int64(_NB_STATE_HASH(us, them, ep) & mask)
                flag = tt_flag[idx]
                if (
                    flag != _NB_EXACT_FLAG_EMPTY
                    and tt_us[idx] == us
                    and tt_them[idx] == them
                    and tt_ep[idx] == ep
                ):
                    if flag == _NB_EXACT_FLAG_WIN:
                        ret_val = _np.int64(1)
                    elif flag == _NB_EXACT_FLAG_DRAW:
                        ret_val = _np.int64(0)
                    else:
                        ret_val = _np.int64(-1)
                    if sp == 0:
                        return ret_val, nodes, tt_move[idx]
                    sp -= 1
                    have_child = True
                    continue
                mbuf = moves_stack[sp]
                num = _NB_GEN_ORDERED(us, them, ep, mbuf)
                if num == 0:
                    tt_us[idx] = us
                    tt_them[idx] = them
                    tt_ep[idx] = ep
                    tt_flag[idx] = _NB_EXACT_FLAG_DRAW
                    tt_move[idx] = _np.int32(-1)
                    ret_val = _np.int64(0)
                    if sp == 0:
                        return ret_val, nodes, _np.int32(-1)
                    sp -= 1
                    have_child = True
                    continue
                if num > 1:
                    _NB_FAST_ORDER_MOVES(
                        us,
                        them,
                        mbuf,
                        num,
                        killers[sp, 0],
                        killers[sp, 1],
                        history,
                        scores_stack[sp],
                    )
                s_idx[sp] = idx
                s_num[sp] = num
                s_k[sp] = 0
                s_has_draw[sp] = _np.int8(0)
                s_best_move[sp] = _np.int32(-1)
                s_first_move[sp] = _NB_ENCODE_MOVE(
                    mbuf[0, 0], mbuf[0, 1], mbuf[0, 2]
                )
                have_child = False
            elif have_child:
                k_done = s_k[sp] - 1
                if ret_val == -1:
                    mbuf = moves_stack[sp]
                    fb = mbuf[k_done, 0]
                    tb = mbuf[k_done, 1]
                    fl = mbuf[k_done, 2]
                    win_mc = _NB_ENCODE_MOVE(fb, tb, fl)
                    if killers[sp, 0] != win_mc:
                        killers[sp, 1] = killers[sp, 0]
                        killers[sp, 0] = win_mc
                    h_idx = _NB_MSB64(fb) * 64 + _NB_MSB64(tb)
                    hv = history[h_idx] + _np.int32(k_done * 8 + 16)
                    history[h_idx] = _np.int32(80_000) if hv > 80_000 else hv
                    idx = s_idx[sp]
                    tt_us[idx] = s_us[sp]
                    tt_them[idx] = s_them[sp]
                    tt_ep[idx] = s_ep[sp]
                    tt_flag[idx] = _NB_EXACT_FLAG_WIN
                    tt_move[idx] = win_mc
                    if sp == 0:
                        return _np.int64(1), nodes, win_mc
                    ret_val = _np.int64(1)
                    sp -= 1
                    have_child = True
                    continue
                if ret_val == 0 and s_has_draw[sp] == 0:
                    s_has_draw[sp] = _np.int8(1)
                    mbuf = moves_stack[sp]
                    s_best_move[sp] = _NB_ENCODE_MOVE(
                        mbuf[k_done, 0], mbuf[k_done, 1], mbuf[k_done, 2]
                    )
                have_child = False

            k = s_k[sp]
            num = s_num[sp]
            if k >= num:
                idx = s_idx[sp]
                tt_us[idx] = s_us[sp]
                tt_them[idx] = s_them[sp]
                tt_ep[idx] = s_ep[sp]
                if s_has_draw[sp] != 0:
                    tt_flag[idx] = _NB_EXACT_FLAG_DRAW
                    out_mc = s_best_move[sp]
                    ret_val = _np.int64(0)
                else:
                    tt_flag[idx] = _NB_EXACT_FLAG_LOSS
                    out_mc = s_first_move[sp]
                    ret_val = _np.int64(-1)
                tt_move[idx] = out_mc
                if sp == 0:
                    return ret_val, nodes, out_mc
                sp -= 1
                have_child = True
                continue

            mbuf = moves_stack[sp]
            fb = mbuf[k, 0]
            tb = mbuf[k, 1]
            fl = mbuf[k, 2]
            if tb & _NB_RANK_8:
                win_mc = _NB_ENCODE_MOVE(fb, tb, fl)
                idx = s_idx[sp]
                tt_us[idx] = s_us[sp]
                tt_them[idx] = s_them[sp]
                tt_ep[idx] = s_ep[sp]
                tt_flag[idx] = _NB_EXACT_FLAG_WIN
                tt_move[idx] = win_mc
                if sp == 0:
                    return _np.int64(1), nodes, win_mc
                ret_val = _np.int64(1)
                sp -= 1
                have_child = True
                continue

            s_k[sp] = k + 1
            c_us, c_them, c_ep = _NB_APPLY_MOVE(
                s_us[sp], s_them[sp], s_ep[sp], fb, tb, fl
            )
            if sp + 1 >= s_us.shape[0] - 1:
                return _np.int64(-2), nodes, _np.int32(-1)
            sp += 1
            s_us[sp] = c_us
            s_them[sp] = c_them
            s_ep[sp] = _NB_CANONICAL_EP(c_ep, c_us)
            s_k[sp] = -1
            have_child = False

        return _np.int64(-2), nodes, _np.int32(-1)

    @_njit(inline="always", cache=True)
    def _NB_DFPN_SAT_ADD(a, b):
        if a >= _NB_INF_PN or b >= _NB_INF_PN:
            return _NB_INF_PN
        s = a + b
        return _NB_INF_PN if s >= _NB_INF_PN or s < 0 else s

    @_njit(inline="always", cache=True)
    def _NB_DFPN_EPS_THRESH(val, eps_num):
        if val >= _NB_INF_PN:
            return _NB_INF_PN
        add = (_np.int64(val) * _np.int64(eps_num)) >> 4
        if add < 1:
            add = 1
        out = _np.int64(val) + add
        if out >= _np.int64(_NB_INF_PN):
            return _NB_INF_PN
        return _np.int32(out)

    @_njit(inline="always", cache=True)
    def _NB_DFPN1_LOOKUP(
        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
        mask, us, them, ep, kind,
    ):
        idx = _np.int64(_NB_STATE_HASH(us, them, ep) & mask)
        if (
            tt_valid[idx] != _np.int8(0)
            and tt_us[idx] == us
            and tt_them[idx] == them
            and tt_ep[idx] == ep
        ):
            if kind == 0:
                return tt_wpn[idx], tt_wdn[idx]
            return tt_lpn[idx], tt_ldn[idx]
        return _np.int32(1), _np.int32(1)

    @_njit(inline="always", cache=True)
    def _NB_DFPN1_STORE(
        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
        mask, us, them, ep, kind, pn, dn,
    ):
        idx = _np.int64(_NB_STATE_HASH(us, them, ep) & mask)
        if (
            tt_valid[idx] != _np.int8(0)
            and tt_us[idx] == us
            and tt_them[idx] == them
            and tt_ep[idx] == ep
        ):
            if kind == 0:
                tt_wpn[idx] = pn
                tt_wdn[idx] = dn
                if pn == 0:
                    tt_lpn[idx] = _NB_INF_PN
                    tt_ldn[idx] = _np.int32(0)
            else:
                tt_lpn[idx] = pn
                tt_ldn[idx] = dn
                if pn == 0:
                    tt_wpn[idx] = _NB_INF_PN
                    tt_wdn[idx] = _np.int32(0)
            return
        tt_us[idx] = us
        tt_them[idx] = them
        tt_ep[idx] = ep
        tt_valid[idx] = _np.int8(1)
        if kind == 0:
            tt_wpn[idx] = pn
            tt_wdn[idx] = dn
            if pn == 0:
                tt_lpn[idx] = _NB_INF_PN
                tt_ldn[idx] = _np.int32(0)
            else:
                tt_lpn[idx] = _np.int32(1)
                tt_ldn[idx] = _np.int32(1)
        else:
            tt_lpn[idx] = pn
            tt_ldn[idx] = dn
            if pn == 0:
                tt_wpn[idx] = _NB_INF_PN
                tt_wdn[idx] = _np.int32(0)
            else:
                tt_wpn[idx] = _np.int32(1)
                tt_wdn[idx] = _np.int32(1)

    @_njit(inline="always", cache=True)
    def _NB_DFPN1_STORE_WIN(
        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
        mask, us, them, ep,
    ):
        idx = _np.int64(_NB_STATE_HASH(us, them, ep) & mask)
        tt_us[idx] = us
        tt_them[idx] = them
        tt_ep[idx] = ep
        tt_valid[idx] = _np.int8(1)
        tt_wpn[idx] = _np.int32(0)
        tt_wdn[idx] = _NB_INF_PN
        tt_lpn[idx] = _NB_INF_PN
        tt_ldn[idx] = _np.int32(0)

    @_njit(inline="always", cache=True)
    def _NB_DFPN1_STORE_DRAW(
        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
        mask, us, them, ep,
    ):
        idx = _np.int64(_NB_STATE_HASH(us, them, ep) & mask)
        tt_us[idx] = us
        tt_them[idx] = them
        tt_ep[idx] = ep
        tt_valid[idx] = _np.int8(1)
        tt_wpn[idx] = _NB_INF_PN
        tt_wdn[idx] = _np.int32(0)
        tt_lpn[idx] = _NB_INF_PN
        tt_ldn[idx] = _np.int32(0)

    @_njit(inline="always", cache=True)
    def _NB_EXACT_LOOKUP_AS_PNDN(
        ex_us, ex_them, ex_ep, ex_flag, ex_mask, us, them, ep, kind
    ):
        """Read-only lookup in the W/L/D exact TT mapped to (found, pn, dn)."""
        idx = _np.int64(_NB_STATE_HASH(us, them, ep) & ex_mask)
        fl = ex_flag[idx]
        if (
            fl != _np.int8(0)
            and ex_us[idx] == us
            and ex_them[idx] == them
            and ex_ep[idx] == ep
        ):
            if fl == _NB_EXACT_FLAG_WIN:
                if kind == 0:
                    return True, _np.int32(0), _NB_INF_PN
                return True, _NB_INF_PN, _np.int32(0)
            if fl == _NB_EXACT_FLAG_LOSS:
                if kind == 0:
                    return True, _NB_INF_PN, _np.int32(0)
                return True, _np.int32(0), _NB_INF_PN
            return True, _NB_INF_PN, _np.int32(0)
        return False, _np.int32(1), _np.int32(1)

    @_njit(nogil=True, cache=True)
    def _NB_DFPN_FAST_KIND_SEEDED(
        root_us,
        root_them,
        root_ep,
        root_kind,
        tt_us,
        tt_them,
        tt_ep,
        tt_wpn,
        tt_wdn,
        tt_lpn,
        tt_ldn,
        tt_valid,
        ex_us,
        ex_them,
        ex_ep,
        ex_flag,
        use_exseed,
        node_budget,
        eps_num,
        control,
        moves_stack,
        c_pn_stack,
        c_dn_stack,
        c_us_stack,
        c_them_stack,
        c_ep_stack,
        s_us,
        s_them,
        s_ep,
        s_kind,
        s_th_pn,
        s_th_dn,
        s_num,
        s_best_idx,
    ):
        """Iterative cached 1-bucket dual-kind DF-PN solver with child checks.

        Adds interior and child-expansion terminal / unstoppable-passer checks
        and optional read-only seeding from the W/L/D exact transposition table.
        """
        mask = _NB_U64(tt_us.shape[0] - 1)
        ex_mask = _NB_U64(ex_us.shape[0] - 1)
        nodes = _np.int64(0)
        if control[0] != 0.0 or node_budget <= 0:
            return _np.int64(-2), nodes, _np.int32(-1)
        r_ep = _NB_CANONICAL_EP(root_ep, root_us)
        if root_us == _NB_U64_0 or not _NB_HAS_LEGAL_MOVE(
            root_us, root_them, r_ep
        ):
            return _np.int64(0), _np.int64(1), _np.int32(-1)
        if _NB_HAS_IMMEDIATE_WIN(
            root_us, root_them
        ) or _NB_FAST_UNSTOPPABLE_WIN(root_us, root_them, r_ep):
            if root_kind == 0:
                return (
                    _np.int64(1),
                    _np.int64(1),
                    _NB_FAST_UNSTOPPABLE_MOVE(root_us, root_them, r_ep),
                )
            return _np.int64(0), _np.int64(1), _np.int32(-1)

        rpn, rdn = _NB_DFPN1_LOOKUP(
            tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
            mask, root_us, root_them, r_ep, _np.int8(root_kind),
        )
        if rpn == 0 or rdn == 0:
            mc = _np.int32(-1)
            mbuf = moves_stack[0]
            num = _NB_GEN_ORDERED(root_us, root_them, r_ep, mbuf)
            ckind = _np.int8(1 - root_kind)
            if root_kind == 0 and rpn == 0:
                for k in range(num):
                    fb = mbuf[k, 0]
                    tb = mbuf[k, 1]
                    fl = mbuf[k, 2]
                    if tb & _NB_RANK_8:
                        mc = _NB_ENCODE_MOVE(fb, tb, fl)
                        break
                    cus, cthem, cep = _NB_APPLY_MOVE(
                        root_us, root_them, r_ep, fb, tb, fl
                    )
                    cep = _NB_CANONICAL_EP(cep, cus)
                    cpn, _ = _NB_DFPN1_LOOKUP(
                        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn,
                        tt_valid, mask, cus, cthem, cep, ckind,
                    )
                    if cpn != 0 and use_exseed != 0:
                        fnd, epn, _ = _NB_EXACT_LOOKUP_AS_PNDN(
                            ex_us, ex_them, ex_ep, ex_flag, ex_mask,
                            cus, cthem, cep, ckind,
                        )
                        if fnd:
                            cpn = epn
                    if cpn == 0:
                        mc = _NB_ENCODE_MOVE(fb, tb, fl)
                        break
                if mc >= _np.int32(0):
                    return _np.int64(1), _np.int64(1), mc
            elif root_kind == 1 and rdn == 0:
                for k in range(num):
                    fb = mbuf[k, 0]
                    tb = mbuf[k, 1]
                    fl = mbuf[k, 2]
                    if tb & _NB_RANK_8:
                        mc = _NB_ENCODE_MOVE(fb, tb, fl)
                        break
                    cus, cthem, cep = _NB_APPLY_MOVE(
                        root_us, root_them, r_ep, fb, tb, fl
                    )
                    cep = _NB_CANONICAL_EP(cep, cus)
                    _, cdn = _NB_DFPN1_LOOKUP(
                        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn,
                        tt_valid, mask, cus, cthem, cep, ckind,
                    )
                    if cdn != 0 and use_exseed != 0:
                        fnd, _, edn = _NB_EXACT_LOOKUP_AS_PNDN(
                            ex_us, ex_them, ex_ep, ex_flag, ex_mask,
                            cus, cthem, cep, ckind,
                        )
                        if fnd:
                            cdn = edn
                    if cdn == 0:
                        mc = _NB_ENCODE_MOVE(fb, tb, fl)
                        break
                if mc >= _np.int32(0):
                    return _np.int64(0), _np.int64(1), mc
            else:
                return (
                    (_np.int64(1) if rpn == 0 else _np.int64(0)),
                    _np.int64(1),
                    _np.int32(-1),
                )
            # Evicted winning/drawing child TT slot: fall through to re-prove
            # so a valid move code is always returned.

        sp = 0
        s_us[0] = root_us
        s_them[0] = root_them
        s_ep[0] = r_ep
        s_kind[0] = _np.int8(root_kind)
        s_th_pn[0] = _NB_INF_PN
        s_th_dn[0] = _NB_INF_PN
        s_num[0] = -1
        s_best_idx[0] = -1

        while sp >= 0:
            if s_num[sp] == -1:
                if (nodes & 1023) == 0 and control[0] != 0.0:
                    return _np.int64(-2), nodes, _np.int32(-1)
                nodes += 1
                if nodes > node_budget:
                    return _np.int64(-2), nodes - 1, _np.int32(-1)
                us = s_us[sp]
                them = s_them[sp]
                ep = s_ep[sp]
                kind = s_kind[sp]
                ckind = _np.int8(1 - kind)
                if us == _NB_U64_0:
                    _NB_DFPN1_STORE_DRAW(
                        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn,
                        tt_valid, mask, us, them, ep,
                    )
                    if sp == 0:
                        return _np.int64(0), nodes, _np.int32(-1)
                    sp -= 1
                    bi = s_best_idx[sp]
                    c_pn_stack[sp, bi] = _NB_INF_PN
                    c_dn_stack[sp, bi] = _np.int32(0)
                    continue
                if sp > 0 and (
                    _NB_HAS_IMMEDIATE_WIN(us, them)
                    or _NB_FAST_UNSTOPPABLE_WIN(us, them, ep)
                ):
                    _NB_DFPN1_STORE_WIN(
                        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn,
                        tt_valid, mask, us, them, ep,
                    )
                    sp -= 1
                    bi = s_best_idx[sp]
                    if kind == 0:
                        c_pn_stack[sp, bi] = _np.int32(0)
                        c_dn_stack[sp, bi] = _NB_INF_PN
                    else:
                        c_pn_stack[sp, bi] = _NB_INF_PN
                        c_dn_stack[sp, bi] = _np.int32(0)
                    continue
                mbuf = moves_stack[sp]
                num = _NB_GEN_ORDERED(us, them, ep, mbuf)
                if num == 0:
                    _NB_DFPN1_STORE_DRAW(
                        tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn,
                        tt_valid, mask, us, them, ep,
                    )
                    if sp == 0:
                        return _np.int64(0), nodes, _np.int32(-1)
                    sp -= 1
                    bi = s_best_idx[sp]
                    c_pn_stack[sp, bi] = _NB_INF_PN
                    c_dn_stack[sp, bi] = _np.int32(0)
                    continue
                s_num[sp] = num
                for k in range(num):
                    fb = mbuf[k, 0]
                    tb = mbuf[k, 1]
                    fl = mbuf[k, 2]
                    if tb & _NB_RANK_8:
                        c_us_stack[sp, k] = _NB_U64_0
                        c_them_stack[sp, k] = _NB_U64_0
                        c_ep_stack[sp, k] = _NB_U64_0
                        if kind == 0:
                            c_pn_stack[sp, k] = _np.int32(0)
                            c_dn_stack[sp, k] = _NB_INF_PN
                        else:
                            c_pn_stack[sp, k] = _NB_INF_PN
                            c_dn_stack[sp, k] = _np.int32(0)
                        continue
                    cus, cthem, cep = _NB_APPLY_MOVE(us, them, ep, fb, tb, fl)
                    cep = _NB_CANONICAL_EP(cep, cus)
                    c_us_stack[sp, k] = cus
                    c_them_stack[sp, k] = cthem
                    c_ep_stack[sp, k] = cep
                    c_idx = _np.int64(_NB_STATE_HASH(cus, cthem, cep) & mask)
                    if (
                        tt_valid[c_idx] != _np.int8(0)
                        and tt_us[c_idx] == cus
                        and tt_them[c_idx] == cthem
                        and tt_ep[c_idx] == cep
                    ):
                        if ckind == 0:
                            c_pn_stack[sp, k] = tt_wpn[c_idx]
                            c_dn_stack[sp, k] = tt_wdn[c_idx]
                        else:
                            c_pn_stack[sp, k] = tt_lpn[c_idx]
                            c_dn_stack[sp, k] = tt_ldn[c_idx]
                        continue
                    if use_exseed != 0:
                        fnd, epn, edn = _NB_EXACT_LOOKUP_AS_PNDN(
                            ex_us, ex_them, ex_ep, ex_flag, ex_mask,
                            cus, cthem, cep, ckind,
                        )
                        if fnd:
                            c_pn_stack[sp, k] = epn
                            c_dn_stack[sp, k] = edn
                            continue
                    if cus == _NB_U64_0 or not _NB_HAS_LEGAL_MOVE(
                        cus, cthem, cep
                    ):
                        c_pn_stack[sp, k] = _NB_INF_PN
                        c_dn_stack[sp, k] = _np.int32(0)
                        continue
                    if _NB_HAS_IMMEDIATE_WIN(
                        cus, cthem
                    ) or _NB_FAST_UNSTOPPABLE_WIN(cus, cthem, cep):
                        if ckind == 0:
                            c_pn_stack[sp, k] = _np.int32(0)
                            c_dn_stack[sp, k] = _NB_INF_PN
                        else:
                            c_pn_stack[sp, k] = _NB_INF_PN
                            c_dn_stack[sp, k] = _np.int32(0)
                        continue
                    c_pn_stack[sp, k] = _np.int32(1)
                    c_dn_stack[sp, k] = _np.int32(1)

            kind = s_kind[sp]
            num = s_num[sp]
            if kind == 0:
                pn = _NB_INF_PN
                pn2 = _NB_INF_PN
                dn = _np.int32(0)
                best_k = 0
                for k in range(num):
                    cpn = c_pn_stack[sp, k]
                    cdn = c_dn_stack[sp, k]
                    dn = _NB_DFPN_SAT_ADD(dn, cdn)
                    if cpn < pn:
                        pn2 = pn
                        pn = cpn
                        best_k = k
                    elif cpn < pn2:
                        pn2 = cpn
            else:
                dn = _NB_INF_PN
                dn2 = _NB_INF_PN
                pn = _np.int32(0)
                best_k = 0
                for k in range(num):
                    cpn = c_pn_stack[sp, k]
                    cdn = c_dn_stack[sp, k]
                    pn = _NB_DFPN_SAT_ADD(pn, cpn)
                    if cdn < dn:
                        dn2 = dn
                        dn = cdn
                        best_k = k
                    elif cdn < dn2:
                        dn2 = cdn

            if pn == 0 or dn == 0 or pn >= s_th_pn[sp] or dn >= s_th_dn[sp]:
                _NB_DFPN1_STORE(
                    tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn,
                    tt_valid, mask, s_us[sp], s_them[sp], s_ep[sp], kind,
                    pn, dn,
                )
                if sp == 0:
                    mc = _np.int32(-1)
                    if (root_kind == 0 and pn == 0) or (
                        root_kind == 1 and dn == 0
                    ):
                        mbuf = moves_stack[0]
                        mc = _NB_ENCODE_MOVE(
                            mbuf[best_k, 0], mbuf[best_k, 1], mbuf[best_k, 2]
                        )
                    if pn == 0:
                        return _np.int64(1), nodes, mc
                    if dn == 0:
                        return _np.int64(0), nodes, mc
                    return _np.int64(-2), nodes, _np.int32(-1)
                sp -= 1
                bi = s_best_idx[sp]
                c_pn_stack[sp, bi] = pn
                c_dn_stack[sp, bi] = dn
                continue

            s_best_idx[sp] = best_k
            if kind == 0:
                child_th_dn = s_th_dn[sp] - dn + c_dn_stack[sp, best_k]
                if child_th_dn > _NB_INF_PN:
                    child_th_dn = _NB_INF_PN
                p_lim = (
                    _NB_DFPN_EPS_THRESH(pn2, eps_num)
                    if eps_num > 0
                    else _NB_DFPN_SAT_ADD(pn2, _np.int32(1))
                )
                child_th_pn = s_th_pn[sp] if s_th_pn[sp] < p_lim else p_lim
            else:
                child_th_pn = s_th_pn[sp] - pn + c_pn_stack[sp, best_k]
                if child_th_pn > _NB_INF_PN:
                    child_th_pn = _NB_INF_PN
                d_lim = (
                    _NB_DFPN_EPS_THRESH(dn2, eps_num)
                    if eps_num > 0
                    else _NB_DFPN_SAT_ADD(dn2, _np.int32(1))
                )
                child_th_dn = s_th_dn[sp] if s_th_dn[sp] < d_lim else d_lim

            n_sp = sp + 1
            if n_sp >= 127:
                return _np.int64(-2), nodes, _np.int32(-1)
            s_us[n_sp] = c_us_stack[sp, best_k]
            s_them[n_sp] = c_them_stack[sp, best_k]
            s_ep[n_sp] = c_ep_stack[sp, best_k]
            s_kind[n_sp] = _np.int8(1 - kind)
            s_th_pn[n_sp] = child_th_pn
            s_th_dn[n_sp] = child_th_dn
            s_num[n_sp] = -1
            s_best_idx[n_sp] = -1
            sp = n_sp

        return _np.int64(-2), nodes, _np.int32(-1)

    @_njit(nogil=True, cache=True)
    def _NB_DFPN_FAST_KIND(
        root_us,
        root_them,
        root_ep,
        root_kind,
        tt_us,
        tt_them,
        tt_ep,
        tt_wpn,
        tt_wdn,
        tt_lpn,
        tt_ldn,
        tt_valid,
        node_budget,
        eps_num,
        control,
        moves_stack,
        c_pn_stack,
        c_dn_stack,
        c_us_stack,
        c_them_stack,
        c_ep_stack,
        s_us,
        s_them,
        s_ep,
        s_kind,
        s_th_pn,
        s_th_dn,
        s_num,
        s_best_idx,
    ):
        """Iterative cached 1-bucket dual-kind DF-PN solver.

        For ``root_kind=0`` returns ``1`` when proven winning (with winning
        move code), ``0`` when proven not-winning (draw or loss), or ``-2``
        when budget exhausted or cancelled.
        """
        dummy_u = _np.zeros(1, dtype=_np.uint64)
        dummy_f = _np.zeros(1, dtype=_np.int8)
        return _NB_DFPN_FAST_KIND_SEEDED(
            root_us, root_them, root_ep, root_kind,
            tt_us, tt_them, tt_ep, tt_wpn, tt_wdn, tt_lpn, tt_ldn, tt_valid,
            dummy_u, dummy_u, dummy_u, dummy_f, _np.int8(0),
            node_budget, eps_num, control,
            moves_stack, c_pn_stack, c_dn_stack,
            c_us_stack, c_them_stack, c_ep_stack,
            s_us, s_them, s_ep, s_kind, s_th_pn, s_th_dn, s_num, s_best_idx,
        )

    @_njit(inline="always")
    def _NB_TT_CHECKSUM(val, move_code, depth8, flag8):
        """Probabilistic lockless Stockfish-style XOR checksum for TT slots."""
        return _np.float64(val).view(_np.uint64) ^ (
            (_np.uint64(_np.uint32(move_code)) << _np.uint64(16))
            | (_np.uint64(_np.uint8(depth8)) << _np.uint64(8))
            | _np.uint64(_np.uint8(flag8))
        )

    @_njit(inline="always")
    def _NB_LEAF_CHECKSUM(val):
        """Probabilistic lockless XOR checksum for leaf-cache entries."""
        return _np.float64(val).view(_np.uint64)

    @_njit(nogil=True, cache=True)
    def _NB_SEARCH_ITER(
        root_us,
        root_them,
        root_ep,
        root_depth,
        root_alpha,
        root_beta,
        discount,
        model_kind,
        W_h,
        b_h,
        W_hT,
        W_h2,
        b_h2,
        W_o,
        b_o,
        W_hT_f32,
        W_v4_f32,
        b_h_f32,
        W_o_f32,
        b_o_f32,
        W_sparse_f32,
        b_sparse_f32,
        Wo_sparse_f32,
        bo_sparse_f32,
        sparse_mirror_idx,
        W_sparse_mirror_f32,
        acc_us_mirror_stack,
        acc_opp_mirror_stack,
        sparse_qa,
        sparse_scale,
        W_sparse_pair_i16,
        Wo_sparse_pair_i16,
        scratch_acc_uv_i16,
        scratch_acc_uv_i32,
        sparse_use_i16_acc,
        tt_keys,
        tt_depths,
        tt_flags,
        tt_values,
        tt_moves,
        leaf_keys,
        leaf_vals,
        history,
        control,
        moves_stack,
        scratch_feats,
        scratch_h1,
        scratch_acc,
        scratch_acc_f32,
        scratch_nz_idx,
        scratch_nz_val,
        acc_us_stack,
        acc_opp_stack,
        f_us,
        f_them,
        f_ep,
        f_depth,
        f_alpha,
        f_beta,
        f_alpha_orig,
        f_beta_orig,
        f_best,
        f_best_from,
        f_best_to,
        f_best_flags,
        f_num_moves,
        f_move_idx,
        f_tt_key,
        f_tt_index,
        f_storable,
        f_proven_lb,
        f_is_null,
        f_mode,
        f_is_pv,
        f_static_ev,
        f_has_ev,
        f_pruned,
        node_tick,
    ):
        """Iterative alpha-beta search with TT, PVS, LMR, QS, RFP, and FP."""
        tt_mask = _NB_U64((tt_keys.shape[0] >> 1) - 1)
        leaf_mask = _NB_U64(leaf_keys.shape[0] - 1)
        is_undisc = discount == 1.0
        half_gap = 0.5 * (1.0 - discount)
        max_sp = f_us.shape[0] - 3
        f_us[0] = root_us
        f_them[0] = root_them
        f_ep[0] = root_ep
        f_depth[0] = root_depth
        f_alpha[0] = root_alpha
        f_beta[0] = root_beta
        f_is_null[0] = _np.int8(0)
        f_mode[0] = _np.int8(0)
        f_is_pv[0] = _np.int8(1)
        f_has_ev[0] = _np.int8(0)
        f_pruned[0] = _np.int8(0)
        if model_kind == 2:
            _NB_ACC_INIT(
                root_us, root_them, W_hT_f32, b_h_f32,
                acc_us_stack[0], acc_opp_stack[0],
            )
        elif model_kind == 3 or model_kind == 4:
            _NB_ACC_INIT(
                root_us, root_them, W_sparse_f32, b_sparse_f32,
                acc_us_stack[0], acc_opp_stack[0],
            )
            _NB_ACC_INIT(
                root_us, root_them, W_sparse_mirror_f32, b_sparse_f32,
                acc_us_mirror_stack[0], acc_opp_mirror_stack[0],
            )
        sp = 0
        have_child = False
        child_value = 0.0
        ticks = node_tick[0]
        while True:
            if not have_child:
                ticks += 1
                if (ticks & 1023) == 0 and control[0] != 0.0:
                    node_tick[0] = ticks
                    return -1.0
                us = f_us[sp]
                them = f_them[sp]
                ep = _NB_CANONICAL_EP(f_ep[sp], us)
                f_ep[sp] = ep
                depth = f_depth[sp]
                alpha = f_alpha[sp]
                beta = f_beta[sp]
                mode = f_mode[sp]
                is_pv = f_is_pv[sp] != 0
                has_ev = False
                static_ev = 0.0
                result = 0.0
                immediate = False
                if us == _NB_U64_0:
                    result = 0.5
                    immediate = True
                elif not _NB_HAS_LEGAL_MOVE(us, them, ep):
                    result = 0.5
                    immediate = True
                elif beta <= 0.0:
                    result = 0.0
                    immediate = True
                elif alpha >= 1.0:
                    result = 1.0
                    immediate = True
                elif _NB_HAS_IMMEDIATE_WIN(us, them):
                    result = 1.0
                    immediate = True
                elif them == _NB_U64_0:
                    result = 0.5
                    immediate = True
                alpha_orig = alpha
                beta_orig = beta
                storable = (
                    mode == 0
                    and alpha_orig >= 0.0
                    and beta_orig <= 1.0
                    and alpha_orig < beta_orig
                )
                tt_key = _NB_U64_0
                tt_index = _np.int64(0)
                tt_move_code = _np.int32(-1)
                if not immediate:
                    tt_key = _NB_STATE_HASH_NZ(us, them, ep)
                    bucket = _np.int64(tt_key & tt_mask) << 1
                    tt_index = bucket
                    if mode == 0 and depth > 0:
                        for slot in range(2):
                            idx = bucket + slot
                            _tk_raw = tt_keys[idx]
                            _td = tt_depths[idx]
                            _tf = tt_flags[idx]
                            _tv = tt_values[idx]
                            _tm = tt_moves[idx]
                            _chk = _NB_TT_CHECKSUM(_tv, _tm, _td, _tf)
                            if (_tk_raw ^ _chk) == tt_key:
                                if tt_move_code < _np.int32(0):
                                    tt_move_code = _tm
                                if _td >= depth:
                                    tt_flag = _tf
                                    tt_value = _tv
                                    if tt_flag == _np.int8(0):
                                        result = tt_value
                                        immediate = True
                                    elif tt_flag == _np.int8(1):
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
                proven_lb = 0.0
                if not immediate:
                    win_plies = _NB_SOUND_MULTI_WIN_PLIES(us, them)
                    if win_plies > 0:
                        if is_undisc:
                            result = _NEXTAFTER_1
                            immediate = True
                        else:
                            pv = 0.5 * (1.0 + discount ** (win_plies - 1))
                            if pv > _NEXTAFTER_1:
                                pv = _NEXTAFTER_1
                            if win_plies == 3:
                                result = pv
                                immediate = True
                            else:
                                proven_lb = pv
                                if proven_lb >= beta:
                                    result = proven_lb
                                    immediate = True
                                elif proven_lb > alpha:
                                    alpha = proven_lb
                if not immediate and mode == 0 and depth <= 0:
                    if sp >= max_sp:
                        li = _np.int64(tt_key & leaf_mask)
                        _lv = leaf_vals[li]
                        if (leaf_keys[li] ^ _NB_LEAF_CHECKSUM(_lv)) == tt_key:
                            raw = _lv
                        else:
                            if model_kind == 4:
                                raw = _NB_SPARSE_V6_PAIRWISE_INC_PACKED(
                                    us, them,
                                    W_sparse_pair_i16, Wo_sparse_pair_i16,
                                    bo_sparse_f32, sparse_qa, sparse_scale,
                                    scratch_nz_idx,
                                    acc_us_stack[sp],
                                    acc_us_mirror_stack[sp],
                                    scratch_acc_uv_i16,
                                    scratch_acc_uv_i32,
                                    sparse_use_i16_acc,
                                )
                            elif model_kind == 3:
                                raw = _NB_SPARSE_SCRELU_INC_PACKED(
                                    us, them,
                                    W_sparse_pair_i16, Wo_sparse_pair_i16,
                                    bo_sparse_f32, sparse_qa, sparse_scale,
                                    scratch_nz_idx,
                                    acc_us_stack[sp],
                                    acc_us_mirror_stack[sp],
                                    scratch_acc_uv_i16,
                                    scratch_acc_uv_i32,
                                    sparse_use_i16_acc,
                                )
                            else:
                                _NB_FILL_FEATURES(
                                    us, them, ep, scratch_feats
                                )
                                if model_kind == 2:
                                    raw = _NB_HYBRID_SCRELU_FROM_ACC_FAST(
                                        acc_us_stack[sp],
                                        scratch_feats,
                                        W_v4_f32,
                                        W_o_f32,
                                        b_o_f32,
                                        scratch_acc_f32,
                                        scratch_nz_idx,
                                        scratch_nz_val,
                                    )
                                elif model_kind == 1:
                                    raw = _NB_MLP2_PREDICT(
                                        scratch_feats, scratch_h1,
                                        W_h, b_h, W_h2, b_h2, W_o, b_o,
                                    )
                                else:
                                    raw = _NB_MLP1_PREDICT_FAST(
                                        scratch_feats, W_hT, b_h, W_o, b_o,
                                        scratch_acc,
                                    )
                            if raw < 1e-12:
                                raw = 1e-12
                            elif raw > _NEXTAFTER_1:
                                raw = _NEXTAFTER_1
                            leaf_vals[li] = raw
                            leaf_keys[li] = tt_key ^ _NB_LEAF_CHECKSUM(raw)
                        result = proven_lb if proven_lb > raw else raw
                        immediate = True
                    else:
                        mode = _np.int8(1)
                        f_mode[sp] = mode
                        depth = _np.int64(_NB_QS_MAX_DEPTH)
                        f_depth[sp] = depth
                        storable = False
                if not immediate and mode == 1:
                    li = _np.int64(tt_key & leaf_mask)
                    _lv = leaf_vals[li]
                    if (leaf_keys[li] ^ _NB_LEAF_CHECKSUM(_lv)) == tt_key:
                        raw = _lv
                    else:
                        if model_kind == 4:
                            raw = _NB_SPARSE_V6_PAIRWISE_INC_PACKED(
                                us, them,
                                W_sparse_pair_i16, Wo_sparse_pair_i16,
                                bo_sparse_f32, sparse_qa, sparse_scale,
                                scratch_nz_idx,
                                acc_us_stack[sp],
                                acc_us_mirror_stack[sp],
                                scratch_acc_uv_i16,
                                scratch_acc_uv_i32,
                                sparse_use_i16_acc,
                            )
                        elif model_kind == 3:
                            raw = _NB_SPARSE_SCRELU_INC_PACKED(
                                us, them,
                                W_sparse_pair_i16, Wo_sparse_pair_i16,
                                bo_sparse_f32, sparse_qa, sparse_scale,
                                scratch_nz_idx,
                                acc_us_stack[sp],
                                acc_us_mirror_stack[sp],
                                scratch_acc_uv_i16,
                                scratch_acc_uv_i32,
                                sparse_use_i16_acc,
                            )
                        else:
                            _NB_FILL_FEATURES(us, them, ep, scratch_feats)
                            if model_kind == 2:
                                raw = _NB_HYBRID_SCRELU_FROM_ACC_FAST(
                                    acc_us_stack[sp],
                                    scratch_feats,
                                    W_v4_f32,
                                    W_o_f32,
                                    b_o_f32,
                                    scratch_acc_f32,
                                    scratch_nz_idx,
                                    scratch_nz_val,
                                )
                            elif model_kind == 1:
                                raw = _NB_MLP2_PREDICT(
                                    scratch_feats, scratch_h1,
                                    W_h, b_h, W_h2, b_h2, W_o, b_o,
                                )
                            else:
                                raw = _NB_MLP1_PREDICT_FAST(
                                    scratch_feats, W_hT, b_h, W_o, b_o,
                                    scratch_acc,
                                )
                        if raw < 1e-12:
                            raw = 1e-12
                        elif raw > _NEXTAFTER_1:
                            raw = _NEXTAFTER_1
                        leaf_vals[li] = raw
                        leaf_keys[li] = tt_key ^ _NB_LEAF_CHECKSUM(raw)
                    static_ev = proven_lb if proven_lb > raw else raw
                    has_ev = True
                    if static_ev >= beta or depth <= 0 or sp >= max_sp:
                        result = static_ev
                        immediate = True
                    elif static_ev > alpha:
                        alpha = static_ev
                if (
                    not immediate
                    and mode == 0
                    and not is_pv
                    and alpha > 0.001
                    and beta < 0.999
                    and (depth == 1 or depth == 2)
                ):
                    li = _np.int64(tt_key & leaf_mask)
                    _lv = leaf_vals[li]
                    if (leaf_keys[li] ^ _NB_LEAF_CHECKSUM(_lv)) == tt_key:
                        raw = _lv
                    else:
                        if model_kind == 4:
                            raw = _NB_SPARSE_V6_PAIRWISE_INC_PACKED(
                                us, them,
                                W_sparse_pair_i16, Wo_sparse_pair_i16,
                                bo_sparse_f32, sparse_qa, sparse_scale,
                                scratch_nz_idx,
                                acc_us_stack[sp],
                                acc_us_mirror_stack[sp],
                                scratch_acc_uv_i16,
                                scratch_acc_uv_i32,
                                sparse_use_i16_acc,
                            )
                        elif model_kind == 3:
                            raw = _NB_SPARSE_SCRELU_INC_PACKED(
                                us, them,
                                W_sparse_pair_i16, Wo_sparse_pair_i16,
                                bo_sparse_f32, sparse_qa, sparse_scale,
                                scratch_nz_idx,
                                acc_us_stack[sp],
                                acc_us_mirror_stack[sp],
                                scratch_acc_uv_i16,
                                scratch_acc_uv_i32,
                                sparse_use_i16_acc,
                            )
                        else:
                            _NB_FILL_FEATURES(us, them, ep, scratch_feats)
                            if model_kind == 2:
                                raw = _NB_HYBRID_SCRELU_FROM_ACC_FAST(
                                    acc_us_stack[sp],
                                    scratch_feats,
                                    W_v4_f32,
                                    W_o_f32,
                                    b_o_f32,
                                    scratch_acc_f32,
                                    scratch_nz_idx,
                                    scratch_nz_val,
                                )
                            elif model_kind == 1:
                                raw = _NB_MLP2_PREDICT(
                                    scratch_feats, scratch_h1,
                                    W_h, b_h, W_h2, b_h2, W_o, b_o,
                                )
                            else:
                                raw = _NB_MLP1_PREDICT_FAST(
                                    scratch_feats, W_hT, b_h, W_o, b_o,
                                    scratch_acc,
                                )
                        if raw < 1e-12:
                            raw = 1e-12
                        elif raw > _NEXTAFTER_1:
                            raw = _NEXTAFTER_1
                        leaf_vals[li] = raw
                        leaf_keys[li] = tt_key ^ _NB_LEAF_CHECKSUM(raw)
                    static_ev = raw
                    has_ev = True
                    rfp_m = _NB_RFP_D1 if depth == 1 else _NB_RFP_D2
                    if static_ev - rfp_m >= beta:
                        result = static_ev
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
                num_moves = _NB_GEN_ORDERED(us, them, ep, moves_buf)
                if mode == 1:
                    w = 0
                    for qi in range(num_moves):
                        qfl = moves_buf[qi, 2]
                        qtb = moves_buf[qi, 1]
                        if (qfl & _NB_U64(5)) != _NB_U64_0 or (
                            qtb & _NB_RANK_7
                        ) != _NB_U64_0:
                            if w != qi:
                                moves_buf[w, 0] = moves_buf[qi, 0]
                                moves_buf[w, 1] = qtb
                                moves_buf[w, 2] = qfl
                            w += 1
                    num_moves = w
                    if num_moves == 0:
                        if sp == 0:
                            node_tick[0] = ticks
                            return static_ev
                        sp -= 1
                        child_value = static_ev
                        have_child = True
                        continue
                else:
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
                    if tt_move_code >= _np.int32(0):
                        code = int(tt_move_code)
                        target_from = _NB_U64_1 << _NB_U64(code & 63)
                        target_to = _NB_U64_1 << _NB_U64((code >> 6) & 63)
                        target_flags = _NB_U64((code >> 12) & 7)
                        for reorder_idx in range(num_moves):
                            if (
                                moves_buf[reorder_idx, 0] == target_from
                                and moves_buf[reorder_idx, 1] == target_to
                                and moves_buf[reorder_idx, 2] == target_flags
                            ):
                                if reorder_idx != 0:
                                    for col in range(3):
                                        tmp = moves_buf[0, col]
                                        moves_buf[0, col] = moves_buf[
                                            reorder_idx, col
                                        ]
                                        moves_buf[reorder_idx, col] = tmp
                                ordered_start = 1
                                break
                    if ordered_start < num_moves - 1:
                        q_start = ordered_start
                        while q_start < num_moves:
                            if (
                                moves_buf[q_start, 2] & _NB_U64(5)
                            ) != _NB_U64_0 or (
                                moves_buf[q_start, 1] & _NB_RANK_8
                            ) != _NB_U64_0:
                                q_start += 1
                            else:
                                break
                        if q_start < num_moves - 1:
                            for i in range(q_start + 1, num_moves):
                                fbi = moves_buf[i, 0]
                                tbi = moves_buf[i, 1]
                                fli = moves_buf[i, 2]
                                si = history[
                                    (_NB_MSB64(fbi) << 6) | _NB_MSB64(tbi)
                                ]
                                j = i - 1
                                while j >= q_start:
                                    sj = history[
                                        (_NB_MSB64(moves_buf[j, 0]) << 6)
                                        | _NB_MSB64(moves_buf[j, 1])
                                    ]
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
                f_best[sp] = static_ev if mode == 1 else 0.0
                f_best_from[sp] = moves_buf[0, 0]
                f_best_to[sp] = moves_buf[0, 1]
                f_best_flags[sp] = moves_buf[0, 2]
                f_num_moves[sp] = num_moves
                f_move_idx[sp] = 0
                f_tt_key[sp] = tt_key
                f_tt_index[sp] = tt_index
                f_storable[sp] = _np.int8(1 if storable else 0)
                f_proven_lb[sp] = proven_lb
                f_static_ev[sp] = static_ev
                f_has_ev[sp] = _np.int8(1 if has_ev else 0)
                f_pruned[sp] = _np.int8(0)
                f_is_null[sp] = _np.int8(0)
                from_bit = moves_buf[0, 0]
                to_bit = moves_buf[0, 1]
                flags = moves_buf[0, 2]
                c_us, c_them, c_ep = _NB_APPLY_MOVE(
                    us, them, ep, from_bit, to_bit, flags
                )
                if model_kind == 2:
                    _NB_ACC_UPDATE(
                        sp, from_bit, to_bit, flags, W_hT_f32,
                        acc_us_stack, acc_opp_stack,
                    )
                elif model_kind == 3 or model_kind == 4:
                    _NB_ACC_UPDATE(
                        sp, from_bit, to_bit, flags, W_sparse_f32,
                        acc_us_stack, acc_opp_stack,
                    )
                    _NB_ACC_UPDATE(
                        sp, from_bit, to_bit, flags,
                        W_sparse_mirror_f32,
                        acc_us_mirror_stack, acc_opp_mirror_stack,
                    )
                low, high = _NB_CHILD_WINDOW(alpha, beta, discount)
                sp += 1
                f_us[sp] = c_us
                f_them[sp] = c_them
                f_ep[sp] = c_ep
                f_depth[sp] = depth - 1
                f_alpha[sp] = low
                f_beta[sp] = high
                f_mode[sp] = mode
                f_is_pv[sp] = _np.int8(1 if is_pv else 0)
                f_has_ev[sp] = _np.int8(0)
                f_pruned[sp] = _np.int8(0)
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
            mode = f_mode[sp]
            is_pv = f_is_pv[sp] != 0
            k = f_move_idx[sp]
            moves_buf = moves_stack[sp + 1]
            from_bit = moves_buf[k, 0]
            to_bit = moves_buf[k, 1]
            flags = moves_buf[k, 2]
            if child_value == 0.5:
                value = 0.5
            else:
                value = (
                    1.0 - child_value
                    if is_undisc
                    else half_gap + discount * (1.0 - child_value)
                )
                if value > _NEXTAFTER_1:
                    value = _NEXTAFTER_1
            stage = f_is_null[sp]
            if stage == _np.int8(2):
                f_is_null[sp] = _np.int8(0)
                if value > alpha:
                    c_us, c_them, c_ep = _NB_APPLY_MOVE(
                        us, them, ep, from_bit, to_bit, flags
                    )
                    low, high = _NB_CHILD_WINDOW(alpha, beta, discount)
                    sp += 1
                    f_us[sp] = c_us
                    f_them[sp] = c_them
                    f_ep[sp] = c_ep
                    f_depth[sp] = depth - 1
                    f_alpha[sp] = low
                    f_beta[sp] = high
                    f_mode[sp] = _np.int8(0)
                    f_is_pv[sp] = _np.int8(1 if is_pv else 0)
                    f_has_ev[sp] = _np.int8(0)
                    f_pruned[sp] = _np.int8(0)
                    have_child = False
                    continue
            elif stage == _np.int8(1):
                f_is_null[sp] = _np.int8(0)
                if alpha < value < beta:
                    c_us, c_them, c_ep = _NB_APPLY_MOVE(
                        us, them, ep, from_bit, to_bit, flags
                    )
                    low, high = _NB_CHILD_WINDOW(alpha, beta, discount)
                    sp += 1
                    f_us[sp] = c_us
                    f_them[sp] = c_them
                    f_ep[sp] = c_ep
                    f_depth[sp] = depth - 1
                    f_alpha[sp] = low
                    f_beta[sp] = high
                    f_mode[sp] = mode
                    f_is_pv[sp] = _np.int8(1 if is_pv else 0)
                    f_has_ev[sp] = _np.int8(0)
                    f_pruned[sp] = _np.int8(0)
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
            if (
                not cutoff
                and mode == 0
                and not is_pv
                and depth == 1
                and f_has_ev[sp] != 0
                and alpha > 0.001
                and beta < 0.999
                and best > 0.0
                and f_static_ev[sp] + _NB_FP_D1 < alpha
            ):
                while next_idx < num_moves:
                    nfl = moves_buf[next_idx, 2]
                    ntb = moves_buf[next_idx, 1]
                    if (nfl & _NB_U64(5)) != _NB_U64_0 or (
                        ntb & (_NB_RANK_8 | _NB_RANK_7 | _NB_RANK_6)
                    ) != _NB_U64_0:
                        break
                    f_pruned[sp] = _np.int8(1)
                    next_idx += 1
            if cutoff or next_idx >= num_moves:
                if (
                    cutoff
                    and mode == 0
                    and (flags & _NB_U64(5)) == _NB_U64_0
                    and (to_bit & _NB_RANK_8) == _NB_U64_0
                ):
                    bonus = depth * depth
                    if bonus > 4096:
                        bonus = 4096
                    hidx = (_NB_MSB64(from_bit) << 6) | _NB_MSB64(to_bit)
                    history[hidx] += bonus - (history[hidx] * bonus) // 16384
                    for pi in range(k):
                        pfl = moves_buf[pi, 2]
                        ptb = moves_buf[pi, 1]
                        if (pfl & _NB_U64(5)) == _NB_U64_0 and (
                            ptb & _NB_RANK_8
                        ) == _NB_U64_0:
                            pidx = (
                                _NB_MSB64(moves_buf[pi, 0]) << 6
                            ) | _NB_MSB64(ptb)
                            history[pidx] += (
                                -bonus - (history[pidx] * bonus) // 16384
                            )
                proof_clamped = False
                proven_lb = f_proven_lb[sp]
                if proven_lb > best:
                    best = proven_lb
                    proof_clamped = True
                if f_storable[sp] != 0 and not proof_clamped:
                    alpha_orig = f_alpha_orig[sp]
                    beta_orig = f_beta_orig[sp]
                    skip_store = f_pruned[sp] != 0
                    if best >= 1.0:
                        tt_flag = _np.int8(0)
                    elif best <= alpha_orig:
                        tt_flag = _np.int8(2)
                    elif best >= beta_orig:
                        tt_flag = _np.int8(1)
                    else:
                        tt_flag = _np.int8(0)
                    if not skip_store:
                        move_code_out = _NB_ENCODE_MOVE(
                            f_best_from[sp], f_best_to[sp], f_best_flags[sp]
                        )
                        tt_key = f_tt_key[sp]
                        s0 = f_tt_index[sp]
                        s1 = s0 + 1
                        d8 = _np.int8(depth if depth <= 127 else 127)
                        _s0_raw = tt_keys[s0]
                        _s0_d = tt_depths[s0]
                        _s0_f = tt_flags[s0]
                        _s0_v = tt_values[s0]
                        _s0_m = tt_moves[s0]
                        _s0_chk = _NB_TT_CHECKSUM(_s0_v, _s0_m, _s0_d, _s0_f)
                        _s0_key = _s0_raw ^ _s0_chk
                        _new_chk = _NB_TT_CHECKSUM(
                            best, move_code_out, d8, tt_flag
                        )
                        if _s0_key == tt_key:
                            if d8 > _s0_d or (
                                d8 == _s0_d
                                and (
                                    tt_flag == _np.int8(0)
                                    or _s0_f != _np.int8(0)
                                )
                            ):
                                tt_depths[s0] = d8
                                tt_flags[s0] = tt_flag
                                tt_values[s0] = best
                                tt_moves[s0] = move_code_out
                                tt_keys[s0] = tt_key ^ _new_chk
                        elif _s0_d == _np.int8(0) or d8 >= _s0_d:
                            tt_depths[s1] = _s0_d
                            tt_flags[s1] = _s0_f
                            tt_values[s1] = _s0_v
                            tt_moves[s1] = _s0_m
                            tt_keys[s1] = _s0_raw
                            tt_depths[s0] = d8
                            tt_flags[s0] = tt_flag
                            tt_values[s0] = best
                            tt_moves[s0] = move_code_out
                            tt_keys[s0] = tt_key ^ _new_chk
                        else:
                            tt_depths[s1] = d8
                            tt_flags[s1] = tt_flag
                            tt_values[s1] = best
                            tt_moves[s1] = move_code_out
                            tt_keys[s1] = tt_key ^ _new_chk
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
            c_us, c_them, c_ep = _NB_APPLY_MOVE(
                us, them, ep, from_bit, to_bit, flags
            )
            if model_kind == 2:
                _NB_ACC_UPDATE(
                    sp, from_bit, to_bit, flags, W_hT_f32,
                    acc_us_stack, acc_opp_stack,
                )
            elif model_kind == 3 or model_kind == 4:
                _NB_ACC_UPDATE(
                    sp, from_bit, to_bit, flags, W_sparse_f32,
                    acc_us_stack, acc_opp_stack,
                )
                _NB_ACC_UPDATE(
                    sp, from_bit, to_bit, flags,
                    W_sparse_mirror_f32,
                    acc_us_mirror_stack, acc_opp_mirror_stack,
                )
            do_lmr = (
                mode == 0
                and depth >= _NB_LMR_MIN_DEPTH
                and next_idx >= _NB_LMR_MIN_MOVE_IDX
                and (flags & _NB_U64(5)) == _NB_U64_0
                and (to_bit & _NB_RANK_8) == _NB_U64_0
            )
            edge = alpha + 1e-12
            if edge > 1.0:
                edge = 1.0
            if do_lmr:
                if edge > beta:
                    edge = beta
                low, high = _NB_CHILD_WINDOW(alpha, edge, discount)
                f_is_null[sp] = _np.int8(2)
                child_d = depth - 2
            elif edge > alpha and edge < beta:
                low, high = _NB_CHILD_WINDOW(alpha, edge, discount)
                f_is_null[sp] = _np.int8(1)
                child_d = depth - 1
            else:
                low, high = _NB_CHILD_WINDOW(alpha, beta, discount)
                f_is_null[sp] = _np.int8(0)
                child_d = depth - 1
            sp += 1
            f_us[sp] = c_us
            f_them[sp] = c_them
            f_ep[sp] = c_ep
            f_depth[sp] = child_d
            f_alpha[sp] = low
            f_beta[sp] = high
            f_mode[sp] = mode
            f_is_pv[sp] = _np.int8(0)
            f_has_ev[sp] = _np.int8(0)
            f_pruned[sp] = _np.int8(0)
            have_child = False

    @_njit(nogil=True, cache=True)
    def _NB_CHOOSE_PLAY(
        us,
        them,
        ep,
        max_depth,
        discount,
        model_kind,
        W_h,
        b_h,
        W_hT,
        W_h2,
        b_h2,
        W_o,
        b_o,
        W_hT_f32,
        W_v4_f32,
        b_h_f32,
        W_o_f32,
        b_o_f32,
        W_sparse_f32,
        b_sparse_f32,
        Wo_sparse_f32,
        bo_sparse_f32,
        sparse_mirror_idx,
        W_sparse_mirror_f32,
        acc_us_mirror_stack,
        acc_opp_mirror_stack,
        sparse_qa,
        sparse_scale,
        W_sparse_pair_i16,
        Wo_sparse_pair_i16,
        scratch_acc_uv_i16,
        scratch_acc_uv_i32,
        sparse_use_i16_acc,
        tt_keys,
        tt_depths,
        tt_flags,
        tt_values,
        tt_moves,
        leaf_keys,
        leaf_vals,
        history,
        control,
        moves_stack,
        tmp_feats,
        scratch_h1,
        scratch_acc,
        scratch_acc_f32,
        scratch_nz_idx,
        scratch_nz_val,
        acc_us_stack,
        acc_opp_stack,
    ):
        """Iterative-deepening PVS + aspiration search returning best move."""
        moves_buf = moves_stack[0]
        num_moves = _NB_GEN_ORDERED(us, them, ep, moves_buf)
        if num_moves == 0:
            return _NB_U64_0, _NB_U64_0, _NB_U64_0, False, _np.int64(0)
        best_from = moves_buf[0, 0]
        best_to = moves_buf[0, 1]
        best_flags = moves_buf[0, 2]
        completed = _np.int64(0)
        if control[0] != 0.0:
            return best_from, best_to, best_flags, True, completed
        history >>= 1
        max_stack = moves_stack.shape[0]
        f_us = _np.empty(max_stack, dtype=_np.uint64)
        f_them = _np.empty(max_stack, dtype=_np.uint64)
        f_ep = _np.empty(max_stack, dtype=_np.uint64)
        f_depth = _np.empty(max_stack, dtype=_np.int64)
        f_alpha = _np.empty(max_stack, dtype=_np.float64)
        f_beta = _np.empty(max_stack, dtype=_np.float64)
        f_alpha_orig = _np.empty(max_stack, dtype=_np.float64)
        f_beta_orig = _np.empty(max_stack, dtype=_np.float64)
        f_best = _np.empty(max_stack, dtype=_np.float64)
        f_best_from = _np.empty(max_stack, dtype=_np.uint64)
        f_best_to = _np.empty(max_stack, dtype=_np.uint64)
        f_best_flags = _np.empty(max_stack, dtype=_np.uint64)
        f_num_moves = _np.empty(max_stack, dtype=_np.int64)
        f_move_idx = _np.empty(max_stack, dtype=_np.int64)
        f_tt_key = _np.empty(max_stack, dtype=_np.uint64)
        f_tt_index = _np.empty(max_stack, dtype=_np.int64)
        f_storable = _np.empty(max_stack, dtype=_np.int8)
        f_proven_lb = _np.empty(max_stack, dtype=_np.float64)
        f_is_null = _np.empty(max_stack, dtype=_np.int8)
        f_mode = _np.empty(max_stack, dtype=_np.int8)
        f_is_pv = _np.empty(max_stack, dtype=_np.int8)
        f_static_ev = _np.empty(max_stack, dtype=_np.float64)
        f_has_ev = _np.empty(max_stack, dtype=_np.int8)
        f_pruned = _np.empty(max_stack, dtype=_np.int8)
        node_tick = _np.zeros(1, dtype=_np.int64)
        is_undisc = discount == 1.0
        half_gap = 0.5 * (1.0 - discount)
        remaining_bound = _NB_REMAINING_BOUND(us, them)
        prev_score = 0.5
        for depth in range(1, max_depth + 1):
            if control[0] != 0.0:
                break
            if depth >= 3:
                delta = 0.06
                asp_low = prev_score - delta
                asp_high = prev_score + delta
                if asp_low < 0.0:
                    asp_low = 0.0
                if asp_high > 1.0:
                    asp_high = 1.0
            else:
                delta = 1.0
                asp_low = 0.0
                asp_high = 1.0
            aborted = False
            local_best = 0
            local_value = -1.0
            while True:
                alpha = asp_low
                beta = asp_high
                local_best = 0
                local_value = -1.0
                for k in range(num_moves):
                    if control[0] != 0.0:
                        aborted = True
                        break
                    from_bit = moves_buf[k, 0]
                    to_bit = moves_buf[k, 1]
                    flags = moves_buf[k, 2]
                    if to_bit & _NB_RANK_8:
                        value = 1.0
                    else:
                        c_us, c_them, c_ep = _NB_APPLY_MOVE(
                            us, them, ep, from_bit, to_bit, flags
                        )
                        if k == 0:
                            low, high = _NB_CHILD_WINDOW(alpha, beta, discount)
                            opponent = _NB_SEARCH_ITER(
                                c_us, c_them, c_ep, depth - 1, low, high,
                                discount, model_kind, W_h, b_h, W_hT,
                                W_h2, b_h2, W_o, b_o,
                                W_hT_f32, W_v4_f32, b_h_f32, W_o_f32, b_o_f32,
                                W_sparse_f32, b_sparse_f32,
                                Wo_sparse_f32, bo_sparse_f32,
                                sparse_mirror_idx,
                                W_sparse_mirror_f32,
                                acc_us_mirror_stack,
                                acc_opp_mirror_stack,
                                sparse_qa, sparse_scale,
                                W_sparse_pair_i16, Wo_sparse_pair_i16,
                                scratch_acc_uv_i16, scratch_acc_uv_i32,
                                sparse_use_i16_acc,
                                tt_keys, tt_depths, tt_flags, tt_values,
                                tt_moves, leaf_keys, leaf_vals, history,
                                control, moves_stack, tmp_feats, scratch_h1,
                                scratch_acc, scratch_acc_f32,
                                scratch_nz_idx, scratch_nz_val,
                                acc_us_stack, acc_opp_stack,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best,
                                f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index,
                                f_storable, f_proven_lb, f_is_null,
                                f_mode, f_is_pv, f_static_ev, f_has_ev,
                                f_pruned, node_tick,
                            )
                        else:
                            edge = alpha + 1e-12
                            if edge > beta:
                                edge = beta
                            low, high = _NB_CHILD_WINDOW(alpha, edge, discount)
                            opponent = _NB_SEARCH_ITER(
                                c_us, c_them, c_ep, depth - 1, low, high,
                                discount, model_kind, W_h, b_h, W_hT,
                                W_h2, b_h2, W_o, b_o,
                                W_hT_f32, W_v4_f32, b_h_f32, W_o_f32, b_o_f32,
                                W_sparse_f32, b_sparse_f32,
                                Wo_sparse_f32, bo_sparse_f32,
                                sparse_mirror_idx,
                                W_sparse_mirror_f32,
                                acc_us_mirror_stack,
                                acc_opp_mirror_stack,
                                sparse_qa, sparse_scale,
                                W_sparse_pair_i16, Wo_sparse_pair_i16,
                                scratch_acc_uv_i16, scratch_acc_uv_i32,
                                sparse_use_i16_acc,
                                tt_keys, tt_depths, tt_flags, tt_values,
                                tt_moves, leaf_keys, leaf_vals, history,
                                control, moves_stack, tmp_feats, scratch_h1,
                                scratch_acc, scratch_acc_f32,
                                scratch_nz_idx, scratch_nz_val,
                                acc_us_stack, acc_opp_stack,
                                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                f_alpha_orig, f_beta_orig, f_best,
                                f_best_from, f_best_to, f_best_flags,
                                f_num_moves, f_move_idx, f_tt_key, f_tt_index,
                                f_storable, f_proven_lb, f_is_null,
                                f_mode, f_is_pv, f_static_ev, f_has_ev,
                                f_pruned, node_tick,
                            )
                            if opponent >= 0.0:
                                v_probe = (
                                    0.5
                                    if opponent == 0.5
                                    else (
                                        1.0 - opponent
                                        if is_undisc
                                        else half_gap
                                        + discount * (1.0 - opponent)
                                    )
                                )
                                if v_probe > alpha and v_probe < beta:
                                    low, high = _NB_CHILD_WINDOW(
                                        alpha, beta, discount
                                    )
                                    opponent = _NB_SEARCH_ITER(
                                        c_us, c_them, c_ep, depth - 1, low,
                                        high, discount, model_kind, W_h, b_h,
                                        W_hT, W_h2, b_h2, W_o, b_o,
                                        W_hT_f32, W_v4_f32, b_h_f32, W_o_f32,
                                        b_o_f32,
                                        W_sparse_f32, b_sparse_f32,
                                        Wo_sparse_f32, bo_sparse_f32,
                                        sparse_mirror_idx,
                                        W_sparse_mirror_f32,
                                        acc_us_mirror_stack,
                                        acc_opp_mirror_stack,
                                        sparse_qa, sparse_scale,
                                        W_sparse_pair_i16, Wo_sparse_pair_i16,
                                        scratch_acc_uv_i16, scratch_acc_uv_i32,
                                        sparse_use_i16_acc,
                                        tt_keys, tt_depths, tt_flags,
                                        tt_values, tt_moves, leaf_keys,
                                        leaf_vals, history, control,
                                        moves_stack, tmp_feats, scratch_h1,
                                        scratch_acc, scratch_acc_f32,
                                        scratch_nz_idx, scratch_nz_val,
                                        acc_us_stack, acc_opp_stack,
                                        f_us, f_them, f_ep, f_depth, f_alpha,
                                        f_beta, f_alpha_orig, f_beta_orig,
                                        f_best, f_best_from, f_best_to,
                                        f_best_flags, f_num_moves, f_move_idx,
                                        f_tt_key, f_tt_index, f_storable,
                                        f_proven_lb, f_is_null, f_mode,
                                        f_is_pv, f_static_ev, f_has_ev,
                                        f_pruned, node_tick,
                                    )
                        if opponent < 0.0:
                            aborted = True
                            break
                        if opponent == 0.5:
                            value = 0.5
                        else:
                            value = (
                                1.0 - opponent
                                if is_undisc
                                else half_gap + discount * (1.0 - opponent)
                            )
                            if value > _NEXTAFTER_1:
                                value = _NEXTAFTER_1
                    if value > local_value:
                        local_value = value
                        local_best = k
                    if value > alpha:
                        alpha = value
                    if alpha >= beta or alpha >= 1.0:
                        break
                if aborted:
                    break
                if asp_low > 0.0 and local_value <= asp_low:
                    delta *= 2.5
                    if delta > 0.4:
                        asp_low = 0.0
                        asp_high = 1.0
                    else:
                        asp_low = prev_score - delta
                        if asp_low < 0.0:
                            asp_low = 0.0
                    continue
                if asp_high < 1.0 and local_value >= asp_high:
                    delta *= 2.5
                    if delta > 0.4:
                        asp_low = 0.0
                        asp_high = 1.0
                    else:
                        asp_high = prev_score + delta
                        if asp_high > 1.0:
                            asp_high = 1.0
                    continue
                break
            if aborted:
                break
            best_from = moves_buf[local_best, 0]
            best_to = moves_buf[local_best, 1]
            best_flags = moves_buf[local_best, 2]
            prev_score = local_value
            completed = _np.int64(depth)
            if local_value >= 1.0 or depth >= remaining_bound:
                break
            if local_best != 0:
                for col in range(3):
                    tmp = moves_buf[0, col]
                    moves_buf[0, col] = moves_buf[local_best, col]
                    moves_buf[local_best, col] = tmp
        return best_from, best_to, best_flags, True, completed

    @_njit(nogil=True, cache=True)
    def _NB_SCORE_PLAY(
        us,
        them,
        ep,
        max_depth,
        discount,
        model_kind,
        W_h,
        b_h,
        W_hT,
        W_h2,
        b_h2,
        W_o,
        b_o,
        W_hT_f32,
        W_v4_f32,
        b_h_f32,
        W_o_f32,
        b_o_f32,
        W_sparse_f32,
        b_sparse_f32,
        Wo_sparse_f32,
        bo_sparse_f32,
        sparse_mirror_idx,
        W_sparse_mirror_f32,
        acc_us_mirror_stack,
        acc_opp_mirror_stack,
        sparse_qa,
        sparse_scale,
        W_sparse_pair_i16,
        Wo_sparse_pair_i16,
        scratch_acc_uv_i16,
        scratch_acc_uv_i32,
        sparse_use_i16_acc,
        tt_keys,
        tt_depths,
        tt_flags,
        tt_values,
        tt_moves,
        leaf_keys,
        leaf_vals,
        history,
        control,
        moves_stack,
        tmp_feats,
        scratch_h1,
        scratch_acc,
        scratch_acc_f32,
        scratch_nz_idx,
        scratch_nz_val,
        acc_us_stack,
        acc_opp_stack,
    ):
        """Return ``(score, completed_depth)`` using iterative deepening."""
        max_stack = moves_stack.shape[0]
        f_us = _np.empty(max_stack, dtype=_np.uint64)
        f_them = _np.empty(max_stack, dtype=_np.uint64)
        f_ep = _np.empty(max_stack, dtype=_np.uint64)
        f_depth = _np.empty(max_stack, dtype=_np.int64)
        f_alpha = _np.empty(max_stack, dtype=_np.float64)
        f_beta = _np.empty(max_stack, dtype=_np.float64)
        f_alpha_orig = _np.empty(max_stack, dtype=_np.float64)
        f_beta_orig = _np.empty(max_stack, dtype=_np.float64)
        f_best = _np.empty(max_stack, dtype=_np.float64)
        f_best_from = _np.empty(max_stack, dtype=_np.uint64)
        f_best_to = _np.empty(max_stack, dtype=_np.uint64)
        f_best_flags = _np.empty(max_stack, dtype=_np.uint64)
        f_num_moves = _np.empty(max_stack, dtype=_np.int64)
        f_move_idx = _np.empty(max_stack, dtype=_np.int64)
        f_tt_key = _np.empty(max_stack, dtype=_np.uint64)
        f_tt_index = _np.empty(max_stack, dtype=_np.int64)
        f_storable = _np.empty(max_stack, dtype=_np.int8)
        f_proven_lb = _np.empty(max_stack, dtype=_np.float64)
        f_is_null = _np.empty(max_stack, dtype=_np.int8)
        f_mode = _np.empty(max_stack, dtype=_np.int8)
        f_is_pv = _np.empty(max_stack, dtype=_np.int8)
        f_static_ev = _np.empty(max_stack, dtype=_np.float64)
        f_has_ev = _np.empty(max_stack, dtype=_np.int8)
        f_pruned = _np.empty(max_stack, dtype=_np.int8)
        node_tick = _np.zeros(1, dtype=_np.int64)
        remaining_bound = _NB_REMAINING_BOUND(us, them)
        last_score = 0.5
        completed = _np.int64(0)
        for depth in range(1, max_depth + 1):
            if control[0] != 0.0:
                break
            if depth >= 3:
                delta = 0.06
                low = last_score - delta
                high = last_score + delta
                if low < 0.0:
                    low = 0.0
                if high > 1.0:
                    high = 1.0
            else:
                delta = 1.0
                low = 0.0
                high = 1.0
            aborted = False
            score = -1.0
            while True:
                score = _NB_SEARCH_ITER(
                    us, them, ep, depth, low, high, discount, model_kind,
                    W_h, b_h, W_hT, W_h2, b_h2, W_o, b_o,
                    W_hT_f32, W_v4_f32, b_h_f32, W_o_f32, b_o_f32,
                    W_sparse_f32, b_sparse_f32,
                    Wo_sparse_f32, bo_sparse_f32,
                    sparse_mirror_idx,
                    W_sparse_mirror_f32,
                    acc_us_mirror_stack,
                    acc_opp_mirror_stack,
                    sparse_qa, sparse_scale,
                    W_sparse_pair_i16, Wo_sparse_pair_i16,
                    scratch_acc_uv_i16, scratch_acc_uv_i32,
                    sparse_use_i16_acc,
                    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                    leaf_keys, leaf_vals, history, control, moves_stack,
                    tmp_feats, scratch_h1, scratch_acc, scratch_acc_f32,
                    scratch_nz_idx, scratch_nz_val,
                    acc_us_stack, acc_opp_stack,
                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                    f_alpha_orig, f_beta_orig, f_best, f_best_from,
                    f_best_to, f_best_flags, f_num_moves, f_move_idx,
                    f_tt_key, f_tt_index, f_storable, f_proven_lb,
                    f_is_null, f_mode, f_is_pv, f_static_ev, f_has_ev,
                    f_pruned, node_tick,
                )
                if score < 0.0:
                    aborted = True
                    break
                if low > 0.0 and score <= low:
                    delta *= 2.5
                    if delta > 0.4:
                        low = 0.0
                        high = 1.0
                    else:
                        low = last_score - delta
                        if low < 0.0:
                            low = 0.0
                    continue
                if high < 1.0 and score >= high:
                    delta *= 2.5
                    if delta > 0.4:
                        low = 0.0
                        high = 1.0
                    else:
                        high = last_score + delta
                        if high > 1.0:
                            high = 1.0
                    continue
                break
            if aborted:
                break
            last_score = score
            completed = _np.int64(depth)
            if depth >= remaining_bound or score >= 1.0 or score <= 0.0:
                break
        return last_score, completed

    @_njit(nogil=True, cache=True)
    def _NB_SMP_HELPER_LOOP(
        us,
        them,
        ep,
        start_depth,
        step_depth,
        max_depth,
        discount,
        model_kind,
        W_h, b_h, W_hT, W_h2, b_h2, W_o, b_o,
        W_hT_f32, W_v4_f32, b_h_f32, W_o_f32, b_o_f32,
        W_sparse_f32, b_sparse_f32, Wo_sparse_f32, bo_sparse_f32,
        sparse_mirror_idx, W_sparse_mirror_f32,
        acc_us_mirror_stack, acc_opp_mirror_stack,
        sparse_qa, sparse_scale,
        W_sparse_pair_i16, Wo_sparse_pair_i16,
        scratch_acc_uv_i16, scratch_acc_uv_i32, sparse_use_i16_acc,
        tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
        leaf_keys, leaf_vals, history, control, moves_stack,
        tmp_feats, scratch_h1, scratch_acc, scratch_acc_f32,
        scratch_nz_idx, scratch_nz_val, acc_us_stack, acc_opp_stack,
    ):
        """Run a staggered Lazy SMP helper search populating shared TT/leaf."""
        max_stack = moves_stack.shape[0]
        f_us = _np.empty(max_stack, dtype=_np.uint64)
        f_them = _np.empty(max_stack, dtype=_np.uint64)
        f_ep = _np.empty(max_stack, dtype=_np.uint64)
        f_depth = _np.empty(max_stack, dtype=_np.int64)
        f_alpha = _np.empty(max_stack, dtype=_np.float64)
        f_beta = _np.empty(max_stack, dtype=_np.float64)
        f_alpha_orig = _np.empty(max_stack, dtype=_np.float64)
        f_beta_orig = _np.empty(max_stack, dtype=_np.float64)
        f_best = _np.empty(max_stack, dtype=_np.float64)
        f_best_from = _np.empty(max_stack, dtype=_np.uint64)
        f_best_to = _np.empty(max_stack, dtype=_np.uint64)
        f_best_flags = _np.empty(max_stack, dtype=_np.uint64)
        f_num_moves = _np.empty(max_stack, dtype=_np.int64)
        f_move_idx = _np.empty(max_stack, dtype=_np.int64)
        f_tt_key = _np.empty(max_stack, dtype=_np.uint64)
        f_tt_index = _np.empty(max_stack, dtype=_np.int64)
        f_storable = _np.empty(max_stack, dtype=_np.int8)
        f_proven_lb = _np.empty(max_stack, dtype=_np.float64)
        f_is_null = _np.empty(max_stack, dtype=_np.int8)
        f_mode = _np.empty(max_stack, dtype=_np.int8)
        f_is_pv = _np.empty(max_stack, dtype=_np.int8)
        f_static_ev = _np.empty(max_stack, dtype=_np.float64)
        f_has_ev = _np.empty(max_stack, dtype=_np.int8)
        f_pruned = _np.empty(max_stack, dtype=_np.int8)
        node_tick = _np.zeros(1, dtype=_np.int64)
        remaining_bound = _NB_REMAINING_BOUND(us, them)
        last_score = 0.5
        depth = start_depth
        while depth <= max_depth and control[0] == 0.0:
            if depth >= 3:
                delta = 0.06
                low = max(0.0, last_score - delta)
                high = min(1.0, last_score + delta)
            else:
                delta = 1.0
                low = 0.0
                high = 1.0
            score = -1.0
            while control[0] == 0.0:
                score = _NB_SEARCH_ITER(
                    us, them, ep, depth, low, high, discount, model_kind,
                    W_h, b_h, W_hT, W_h2, b_h2, W_o, b_o,
                    W_hT_f32, W_v4_f32, b_h_f32, W_o_f32, b_o_f32,
                    W_sparse_f32, b_sparse_f32,
                    Wo_sparse_f32, bo_sparse_f32,
                    sparse_mirror_idx, W_sparse_mirror_f32,
                    acc_us_mirror_stack, acc_opp_mirror_stack,
                    sparse_qa, sparse_scale,
                    W_sparse_pair_i16, Wo_sparse_pair_i16,
                    scratch_acc_uv_i16, scratch_acc_uv_i32,
                    sparse_use_i16_acc,
                    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                    leaf_keys, leaf_vals, history, control, moves_stack,
                    tmp_feats, scratch_h1, scratch_acc, scratch_acc_f32,
                    scratch_nz_idx, scratch_nz_val,
                    acc_us_stack, acc_opp_stack,
                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                    f_alpha_orig, f_beta_orig, f_best, f_best_from,
                    f_best_to, f_best_flags, f_num_moves, f_move_idx,
                    f_tt_key, f_tt_index, f_storable, f_proven_lb,
                    f_is_null, f_mode, f_is_pv, f_static_ev, f_has_ev,
                    f_pruned, node_tick,
                )
                if score < 0.0:
                    break
                if low > 0.0 and score <= low:
                    delta *= 2.5
                    if delta > 0.4:
                        low = 0.0
                        high = 1.0
                    else:
                        low = max(0.0, last_score - delta)
                    continue
                if high < 1.0 and score >= high:
                    delta *= 2.5
                    if delta > 0.4:
                        low = 0.0
                        high = 1.0
                    else:
                        high = min(1.0, last_score + delta)
                    continue
                break
            if score < 0.0:
                break
            last_score = score
            if depth >= remaining_bound or score >= 1.0 or score <= 0.0:
                break
            depth += step_depth

    class NumbaPlayBackend:
        """Persistent Numba tables and cancellation plumbing for one chooser."""

        def __init__(
            self,
            model: Model,
            *,
            discount: float,
            threads: int | None = None,
        ) -> None:
            """Allocate persistent tables and warm up the compiled kernels.

            ``discount`` must be a finite number in ``(0, 1]``. ``threads``
            sets the Lazy SMP worker count for unbounded/time-limited live
            searches (defaults to ``DEFAULT_SEARCH_THREADS`` when ``None``).
            One backend serializes top-level calls; helpers share only the
            lockless XOR-checksummed TT and leaf tables.

            Raises:
                ValueError: If ``discount`` or ``threads`` is invalid.
            """
            if not _ensure_numba_play_helpers():
                raise RuntimeError("Numba play helpers are unavailable")
            if isinstance(discount, bool) or not isinstance(
                discount, (int, float)
            ):
                raise ValueError("discount must be a finite number in (0, 1]")
            try:
                valid_discount = math.isfinite(discount) and (
                    0.0 < discount <= 1.0
                )
            except OverflowError:
                valid_discount = False
            if not valid_discount:
                raise ValueError("discount must be a finite number in (0, 1]")
            is_sparse_v6 = isinstance(model, SparsePairwiseNetwork)
            is_sparse = isinstance(model, SparseSCReLUNetwork)
            is_hybrid = isinstance(model, HybridSCReLUNetwork)
            is_2layer = hasattr(model, "hidden2_weights")
            expected_dim = (
                SPARSE_V6_FEATURE_DIM
                if is_sparse_v6
                else (
                    SPARSE_FEATURE_DIM
                    if is_sparse
                    else (HYBRID_FEATURE_DIM if is_hybrid else _NB_FEATURE_DIM)
                )
            )
            if int(model.input_dim) != expected_dim:
                raise ValueError(
                    f"expected {expected_dim} features, got {model.input_dim}"
                )
            self.model = model
            self.is_2layer = is_2layer
            self.model_kind = _np.int8(
                4
                if is_sparse_v6
                else (
                    3
                    if is_sparse
                    else (2 if is_hybrid else (1 if is_2layer else 0))
                )
            )
            self.discount = float(discount)
            h_dim = int(model.hidden_dim)
            if is_sparse_v6:
                model._validate()
                f32_max = float(_np.finfo(_np.float32).max)
                raw_input = _np.asarray(model.input_weights, dtype=_np.float64)
                raw_bias = _np.asarray(model.hidden_bias, dtype=_np.float64)
                raw_output = _np.asarray(
                    model.output_weights, dtype=_np.float64
                )
                for arr in (raw_input, raw_bias, raw_output):
                    if not _np.all(_np.isfinite(arr)) or (
                        arr.size and float(_np.max(_np.abs(arr))) > f32_max
                    ):
                        raise ValueError(
                            "sparse-v6 model weights must be finite in float32"
                        )
                qa, qb, qscale = _sparse_quant_scales(
                    model.input_weights,
                    model.hidden_bias,
                    [model.output_weights],
                )
                wi = _np.rint(raw_input * qa)
                bi = _np.rint(raw_bias * qa)
                wo = _np.rint(raw_output * qb)
                if (
                    (wi.size and float(_np.max(_np.abs(wi))) > 32767.0)
                    or (bi.size and float(_np.max(_np.abs(bi))) > 32767.0)
                    or (wo.size and float(_np.max(_np.abs(wo))) > 32767.0)
                ):
                    raise ValueError(
                        "sparse-v6 weights exceed int16 quantization range"
                    )
                half = int(model.half_hidden)
                pdim = int(model.pair_dim)
                self.W_sparse_f32 = _np.ascontiguousarray(wi.astype(_np.int16))
                self.W_sparse_mirror_f32 = _np.ascontiguousarray(
                    self.W_sparse_f32[
                        _np.asarray(SPARSE_V6_MIRROR_INDEX, dtype=_np.intp)
                    ]
                )
                self.b_sparse_f32 = _np.ascontiguousarray(bi.astype(_np.int16))
                wo_full = _np.zeros((1, 2 * half), dtype=_np.int16)
                wo_full[0, :pdim] = wo.astype(_np.int16)
                self.Wo_sparse_f32 = _np.zeros((1, half), dtype=_np.int16)
                self.Wo_sparse_pair_i16 = _np.ascontiguousarray(wo_full)
                self.bo_sparse_f32 = _np.asarray(
                    [float(model.output_bias)], dtype=_np.float64
                )
                self.sparse_qa = _np.int32(qa)
                self.sparse_scale = _np.float64(qscale)
                self.sparse_mirror_idx = _np.asarray(
                    SPARSE_V6_MIRROR_INDEX, dtype=_np.int32
                )
                self.W_sparse_pair_i16 = _np.ascontiguousarray(
                    _np.concatenate(
                        [self.W_sparse_f32, self.W_sparse_mirror_f32], axis=1
                    )
                )
                self.scratch_acc_uv_i16 = _np.empty(2 * half, dtype=_np.int16)
                self.scratch_acc_uv_i32 = _np.empty(2 * half, dtype=_np.int32)
                self.sparse_use_i16_acc = _sparse_i16_acc_is_safe(
                    self.W_sparse_pair_i16, self.b_sparse_f32, half, qa
                )
                self.W_h = _np.zeros((1, 1), dtype=_np.float64)
                self.W_hT = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h = _np.zeros(1, dtype=_np.float64)
                self.W_h2 = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h2 = _np.zeros(1, dtype=_np.float64)
                self.W_o = _np.zeros(1, dtype=_np.float64)
                self.W_hT_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.W_v4_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.b_h_f32 = _np.zeros(1, dtype=_np.float32)
                self.W_o_f32 = _np.zeros(1, dtype=_np.float32)
                self.scratch_h1 = _np.empty(1, dtype=_np.float64)
                self.scratch_acc = _np.empty(1, dtype=_np.float64)
                self.scratch_acc_f32 = _np.empty(half, dtype=_np.int32)
                self.scratch_nz_idx = _np.empty(
                    SPARSE_V6_FEATURE_DIM, dtype=_np.int32
                )
                self.scratch_nz_val = _np.empty(half, dtype=_np.int32)
                self.acc_us_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
                self.acc_opp_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
                self.acc_us_mirror_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
                self.acc_opp_mirror_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
            elif is_sparse:
                model._validate()
                f32_max = float(_np.finfo(_np.float32).max)
                raw_input = _np.asarray(
                    model.input_weights, dtype=_np.float64
                )
                raw_bias = _np.asarray(
                    model.hidden_bias, dtype=_np.float64
                )
                raw_output = _np.asarray(
                    model.output_weights, dtype=_np.float64
                )
                raw_out_bias = _np.asarray(
                    model.output_bias, dtype=_np.float64
                )
                for arr in (raw_input, raw_bias, raw_output, raw_out_bias):
                    if not _np.all(_np.isfinite(arr)) or (
                        arr.size and float(_np.max(_np.abs(arr))) > f32_max
                    ):
                        raise ValueError(
                            "sparse model weights must be finite in float32"
                        )
                qa, qb, qscale = _sparse_quant_scales(
                    model.input_weights,
                    model.hidden_bias,
                    model.output_weights,
                )
                wi = _np.rint(raw_input * qa)
                bi = _np.rint(raw_bias * qa)
                wo = _np.rint(raw_output * qb)
                if (
                    (wi.size and float(_np.max(_np.abs(wi))) > 32767.0)
                    or (bi.size and float(_np.max(_np.abs(bi))) > 32767.0)
                    or (wo.size and float(_np.max(_np.abs(wo))) > 32767.0)
                ):
                    raise ValueError(
                        "sparse model weights exceed int16 quantization range"
                    )
                self.W_sparse_f32 = _np.ascontiguousarray(
                    wi.astype(_np.int16)
                )
                self.W_sparse_mirror_f32 = _np.ascontiguousarray(
                    self.W_sparse_f32[
                        _np.asarray(SPARSE_MIRROR_INDEX, dtype=_np.intp)
                    ]
                )
                self.b_sparse_f32 = _np.ascontiguousarray(
                    bi.astype(_np.int16)
                )
                self.Wo_sparse_f32 = _np.ascontiguousarray(
                    wo.astype(_np.int16)
                )
                self.bo_sparse_f32 = _np.ascontiguousarray(
                    raw_out_bias.astype(_np.float64)
                )
                self.sparse_qa = _np.int32(qa)
                self.sparse_scale = _np.float64(qscale)
                self.sparse_mirror_idx = _np.asarray(
                    SPARSE_MIRROR_INDEX, dtype=_np.int32
                )
                half = int(model.half_hidden)
                self.W_sparse_pair_i16 = _np.ascontiguousarray(
                    _np.concatenate(
                        [self.W_sparse_f32, self.W_sparse_mirror_f32], axis=1
                    )
                )
                self.Wo_sparse_pair_i16 = _np.ascontiguousarray(
                    _np.concatenate(
                        [self.Wo_sparse_f32, self.Wo_sparse_f32], axis=1
                    )
                )
                self.scratch_acc_uv_i16 = _np.empty(2 * half, dtype=_np.int16)
                self.scratch_acc_uv_i32 = _np.empty(2 * half, dtype=_np.int32)
                self.sparse_use_i16_acc = _sparse_i16_acc_is_safe(
                    self.W_sparse_pair_i16, self.b_sparse_f32, half, qa
                )
                self.W_h = _np.zeros((1, 1), dtype=_np.float64)
                self.W_hT = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h = _np.zeros(1, dtype=_np.float64)
                self.W_h2 = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h2 = _np.zeros(1, dtype=_np.float64)
                self.W_o = _np.zeros(1, dtype=_np.float64)
                self.W_hT_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.W_v4_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.b_h_f32 = _np.zeros(1, dtype=_np.float32)
                self.W_o_f32 = _np.zeros(1, dtype=_np.float32)
                self.scratch_h1 = _np.empty(1, dtype=_np.float64)
                self.scratch_acc = _np.empty(1, dtype=_np.float64)
                self.scratch_acc_f32 = _np.empty(half, dtype=_np.int32)
                self.scratch_nz_idx = _np.empty(
                    SPARSE_FEATURE_DIM, dtype=_np.int32
                )
                self.scratch_nz_val = _np.empty(half, dtype=_np.int32)
                self.acc_us_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
                self.acc_opp_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
                self.acc_us_mirror_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
                self.acc_opp_mirror_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, half), dtype=_np.int32
                )
            elif is_hybrid:
                self.W_h = _np.zeros((1, 1), dtype=_np.float64)
                self.W_hT = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h = _np.zeros(1, dtype=_np.float64)
                self.W_h2 = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h2 = _np.zeros(1, dtype=_np.float64)
                self.W_o = _np.zeros(1, dtype=_np.float64)
                f32_max = float(_np.finfo(_np.float32).max)
                raw_hidden = _np.asarray(
                    model.hidden_weights, dtype=_np.float64
                )
                raw_bias = _np.asarray(model.hidden_bias, dtype=_np.float64)
                raw_output = _np.asarray(
                    model.output_weights, dtype=_np.float64
                )
                for arr in (raw_hidden, raw_bias, raw_output):
                    if not _np.all(_np.isfinite(arr)) or (
                        arr.size and float(_np.max(_np.abs(arr))) > f32_max
                    ):
                        raise ValueError(
                            "hybrid model weights must be finite in float32"
                        )
                self.W_hT_f32 = _np.ascontiguousarray(
                    raw_hidden.astype(_np.float32).T
                )
                self.W_v4_f32 = _np.ascontiguousarray(self.W_hT_f32[96:180])
                self.b_h_f32 = _np.ascontiguousarray(
                    raw_bias.astype(_np.float32)
                )
                self.W_o_f32 = _np.ascontiguousarray(
                    raw_output.astype(_np.float32)
                )
                if not (
                    _np.all(_np.isfinite(self.W_hT_f32))
                    and _np.all(_np.isfinite(self.b_h_f32))
                    and _np.all(_np.isfinite(self.W_o_f32))
                ):
                    raise ValueError(
                        "hybrid model weights must be finite in float32"
                    )
                self.scratch_h1 = _np.empty(1, dtype=_np.float64)
                self.scratch_acc = _np.empty(1, dtype=_np.float64)
                self.scratch_acc_f32 = _np.empty(h_dim, dtype=_np.float32)
                self.scratch_nz_idx = _np.empty(84, dtype=_np.int32)
                self.scratch_nz_val = _np.empty(84, dtype=_np.float32)
                self.acc_us_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, h_dim), dtype=_np.float32
                )
                self.acc_opp_stack = _np.empty(
                    (_NB_PLAY_STACK_DEPTH, h_dim), dtype=_np.float32
                )
            else:
                self.W_h = _np.asarray(model.hidden_weights, dtype=_np.float64)
                self.W_hT = _np.ascontiguousarray(
                    self.W_h.T, dtype=_np.float64
                )
                self.b_h = _np.asarray(model.hidden_bias, dtype=_np.float64)
                if is_2layer:
                    self.W_h2 = _np.asarray(
                        model.hidden2_weights, dtype=_np.float64
                    )
                    self.b_h2 = _np.asarray(
                        model.hidden2_bias, dtype=_np.float64
                    )
                else:
                    self.W_h2 = _np.zeros((1, 1), dtype=_np.float64)
                    self.b_h2 = _np.zeros(1, dtype=_np.float64)
                self.W_o = _np.asarray(model.output_weights, dtype=_np.float64)
                self.W_hT_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.W_v4_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.b_h_f32 = _np.zeros(1, dtype=_np.float32)
                self.W_o_f32 = _np.zeros(1, dtype=_np.float32)
                self.scratch_h1 = _np.empty(h_dim, dtype=_np.float64)
                self.scratch_acc = _np.empty(h_dim, dtype=_np.float64)
                self.scratch_acc_f32 = _np.empty(1, dtype=_np.float32)
                self.scratch_nz_idx = _np.empty(1, dtype=_np.int32)
                self.scratch_nz_val = _np.empty(1, dtype=_np.float32)
                self.acc_us_stack = _np.empty((1, 1), dtype=_np.float32)
                self.acc_opp_stack = _np.empty((1, 1), dtype=_np.float32)
            if not is_sparse and not is_sparse_v6:
                self.W_sparse_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.W_sparse_mirror_f32 = _np.zeros(
                    (1, 1), dtype=_np.float32
                )
                self.b_sparse_f32 = _np.zeros(1, dtype=_np.float32)
                self.Wo_sparse_f32 = _np.zeros((1, 1), dtype=_np.float32)
                self.bo_sparse_f32 = _np.zeros(1, dtype=_np.float32)
                self.sparse_mirror_idx = _np.zeros(1, dtype=_np.int32)
                self.acc_us_mirror_stack = _np.empty(
                    (1, 1), dtype=_np.float32
                )
                self.acc_opp_mirror_stack = _np.empty(
                    (1, 1), dtype=_np.float32
                )
                self.sparse_qa = _np.int32(0)
                self.sparse_scale = _np.float64(1.0)
                self.W_sparse_pair_i16 = _np.zeros((1, 2), dtype=_np.int16)
                self.Wo_sparse_pair_i16 = _np.zeros((1, 2), dtype=_np.int16)
                self.scratch_acc_uv_i16 = _np.empty(2, dtype=_np.int16)
                self.scratch_acc_uv_i32 = _np.empty(2, dtype=_np.int32)
                self.sparse_use_i16_acc = False
            if is_sparse or is_sparse_v6:
                self.b_o = 0.0
            else:
                self.b_o = float(model.output_bias)
            self.b_o_f32 = _np.float32(self.b_o)
            # 2-tier depth-independent TT (same total _NB_TT_SIZE slots).
            self.tt_keys = _np.zeros(_NB_TT_SIZE, dtype=_np.uint64)
            self.tt_depths = _np.zeros(_NB_TT_SIZE, dtype=_np.int8)
            self.tt_flags = _np.zeros(_NB_TT_SIZE, dtype=_np.int8)
            self.tt_values = _np.zeros(_NB_TT_SIZE, dtype=_np.float64)
            self.tt_moves = _np.full(_NB_TT_SIZE, -1, dtype=_np.int32)
            self.leaf_keys = _np.zeros(_NB_LEAF_CACHE_SIZE, dtype=_np.uint64)
            self.leaf_vals = _np.zeros(_NB_LEAF_CACHE_SIZE, dtype=_np.float64)
            self.history = _np.zeros(4096, dtype=_np.int32)
            self.moves_stack = _np.empty(
                (_NB_PLAY_STACK_DEPTH, 64, 3), dtype=_np.uint64
            )
            self.tmp_feats = _np.empty(_NB_FEATURE_DIM, dtype=_np.float64)
            if threads is None:
                n_threads = DEFAULT_SEARCH_THREADS
            else:
                if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
                    raise ValueError("threads must be a positive integer")
                n_threads = threads
            self.num_threads = n_threads
            self._smp_helpers: list[dict[str, object]] = []
            for _ in range(n_threads - 1):
                self._smp_helpers.append(
                    {
                        "history": _np.zeros(4096, dtype=_np.int32),
                        "moves_stack": _np.empty_like(self.moves_stack),
                        "tmp_feats": _np.empty_like(self.tmp_feats),
                        "scratch_h1": _np.empty_like(self.scratch_h1),
                        "scratch_acc": _np.empty_like(self.scratch_acc),
                        "scratch_acc_f32": _np.empty_like(self.scratch_acc_f32),
                        "scratch_nz_idx": _np.empty_like(self.scratch_nz_idx),
                        "scratch_nz_val": _np.empty_like(self.scratch_nz_val),
                        "acc_us_stack": _np.empty_like(self.acc_us_stack),
                        "acc_opp_stack": _np.empty_like(self.acc_opp_stack),
                        "acc_us_mirror_stack": _np.empty_like(
                            self.acc_us_mirror_stack
                        ),
                        "acc_opp_mirror_stack": _np.empty_like(
                            self.acc_opp_mirror_stack
                        ),
                        "scratch_acc_uv_i16": _np.empty_like(
                            self.scratch_acc_uv_i16
                        ),
                        "scratch_acc_uv_i32": _np.empty_like(
                            self.scratch_acc_uv_i32
                        ),
                    }
                )
            self.last_completed_depth = 0
            self.last_exact_move = False
            self._exact_tt: tuple[object, ...] | None = None
            self._exact_scratch: tuple[object, ...] | None = None
            self._dfpn_tt: tuple[object, ...] | None = None
            self._dfpn_scratch: tuple[object, ...] | None = None
            self.exact_ready = False
            self._exact_ready_event = threading.Event()
            self._warmup()
            self._exact_warm_thread = threading.Thread(
                target=self._warmup_exact,
                name="pawnrace-exact-init",
                daemon=True,
            )
            self._exact_warm_thread.start()

        def _run_kernel(
            self,
            us: int,
            them: int,
            ep: int,
            max_depth: int,
            control: _np.ndarray,
        ) -> tuple[tuple[int, int, int] | None, int]:
            fb, tb, fl, ok, completed = _NB_CHOOSE_PLAY(
                _NB_U64(us),
                _NB_U64(them),
                _NB_U64(ep),
                _np.int64(max_depth),
                _np.float64(self.discount),
                self.model_kind,
                self.W_h,
                self.b_h,
                self.W_hT,
                self.W_h2,
                self.b_h2,
                self.W_o,
                self.b_o,
                self.W_hT_f32,
                self.W_v4_f32,
                self.b_h_f32,
                self.W_o_f32,
                self.b_o_f32,
                self.W_sparse_f32,
                self.b_sparse_f32,
                self.Wo_sparse_f32,
                self.bo_sparse_f32,
                self.sparse_mirror_idx,
                self.W_sparse_mirror_f32,
                self.acc_us_mirror_stack,
                self.acc_opp_mirror_stack,
                self.sparse_qa,
                self.sparse_scale,
                self.W_sparse_pair_i16,
                self.Wo_sparse_pair_i16,
                self.scratch_acc_uv_i16,
                self.scratch_acc_uv_i32,
                self.sparse_use_i16_acc,
                self.tt_keys,
                self.tt_depths,
                self.tt_flags,
                self.tt_values,
                self.tt_moves,
                self.leaf_keys,
                self.leaf_vals,
                self.history,
                control,
                self.moves_stack,
                self.tmp_feats,
                self.scratch_h1,
                self.scratch_acc,
                self.scratch_acc_f32,
                self.scratch_nz_idx,
                self.scratch_nz_val,
                self.acc_us_stack,
                self.acc_opp_stack,
            )
            completed_int = int(completed)
            self.last_completed_depth = completed_int
            if not ok:
                return None, completed_int
            return (int(fb), int(tb), int(fl)), completed_int

        def score_position(
            self,
            us: int,
            them: int,
            ep: int,
            max_depth: int,
            *,
            control: object | None = None,
        ) -> tuple[float, int]:
            """Return ``(value, completed_depth)`` sharing this backend's TT."""
            if (
                isinstance(max_depth, bool)
                or not isinstance(max_depth, int)
                or max_depth <= 0
            ):
                raise ValueError("max_depth must be a positive integer")
            control_arr = (
                _np.zeros(1, dtype=_np.float64) if control is None else control
            )
            score, completed = _NB_SCORE_PLAY(
                _NB_U64(us),
                _NB_U64(them),
                _NB_U64(ep),
                _np.int64(min(max_depth, _NB_UNBOUNDED_DEPTH)),
                _np.float64(self.discount),
                self.model_kind,
                self.W_h,
                self.b_h,
                self.W_hT,
                self.W_h2,
                self.b_h2,
                self.W_o,
                self.b_o,
                self.W_hT_f32,
                self.W_v4_f32,
                self.b_h_f32,
                self.W_o_f32,
                self.b_o_f32,
                self.W_sparse_f32,
                self.b_sparse_f32,
                self.Wo_sparse_f32,
                self.bo_sparse_f32,
                self.sparse_mirror_idx,
                self.W_sparse_mirror_f32,
                self.acc_us_mirror_stack,
                self.acc_opp_mirror_stack,
                self.sparse_qa,
                self.sparse_scale,
                self.W_sparse_pair_i16,
                self.Wo_sparse_pair_i16,
                self.scratch_acc_uv_i16,
                self.scratch_acc_uv_i32,
                self.sparse_use_i16_acc,
                self.tt_keys,
                self.tt_depths,
                self.tt_flags,
                self.tt_values,
                self.tt_moves,
                self.leaf_keys,
                self.leaf_vals,
                self.history,
                control_arr,
                self.moves_stack,
                self.tmp_feats,
                self.scratch_h1,
                self.scratch_acc,
                self.scratch_acc_f32,
                self.scratch_nz_idx,
                self.scratch_nz_val,
                self.acc_us_stack,
                self.acc_opp_stack,
            )
            return float(score), int(completed)

        def _warmup(self) -> None:
            control = _np.zeros(1, dtype=_np.float64)
            control[0] = 1.0
            self._run_kernel(1 << 8, 1 << 47, 0, 1, control)
            _NB_SCORE_PLAY(
                _NB_U64(1 << 8),
                _NB_U64(1 << 47),
                _NB_U64(0),
                _np.int64(1),
                _np.float64(self.discount),
                self.model_kind,
                self.W_h,
                self.b_h,
                self.W_hT,
                self.W_h2,
                self.b_h2,
                self.W_o,
                self.b_o,
                self.W_hT_f32,
                self.W_v4_f32,
                self.b_h_f32,
                self.W_o_f32,
                self.b_o_f32,
                self.W_sparse_f32,
                self.b_sparse_f32,
                self.Wo_sparse_f32,
                self.bo_sparse_f32,
                self.sparse_mirror_idx,
                self.W_sparse_mirror_f32,
                self.acc_us_mirror_stack,
                self.acc_opp_mirror_stack,
                self.sparse_qa,
                self.sparse_scale,
                self.W_sparse_pair_i16,
                self.Wo_sparse_pair_i16,
                self.scratch_acc_uv_i16,
                self.scratch_acc_uv_i32,
                self.sparse_use_i16_acc,
                self.tt_keys,
                self.tt_depths,
                self.tt_flags,
                self.tt_values,
                self.tt_moves,
                self.leaf_keys,
                self.leaf_vals,
                self.history,
                control,
                self.moves_stack,
                self.tmp_feats,
                self.scratch_h1,
                self.scratch_acc,
                self.scratch_acc_f32,
                self.scratch_nz_idx,
                self.scratch_nz_val,
                self.acc_us_stack,
                self.acc_opp_stack,
            )
            if self._smp_helpers:
                hs = self._smp_helpers[0]
                _NB_SMP_HELPER_LOOP(
                    _NB_U64(1 << 8), _NB_U64(1 << 47), _NB_U64(0),
                    _np.int64(1), _np.int64(1), _np.int64(1),
                    _np.float64(self.discount), self.model_kind,
                    self.W_h, self.b_h, self.W_hT, self.W_h2, self.b_h2,
                    self.W_o, self.b_o, self.W_hT_f32, self.W_v4_f32,
                    self.b_h_f32, self.W_o_f32, self.b_o_f32,
                    self.W_sparse_f32, self.b_sparse_f32,
                    self.Wo_sparse_f32, self.bo_sparse_f32,
                    self.sparse_mirror_idx, self.W_sparse_mirror_f32,
                    hs["acc_us_mirror_stack"], hs["acc_opp_mirror_stack"],
                    self.sparse_qa, self.sparse_scale,
                    self.W_sparse_pair_i16, self.Wo_sparse_pair_i16,
                    hs["scratch_acc_uv_i16"], hs["scratch_acc_uv_i32"],
                    self.sparse_use_i16_acc,
                    self.tt_keys, self.tt_depths, self.tt_flags,
                    self.tt_values, self.tt_moves,
                    self.leaf_keys, self.leaf_vals,
                    hs["history"], control,
                    hs["moves_stack"], hs["tmp_feats"],
                    hs["scratch_h1"], hs["scratch_acc"],
                    hs["scratch_acc_f32"], hs["scratch_nz_idx"],
                    hs["scratch_nz_val"],
                    hs["acc_us_stack"], hs["acc_opp_stack"],
                )

        def _ensure_exact_scratch(self) -> tuple[object, ...]:
            if self._exact_scratch is None:
                st = _NB_PLAY_STACK_DEPTH
                self._exact_scratch = (
                    _np.empty((st, 64, 3), dtype=_np.uint64),
                    _np.empty((st, 64), dtype=_np.int32),
                    _np.full((st, 2), -1, dtype=_np.int32),
                    _np.zeros(4096, dtype=_np.int32),
                    _np.empty(st, dtype=_np.uint64),
                    _np.empty(st, dtype=_np.uint64),
                    _np.empty(st, dtype=_np.uint64),
                    _np.empty(st, dtype=_np.int64),
                    _np.empty(st, dtype=_np.int64),
                    _np.empty(st, dtype=_np.int64),
                    _np.empty(st, dtype=_np.int8),
                    _np.empty(st, dtype=_np.int32),
                    _np.empty(st, dtype=_np.int32),
                )
            return self._exact_scratch

        def _ensure_exact_tt(self) -> tuple[object, ...]:
            if self._exact_tt is None:
                size = _NB_EXACT_TT_SIZE
                self._exact_tt = (
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.int8),
                    _np.full(size, -1, dtype=_np.int32),
                )
            return self._exact_tt

        def _ensure_dfpn_scratch(self) -> tuple[object, ...]:
            if self._dfpn_scratch is None:
                st = _NB_PLAY_STACK_DEPTH
                self._dfpn_scratch = (
                    _np.empty((st, 64, 3), dtype=_np.uint64),
                    _np.empty((st, 64), dtype=_np.int32),
                    _np.empty((st, 64), dtype=_np.int32),
                    _np.empty((st, 64), dtype=_np.uint64),
                    _np.empty((st, 64), dtype=_np.uint64),
                    _np.empty((st, 64), dtype=_np.uint64),
                    _np.empty(st, dtype=_np.uint64),
                    _np.empty(st, dtype=_np.uint64),
                    _np.empty(st, dtype=_np.uint64),
                    _np.empty(st, dtype=_np.int8),
                    _np.empty(st, dtype=_np.int32),
                    _np.empty(st, dtype=_np.int32),
                    _np.empty(st, dtype=_np.int64),
                    _np.empty(st, dtype=_np.int64),
                )
            return self._dfpn_scratch

        def _ensure_dfpn_tt(self) -> tuple[object, ...]:
            if self._dfpn_tt is None:
                size = _NB_EXACT_TT_SIZE
                self._dfpn_tt = (
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.ones(size, dtype=_np.int32),
                    _np.ones(size, dtype=_np.int32),
                    _np.ones(size, dtype=_np.int32),
                    _np.ones(size, dtype=_np.int32),
                    _np.zeros(size, dtype=_np.int8),
                )
            return self._dfpn_tt

        def _warmup_exact(self) -> None:
            """Load/compile the cached iterative exact and DF-PN kernels."""
            global _NB_EXACT_COMPILED
            try:
                with _NB_EXACT_COMPILE_LOCK:
                    if not _NB_EXACT_COMPILED:
                        zeros_u = _np.zeros(1, dtype=_np.uint64)
                        zeros_f = _np.zeros(1, dtype=_np.int8)
                        ones_i = _np.ones(1, dtype=_np.int32)
                        neg_m = _np.full(1, -1, dtype=_np.int32)
                        warm_control = _np.zeros(1, dtype=_np.float64)
                        ex_scratch = self._ensure_exact_scratch()
                        _NB_SOLVE_ITER(
                            _NB_U64(1 << 8),
                            _NB_U64(1 << 47),
                            _NB_U64(0),
                            zeros_u,
                            zeros_u,
                            zeros_u,
                            zeros_f,
                            neg_m,
                            _np.int64(0),
                            warm_control,
                            *ex_scratch,
                        )
                        df_scratch = self._ensure_dfpn_scratch()
                        _NB_DFPN_FAST_KIND(
                            _NB_U64(1 << 8),
                            _NB_U64(1 << 47),
                            _NB_U64(0),
                            _np.int8(0),
                            zeros_u,
                            zeros_u,
                            zeros_u,
                            ones_i,
                            ones_i,
                            ones_i,
                            ones_i,
                            zeros_f,
                            _np.int64(0),
                            _np.int32(EXACT_GATE_DFPN_EPS_NUM),
                            warm_control,
                            *df_scratch,
                        )
                        _NB_EXACT_COMPILED = True
            except Exception:
                traceback.print_exc(file=sys.stderr)
            else:
                self.exact_ready = True
            finally:
                self._exact_ready_event.set()

        @staticmethod
        def _decode_move_checked(
            us: int, them: int, ep: int, code: int
        ) -> tuple[int, int, int] | None:
            if code < 0:
                return None
            moves = pr.generate_moves(us, them, ep)
            if not moves:
                return None
            move = (
                1 << (code & 63),
                1 << ((code >> 6) & 63),
                (code >> 12) & 7,
            )
            if move in moves:
                return move
            return None

        def probe_exact_move(
            self,
            us: int,
            them: int,
            ep: int,
            node_budget: int,
            *,
            control: object | None = None,
            use_dfpn: bool = True,
        ) -> tuple[int, tuple[int, int, int] | None]:
            """Run exact W/L/D solver (with optional DF-PN win-proof fallback).

            Returns ``(result, move)`` where ``result`` is ``1`` (proven win),
            ``0`` (proven draw from W/L/D solver), ``-1`` (proven loss), or
            ``-2`` (unresolved / cancelled).
            """
            if (
                isinstance(node_budget, bool)
                or not isinstance(node_budget, int)
                or node_budget < 0
            ):
                raise ValueError(
                    "node_budget must be a non-negative integer"
                )
            control_arr = (
                _np.zeros(1, dtype=_np.float64) if control is None else control
            )
            if control_arr[0] != 0.0:
                return -2, None
            while not self._exact_ready_event.is_set():
                if control_arr[0] != 0.0:
                    return -2, None
                self._exact_ready_event.wait(0.01)
            if not self.exact_ready or control_arr[0] != 0.0:
                return -2, None
            budget = min(int(node_budget), (1 << 63) - 1)
            fast_budget = (
                min(budget, EXACT_GATE_FAST_BUDGET) if use_dfpn else budget
            )
            tt_us, tt_them, tt_ep, tt_flag, tt_move = self._ensure_exact_tt()
            ex_scratch = self._ensure_exact_scratch()
            ex_scratch[2].fill(-1)
            ex_scratch[3].fill(0)
            res, used, code = _NB_SOLVE_ITER(
                _NB_U64(us),
                _NB_U64(them),
                _NB_U64(ep),
                tt_us,
                tt_them,
                tt_ep,
                tt_flag,
                tt_move,
                _np.int64(fast_budget),
                control_arr,
                *ex_scratch,
            )
            res_int = int(res)
            code_int = int(code)
            if res_int != -2:
                move = self._decode_move_checked(us, them, ep, code_int)
                if res_int == 1 and move is None:
                    moves = pr.generate_moves(us, them, ep)
                    for m in moves:
                        if m[1] & pr.RANK_8:
                            move = m
                            break
                    if move is None:
                        cand = _unstoppable_winning_move(us, them, ep)
                        if cand is not None and cand in moves:
                            move = cand
                return res_int, move
            rem = budget - int(used)
            if not use_dfpn or rem <= 0 or control_arr[0] != 0.0:
                return -2, None
            df_tt = self._ensure_dfpn_tt()
            df_scratch = self._ensure_dfpn_scratch()
            dres, _dused, dcode = _NB_DFPN_FAST_KIND_SEEDED(
                _NB_U64(us),
                _NB_U64(them),
                _NB_U64(ep),
                _np.int8(0),
                *df_tt,
                tt_us,
                tt_them,
                tt_ep,
                tt_flag,
                _np.int8(1),
                _np.int64(rem),
                _np.int32(EXACT_GATE_DFPN_EPS_NUM),
                control_arr,
                *df_scratch,
            )
            if int(dres) == 1:
                move = self._decode_move_checked(us, them, ep, int(dcode))
                if move is None:
                    moves = pr.generate_moves(us, them, ep)
                    for m in moves:
                        if m[1] & pr.RANK_8:
                            move = m
                            break
                    if move is None:
                        cand = _unstoppable_winning_move(us, them, ep)
                        if cand is not None and cand in moves:
                            move = cand
                if move is not None:
                    return 1, move
            return -2, None

        def choose_exact_winning_move(
            self,
            us: int,
            them: int,
            ep: int,
            node_budget: int,
            *,
            control: object | None = None,
        ) -> tuple[int, int, int] | None:
            """Return a proven winning move or ``None`` if not solved/winning.

            ``node_budget`` must be a non-negative integer.  Waits for the
            background exact-kernel warmup to finish before solving.

            Raises:
                ValueError: If ``node_budget`` is invalid.
            """
            res, move = self.probe_exact_move(
                us, them, ep, node_budget, control=control, use_dfpn=True
            )
            if res == 1 and move is not None:
                return move
            return None

        def _probe_child_bounded(
            self,
            us: int,
            them: int,
            ep: int,
            move: tuple[int, int, int],
            child_budget: int,
            control: _np.ndarray,
            limit_s: float | None,
        ) -> int:
            child_us, child_them, child_ep = pr.make_child(us, them, ep, move)
            if limit_s is None:
                res, _ = self.probe_exact_move(
                    child_us,
                    child_them,
                    child_ep,
                    child_budget,
                    control=control,
                    use_dfpn=True,
                )
                return res
            c_ctrl = _np.zeros(1, dtype=_np.float64)
            c_done = threading.Event()
            c_deadline = time.monotonic() + limit_s

            def _watch_child() -> None:
                while not c_done.is_set():
                    if control[0] != 0.0 or time.monotonic() >= c_deadline:
                        c_ctrl[0] = 1.0
                        return
                    c_done.wait(0.002)

            c_watcher = threading.Thread(
                target=_watch_child,
                name="pawnrace-child-watch",
                daemon=True,
            )
            c_watcher.start()
            try:
                res, _ = self.probe_exact_move(
                    child_us,
                    child_them,
                    child_ep,
                    child_budget,
                    control=c_ctrl,
                    use_dfpn=True,
                )
            finally:
                c_done.set()
                c_watcher.join(timeout=0.05)
            return res

        def choose_move(
            self,
            us: int,
            them: int,
            ep: int,
            *,
            max_depth: int | None,
            time_limit: float | None,
            stop_event: threading.Event | None,
            exact_win_budget: int = 0,
        ) -> tuple[int, int, int]:
            """Return the best legal move from the persistent Numba tables.

            ``max_depth`` is ``None`` (unbounded iterative deepening) or a
            positive integer; ``time_limit`` is ``None`` or a positive finite
            number of seconds; ``stop_event`` optionally cancels cooperatively;
            ``exact_win_budget`` is a non-negative integer node budget for the
            optional exact-proof gate (0 disables it).  Sets
            ``last_completed_depth`` and ``last_exact_move``.

            Raises:
                ValueError: If an argument is invalid or no legal move exists.
            """
            if max_depth is not None and (
                isinstance(max_depth, bool)
                or not isinstance(max_depth, int)
                or max_depth <= 0
            ):
                raise ValueError("max_depth must be None or a positive integer")
            if time_limit is not None:
                if isinstance(time_limit, bool) or not isinstance(
                    time_limit, (int, float)
                ):
                    raise ValueError(
                        "time_limit must be None or a positive finite number"
                    )
                try:
                    valid_time_limit = (
                        math.isfinite(time_limit) and time_limit > 0.0
                    )
                except OverflowError:
                    valid_time_limit = False
                if not valid_time_limit:
                    raise ValueError(
                        "time_limit must be None or a positive finite number"
                    )
            if (
                isinstance(exact_win_budget, bool)
                or not isinstance(exact_win_budget, int)
                or exact_win_budget < 0
            ):
                raise ValueError(
                    "exact_win_budget must be a non-negative integer"
                )
            if max_depth is None and time_limit is None and stop_event is None:
                raise ValueError(
                    "unbounded search requires time_limit or stop_event"
                )
            self.last_exact_move = False
            if max_depth is None:
                depth_limit = _NB_UNBOUNDED_DEPTH
            else:
                depth_limit = min(int(max_depth), _NB_UNBOUNDED_DEPTH)
            control = _np.zeros(1, dtype=_np.float64)
            watcher: threading.Thread | None = None
            done = threading.Event()
            if time_limit is not None or stop_event is not None:
                if stop_event is not None and stop_event.is_set():
                    control[0] = 1.0
                else:
                    deadline = (
                        time.monotonic() + float(time_limit)
                        if time_limit is not None
                        else None
                    )

                    def watch() -> None:
                        while not done.is_set():
                            if (
                                stop_event is not None
                                and stop_event.is_set()
                            ):
                                control[0] = 1.0
                                return
                            if (
                                deadline is not None
                                and time.monotonic() >= deadline
                            ):
                                control[0] = 1.0
                                return
                            if stop_event is not None:
                                if stop_event.wait(0.005):
                                    control[0] = 1.0
                                    return
                            else:
                                done.wait(0.005)

                    watcher = threading.Thread(
                        target=watch,
                        name="pawnrace-stop-watch",
                        daemon=True,
                    )
                    watcher.start()
            try:
                proven_draw_move: tuple[int, int, int] | None = None
                exact_res = -2
                if (
                    exact_win_budget > 0
                    and self.exact_ready
                    and control[0] == 0.0
                ):
                    exact_control = control
                    exact_done = threading.Event()
                    exact_watcher: threading.Thread | None = None
                    if time_limit is not None:
                        exact_limit = min(0.60, 0.20 * float(time_limit))
                        exact_control = _np.zeros(1, dtype=_np.float64)
                        exact_deadline = time.monotonic() + exact_limit

                        def _watch_exact() -> None:
                            while not exact_done.is_set():
                                if (
                                    control[0] != 0.0
                                    or time.monotonic() >= exact_deadline
                                ):
                                    exact_control[0] = 1.0
                                    return
                                exact_done.wait(0.002)

                        exact_watcher = threading.Thread(
                            target=_watch_exact,
                            name="pawnrace-exact-watch",
                            daemon=True,
                        )
                        exact_watcher.start()
                    try:
                        exact_res, exact_move = self.probe_exact_move(
                            us,
                            them,
                            ep,
                            exact_win_budget,
                            control=exact_control,
                            use_dfpn=True,
                        )
                    finally:
                        exact_done.set()
                        if exact_watcher is not None:
                            exact_watcher.join(timeout=0.05)
                    if exact_res == 1 and exact_move is not None:
                        self.last_exact_move = True
                        return exact_move
                    if exact_res == 0 and exact_move is not None:
                        proven_draw_move = exact_move
                smp_threads: list[threading.Thread] = []
                smp_control: object | None = None
                try:
                    if (
                        self._smp_helpers
                        and max_depth is None
                        and control[0] == 0.0
                    ):
                        smp_control = _np.zeros(1, dtype=_np.float64)
                        stagger = ((2, 1), (1, 2), (2, 2))
                        for hi, hs in enumerate(self._smp_helpers):
                            sd, st = stagger[hi % len(stagger)]

                            def _run_helper(
                                ws: dict[str, object] = hs,
                                s_d: int = sd,
                                st_d: int = st,
                                ctl: object = smp_control,
                            ) -> None:
                                _NB_SMP_HELPER_LOOP(
                                    _NB_U64(us), _NB_U64(them), _NB_U64(ep),
                                    _np.int64(s_d), _np.int64(st_d),
                                    _np.int64(depth_limit),
                                    _np.float64(self.discount),
                                    self.model_kind,
                                    self.W_h, self.b_h, self.W_hT,
                                    self.W_h2, self.b_h2, self.W_o, self.b_o,
                                    self.W_hT_f32, self.W_v4_f32,
                                    self.b_h_f32, self.W_o_f32, self.b_o_f32,
                                    self.W_sparse_f32, self.b_sparse_f32,
                                    self.Wo_sparse_f32, self.bo_sparse_f32,
                                    self.sparse_mirror_idx,
                                    self.W_sparse_mirror_f32,
                                    ws["acc_us_mirror_stack"],
                                    ws["acc_opp_mirror_stack"],
                                    self.sparse_qa, self.sparse_scale,
                                    self.W_sparse_pair_i16,
                                    self.Wo_sparse_pair_i16,
                                    ws["scratch_acc_uv_i16"],
                                    ws["scratch_acc_uv_i32"],
                                    self.sparse_use_i16_acc,
                                    self.tt_keys, self.tt_depths,
                                    self.tt_flags, self.tt_values,
                                    self.tt_moves,
                                    self.leaf_keys, self.leaf_vals,
                                    ws["history"], ctl,
                                    ws["moves_stack"], ws["tmp_feats"],
                                    ws["scratch_h1"], ws["scratch_acc"],
                                    ws["scratch_acc_f32"],
                                    ws["scratch_nz_idx"],
                                    ws["scratch_nz_val"],
                                    ws["acc_us_stack"], ws["acc_opp_stack"],
                                )

                            th = threading.Thread(
                                target=_run_helper,
                                name=f"pawnrace-smp-{hi + 1}",
                                daemon=True,
                            )
                            smp_threads.append(th)
                            th.start()
                    move, _completed = self._run_kernel(
                        us, them, ep, depth_limit, control
                    )
                finally:
                    if smp_control is not None:
                        smp_control[0] = 1.0
                    for th in smp_threads:
                        if th.ident is not None:
                            th.join()
                if (
                    proven_draw_move is not None
                    and move is not None
                    and move != proven_draw_move
                    and not (move[1] & pr.RANK_8)
                    and control[0] == 0.0
                ):
                    child_us, child_them, child_ep = pr.make_child(
                        us, them, ep, move
                    )
                    child_budget = min(
                        max(exact_win_budget // 4, 1), EXACT_GATE_CHILD_BUDGET
                    )
                    child_res, _ = self.probe_exact_move(
                        child_us,
                        child_them,
                        child_ep,
                        child_budget,
                        control=control,
                        use_dfpn=False,
                    )
                    if child_res == 1:
                        self.last_exact_move = True
                        return proven_draw_move
                if (
                    exact_res == -2
                    and exact_win_budget > 0
                    and self.exact_ready
                    and move is not None
                    and not (move[1] & pr.RANK_8)
                    and control[0] == 0.0
                    and (time_limit is None or time_limit >= 0.50)
                ):
                    child_budget = min(
                        max(exact_win_budget // 4, 1), EXACT_GATE_CHILD_BUDGET
                    )
                    child_limit = (
                        None
                        if time_limit is None
                        else min(0.05, 0.08 * float(time_limit))
                    )
                    child_res = self._probe_child_bounded(
                        us, them, ep, move, child_budget, control, child_limit
                    )
                    if child_res == 1 and control[0] == 0.0:
                        alt_depth = max(1, min(4, depth_limit - 2))
                        scored_alts: list[tuple[float, tuple[int, int, int]]] = []
                        for alt in pr.generate_moves(us, them, ep):
                            if alt == move:
                                continue
                            if alt[1] & pr.RANK_8:
                                self.last_exact_move = True
                                return alt
                            a_us, a_them, a_ep = pr.make_child(
                                us, them, ep, alt
                            )
                            opp_sc, _ = self.score_position(
                                a_us, a_them, a_ep, alt_depth, control=control
                            )
                            scored_alts.append((1.0 - opp_sc, alt))
                            if control[0] != 0.0:
                                break
                        scored_alts.sort(key=lambda item: item[0], reverse=True)
                        for _sc, alt in scored_alts[:5]:
                            if control[0] != 0.0:
                                break
                            alt_res = self._probe_child_bounded(
                                us,
                                them,
                                ep,
                                alt,
                                child_budget,
                                control,
                                child_limit,
                            )
                            if alt_res in (-1, 0) and control[0] == 0.0:
                                self.last_exact_move = True
                                return alt
            finally:
                done.set()
                if watcher is not None:
                    watcher.join(timeout=0.05)
            if move is None:
                raise ValueError("no legal moves available")
            return move
else:  # pragma: no cover - no Numba/NumPy installed
    NumbaPlayBackend = None  # type: ignore[misc]




def _make_numba_backend(
    model: Model, discount: float
) -> object | None:
    """Return a persistent Numba play backend or ``None`` if unavailable."""
    if NumbaPlayBackend is None or not _ensure_numba_play_helpers():
        return None
    try:
        return NumbaPlayBackend(model, discount=discount)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return None


def _init_numba_backend_thread(
    model: Model,
    discount: float,
    holder: list[object | None],
    ready: threading.Event,
) -> None:
    """Compile/allocate a Numba backend in the background."""
    try:
        holder[0] = _make_numba_backend(model, discount)
    except Exception:
        traceback.print_exc(file=sys.stderr)
    finally:
        ready.set()


class _GameChooser:
    """Callable per-game move chooser with shared tables and pondering."""

    def __init__(
        self,
        model: Model,
        *,
        rng: random.Random | None,
        epsilon: float,
        search_depth: int | None,
        win_delay_penalty: float,
        time_limit: float | None,
        ponder: bool,
        ponder_max_depth: int | None,
        use_numba: bool,
        exact_gate: bool,
    ) -> None:
        self.model = model
        self.rng = rng
        self.epsilon = epsilon
        self.search_depth = search_depth
        self.win_delay_penalty = win_delay_penalty
        self.time_limit = time_limit
        self.ponder = ponder
        self.ponder_max_depth = ponder_max_depth
        self.exact_gate = exact_gate
        self._own_calls = 0
        self.tt: _TTTable = {}
        self.hints: _TTHints = {}
        self.memo: _LeafMemo = {}
        self.numba_backend: object | None = None
        self._backend_holder: list[object | None] = [None]
        self._backend_ready = threading.Event()
        self._backend_thread: threading.Thread | None = None
        if (
            use_numba
            and rng is None
            and epsilon == 0.0
            and search_depth != 1
            and packed_inference_ok(model)
        ):
            self._backend_thread = threading.Thread(
                target=_init_numba_backend_thread,
                args=(
                    model,
                    1.0 - win_delay_penalty,
                    self._backend_holder,
                    self._backend_ready,
                ),
                name="pawnrace-numba-init",
                daemon=True,
            )
            self._backend_thread.start()
            self._backend_ready.wait(0.5)
            self._refresh_numba_backend()
        self._lifecycle_lock = threading.Lock()
        self._table_lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    def _refresh_numba_backend(self) -> None:
        if (
            self.numba_backend is None
            and self._backend_thread is not None
            and not self._backend_thread.is_alive()
        ):
            self.numba_backend = self._backend_holder[0]

    def _stop_ponder_locked(self) -> None:
        event = self._stop_event
        thread = self._thread
        self._stop_event = None
        self._thread = None
        if event is not None:
            event.set()
        if (
            thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join()

    def _stop_ponder(self) -> None:
        with self._lifecycle_lock:
            self._stop_ponder_locked()

    def close(self) -> None:
        """Stop any background pondering search and disable new pondering."""
        with self._lifecycle_lock:
            self._closed = True
            self._stop_ponder_locked()

    def __enter__(self) -> _GameChooser:
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback_obj: object,
    ) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self._stop_ponder()
        except Exception:
            pass

    def start_pondering(self, state: tuple[int, int, int]) -> None:
        """Start (or restart) background pondering from ``state``."""
        self._refresh_numba_backend()
        if not self.ponder or self.search_depth == 1:
            return
        if (
            self._backend_thread is not None
            and self._backend_thread.is_alive()
            and self.numba_backend is None
        ):
            # Let cold Numba compilation finish without GIL/CPU contention
            # from pure-Python pondering; pondering resumes once it is ready.
            return
        with self._lifecycle_lock:
            if self._closed:
                return
            self._stop_ponder_locked()
            event = threading.Event()
            if self.ponder_max_depth is None:
                ponder_depth = None
            elif self.search_depth is None:
                ponder_depth = self.ponder_max_depth
            else:
                ponder_depth = max(
                    self.search_depth, self.ponder_max_depth
                )
            thread = threading.Thread(
                target=_run_ponder_search,
                args=(
                    self.model,
                    state,
                    event,
                    ponder_depth,
                    self.win_delay_penalty,
                    (
                        self.search_depth is None
                        or self.search_depth > 1
                    ),
                    self.tt,
                    self.hints,
                    self.memo,
                    self.numba_backend,
                    self._table_lock,
                ),
                name="pawnrace-ponder",
                daemon=True,
            )
            self._stop_event = event
            self._thread = thread
            thread.start()

    def choose_gaps(
        self,
        *,
        search_depth: int = DEFAULT_GAP_SEARCH_DEPTH,
        win_delay_penalty: float | None = None,
        time_limit: float | None = None,
    ) -> str:
        """Choose Black's starting gap pair using this chooser's tables."""
        self._refresh_numba_backend()
        penalty = (
            self.win_delay_penalty
            if win_delay_penalty is None
            else win_delay_penalty
        )
        nb_backend = self.numba_backend
        if nb_backend is not None:
            with self._table_lock:
                return "".join(
                    _choose_gaps_fast(
                        self.model,
                        search_depth=search_depth,
                        win_delay_penalty=penalty,
                        numba_backend=nb_backend,
                        time_limit=time_limit,
                    )
                )
        if (
            self._backend_thread is not None
            and self._backend_thread.is_alive()
        ):
            # Avoid contending with cold Numba compilation on the GIL/CPU.
            return "".join(
                _choose_gaps_fast(
                    self.model,
                    search_depth=2,
                    win_delay_penalty=penalty,
                    time_limit=time_limit,
                )
            )
        return "".join(
            _choose_gaps_fast(
                self.model,
                search_depth=search_depth,
                win_delay_penalty=penalty,
                time_limit=time_limit,
            )
        )

    def __call__(self, us: int, them: int, ep: int) -> pr.Move:
        self._refresh_numba_backend()
        start = time.monotonic()
        self._stop_ponder()
        time_limit = self.time_limit
        if time_limit is not None:
            remaining = time_limit - (time.monotonic() - start)
            time_limit = max(remaining, 1e-3)
        exact_win_budget = 0
        if (
            self.exact_gate
            and self.numba_backend is not None
            and getattr(self.numba_backend, "exact_ready", False)
            and 2 * self._own_calls >= EXACT_GATE_MIN_PLY
        ):
            exact_win_budget = EXACT_GATE_NODE_BUDGET
        with self._table_lock:
            move = choose_move(
                self.model,
                us,
                them,
                ep,
                rng=self.rng,
                epsilon=self.epsilon,
                search_depth=self.search_depth,
                win_delay_penalty=self.win_delay_penalty,
                exact_endgame=(
                    self.search_depth is None or self.search_depth > 1
                ),
                tt=self.tt,
                hints=self.hints,
                memo=self.memo,
                time_limit=time_limit,
                numba_backend=self.numba_backend,
                exact_win_budget=exact_win_budget,
            )
        self._own_calls += 1
        if self.ponder and not (move[1] & pr.RANK_8):
            child = pr.make_child(us, them, ep, move)
            if pr.has_legal_move(*child):
                self.start_pondering(child)
        return move


def make_chooser(
    model: Model,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int | None = DEFAULT_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    time_limit: float | None = DEFAULT_MOVE_TIME_LIMIT,
    ponder: bool = True,
    ponder_max_depth: int | None = DEFAULT_PONDER_MAX_DEPTH,
    use_numba: bool = True,
    exact_gate: bool = True,
) -> pr.MoveChooser:
    """Return a per-game ``pawnrace.play_game`` callback backed by ``model``.

    The returned chooser keeps its transposition table, move hints and leaf
    memo across all moves of a game, stops any background pondering before
    each own move, and starts pondering on the opponent's turn after each
    move using the same tables (the Numba backend's arrays when active).
    ``rng``, ``epsilon``, ``search_depth``, ``win_delay_penalty`` and
    ``time_limit`` are forwarded to :func:`choose_move`; exact endgame solving
    is enabled automatically when ``search_depth`` is None or greater than 1.
    ``time_limit`` bounds each own-turn search (default
    :data:`DEFAULT_MOVE_TIME_LIMIT`) except at ``search_depth == 1``, where
    the one-ply evaluation returns immediately.  ``search_depth=None`` (the
    default) runs iterative deepening without a depth cap until the move time
    limit expires and therefore requires a finite ``time_limit``.
    ``ponder_max_depth`` optionally caps background iterative deepening; by
    default (``None``) pondering keeps deepening until cancelled or stopped.
    With ``ponder=False`` no background thread starts.  ``use_numba`` enables
    the optional Numba backend when available and the model is not patched.
    ``exact_gate`` enables the bounded exact W/L/D proof gate (with DF-PN
    fallback and draw-preserving child-loss check) from about ply 5 once the
    Numba exact kernels are ready.
    Use the returned chooser as a context manager or call ``close()`` to stop
    pondering when the game ends.  Invalid values raise ``ValueError``
    immediately.
    """
    _validate_optional_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
    _validate_epsilon(epsilon)
    _validate_time_limit(time_limit)
    if search_depth is None and time_limit is None:
        raise ValueError(
            "search_depth=None requires a finite move time_limit"
        )
    if ponder_max_depth is not None:
        _validate_search_depth(ponder_max_depth)
    if not isinstance(ponder, bool):
        raise ValueError("ponder must be a boolean")
    if not isinstance(use_numba, bool):
        raise ValueError("use_numba must be a boolean")
    if not isinstance(exact_gate, bool):
        raise ValueError("exact_gate must be a boolean")
    return _GameChooser(
        model,
        rng=rng,
        epsilon=epsilon,
        search_depth=search_depth,
        win_delay_penalty=win_delay_penalty,
        time_limit=time_limit,
        ponder=ponder,
        ponder_max_depth=ponder_max_depth,
        use_numba=use_numba,
        exact_gate=exact_gate,
    )


def _gap_options(gap: str | None) -> str:
    if gap is None:
        return pr.FILES
    if not isinstance(gap, str):
        raise ValueError("gap files must be letters from 'a' to 'h'")
    normalized = gap.lower()
    if normalized not in pr.FILES_SET:
        raise ValueError("gap files must be letters from 'a' to 'h'")
    return normalized


gap_options = _gap_options


def score_gap_pair(
    model: Model,
    white_gap: str,
    black_gap: str,
    *,
    search_depth: int = 1,
) -> float:
    """Return Black's estimated win probability for a starting gap pair.

    The network evaluates the initial position from White's perspective, so
    Black's value is one minus that probability.  With ``search_depth=1`` it
    calls :func:`evaluate_position`; larger depths evaluate the opening with
    alpha-beta search.

    Raises:
        ValueError: If either gap is not a letter from ``a`` to ``h`` or
            ``search_depth`` is not a positive integer.
    """
    _validate_search_depth(search_depth)
    state = pr.initial_position(white_gap, black_gap)
    if search_depth == 1:
        white_value = evaluate_position(model, *state)
    else:
        white_value = _search_value(
            model, *state, search_depth, 0.0, 1.0
        )
    return 1.0 - white_value


def score_gap_pairs(
    model: Model,
    *,
    white_gap: str | None = None,
    black_gap: str | None = None,
    search_depth: int = 1,
) -> list[tuple[tuple[str, str], float]]:
    """Score all White-gap/Black-gap combinations for Black.

    With neither gap fixed this returns all 64 combinations.  Fixing one gap
    restricts the list to the 8 combinations compatible with it; fixing both
    leaves a single pair.  ``search_depth`` is forwarded to
    :func:`score_gap_pair`.

    Raises:
        ValueError: If either gap is not a letter from ``a`` to ``h`` or
            ``search_depth`` is not a positive integer.
    """
    white_options = _gap_options(white_gap)
    black_options = _gap_options(black_gap)
    return [
        (
            (white_file, black_file),
            score_gap_pair(
                model,
                white_file,
                black_file,
                search_depth=search_depth,
            ),
        )
        for white_file in white_options
        for black_file in black_options
    ]


def choose_gaps(
    model: Model,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    white_gap: str | None = None,
    black_gap: str | None = None,
    search_depth: int = 1,
) -> tuple[str, str]:
    """Choose Black's starting gaps by evaluating the valid combinations.

    With neither gap fixed, all 64 combinations are evaluated; fixing one
    gap evaluates the 8 completions of the other.  Returns
    ``(white_gap, black_gap)`` in lowercase.  With probability ``epsilon`` a
    uniformly random valid pair is chosen instead, for exploration during
    self-play.  Ties are broken randomly when ``rng`` is supplied.  With
    ``rng=None`` and ``epsilon == 0`` the first best pair is returned; with
    ``epsilon > 0`` an unseeded RNG is created for exploration and
    tie-breaking.  ``search_depth`` controls how each opening is evaluated.

    Raises:
        ValueError: If ``epsilon`` is outside ``[0, 1]``, ``search_depth``
            is not a positive integer, or a supplied gap is not a letter
            from ``a`` to ``h``.
    """
    _validate_epsilon(epsilon)
    _validate_search_depth(search_depth)
    white_options = _gap_options(white_gap)
    black_options = _gap_options(black_gap)
    pairs = [
        (white_file, black_file)
        for white_file in white_options
        for black_file in black_options
    ]
    if epsilon > 0.0:
        rng = random.Random() if rng is None else rng
        if rng.random() < epsilon:
            return rng.choice(pairs)
    scored = score_gap_pairs(
        model,
        white_gap=white_gap,
        black_gap=black_gap,
        search_depth=search_depth,
    )
    best_score = max(score for _, score in scored)
    best_pairs = [pair for pair, score in scored if score == best_score]
    if rng is None:
        return best_pairs[0]
    return rng.choice(best_pairs)


def _choose_gaps_fast(
    model: Model,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int = DEFAULT_GAP_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    numba_backend: object | None = None,
    time_limit: float | None = None,
) -> tuple[str, str]:
    """Choose Black's gap pair over the 32 canonical mirrored openings.

    Shares one TT/memo/hints table across all canonical openings and averages
    each pair with its horizontal mirror for exact left-right symmetry.
    When ``numba_backend`` is provided (and matches ``model`` and
    ``win_delay_penalty``), uses its accelerated search and leaves its TT warm
    for move-1 pondering.
    When ``search_depth >= 4``, successive halving screens all 32 canonical
    pairs at depth 4, refines the top 12 at depth 5, the top 6 at depth 6, and
    scores the top 3 finalists at ``search_depth`` (skipping stages at or
    above ``search_depth``).  If ``time_limit`` expires, returns the best
    result from the last completed stage.

    Raises:
        ValueError: If ``epsilon`` is outside ``[0, 1]``, ``search_depth``
            is not a positive integer, ``win_delay_penalty`` is outside
            ``[0, 1)``, ``time_limit`` is invalid, or ``numba_backend`` does
            not match ``model`` / ``win_delay_penalty``.
    """
    _validate_epsilon(epsilon)
    _validate_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
    _validate_time_limit(time_limit)
    discount = 1.0 - win_delay_penalty
    _validate_numba_backend(model, discount, numba_backend)
    if epsilon > 0.0:
        rng = random.Random() if rng is None else rng
        if rng.random() < epsilon:
            wg, bg = rng.choice(_CANONICAL_GAP_PAIRS)
            if rng.random() < 0.5:
                files = pr.FILES
                wg = files[7 - files.index(wg)]
                bg = files[7 - files.index(bg)]
            return wg, bg
    packed = (
        model._pack_inference() if packed_inference_ok(model) else None
    )
    use_nb_score = (
        numba_backend is not None
        and callable(getattr(numba_backend, "score_position", None))
    )
    deadline = (
        time.monotonic() + float(time_limit)
        if time_limit is not None
        else None
    )
    tt: _TTTable = {}
    hints: _TTHints = {}
    memo: dict[tuple[int, int, int], float] = {}
    files = pr.FILES

    nb_control = (
        _np.zeros(1, dtype=_np.float64)
        if use_nb_score and _np is not None
        else None
    )
    watcher: threading.Thread | None = None
    watch_done = threading.Event()
    if use_nb_score and deadline is not None and nb_control is not None:

        def _watch_gaps() -> None:
            while not watch_done.is_set():
                if time.monotonic() >= deadline:
                    nb_control[0] = 1.0
                    return
                watch_done.wait(0.005)

        watcher = threading.Thread(
            target=_watch_gaps,
            name="pawnrace-gap-watch",
            daemon=True,
        )
        watcher.start()

    def _score_pair(
        wg: str, bg: str, depth: int
    ) -> tuple[tuple[str, str], float] | None:
        if deadline is not None and time.monotonic() >= deadline:
            return None
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        s1 = pr.initial_position(wg, bg)
        s2 = pr.initial_position(mw, mb)
        if depth == 1:
            if packed is not None:
                w1 = model._predict_packed(
                    _position_features_for(model, *s1), packed
                )
                w2 = model._predict_packed(
                    _position_features_for(model, *s2), packed
                )
            else:
                w1 = evaluate_position(model, *s1)
                w2 = evaluate_position(model, *s2)
        elif use_nb_score:
            w1, c1 = numba_backend.score_position(  # type: ignore[attr-defined]
                *s1, depth, control=nb_control
            )
            if nb_control is not None and nb_control[0] != 0.0:
                return None
            if c1 == 0:
                return None
            w2, c2 = numba_backend.score_position(  # type: ignore[attr-defined]
                *s2, depth, control=nb_control
            )
            if nb_control is not None and nb_control[0] != 0.0:
                return None
            if c2 == 0:
                return None
        else:
            search_control = (
                _SearchControl(deadline=deadline)
                if deadline is not None
                else None
            )
            try:
                w1 = _search_core(
                    model, packed, *s1, depth, 0.0, 1.0,
                    memo, discount, tt, True, hints, use_unstoppable=True,
                    control=search_control,
                )
                w2 = _search_core(
                    model, packed, *s2, depth, 0.0, 1.0,
                    memo, discount, tt, True, hints, use_unstoppable=True,
                    control=search_control,
                )
            except _SearchAborted:
                return None
        return (wg, bg), 1.0 - 0.5 * (w1 + w2)

    try:
        if search_depth >= 4:
            # Improved successive halving: screen all 32 canonical pairs at d4
            # (d2 heavily overrates edge gaps and drops cc/aa/dd/bf early).
            # When search_depth == 4, stages is empty and all 32 run at d4.
            all_stages: list[tuple[int, int]] = [(4, 12), (5, 6), (6, 3)]
            stages = [
                (sd, keep) for sd, keep in all_stages if sd < search_depth
            ]
            candidates = list(_CANONICAL_GAP_PAIRS)
            last_scored: list[tuple[tuple[str, str], float]] = []
            for stage_depth, keep in stages:
                stage_candidates = list(candidates)
                if rng is not None:
                    rng.shuffle(stage_candidates)
                stage_scored: list[tuple[tuple[str, str], float]] = []
                aborted = False
                for wg, bg in stage_candidates:
                    item = _score_pair(wg, bg, stage_depth)
                    if item is None:
                        aborted = True
                        break
                    stage_scored.append(item)
                if aborted or not stage_scored:
                    if last_scored:
                        scored = last_scored
                        break
                    return (
                        candidates[0]
                        if rng is None
                        else rng.choice(candidates)
                    )
                stage_scored.sort(key=lambda item: item[1], reverse=True)
                last_scored = stage_scored
                candidates = [pair for pair, _ in stage_scored[:keep]]
            else:
                final_scored: list[tuple[tuple[str, str], float]] = []
                aborted = False
                for wg, bg in candidates:
                    item = _score_pair(wg, bg, search_depth)
                    if item is None:
                        aborted = True
                        break
                    final_scored.append(item)
                if aborted or not final_scored:
                    scored = last_scored
                    if not scored:
                        return (
                            candidates[0]
                            if rng is None
                            else rng.choice(candidates)
                        )
                else:
                    scored = final_scored
        else:
            candidates = list(_CANONICAL_GAP_PAIRS)
            scored = []
            for wg, bg in candidates:
                item = _score_pair(wg, bg, search_depth)
                if item is None:
                    break
                scored.append(item)
            if not scored:
                return candidates[0] if rng is None else rng.choice(candidates)
    finally:
        watch_done.set()
        if watcher is not None:
            watcher.join(timeout=0.05)
    best_score = max(score for _, score in scored)
    best_pairs = [pair for pair, score in scored if score == best_score]
    if rng is None:
        return best_pairs[0]
    return rng.choice(best_pairs)


def make_gap_chooser(
    model: Model,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int = DEFAULT_GAP_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    numba_backend: object | None = None,
    time_limit: float | None = None,
) -> pr.GapChooser:
    """Return a ``pawnrace.play_game`` gap callback for Black.

    Evaluates the 32 canonical mirrored openings with a shared transposition
    table and mirror averaging.  ``search_depth`` defaults to
    :data:`DEFAULT_GAP_SEARCH_DEPTH`.  Optional ``rng``, ``epsilon``,
    ``win_delay_penalty``, ``numba_backend``, and ``time_limit`` are validated
    eagerly and forwarded to :func:`_choose_gaps_fast`.
    """
    _validate_search_depth(search_depth)
    _validate_epsilon(epsilon)
    _validate_win_delay_penalty(win_delay_penalty)
    _validate_time_limit(time_limit)
    _validate_numba_backend(model, 1.0 - win_delay_penalty, numba_backend)

    def gap_chooser() -> str:
        kwargs: dict[str, object] = {
            "rng": rng,
            "epsilon": epsilon,
            "search_depth": search_depth,
            "win_delay_penalty": win_delay_penalty,
        }
        if numba_backend is not None:
            kwargs["numba_backend"] = numba_backend
        if time_limit is not None:
            kwargs["time_limit"] = time_limit
        return "".join(_choose_gaps_fast(model, **kwargs))  # type: ignore[arg-type]

    return gap_chooser


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pawn Race AI gameplay")
    subparsers = parser.add_subparsers(dest="command", required=True)
    play_parser = subparsers.add_parser(
        "play", help="play one protocol game using a saved model"
    )
    play_parser.add_argument("colour", type=str.upper, choices=("W", "B"))
    play_parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH
    )
    play_parser.add_argument(
        "--time-limit",
        type=float,
        default=DEFAULT_MOVE_TIME_LIMIT,
        help="per-move search time budget in seconds",
    )
    play_parser.add_argument(
        "--no-ponder",
        action="store_true",
        help="disable background pondering on the opponent's turn",
    )
    play_parser.add_argument(
        "--no-numba",
        action="store_true",
        help="disable the optional Numba gameplay search backend",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for protocol gameplay."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    chooser: _GameChooser | None = None
    try:
        model = ValueNetwork.load(args.model)
        chooser = make_chooser(
            model,
            time_limit=args.time_limit,
            ponder=not args.no_ponder,
            use_numba=not args.no_numba,
        )

        def pondering_gap_chooser() -> str:
            gap_limit = min(2.5, max(0.5, float(args.time_limit)))
            choice = chooser.choose_gaps(time_limit=gap_limit)
            if len(choice) == 2:
                try:
                    state = pr.initial_position(choice[0], choice[1])
                except ValueError:
                    return choice
                chooser.start_pondering(state)
            return choice

        pr.play_game(
            args.colour,
            sys.stdin,
            sys.stdout,
            chooser=chooser,
            gap_chooser=pondering_gap_chooser,
        )
    except (OSError, ValueError) as exc:
        print(f"ai: {exc}", file=sys.stderr)
        return 1
    finally:
        if chooser is not None:
            chooser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
