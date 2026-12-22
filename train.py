"""Self-play training for the Pawn Race value network.

The gameplay engine, features, model definition, search, and gap selection
live in :mod:`ai`; this module owns self-play data generation, lambda-return
targets, replay sampling, AdamW/SGD fitting, and the training command line.

Command-line usage::

    python3 train.py --generations 20 --games 30 --model ai_model.json
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import ai
import pawnrace as pr

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional training dependency
    np = None  # type: ignore[assignment]

try:
    if np is not None:
        from numba import get_num_threads, njit, prange
    else:
        get_num_threads = None  # type: ignore[assignment]
        njit = None  # type: ignore[assignment]
        prange = None  # type: ignore[assignment]
except ImportError:  # pragma: no cover - optional training dependency
    get_num_threads = None  # type: ignore[assignment]
    njit = None  # type: ignore[assignment]
    prange = None  # type: ignore[assignment]

_HAS_NUMPY = np is not None
_HAS_NUMBA = njit is not None

_PROGRESS_LINE_WIDTH = 78
DEFAULT_TRAIN_SEARCH_DEPTH = 1
# Every pawn move advances at least one rank, and the initial total pawn
# distance to promotion is at most 14 * 6 = 84 plies, so no legal game can
# exceed 84 plies. 128 leaves headroom for allocation.
MAX_GAME_PLIES = 128
FEATURE_DIM = ai.FEATURE_DIM


def _validate_positive_int(value: object, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_non_negative_int(value: object, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_number(
    value: object,
    name: str,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
    exclusive_maximum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if exclusive_minimum:
        if number <= minimum:
            raise ValueError(f"{name} must be greater than {minimum}")
    elif number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None:
        if exclusive_maximum:
            if number >= maximum:
                raise ValueError(f"{name} must be less than {maximum}")
        elif number > maximum:
            raise ValueError(f"{name} must be at most {maximum}")
    return number


def _validate_round_robin_gaps(value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError("round_robin_gaps must be a boolean")
    return value


def _validate_workers(value: object) -> int:
    return _validate_positive_int(value, "workers")


def _check_workers_launchable(workers: int) -> None:
    if workers <= 1:
        return
    import multiprocessing

    if multiprocessing.get_start_method() != "spawn":
        return
    main_module = sys.modules.get("__main__")
    main_file = getattr(main_module, "__file__", None)
    if not main_file or str(main_file).startswith("<"):
        raise ValueError(
            "workers > 1 requires running from a script file when using "
            "the spawn start method (stdin/REPL/-c are not supported)"
        )


def _validate_seed(seed: object) -> None:
    if seed is not None and (
        isinstance(seed, bool)
        or not isinstance(seed, (int, str, bytes))
    ):
        raise ValueError(
            "seed must be an integer, string, bytes, or None"
        )


def _validate_examples(
    model: ai.ValueNetwork, examples: Sequence[TrainingExample]
) -> None:
    dim = model.input_dim
    for example in examples:
        features = example.features
        if isinstance(features, (bytes, bytearray, memoryview)):
            raise ValueError(
                "training features must be finite and match the model"
            )
        try:
            width = len(features)
        except TypeError as exc:
            raise ValueError(
                "training features must be finite and match the model"
            ) from exc
        if width != dim:
            raise ValueError(
                "training features must be finite and match the model"
            )
        for value in features:
            if type(value) is float:
                number = value
            else:
                if isinstance(value, bool) or not isinstance(
                    value, Real
                ):
                    raise ValueError(
                        "training features must be finite and match "
                        "the model"
                    )
                try:
                    number = float(value)
                except (OverflowError, ValueError, TypeError) as exc:
                    raise ValueError(
                        "training features must be finite and match "
                        "the model"
                    ) from exc
            if not math.isfinite(number):
                raise ValueError(
                    "training features must be finite and match "
                    "the model"
                )
        outcome = example.outcome
        if type(outcome) is float:
            outcome_value = outcome
        else:
            if isinstance(outcome, bool) or not isinstance(
                outcome, Real
            ):
                raise ValueError(
                    "training outcomes must be finite and in [0, 1]"
                )
            try:
                outcome_value = float(outcome)
            except (OverflowError, ValueError, TypeError) as exc:
                raise ValueError(
                    "training outcomes must be finite and in [0, 1]"
                ) from exc
        if not math.isfinite(outcome_value) or not (
            0.0 <= outcome_value <= 1.0
        ):
            raise ValueError(
                "training outcomes must be finite and in [0, 1]"
            )


if _HAS_NUMBA:
    _U64 = np.uint64
    _FULL = _U64((1 << 64) - 1)
    _NOT_FILE_A = _U64(pr.NOT_FILE_A)
    _NOT_FILE_H = _U64(pr.NOT_FILE_H)
    _RANK_2 = _U64(pr.RANK_2)
    _RANK_7 = _U64(pr.RANK_7)
    _RANK_8 = _U64(pr.RANK_8)
    _RANK_3 = _U64(0xFF << 16)
    _FILE_A = _U64(pr.FILE_A)
    _U64_0 = _U64(0)
    _U64_1 = _U64(1)
    _CAPTURE = _U64(pr.CAPTURE)
    _EN_PASSANT = _U64(pr.EN_PASSANT)
    _DOUBLE = _U64(pr.DOUBLE)
    _MIX_INC = _U64(0x9E3779B97F4A7C15)
    _MIX_M1 = _U64(0xBF58476D1CE4E5B9)
    _MIX_M2 = _U64(0x94D049BB133111EB)
    _TWO_NEG_53 = 1.0 / 9007199254740992.0
    _NEXTAFTER_1 = math.nextafter(1.0, 0.0)
    _TT_SIZE = 1 << 19
    _MIRROR_IDX = np.array(
        [
            (7 - (i // 4)) * 4 + (i % 4)
            for i in range(32)
        ]
        + list(range(32, FEATURE_DIM)),
        dtype=np.int64,
    )
    _PASSED_AHEAD_NP = np.array(
        ai.PASSED_AHEAD, dtype=np.uint64
    )
    _PASSED_BEHIND_NP = np.array(
        ai.PASSED_BEHIND, dtype=np.uint64
    )
    _ABOVE_SAME_NP = np.array(
        ai.ABOVE_SAME_FILE, dtype=np.uint64
    )
    _BELOW_SAME_NP = np.array(
        ai.BELOW_SAME_FILE, dtype=np.uint64
    )
    _OWN_PROGRESS_NP = np.array(ai.OWN_PROGRESS, dtype=np.int64)
    _OPP_PROGRESS_NP = np.array(ai.OPP_PROGRESS, dtype=np.int64)
    _OWN_INTERCEPT_CONE_NP = np.array(
        ai.OWN_INTERCEPT_CONE, dtype=np.uint64
    )
    _INV_6 = 1.0 / 6.0
    _INV_7 = 1.0 / 7.0
    _INV_8 = 1.0 / 8.0
    _INV_15 = 1.0 / 15.0
    _INV_42 = 1.0 / 42.0

    @njit(inline="always", cache=True)
    def _popcount64(x):
        x = x - ((x >> _U64(1)) & _U64(0x5555555555555555))
        x = (x & _U64(0x3333333333333333)) + (
            (x >> _U64(2)) & _U64(0x3333333333333333)
        )
        x = (x + (x >> _U64(4))) & _U64(0x0F0F0F0F0F0F0F0F)
        return np.int64(
            (x * _U64(0x0101010101010101)) >> _U64(56)
        )

    @njit(inline="always", cache=True)
    def _msb64(x):
        result = 0
        if x >= (_U64(1) << _U64(32)):
            x = x >> _U64(32)
            result += 32
        if x >= (_U64(1) << _U64(16)):
            x = x >> _U64(16)
            result += 16
        if x >= (_U64(1) << _U64(8)):
            x = x >> _U64(8)
            result += 8
        if x >= (_U64(1) << _U64(4)):
            x = x >> _U64(4)
            result += 4
        if x >= (_U64(1) << _U64(2)):
            x = x >> _U64(2)
            result += 2
        if x >= (_U64(1) << _U64(1)):
            x = x >> _U64(1)
            result += 1
        return result

    @njit(inline="always", cache=True)
    def _flip64(x):
        return (
            ((x & _U64(0x00000000000000FF)) << _U64(56))
            | ((x & _U64(0x000000000000FF00)) << _U64(40))
            | ((x & _U64(0x0000000000FF0000)) << _U64(24))
            | ((x & _U64(0x00000000FF000000)) << _U64(8))
            | ((x & _U64(0x000000FF00000000)) >> _U64(8))
            | ((x & _U64(0x0000FF0000000000)) >> _U64(24))
            | ((x & _U64(0x00FF000000000000)) >> _U64(40))
            | ((x & _U64(0xFF00000000000000)) >> _U64(56))
        )

    @njit(inline="always", cache=True)
    def _has_legal_move_nb(us, them, ep):
        if us == _U64(0):
            return False
        occupied = us | them
        empty = _FULL ^ occupied
        if (us << _U64(8)) & empty:
            return True
        step = ((us & _RANK_2) << _U64(8)) & empty
        if (step << _U64(8)) & empty:
            return True
        if ((us & _NOT_FILE_A) << _U64(7)) & them:
            return True
        if ((us & _NOT_FILE_H) << _U64(9)) & them:
            return True
        if ep:
            sources = ((ep & _NOT_FILE_H) >> _U64(7)) | (
                (ep & _NOT_FILE_A) >> _U64(9)
            )
            if sources & us:
                return True
        return False

    @njit(cache=True)
    def _fill_features_nb(us, them, ep, feats):
        if ep:
            sources = ((ep & _NOT_FILE_H) >> _U64(7)) | (
                (ep & _NOT_FILE_A) >> _U64(9)
            )
            if not (sources & us):
                ep = _U64(0)
        occupied = us | them
        own_files = _U64(0)
        opp_files = _U64(0)
        own_stacked = 0
        opp_stacked = 0
        for idx in range(FEATURE_DIM):
            feats[idx] = 0.0
        idx = 0
        file_bit = _U64(1)
        for f in range(8):
            file_mask = _FILE_A << _U64(f)
            own_file = us & file_mask
            opp_file = them & file_mask
            if own_file:
                own_files |= file_bit
                if own_file & (own_file - _U64(1)):
                    own_stacked += 1
                feats[idx] = 1.0
                feats[idx + 2] = (
                    _OWN_PROGRESS_NP[_msb64(own_file)] * _INV_6
                )
            if opp_file:
                opp_files |= file_bit
                if opp_file & (opp_file - _U64(1)):
                    opp_stacked += 1
                feats[idx + 1] = 1.0
                low_opp = opp_file & (_U64(0) - opp_file)
                feats[idx + 3] = (
                    _OPP_PROGRESS_NP[_msb64(low_opp)] * _INV_6
                )
            idx += 4
            file_bit <<= _U64(1)

        own_isolated = _popcount64(
            own_files
            & ~(
                (own_files << _U64(1))
                | (own_files >> _U64(1))
            )
        )
        opp_isolated = _popcount64(
            opp_files
            & ~(
                (opp_files << _U64(1))
                | (opp_files >> _U64(1))
            )
        )
        own_count = _popcount64(us)
        opp_count = _popcount64(them)
        own_progress = 0
        opp_progress = 0
        own_passed = 0
        opp_passed = 0
        own_max = 0
        opp_max = 0
        own_race_min = 8
        opp_race_min = 8
        own_passed_min = 8
        opp_passed_min = 8
        own_max2 = 0
        opp_max2 = 0
        own_passed_clean = 0
        opp_passed_clean = 0
        own_best_attacked = 0
        opp_best_attacked = 0
        own_attacks = ((us & _NOT_FILE_H) << _U64(9)) | (
            (us & _NOT_FILE_A) << _U64(7)
        )
        opp_attacks = ((them & _NOT_FILE_A) >> _U64(9)) | (
            (them & _NOT_FILE_H) >> _U64(7)
        )
        own_attacked = us & opp_attacks
        opp_attacked = them & own_attacks

        bits = us
        while bits:
            bit = bits & (_U64(0) - bits)
            bits ^= bit
            square = _msb64(bit)
            progress = _OWN_PROGRESS_NP[square]
            own_progress += progress
            if progress > own_max:
                own_max2 = own_max
                own_max = progress
            elif progress > own_max2:
                own_max2 = progress
            passed = (them & _PASSED_AHEAD_NP[square]) == 0
            if passed:
                own_passed += 1
            if (bit & own_attacked) != _U64(0) and progress > own_best_attacked:
                own_best_attacked = progress
            if not (occupied & _ABOVE_SAME_NP[square]):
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
            bit = bits & (_U64(0) - bits)
            bits ^= bit
            square = _msb64(bit)
            progress = _OPP_PROGRESS_NP[square]
            opp_progress += progress
            if progress > opp_max:
                opp_max2 = opp_max
                opp_max = progress
            elif progress > opp_max2:
                opp_max2 = progress
            passed = (us & _PASSED_BEHIND_NP[square]) == 0
            if passed:
                opp_passed += 1
            if (bit & opp_attacked) != _U64(0) and progress > opp_best_attacked:
                opp_best_attacked = progress
            if not (occupied & _BELOW_SAME_NP[square]):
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

        occ_down = occupied >> _U64(8)
        occ_up = (occupied << _U64(8)) & _FULL
        occ_down2 = occupied >> _U64(16)
        occ_up2 = (occupied << _U64(16)) & _FULL

        own_capturable = own_attacks & them
        opp_capturable = opp_attacks & us
        own_adv = us & ~occ_down
        opp_adv = them & ~occ_up
        own_adv_c = _popcount64(own_adv)
        opp_adv_c = _popcount64(opp_adv)
        own_double = _popcount64(
            us & _RANK_2 & ~occ_down & ~occ_down2
        )
        opp_double = _popcount64(
            them & _RANK_7 & ~occ_up & ~occ_up2
        )
        own_race = (
            own_max + (1 if (own_max == 0 and own_double > 0) else 0)
        ) * _INV_6
        opp_race = (
            opp_max + (1 if (opp_max == 0 and opp_double > 0) else 0)
        ) * _INV_6
        own_capture_moves = _popcount64(
            ((us & _NOT_FILE_A) << _U64(7)) & them
        ) + _popcount64(((us & _NOT_FILE_H) << _U64(9)) & them)
        opp_capture_moves = _popcount64(
            ((them & _NOT_FILE_A) >> _U64(9)) & us
        ) + _popcount64(((them & _NOT_FILE_H) >> _U64(7)) & us)
        ep_flag = 0.0
        ep_moves = 0
        if ep:
            ep_flag = 1.0
            ep_moves = _popcount64(
                ((ep & _NOT_FILE_H) >> _U64(7)) & us
            ) + _popcount64(
                ((ep & _NOT_FILE_A) >> _U64(9)) & us
            )
        own_mobility = (
            own_adv_c + own_double + own_capture_moves + ep_moves
        )
        opp_mobility = opp_adv_c + opp_double + opp_capture_moves
        own_wins_race = (
            1.0
            if (own_passed_min <= opp_passed_min and own_passed_min < 8)
            else 0.0
        )
        own_clear_race_wins = (
            1.0
            if (own_race_min <= opp_race_min and own_race_min < 8)
            else 0.0
        )
        opp_capture_sources = (
            ((us & _NOT_FILE_A) << _U64(7))
            | ((us & _NOT_FILE_H) << _U64(9))
        ) & _FULL
        opp_immobile = _popcount64(
            (them & occ_up) & ~opp_capture_sources
        )
        own_unstoppable = (
            1.0 if _unstoppable_win_plies_nb(us, them) > 0 else 0.0
        )
        opp_unstoppable = (
            1.0
            if _unstoppable_win_plies_nb(_flip64(them), _flip64(us)) > 0
            else 0.0
        )

        feats[32] = own_count * _INV_7
        feats[33] = opp_count * _INV_7
        feats[34] = (own_count - opp_count) * _INV_7
        feats[35] = own_progress * _INV_42
        feats[36] = opp_progress * _INV_42
        feats[37] = (own_progress - opp_progress) * _INV_42
        feats[38] = own_max * _INV_6
        feats[39] = opp_max * _INV_6
        feats[40] = own_passed * _INV_7
        feats[41] = opp_passed * _INV_7
        feats[42] = _popcount64(us & _RANK_7) * _INV_7
        feats[43] = _popcount64(them & _RANK_2) * _INV_7
        feats[44] = ep_flag
        feats[45] = _popcount64(own_capturable) * _INV_7
        feats[46] = _popcount64(opp_capturable) * _INV_7
        feats[47] = (
            _popcount64(opp_capturable & ~own_attacks) * _INV_7
        )
        feats[48] = (
            _popcount64(own_capturable & ~opp_attacks) * _INV_7
        )
        feats[49] = _popcount64(us & occ_down) * _INV_7
        feats[50] = _popcount64(them & occ_up) * _INV_7
        feats[51] = own_adv_c * _INV_7
        feats[52] = opp_adv_c * _INV_7
        feats[53] = own_unstoppable
        feats[54] = opp_unstoppable
        feats[55] = own_best_attacked * _INV_6
        feats[56] = own_race
        feats[57] = opp_race
        feats[58] = (
            _popcount64(opp_capturable & own_attacks) * _INV_7
        )
        feats[59] = (
            _popcount64(own_capturable & opp_attacks) * _INV_7
        )
        feats[60] = _popcount64(us & own_attacks) * _INV_7
        feats[61] = _popcount64(them & opp_attacks) * _INV_7
        feats[62] = own_double * _INV_7
        feats[63] = opp_double * _INV_7
        feats[64] = own_race_min * _INV_7
        feats[65] = opp_race_min * _INV_7
        feats[66] = (opp_race_min - own_race_min) * _INV_7
        feats[67] = own_wins_race
        feats[68] = own_passed_min * _INV_7
        feats[69] = opp_passed_min * _INV_7
        feats[70] = (
            (opp_passed_min - own_passed_min) * _INV_7
        )
        feats[71] = own_mobility * _INV_15
        feats[72] = opp_mobility * _INV_15
        feats[73] = own_stacked * _INV_8
        feats[74] = opp_stacked * _INV_8
        feats[75] = own_isolated * _INV_8
        feats[76] = opp_isolated * _INV_8
        feats[77] = own_max2 * _INV_6
        feats[78] = opp_max2 * _INV_6
        feats[79] = _popcount64(them & _RANK_3) * _INV_7
        feats[80] = own_clear_race_wins
        feats[81] = own_passed_clean * _INV_7
        feats[82] = opp_immobile * _INV_7
        feats[83] = opp_best_attacked * _INV_6

    @njit(fastmath=True, cache=True)
    def _mlp_predict_buf_nb(
        feats, hidden1, W_h, b_h, W_h2, b_h2, W_o, b_o
    ):
        h_dim = W_h.shape[0]
        in_dim = W_h.shape[1]
        for j in range(h_dim):
            total = b_h[j]
            for i in range(in_dim):
                total += W_h[j, i] * feats[i]
            hidden1[j] = math.tanh(total)
        logit = b_o
        for j in range(W_h2.shape[0]):
            total = b_h2[j]
            for i in range(h_dim):
                total += W_h2[j, i] * hidden1[i]
            logit += W_o[j] * math.tanh(total)
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_val = math.exp(logit)
        return exp_val / (1.0 + exp_val)

    @njit(fastmath=True, cache=True)
    def _mlp_predict_nb(
        feats, W_h, b_h, W_h2, b_h2, W_o, b_o
    ):
        hidden1 = np.empty(W_h.shape[0], dtype=np.float64)
        return _mlp_predict_buf_nb(
            feats, hidden1, W_h, b_h, W_h2, b_h2, W_o, b_o
        )

    @njit(inline="always", cache=True)
    def _splitmix64(state):
        state = state + _MIX_INC
        z = state
        z = (z ^ (z >> _U64(30))) * _MIX_M1
        z = (z ^ (z >> _U64(27))) * _MIX_M2
        z = z ^ (z >> _U64(31))
        return state, z

    @njit(inline="always", cache=True)
    def _rand_float(z):
        return float(z >> _U64(11)) * _TWO_NEG_53

    @njit(inline="always", cache=True)
    def _mix64_nb(x):
        x = (x ^ (x >> _U64(30))) * _MIX_M1
        x = (x ^ (x >> _U64(27))) * _MIX_M2
        return x ^ (x >> _U64(31))

    @njit(inline="always", cache=True)
    def _tt_key_nb(us, them, ep, depth, discount):
        # Hash exact IEEE-754 mantissa and exponent bits so close discounts
        # never collide in the TT.
        mant, exp = math.frexp(discount)
        mant_bits = _U64(np.int64(mant * 9007199254740992.0))
        exp_bits = _U64(np.int64(exp + 2048))
        discount_code = _mix64_nb(mant_bits ^ _mix64_nb(exp_bits))
        h = _mix64_nb(
            us
            ^ _mix64_nb(them)
            ^ _mix64_nb(ep ^ _U64(0x9E3779B97F4A7C15))
            ^ _U64(depth)
            ^ discount_code
        )
        if h == _U64(0):
            h = _U64(1)
        return h

    @njit(inline="always", cache=True)
    def _encode_move_nb(from_bit, to_bit, flags):
        from_sq = _msb64(from_bit)
        to_sq = _msb64(to_bit)
        return np.int32(
            from_sq | (to_sq << 6) | (np.int64(flags) << 12)
        )

    @njit(cache=True)
    def _gen_moves_nb(us, them, ep, moves_buf):
        count = 0
        occupied = us | them
        empty = _FULL ^ occupied
        bits = (us << _U64(8)) & empty
        while bits:
            to = bits & (_U64(0) - bits)
            bits ^= to
            moves_buf[count, 0] = to >> _U64(8)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(0)
            count += 1
        step = ((us & _RANK_2) << _U64(8)) & empty
        bits = (step << _U64(8)) & empty
        while bits:
            to = bits & (_U64(0) - bits)
            bits ^= to
            moves_buf[count, 0] = to >> _U64(16)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(pr.DOUBLE)
            count += 1
        bits = ((us & _NOT_FILE_A) << _U64(7)) & them
        while bits:
            to = bits & (_U64(0) - bits)
            bits ^= to
            moves_buf[count, 0] = to >> _U64(7)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(pr.CAPTURE)
            count += 1
        bits = ((us & _NOT_FILE_H) << _U64(9)) & them
        while bits:
            to = bits & (_U64(0) - bits)
            bits ^= to
            moves_buf[count, 0] = to >> _U64(9)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(pr.CAPTURE)
            count += 1
        if ep:
            sources = (ep & _NOT_FILE_H) >> _U64(7)
            if sources & us:
                from_bit = sources & (_U64(0) - sources)
                moves_buf[count, 0] = from_bit
                moves_buf[count, 1] = ep
                moves_buf[count, 2] = _U64(pr.EN_PASSANT)
                count += 1
            sources = (ep & _NOT_FILE_A) >> _U64(9)
            if sources & us:
                from_bit = sources & (_U64(0) - sources)
                moves_buf[count, 0] = from_bit
                moves_buf[count, 1] = ep
                moves_buf[count, 2] = _U64(pr.EN_PASSANT)
                count += 1
        return count

    @njit(cache=True)
    def _apply_move_nb(us, them, ep, from_bit, to_bit, flags):
        new_us = (us ^ from_bit) | to_bit
        if flags & _CAPTURE:
            new_them = them ^ to_bit
        elif flags & _EN_PASSANT:
            new_them = them ^ (to_bit >> _U64(8))
        else:
            new_them = them
        if flags & _DOUBLE:
            # Double pushes land on rank 4 (bits 24..31); flipping rank 3 to
            # rank 6 is simply shifting the destination left by 16 bits.
            new_ep = to_bit << _U64(16)
        else:
            new_ep = _U64(0)
        return _flip64(new_them), _flip64(new_us), new_ep

    @njit(inline="always", cache=True)
    def _canonical_ep_nb(ep, us):
        if ep:
            sources = ((ep & _NOT_FILE_H) >> _U64(7)) | (
                (ep & _NOT_FILE_A) >> _U64(9)
            )
            if not (sources & us):
                return _U64(0)
        return ep

    @njit(inline="always", cache=True)
    def _has_immediate_win_nb(us, them):
        rank7 = us & _RANK_7
        if rank7 == _U64(0):
            return False
        occupied = us | them
        empty = _FULL ^ occupied
        if (rank7 << _U64(8)) & empty & _RANK_8:
            return True
        left = ((rank7 & _NOT_FILE_A) << _U64(7)) & them
        right = ((rank7 & _NOT_FILE_H) << _U64(9)) & them
        return (left | right) != _U64(0)

    @njit(inline="always", cache=True)
    def _unstoppable_win_plies_nb(us, them):
        occupied = us | them
        own_best = 99
        bits = us
        while bits:
            bit = bits & (_U64(0) - bits)
            bits ^= bit
            sq = _msb64(bit)
            if not (occupied & _ABOVE_SAME_NP[sq]) and not (
                them & _OWN_INTERCEPT_CONE_NP[sq]
            ):
                rank = sq >> 3
                dist = 7 - rank
                if rank == 1:
                    dist -= 1
                if dist < own_best:
                    own_best = dist
        if own_best == 99:
            return 0
        opp_lb = 99
        bits = them
        while bits:
            bit = bits & (_U64(0) - bits)
            bits ^= bit
            sq = _msb64(bit)
            rank = sq >> 3
            dist = rank
            if rank == 6:
                dist -= 1
            if dist < opp_lb:
                opp_lb = dist
        if own_best <= opp_lb:
            return 2 * own_best - 1
        return 0

    @njit(inline="always", cache=True)
    def _child_window_nb(alpha, beta, discount):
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

    @njit(cache=True)
    def _gen_ordered_nb(us, them, ep, moves_buf):
        empty = _FULL ^ (us | them)
        count = 0
        rank7 = us & _RANK_7
        targets = ((rank7 & _NOT_FILE_A) << _U64(7)) & them
        while targets:
            to = targets & (_U64(0) - targets)
            targets ^= to
            moves_buf[count, 0] = to >> _U64(7)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _CAPTURE
            count += 1
        targets = ((rank7 & _NOT_FILE_H) << _U64(9)) & them
        while targets:
            to = targets & (_U64(0) - targets)
            targets ^= to
            moves_buf[count, 0] = to >> _U64(9)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _CAPTURE
            count += 1
        quiet_promos = (rank7 << _U64(8)) & empty
        while quiet_promos:
            to = _U64(1) << _U64(_msb64(quiet_promos))
            quiet_promos ^= to
            moves_buf[count, 0] = to >> _U64(8)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(0)
            count += 1
        rest = us & ~_RANK_7
        targets = ((rest & _NOT_FILE_A) << _U64(7)) & them
        while targets:
            to = targets & (_U64(0) - targets)
            targets ^= to
            moves_buf[count, 0] = to >> _U64(7)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _CAPTURE
            count += 1
        targets = ((rest & _NOT_FILE_H) << _U64(9)) & them
        while targets:
            to = targets & (_U64(0) - targets)
            targets ^= to
            moves_buf[count, 0] = to >> _U64(9)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _CAPTURE
            count += 1
        if ep:
            sources = (ep & _NOT_FILE_H) >> _U64(7)
            if sources & us:
                moves_buf[count, 0] = sources & (_U64(0) - sources)
                moves_buf[count, 1] = ep
                moves_buf[count, 2] = _EN_PASSANT
                count += 1
            sources = (ep & _NOT_FILE_A) >> _U64(9)
            if sources & us:
                moves_buf[count, 0] = sources & (_U64(0) - sources)
                moves_buf[count, 1] = ep
                moves_buf[count, 2] = _EN_PASSANT
                count += 1
        quiet = (rest << _U64(8)) & empty
        while quiet:
            to = _U64(1) << _U64(_msb64(quiet))
            quiet ^= to
            moves_buf[count, 0] = to >> _U64(8)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _U64(0)
            count += 1
        doubles = (((us & _RANK_2) << _U64(8)) & empty) << _U64(8)
        doubles &= empty
        while doubles:
            to = doubles & (_U64(0) - doubles)
            doubles ^= to
            moves_buf[count, 0] = to >> _U64(16)
            moves_buf[count, 1] = to
            moves_buf[count, 2] = _DOUBLE
            count += 1
        return count

    # Note: omit cache=True on _search_fast_nb and its callers because Numba
    # 0.68.1 leaves unresolved recursive symbols (_.numba.unresolved$...) when
    # reloading cached callers of a recursive callee from disk.
    @njit
    def _search_fast_nb(
        us,
        them,
        ep,
        depth,
        alpha,
        beta,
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
        stack_idx,
        scratch_feats,
        scratch_h1,
    ):
        if us == _U64(0):
            return 0.0
        ep = _canonical_ep_nb(ep, us)
        if them == _U64(0) and not _has_legal_move_nb(us, them, ep):
            return 0.0
        if beta <= 0.0:
            return 0.0
        if alpha >= 1.0:
            return 1.0
        if them == _U64(0) or _has_immediate_win_nb(us, them):
            return 1.0
        alpha_orig = alpha
        beta_orig = beta
        storable = alpha_orig >= 0.0 and beta_orig <= 1.0 and alpha_orig < beta_orig
        tt_key = _tt_key_nb(us, them, ep, depth, discount)
        tt_index = np.int64(tt_key & _U64(tt_keys.shape[0] - 1))
        tt_move_code = np.int32(-1)
        if tt_keys[tt_index] == tt_key:
            tt_move_code = tt_moves[tt_index]
            tt_flag = tt_flags[tt_index]
            tt_value = tt_values[tt_index]
            if tt_flag == np.int8(0):
                return tt_value
            if tt_flag == np.int8(1):
                if tt_value >= beta:
                    return tt_value
                if tt_value > alpha:
                    alpha = tt_value
            else:
                if tt_value <= alpha:
                    return tt_value
                if tt_value < beta:
                    beta = tt_value
        proven_lb = 0.0
        win_plies = _unstoppable_win_plies_nb(us, them)
        if win_plies:
            if discount == 1.0:
                return _NEXTAFTER_1
            exponent = win_plies - 1 if win_plies > 1 else 0
            proven_lb = 0.5 * (1.0 + discount**exponent)
            if proven_lb >= beta:
                return proven_lb
            if proven_lb > alpha:
                alpha = proven_lb
        if depth <= 0:
            if not _has_legal_move_nb(us, them, ep):
                return 0.0
            _fill_features_nb(us, them, ep, scratch_feats)
            raw = _mlp_predict_buf_nb(
                scratch_feats, scratch_h1, W_h, b_h, W_h2, b_h2, W_o, b_o
            )
            if raw < 1e-12:
                raw = 1e-12
            elif raw > _NEXTAFTER_1:
                raw = _NEXTAFTER_1
            if proven_lb > raw:
                return proven_lb
            if storable:
                tt_keys[tt_index] = tt_key
                tt_flags[tt_index] = np.int8(0)
                tt_values[tt_index] = raw
                tt_moves[tt_index] = np.int32(-1)
            return raw
        moves_buf = moves_stack[stack_idx]
        num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
        if num_moves == 0:
            return 0.0
        if tt_move_code >= np.int32(0):
            code = int(tt_move_code)
            target_from = _U64(1) << _U64(code & 63)
            target_to = _U64(1) << _U64((code >> 6) & 63)
            move_flags = _U64((code >> 12) & 7)
            for hint_index in range(num_moves):
                if (
                    moves_buf[hint_index, 0] == target_from
                    and moves_buf[hint_index, 1] == target_to
                    and moves_buf[hint_index, 2] == move_flags
                ):
                    if hint_index != 0:
                        for col in range(3):
                            tmp = moves_buf[0, col]
                            moves_buf[0, col] = moves_buf[hint_index, col]
                            moves_buf[hint_index, col] = tmp
                    break
        best = 0.0
        best_from = moves_buf[0, 0]
        best_to = moves_buf[0, 1]
        best_flags = moves_buf[0, 2]
        first = True
        is_undisc = discount == 1.0
        half_gap = 0.5 * (1.0 - discount)
        for k in range(num_moves):
            from_bit = moves_buf[k, 0]
            to_bit = moves_buf[k, 1]
            flags = moves_buf[k, 2]
            if to_bit & _RANK_8:
                value = 1.0
            else:
                c_us, c_them, c_ep = _apply_move_nb(
                    us, them, ep, from_bit, to_bit, flags
                )
                if first:
                    low, high = _child_window_nb(alpha, beta, discount)
                    opponent = _search_fast_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_h2, b_h2, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, stack_idx + 1, scratch_feats, scratch_h1,
                    )
                    if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                        value = 1.0
                    else:
                        value = (
                            1.0 - opponent
                            if is_undisc
                            else half_gap + discount * (1.0 - opponent)
                        )
                        if value > _NEXTAFTER_1:
                            value = _NEXTAFTER_1
                    first = False
                else:
                    edge = alpha + 1e-12
                    if edge > 1.0:
                        edge = 1.0
                    if edge <= alpha:
                        low, high = _child_window_nb(alpha, beta, discount)
                        opponent = _search_fast_nb(
                            c_us, c_them, c_ep, depth - 1, low, high, discount,
                            W_h, b_h, W_h2, b_h2, W_o, b_o,
                            tt_keys, tt_flags, tt_values, tt_moves,
                            moves_stack, stack_idx + 1, scratch_feats, scratch_h1,
                        )
                        if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                            value = 1.0
                        else:
                            value = (
                                1.0 - opponent
                                if is_undisc
                                else half_gap + discount * (1.0 - opponent)
                            )
                            if value > _NEXTAFTER_1:
                                value = _NEXTAFTER_1
                    else:
                        low, high = _child_window_nb(alpha, edge, discount)
                        opponent = _search_fast_nb(
                            c_us, c_them, c_ep, depth - 1, low, high, discount,
                            W_h, b_h, W_h2, b_h2, W_o, b_o,
                            tt_keys, tt_flags, tt_values, tt_moves,
                            moves_stack, stack_idx + 1, scratch_feats, scratch_h1,
                        )
                        if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                            value = 1.0
                        else:
                            value = (
                                1.0 - opponent
                                if is_undisc
                                else half_gap + discount * (1.0 - opponent)
                            )
                            if alpha < value < beta:
                                low, high = _child_window_nb(alpha, beta, discount)
                                opponent = _search_fast_nb(
                                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                                    W_h, b_h, W_h2, b_h2, W_o, b_o,
                                    tt_keys, tt_flags, tt_values, tt_moves,
                                    moves_stack, stack_idx + 1, scratch_feats, scratch_h1,
                                )
                                if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                                    value = 1.0
                                else:
                                    value = (
                                        1.0 - opponent
                                        if is_undisc
                                        else half_gap + discount * (1.0 - opponent)
                                    )
                                    if value > _NEXTAFTER_1:
                                        value = _NEXTAFTER_1
                            elif value > _NEXTAFTER_1:
                                value = _NEXTAFTER_1
            if value > best:
                best = value
                best_from = from_bit
                best_to = to_bit
                best_flags = flags
            if value > alpha:
                alpha = value
            if alpha >= beta or best >= 1.0:
                break
        proof_clamped = False
        if proven_lb > best:
            best = proven_lb
            proof_clamped = True
        if storable and not proof_clamped:
            if best >= 1.0:
                tt_flag = np.int8(0)
            elif best <= alpha_orig:
                tt_flag = np.int8(2)
            elif best >= beta_orig:
                tt_flag = np.int8(1)
            else:
                tt_flag = np.int8(0)
            tt_keys[tt_index] = tt_key
            tt_flags[tt_index] = tt_flag
            tt_values[tt_index] = best
            tt_moves[tt_index] = _encode_move_nb(
                best_from, best_to, best_flags
            )
        return best

    @njit
    def _search_value_nb(
        us,
        them,
        ep,
        depth,
        alpha,
        beta,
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
    ):
        stack_depth = depth + 2 if depth > 0 else 2
        moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
        scratch_feats = np.empty(FEATURE_DIM, dtype=np.float64)
        scratch_h1 = np.empty(W_h.shape[0], dtype=np.float64)
        return _search_fast_nb(
            us, them, ep, depth, alpha, beta, discount,
            W_h, b_h, W_h2, b_h2, W_o, b_o,
            tt_keys, tt_flags, tt_values, tt_moves,
            moves_stack, 0, scratch_feats, scratch_h1,
        )

    @njit
    def _root_move_score_nb(
        us,
        them,
        ep,
        from_bit,
        to_bit,
        flags,
        search_depth,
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
    ):
        if to_bit & _RANK_8:
            return 1.0
        c_us, c_them, c_ep = _apply_move_nb(
            us, them, ep, from_bit, to_bit, flags
        )
        if not _has_legal_move_nb(c_us, c_them, c_ep):
            return 1.0
        stack_depth = search_depth + 2 if search_depth > 0 else 2
        moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
        scratch_feats = np.empty(FEATURE_DIM, dtype=np.float64)
        scratch_h1 = np.empty(W_h.shape[0], dtype=np.float64)
        opponent = _search_fast_nb(
            c_us,
            c_them,
            c_ep,
            search_depth - 1,
            0.0,
            1.0,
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
            0,
            scratch_feats,
            scratch_h1,
        )
        if discount == 1.0:
            value = 1.0 - opponent
        else:
            value = (
                0.5 * (1.0 - discount)
                + discount * (1.0 - opponent)
            )
        if value > _NEXTAFTER_1:
            value = _NEXTAFTER_1
        return value

    @njit
    def _simulate_one(
        seed,
        white_file,
        black_file,
        epsilon,
        temperature,
        td_lambda,
        discount,
        search_depth,
        max_plies,
        W_h,
        b_h,
        W_h2,
        b_h2,
        W_o,
        b_o,
        moves_out,
        features_out,
        outcomes_out,
        game_index,
        tt_keys,
        tt_flags,
        tt_values,
        tt_moves,
    ):
        white = _RANK_2 & ~(_U64(1) << _U64(8 + white_file))
        black = _RANK_7 & ~(_U64(1) << _U64(48 + black_file))
        us = white
        them = black
        ep = _U64(0)
        turn_white = True
        winner_code = -1
        last_turn_white = True
        count = 0
        moves_buf = np.empty((64, 3), dtype=np.uint64)
        best_idx = np.empty(64, dtype=np.int64)
        move_scores = np.empty(64, dtype=np.float64)
        state_values = np.empty(max_plies, dtype=np.float64)
        tmp_feats = np.empty(FEATURE_DIM, dtype=np.float64)
        scratch_h1 = np.empty(W_h.shape[0], dtype=np.float64)
        stack_depth = search_depth + 2 if search_depth > 1 else 2
        moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
        is_undisc = discount == 1.0
        half_gap = 0.5 * (1.0 - discount)
        for ply in range(max_plies):
            if search_depth == 1:
                num_moves = _gen_moves_nb(us, them, ep, moves_buf)
            else:
                num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
            if num_moves == 0:
                winner_code = 0 if turn_white else 1
                break
            _fill_features_nb(
                us, them, ep, features_out[game_index, ply]
            )
            state_values[ply] = _mlp_predict_buf_nb(
                features_out[game_index, ply],
                scratch_h1,
                W_h,
                b_h,
                W_h2,
                b_h2,
                W_o,
                b_o,
            )
            last_turn_white = turn_white
            count = ply + 1
            chosen = np.int64(-1)
            use_softmax = temperature > 0.0
            if not use_softmax and epsilon > 0.0:
                seed, z = _splitmix64(seed)
                if _rand_float(z) < epsilon:
                    seed, z = _splitmix64(seed)
                    chosen = np.int64(z % _U64(num_moves))
            if chosen < np.int64(0):
                best_score = -1.0
                tie_count = 0
                promo_found = False
                for k in range(num_moves):
                    from_bit = moves_buf[k, 0]
                    to_bit = moves_buf[k, 1]
                    flags = moves_buf[k, 2]
                    if to_bit & _RANK_8:
                        score = 1.0
                        promo_found = True
                    elif search_depth == 1:
                        c_us, c_them, c_ep = _apply_move_nb(
                            us, them, ep, from_bit, to_bit, flags
                        )
                        if not _has_legal_move_nb(c_us, c_them, c_ep):
                            score = 1.0
                        else:
                            _fill_features_nb(c_us, c_them, c_ep, tmp_feats)
                            value = _mlp_predict_buf_nb(
                                tmp_feats,
                                scratch_h1,
                                W_h,
                                b_h,
                                W_h2,
                                b_h2,
                                W_o,
                                b_o,
                            )
                            score = (
                                1.0 - value
                                if is_undisc
                                else half_gap + discount * (1.0 - value)
                            )
                            if score > _NEXTAFTER_1:
                                score = _NEXTAFTER_1
                    else:
                        c_us, c_them, c_ep = _apply_move_nb(
                            us, them, ep, from_bit, to_bit, flags
                        )
                        if use_softmax:
                            low, high = 0.0, 1.0
                        else:
                            tie_alpha = best_score - 1e-12
                            if tie_alpha < 0.0:
                                tie_alpha = 0.0
                            low, high = _child_window_nb(
                                tie_alpha, 1.0, discount
                            )
                        opponent = _search_fast_nb(
                            c_us,
                            c_them,
                            c_ep,
                            search_depth - 1,
                            low,
                            high,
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
                            0,
                            tmp_feats,
                            scratch_h1,
                        )
                        if opponent == 0.0 and not _has_legal_move_nb(
                            c_us, c_them, c_ep
                        ):
                            score = 1.0
                        else:
                            score = (
                                1.0 - opponent
                                if is_undisc
                                else half_gap + discount * (1.0 - opponent)
                            )
                            if score > _NEXTAFTER_1:
                                score = _NEXTAFTER_1
                    move_scores[k] = score
                    if score > best_score:
                        best_score = score
                        best_idx[0] = k
                        tie_count = 1
                    elif score == best_score:
                        best_idx[tie_count] = k
                        tie_count += 1
                if use_softmax and not promo_found and best_score < 1.0:
                    eff_tau = (
                        temperature
                        if ply < 10
                        else max(min(0.015, temperature), temperature * 0.4)
                    )
                    total_w = 0.0
                    for k in range(num_moves):
                        w = math.exp((move_scores[k] - best_score) / eff_tau)
                        move_scores[k] = w
                        total_w += w
                    seed, z = _splitmix64(seed)
                    target = _rand_float(z) * total_w
                    acc = 0.0
                    chosen = np.int64(num_moves - 1)
                    for k in range(num_moves):
                        acc += move_scores[k]
                        if acc >= target:
                            chosen = np.int64(k)
                            break
                else:
                    seed, z = _splitmix64(seed)
                    chosen = best_idx[np.int64(z % _U64(tie_count))]
            from_bit = moves_buf[chosen, 0]
            to_bit = moves_buf[chosen, 1]
            flags = moves_buf[chosen, 2]
            moves_out[game_index, ply, 0] = from_bit
            moves_out[game_index, ply, 1] = to_bit
            moves_out[game_index, ply, 2] = flags
            if to_bit & _RANK_8:
                winner_code = 1 if turn_white else 0
                break
            us, them, ep = _apply_move_nb(
                us, them, ep, from_bit, to_bit, flags
            )
            if not _has_legal_move_nb(us, them, ep):
                winner_code = 1 if turn_white else 0
                break
            turn_white = not turn_white

        if count > 0:
            if winner_code < 0:
                final_outcome = 0.5
            else:
                winner_white = winner_code == 1
                final_outcome = (
                    1.0 if last_turn_white == winner_white else 0.0
                )
            returns = np.empty(count, dtype=np.float64)
            returns[count - 1] = 2.0 * final_outcome - 1.0
            for idx in range(count - 2, -1, -1):
                next_q = 2.0 * state_values[idx + 1] - 1.0
                returns[idx] = -discount * (
                    (1.0 - td_lambda) * next_q
                    + td_lambda * returns[idx + 1]
                )
            for idx in range(count):
                outcomes_out[game_index, idx] = (
                    0.5 * (1.0 + returns[idx])
                )
        return count, winner_code

    @njit
    def _simulate_games_serial(
        seeds,
        white_files,
        black_files,
        epsilon,
        temperature,
        td_lambda,
        discount,
        search_depth,
        max_plies,
        W_h,
        b_h,
        W_h2,
        b_h2,
        W_o,
        b_o,
        moves_out,
        features_out,
        outcomes_out,
        counts,
        winners,
        tt_keys_pool,
        tt_flags_pool,
        tt_values_pool,
        tt_moves_pool,
    ):
        tk = tt_keys_pool[0]
        tf = tt_flags_pool[0]
        tv = tt_values_pool[0]
        tm = tt_moves_pool[0]
        for game_index in range(seeds.shape[0]):
            count, winner_code = _simulate_one(
                seeds[game_index],
                white_files[game_index],
                black_files[game_index],
                epsilon,
                temperature,
                td_lambda,
                discount,
                search_depth,
                max_plies,
                W_h,
                b_h,
                W_h2,
                b_h2,
                W_o,
                b_o,
                moves_out,
                features_out,
                outcomes_out,
                game_index,
                tk,
                tf,
                tv,
                tm,
            )
            counts[game_index] = count
            winners[game_index] = winner_code

    @njit(parallel=True)
    def _simulate_games_parallel(
        seeds,
        white_files,
        black_files,
        epsilon,
        temperature,
        td_lambda,
        discount,
        search_depth,
        max_plies,
        W_h,
        b_h,
        W_h2,
        b_h2,
        W_o,
        b_o,
        moves_out,
        features_out,
        outcomes_out,
        counts,
        winners,
        tt_keys_pool,
        tt_flags_pool,
        tt_values_pool,
        tt_moves_pool,
    ):
        n_threads = tt_keys_pool.shape[0]
        game_count = seeds.shape[0]
        for tid in prange(n_threads):
            tk = tt_keys_pool[tid]
            tf = tt_flags_pool[tid]
            tv = tt_values_pool[tid]
            tm = tt_moves_pool[tid]
            for game_index in range(tid, game_count, n_threads):
                count, winner_code = _simulate_one(
                    seeds[game_index],
                    white_files[game_index],
                    black_files[game_index],
                    epsilon,
                    temperature,
                    td_lambda,
                    discount,
                    search_depth,
                    max_plies,
                    W_h,
                    b_h,
                    W_h2,
                    b_h2,
                    W_o,
                    b_o,
                    moves_out,
                    features_out,
                    outcomes_out,
                    game_index,
                    tk,
                    tf,
                    tv,
                    tm,
                )
                counts[game_index] = count
                winners[game_index] = winner_code

    def _alloc_tt_pool(
        n_threads: int, tt_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.zeros((n_threads, tt_size), dtype=np.uint64),
            np.zeros((n_threads, tt_size), dtype=np.int8),
            np.zeros((n_threads, tt_size), dtype=np.float64),
            np.full((n_threads, tt_size), -1, dtype=np.int32),
        )

    _ALL_GAP_PAIRS = tuple(
        (white_file, black_file)
        for white_file in pr.FILES
        for black_file in pr.FILES
    )
    _OPENING_FEATURES: object = None

    def _get_opening_features() -> np.ndarray:
        global _OPENING_FEATURES
        if _OPENING_FEATURES is None:
            states = [
                pr.initial_position(white_file, black_file)
                for white_file, black_file in _ALL_GAP_PAIRS
            ]
            _OPENING_FEATURES = np.array(
                [ai.position_features(*state) for state in states],
                dtype=np.float64,
            )
        return _OPENING_FEATURES  # type: ignore[return-value]

    def _predict_features_np(
        features: np.ndarray,
        prepared: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
        ],
    ) -> np.ndarray:
        W_h, b_h, W_h2, b_h2, W_o, b_o = prepared
        hidden1 = np.tanh(features @ W_h.T + b_h)
        hidden2 = np.tanh(hidden1 @ W_h2.T + b_h2)
        logits = hidden2 @ W_o + b_o
        exp_neg = np.exp(-np.abs(logits))
        return np.where(
            logits >= 0.0,
            1.0 / (1.0 + exp_neg),
            exp_neg / (1.0 + exp_neg),
        )

    def _prepare_model(
        model: ai.ValueNetwork,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
    ]:
        return (
            np.asarray(model.hidden_weights, dtype=np.float64),
            np.asarray(model.hidden_bias, dtype=np.float64),
            np.asarray(model.hidden2_weights, dtype=np.float64),
            np.asarray(model.hidden2_bias, dtype=np.float64),
            np.asarray(model.output_weights, dtype=np.float64),
            float(model.output_bias),
        )

    def _fast_choose_gaps_pair(
        prepared: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
        ],
        rng: random.Random | None,
        epsilon: float,
    ) -> tuple[str, str]:
        if prepared[0].shape[1] != ai.FEATURE_DIM:
            raise ValueError(
                f"model expects {prepared[0].shape[1]} features, "
                f"expected {ai.FEATURE_DIM}"
            )
        if epsilon > 0.0:
            if rng is None:
                rng = random.Random()
            if rng.random() < epsilon:
                return rng.choice(_ALL_GAP_PAIRS)
        probs = _predict_features_np(
            _get_opening_features(), prepared
        )
        scores = (1.0 - probs).tolist()
        best_score = max(scores)
        best_pairs = [
            pair
            for pair, score in zip(
                _ALL_GAP_PAIRS, scores, strict=True
            )
            if score == best_score
        ]
        if rng is None:
            return best_pairs[0]
        return rng.choice(best_pairs)

    def _simulate_games_accel(
        prepared: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
        ],
        white_files: list[int],
        black_files: list[int],
        seeds: list[int],
        epsilon: float,
        td_lambda: float,
        discount: float,
        search_depth: int,
        max_plies: int,
        *,
        parallel: bool,
        temperature: float = 0.0,
        tt_pool: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if prepared[0].shape[1] != ai.FEATURE_DIM:
            raise ValueError(
                f"model expects {prepared[0].shape[1]} features, "
                f"expected {ai.FEATURE_DIM}"
            )
        game_count = len(seeds)
        alloc_plies = min(max_plies, MAX_GAME_PLIES)
        moves_out = np.empty(
            (game_count, alloc_plies, 3), dtype=np.uint64
        )
        features_out = np.empty(
            (game_count, alloc_plies, ai.FEATURE_DIM),
            dtype=np.float64,
        )
        outcomes_out = np.empty(
            (game_count, alloc_plies), dtype=np.float64
        )
        counts = np.empty(game_count, dtype=np.int64)
        winners = np.empty(game_count, dtype=np.int8)
        seeds_arr = np.asarray(seeds, dtype=np.uint64)
        white_arr = np.asarray(white_files, dtype=np.int64)
        black_arr = np.asarray(black_files, dtype=np.int64)
        if tt_pool is None:
            n_threads = (
                min(int(get_num_threads()), game_count)
                if parallel and game_count > 1
                else 1
            )
            tt_size = _TT_SIZE if search_depth > 1 else 1
            tt_pool = _alloc_tt_pool(n_threads, tt_size)
        elif search_depth > 1:
            # Zero keys once per generation (weights are constant across games
            # in the same generation, enabling free cross-game TT hits).
            tt_pool[0].fill(0)
        if parallel and game_count > 1:
            _simulate_games_parallel(
                seeds_arr,
                white_arr,
                black_arr,
                float(epsilon),
                float(temperature),
                float(td_lambda),
                float(discount),
                int(search_depth),
                int(alloc_plies),
                *prepared,
                moves_out,
                features_out,
                outcomes_out,
                counts,
                winners,
                *tt_pool,
            )
        else:
            _simulate_games_serial(
                seeds_arr,
                white_arr,
                black_arr,
                float(epsilon),
                float(temperature),
                float(td_lambda),
                float(discount),
                int(search_depth),
                int(alloc_plies),
                *prepared,
                moves_out,
                features_out,
                outcomes_out,
                counts,
                winners,
                *tt_pool,
            )
        return moves_out, features_out, outcomes_out, counts, winners


_DEFAULT_CHOOSE_MOVE = ai.choose_move
_DEFAULT_CHOOSE_GAPS = ai.choose_gaps
_DEFAULT_POSITION_FEATURES = ai.position_features


def _workers_pool_ok(
    model: ai.ValueNetwork, round_robin_gaps: bool
) -> bool:
    return (
        self_play_game is _DEFAULT_SELF_PLAY_GAME
        and ai.packed_inference_ok(model)
        and ai.choose_move is _DEFAULT_CHOOSE_MOVE
        and ai.position_features is _DEFAULT_POSITION_FEATURES
        and (
            round_robin_gaps
            or ai.choose_gaps is _DEFAULT_CHOOSE_GAPS
        )
    )


if _HAS_NUMBA:

    def _fast_model_ok(model: ai.ValueNetwork) -> bool:
        return (
            isinstance(model, ai.ValueNetwork)
            and model.input_dim == ai.FEATURE_DIM
            and ai.packed_inference_ok(model)
            and ai.choose_move is _DEFAULT_CHOOSE_MOVE
            and ai.position_features is _DEFAULT_POSITION_FEATURES
        )

    def _fast_self_play_single(
        prepared: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
        ],
        white_gap: str,
        black_gap: str,
        rng: random.Random,
        epsilon: float,
        search_depth: int,
        max_plies: int,
        td_lambda: float,
        win_delay_penalty: float,
    ) -> SelfPlayGame:
        seed = int(rng.getrandbits(64))
        white_file = pr.FILES.index(white_gap)
        black_file = pr.FILES.index(black_gap)
        (
            moves_out,
            features_out,
            outcomes_out,
            counts,
            winners,
        ) = _simulate_games_accel(
            prepared,
            [white_file],
            [black_file],
            [seed],
            epsilon,
            td_lambda,
            1.0 - win_delay_penalty,
            search_depth,
            max_plies,
            parallel=False,
        )
        count = int(counts[0])
        winner_code = int(winners[0])
        winner = None if winner_code < 0 else bool(winner_code)
        moves: list[pr.Move] = []
        examples: list[TrainingExample] = []
        for idx in range(count):
            raw_move = moves_out[0, idx]
            moves.append(
                (
                    int(raw_move[0]),
                    int(raw_move[1]),
                    int(raw_move[2]),
                )
            )
            features = tuple(features_out[0, idx].tolist())
            outcome = float(outcomes_out[0, idx])
            examples.append(TrainingExample(features, outcome))
        return SelfPlayGame(
            gaps=(white_gap, black_gap),
            moves=tuple(moves),
            winner=winner,
            examples=tuple(examples),
        )

else:

    def _fast_model_ok(model: ai.ValueNetwork) -> bool:
        return False


def _mirror_features(features: Sequence[float]) -> ai.Features:
    """Mirror the eight per-file feature blocks (a<->h) of a position."""
    mirrored: list[float] = []
    for block in range(7, -1, -1):
        start = block * 4
        mirrored.extend(features[start : start + 4])
    mirrored.extend(features[32:])
    return tuple(mirrored)


def _validate_td_lambda(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("td_lambda must be a number between 0 and 1")
    try:
        valid = math.isfinite(value) and 0.0 <= value <= 1.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("td_lambda must be between 0 and 1")


@dataclass(frozen=True)
class TrainingExample:
    """A position and its training target in ``[0, 1]`` for the mover.

    The target is the eventual outcome or a lambda-return bootstrapped from
    the network's own predictions.
    """

    features: ai.Features
    outcome: float


@dataclass(frozen=True)
class SelfPlayGame:
    """The moves and training data produced by one self-play game."""

    gaps: tuple[str, str]
    moves: tuple[pr.Move, ...]
    winner: bool | None  # True for White, False for Black, None if capped
    examples: tuple[TrainingExample, ...]


@dataclass(frozen=True)
class GenerationStats:
    """Training statistics for one self-play generation."""

    generation: int
    games: int
    examples: int  # fresh self-play examples before mirror augmentation
    loss: float
    epsilon: float
    white_wins: int
    black_wins: int
    draws: int


def self_play_game(
    model: ai.ValueNetwork,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    white_gap: str | None = None,
    black_gap: str | None = None,
    max_plies: int = 200,
    search_depth: int = 1,
    td_lambda: float = 1.0,
    win_delay_penalty: float = 0.0,
) -> SelfPlayGame:
    """Play one game against itself and label every visited position.

    Black chooses the starting position by evaluating every gap combination
    compatible with any supplied ``white_gap``/``black_gap`` (all 64 when
    both are omitted), with the same epsilon exploration as move selection.
    Each example stores the normalised position and a win-probability target
    for the side to move.  With ``td_lambda=1.0`` and
    ``win_delay_penalty=0.0`` the target is the final outcome (``1.0`` win,
    ``0.0`` loss, ``0.5`` capped by ``max_plies``).  Smaller lambda values
    use lambda-returns bootstrapped from the network's own predictions of
    later positions (``0.0`` is one-step TD).  A positive
    ``win_delay_penalty`` discounts future plies by ``1 - penalty`` so faster
    wins have higher targets.  Self-play defaults to fast one-ply move
    selection; pass ``search_depth`` to use deeper alpha-beta search.
    With NumPy/Numba installed, all positive search depths use the compiled
    kernel, which uses its own splitmix RNG stream (seeds and tied-best move
    tie-breaking are not comparable to the pure-Python path) and float leaves
    equivalent within normal tolerance (including the 1-ulp cap below 1.0 for
    non-immediate proven wins at discount=1).  Both paths generate moves in the same
    order; only random exploration and random tie-breaking differ.

    Raises:
        ValueError: If ``max_plies`` or ``search_depth`` is not a positive
            integer, ``td_lambda`` is not a finite number in ``[0, 1]``,
            ``win_delay_penalty`` is not in ``[0, 1)``, ``epsilon`` is
            outside ``[0, 1]``, or a supplied gap is not a letter from ``a``
            to ``h``.
    """
    _validate_positive_int(max_plies, "max_plies")
    if model.input_dim != ai.FEATURE_DIM:
        raise ValueError(
            f"model expects {model.input_dim} features, "
            f"expected {ai.FEATURE_DIM}"
        )
    ai.validate_search_depth(search_depth)
    _validate_td_lambda(td_lambda)
    ai.validate_win_delay_penalty(win_delay_penalty)
    ai.validate_epsilon(epsilon)
    if rng is None:
        rng = random.Random()
    fast = (
        _HAS_NUMBA
        and _fast_model_ok(model)
    )
    prepared = None
    if fast:
        if white_gap is None and black_gap is None:
            if ai.choose_gaps is _DEFAULT_CHOOSE_GAPS:
                prepared = _prepare_model(model)
                white_gap, black_gap = _fast_choose_gaps_pair(
                    prepared, rng, epsilon
                )
            else:
                fast = False
        elif white_gap is not None and black_gap is not None:
            white_gap = ai.gap_options(white_gap)
            black_gap = ai.gap_options(black_gap)
        else:
            fast = False
    if fast:
        if prepared is None:
            prepared = _prepare_model(model)
        return _fast_self_play_single(
            prepared,
            white_gap,
            black_gap,
            rng,
            epsilon,
            search_depth,
            max_plies,
            td_lambda,
            win_delay_penalty,
        )
    if white_gap is None or black_gap is None:
        white_gap, black_gap = ai.choose_gaps(
            model,
            rng=rng,
            epsilon=epsilon,
            white_gap=white_gap,
            black_gap=black_gap,
        )
    else:
        white_gap = ai.gap_options(white_gap)
        black_gap = ai.gap_options(black_gap)
    state = pr.initial_position(white_gap, black_gap)
    turn_white = True
    recorded: list[tuple[ai.Features, bool]] = []
    played: list[pr.Move] = []
    winner: bool | None = None

    for _ in range(max_plies):
        moves = pr.generate_moves(*state)
        if not moves:
            winner = not turn_white
            break
        recorded.append((ai.position_features(*state), turn_white))
        move = ai.choose_move(
            model,
            *state,
            rng=rng,
            epsilon=epsilon,
            search_depth=search_depth,
            win_delay_penalty=win_delay_penalty,
            time_limit=None,
        )
        played.append(move)
        if move[1] & pr.RANK_8:
            winner = turn_white
            break
        state = pr.make_child(*state, move)
        if not pr.has_legal_move(*state):
            winner = turn_white
            break
        turn_white = not turn_white

    discount = 1.0 - win_delay_penalty
    returns = [0.0] * len(recorded)
    if recorded:
        final_outcome = (
            0.5
            if winner is None
            else (1.0 if recorded[-1][1] == winner else 0.0)
        )
        returns[-1] = 2.0 * final_outcome - 1.0
        for index in range(len(recorded) - 2, -1, -1):
            next_value = model.predict(recorded[index + 1][0])
            next_q = 2.0 * next_value - 1.0
            returns[index] = -discount * (
                (1.0 - td_lambda) * next_q
                + td_lambda * returns[index + 1]
            )
    outcomes = [0.5 * (1.0 + q) for q in returns]
    examples = tuple(
        TrainingExample(features=features, outcome=outcome)
        for (features, _), outcome in zip(recorded, outcomes, strict=True)
    )
    return SelfPlayGame(
        gaps=(white_gap, black_gap),
        moves=tuple(played),
        winner=winner,
        examples=examples,
    )


_DEFAULT_SELF_PLAY_GAME = self_play_game


@dataclass
class _Gradients:
    """Mean gradients for one :class:`ai.ValueNetwork` parameter set."""

    hidden_weights: list[list[float]]
    hidden_bias: list[float]
    hidden2_weights: list[list[float]]
    hidden2_bias: list[float]
    output_weights: list[float]
    output_bias: float


class AdamOptimizer:
    """AdamW state for a :class:`ai.ValueNetwork` (used while training).

    Weight decay ``l2`` is decoupled from the adaptive gradient update:
    weights are multiplied by ``1 - learning_rate * l2`` each step, while
    biases are not decayed.
    """

    def __init__(
        self,
        model: ai.ValueNetwork,
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.steps = 0
        self.m_hidden_w = [
            [0.0] * model.input_dim for _ in range(model.hidden_dim)
        ]
        self.v_hidden_w = [
            [0.0] * model.input_dim for _ in range(model.hidden_dim)
        ]
        self.m_hidden_b = [0.0] * model.hidden_dim
        self.v_hidden_b = [0.0] * model.hidden_dim
        self.m_hidden2_w = [
            [0.0] * model.hidden_dim for _ in range(model.hidden_dim)
        ]
        self.v_hidden2_w = [
            [0.0] * model.hidden_dim for _ in range(model.hidden_dim)
        ]
        self.m_hidden2_b = [0.0] * model.hidden_dim
        self.v_hidden2_b = [0.0] * model.hidden_dim
        self.m_output_w = [0.0] * model.hidden_dim
        self.v_output_w = [0.0] * model.hidden_dim
        self.m_output_b = 0.0
        self.v_output_b = 0.0

    def step(
        self,
        model: ai.ValueNetwork,
        grads: _Gradients,
        *,
        learning_rate: float,
        l2: float,
    ) -> None:
        """Apply one AdamW update to ``model`` using mean gradients.

        Raises:
            ValueError: If this optimizer's state dimensions do not match
                ``model``.
        """
        if (
            len(self.m_hidden_w) != model.hidden_dim
            or any(
                len(row) != model.input_dim for row in self.m_hidden_w
            )
            or len(self.v_hidden_w) != model.hidden_dim
            or any(
                len(row) != model.input_dim for row in self.v_hidden_w
            )
            or len(self.m_hidden_b) != model.hidden_dim
            or len(self.v_hidden_b) != model.hidden_dim
            or len(self.m_hidden2_w) != model.hidden_dim
            or any(
                len(row) != model.hidden_dim for row in self.m_hidden2_w
            )
            or len(self.v_hidden2_w) != model.hidden_dim
            or any(
                len(row) != model.hidden_dim for row in self.v_hidden2_w
            )
            or len(self.m_hidden2_b) != model.hidden_dim
            or len(self.v_hidden2_b) != model.hidden_dim
            or len(self.m_output_w) != model.hidden_dim
            or len(self.v_output_w) != model.hidden_dim
        ):
            raise ValueError(
                "optimizer state does not match model dimensions"
            )
        self.steps += 1
        beta1 = self.beta1
        beta2 = self.beta2
        one_minus_b1 = 1.0 - beta1
        one_minus_b2 = 1.0 - beta2
        sqrt = math.sqrt
        lr_t = (
            learning_rate
            * sqrt(1.0 - beta2**self.steps)
            / (1.0 - beta1**self.steps)
        )
        epsilon = self.epsilon
        decay = 1.0 - learning_rate * l2

        m_ob = beta1 * self.m_output_b + one_minus_b1 * grads.output_bias
        v_ob = (
            beta2 * self.v_output_b
            + one_minus_b2 * grads.output_bias * grads.output_bias
        )
        self.m_output_b = m_ob
        self.v_output_b = v_ob
        model.output_bias -= lr_t * m_ob / (sqrt(v_ob) + epsilon)

        out_w = model.output_weights
        m_ow = self.m_output_w
        v_ow = self.v_output_w
        grad_ow = grads.output_weights
        hid2_b = model.hidden2_bias
        m_h2b = self.m_hidden2_b
        v_h2b = self.v_hidden2_b
        grad_h2b = grads.hidden2_bias
        hid2_w = model.hidden2_weights
        m_h2w = self.m_hidden2_w
        v_h2w = self.v_hidden2_w
        grad_h2w = grads.hidden2_weights
        hid_b = model.hidden_bias
        m_hb = self.m_hidden_b
        v_hb = self.v_hidden_b
        grad_hb = grads.hidden_bias
        hid_w = model.hidden_weights
        m_hw = self.m_hidden_w
        v_hw = self.v_hidden_w
        grad_hw = grads.hidden_weights
        hidden_dim = model.hidden_dim
        input_dim = model.input_dim
        for j in range(hidden_dim):
            g = grad_ow[j]
            m = beta1 * m_ow[j] + one_minus_b1 * g
            v = beta2 * v_ow[j] + one_minus_b2 * g * g
            m_ow[j] = m
            v_ow[j] = v
            out_w[j] = out_w[j] * decay - lr_t * m / (sqrt(v) + epsilon)

            g = grad_h2b[j]
            m = beta1 * m_h2b[j] + one_minus_b1 * g
            v = beta2 * v_h2b[j] + one_minus_b2 * g * g
            m_h2b[j] = m
            v_h2b[j] = v
            hid2_b[j] -= lr_t * m / (sqrt(v) + epsilon)

            row2 = hid2_w[j]
            grow2 = grad_h2w[j]
            mrow2 = m_h2w[j]
            vrow2 = v_h2w[j]
            for i in range(hidden_dim):
                g = grow2[i]
                m = beta1 * mrow2[i] + one_minus_b1 * g
                v = beta2 * vrow2[i] + one_minus_b2 * g * g
                mrow2[i] = m
                vrow2[i] = v
                row2[i] = row2[i] * decay - lr_t * m / (
                    sqrt(v) + epsilon
                )

            g = grad_hb[j]
            m = beta1 * m_hb[j] + one_minus_b1 * g
            v = beta2 * v_hb[j] + one_minus_b2 * g * g
            m_hb[j] = m
            v_hb[j] = v
            hid_b[j] -= lr_t * m / (sqrt(v) + epsilon)

            row = hid_w[j]
            grow = grad_hw[j]
            mrow = m_hw[j]
            vrow = v_hw[j]
            for i in range(input_dim):
                g = grow[i]
                m = beta1 * mrow[i] + one_minus_b1 * g
                v = beta2 * vrow[i] + one_minus_b2 * g * g
                mrow[i] = m
                vrow[i] = v
                row[i] = row[i] * decay - lr_t * m / (sqrt(v) + epsilon)


_AdamOptimizer = AdamOptimizer
_DEFAULT_ADAM_STEP = AdamOptimizer.step


def _batch_step(
    model: ai.ValueNetwork,
    batch: Sequence[TrainingExample],
    *,
    learning_rate: float,
    l2: float,
    optimizer: AdamOptimizer | None = None,
) -> float:
    input_dim = model.input_dim
    hidden_dim = model.hidden_dim
    total_loss = 0.0
    hidden1_rows: list[list[float]] = []
    hidden2_rows: list[list[float]] = []
    deltas: list[float] = []

    for example in batch:
        hidden1, hidden2, logit = model.forward_layers(example.features)
        probability = ai.sigmoid(logit)
        clamped = min(max(probability, 1e-12), 1.0 - 1e-12)
        total_loss -= (
            example.outcome * math.log(clamped)
            + (1.0 - example.outcome) * math.log(1.0 - clamped)
        )
        deltas.append(probability - example.outcome)
        hidden1_rows.append(hidden1)
        hidden2_rows.append(hidden2)

    count = len(batch)
    features_cols = [
        [example.features[i] for example in batch]
        for i in range(input_dim)
    ]
    hidden1_cols = [
        [hidden1_rows[index][i] for index in range(count)]
        for i in range(hidden_dim)
    ]
    grad_output_b = math.fsum(deltas)
    grad_output_w = [0.0] * hidden_dim
    grad_hidden_b = [0.0] * hidden_dim
    grad_hidden_w = [[0.0] * input_dim for _ in range(hidden_dim)]
    grad_hidden2_b = [0.0] * hidden_dim
    grad_hidden2_w = [[0.0] * hidden_dim for _ in range(hidden_dim)]
    h2_deltas = [[0.0] * hidden_dim for _ in range(count)]
    for j in range(hidden_dim):
        out_weight = model.output_weights[j]
        grad_w = 0.0
        grad_b = 0.0
        for index in range(count):
            activation = hidden2_rows[index][j]
            delta = deltas[index]
            grad_w += delta * activation
            h2_delta = (
                delta * out_weight * (1.0 - activation * activation)
            )
            grad_b += h2_delta
            h2_deltas[index][j] = h2_delta
        grad_output_w[j] = grad_w
        grad_hidden2_b[j] = grad_b
        grad_row2 = grad_hidden2_w[j]
        for i in range(hidden_dim):
            grad_row2[i] = sum(
                h2_deltas[index][j] * hidden1_cols[i][index]
                for index in range(count)
            )
    for i in range(hidden_dim):
        h1_deltas = [0.0] * count
        for index in range(count):
            total = 0.0
            for j in range(hidden_dim):
                total += h2_deltas[index][j] * model.hidden2_weights[j][i]
            h1_deltas[index] = total * (
                1.0 - hidden1_rows[index][i] * hidden1_rows[index][i]
            )
        grad_hidden_b[i] = math.fsum(h1_deltas)
        grad_row = grad_hidden_w[i]
        for k in range(input_dim):
            grad_row[k] = math.sumprod(h1_deltas, features_cols[k])

    mean = 1.0 / count
    if optimizer is None:
        model.output_bias -= learning_rate * (grad_output_b * mean)
        out_w = model.output_weights
        hid2_b = model.hidden2_bias
        hid2_w = model.hidden2_weights
        hid_b = model.hidden_bias
        hid_w = model.hidden_weights
        for j in range(hidden_dim):
            out_w[j] -= learning_rate * (
                grad_output_w[j] * mean + l2 * out_w[j]
            )
            hid2_b[j] -= learning_rate * (grad_hidden2_b[j] * mean)
            row2_weights = hid2_w[j]
            row2_grad = grad_hidden2_w[j]
            for i in range(hidden_dim):
                w = row2_weights[i]
                row2_weights[i] = (
                    w - learning_rate * (row2_grad[i] * mean + l2 * w)
                )
            hid_b[j] -= learning_rate * (grad_hidden_b[j] * mean)
            row_weights = hid_w[j]
            row_grad = grad_hidden_w[j]
            for i in range(input_dim):
                w = row_weights[i]
                row_weights[i] = (
                    w - learning_rate * (row_grad[i] * mean + l2 * w)
                )
    else:
        for j in range(hidden_dim):
            grad_output_w[j] *= mean
            grad_hidden2_b[j] *= mean
            grad_hidden_b[j] *= mean
            grow2 = grad_hidden2_w[j]
            for i in range(hidden_dim):
                grow2[i] *= mean
            grow = grad_hidden_w[j]
            for i in range(input_dim):
                grow[i] *= mean
        optimizer.step(
            model,
            _Gradients(
                hidden_weights=grad_hidden_w,
                hidden_bias=grad_hidden_b,
                hidden2_weights=grad_hidden2_w,
                hidden2_bias=grad_hidden2_b,
                output_weights=grad_output_w,
                output_bias=grad_output_b * mean,
            ),
            learning_rate=learning_rate,
            l2=l2,
        )
    return total_loss / count


def _fit_numpy_arrays(
    features: object,
    outcomes: object,
    weights: list[object],
    opt_arrays: list[object] | None,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    l2: float,
    rng: random.Random,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
    steps: int = 0,
) -> tuple[float, int]:
    W_h, b_h, W_h2, b_h2, W_o, b_o_box = weights
    b_o = float(b_o_box[0])  # type: ignore[index]
    if opt_arrays is not None:
        (
            m_hw, v_hw, m_hb, v_hb,
            m_h2w, v_h2w, m_h2b, v_h2b,
            m_ow, v_ow, m_ob_box, v_ob_box,
        ) = opt_arrays
        m_ob = float(m_ob_box[0])  # type: ignore[index]
        v_ob = float(v_ob_box[0])  # type: ignore[index]
    order = list(range(len(features)))  # type: ignore[arg-type]
    final_loss = 0.0
    one_minus_b1 = 1.0 - beta1
    one_minus_b2 = 1.0 - beta2
    decay = 1.0 - learning_rate * l2
    for _ in range(epochs):
        rng.shuffle(order)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch_features = features[indices]  # type: ignore[index]
            batch_outcomes = outcomes[indices]  # type: ignore[index]
            hidden1 = np.tanh(batch_features @ W_h.T + b_h)  # type: ignore[operator]
            hidden2 = np.tanh(hidden1 @ W_h2.T + b_h2)  # type: ignore[operator]
            logits = hidden2 @ W_o + b_o  # type: ignore[operator]
            exp_neg = np.exp(-np.abs(logits))
            probabilities = np.where(
                logits >= 0.0,
                1.0 / (1.0 + exp_neg),
                exp_neg / (1.0 + exp_neg),
            )
            clamped = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
            total_loss = -float(
                np.sum(
                    batch_outcomes * np.log(clamped)
                    + (1.0 - batch_outcomes) * np.log(1.0 - clamped)
                )
            )
            delta = probabilities - batch_outcomes
            count = len(indices)
            mean = 1.0 / count
            grad_ow = (delta @ hidden2) * mean
            grad_ob = float(np.sum(delta)) * mean
            d2 = (delta[:, None] * W_o[None, :]) * (1.0 - hidden2 * hidden2)  # type: ignore[index]
            grad_h2b = np.sum(d2, axis=0) * mean
            grad_h2w = (d2.T @ hidden1) * mean
            d1 = (d2 @ W_h2) * (1.0 - hidden1 * hidden1)  # type: ignore[operator]
            grad_hb = np.sum(d1, axis=0) * mean
            grad_hw = (d1.T @ batch_features) * mean
            if opt_arrays is None:
                W_o -= learning_rate * (grad_ow + l2 * W_o)  # type: ignore[operator]
                b_o -= learning_rate * grad_ob
                W_h2 -= learning_rate * (grad_h2w + l2 * W_h2)  # type: ignore[operator]
                b_h2 -= learning_rate * grad_h2b
                W_h -= learning_rate * (grad_hw + l2 * W_h)  # type: ignore[operator]
                b_h -= learning_rate * grad_hb
            else:
                steps += 1
                lr_t = (
                    learning_rate
                    * math.sqrt(1.0 - beta2**steps)
                    / (1.0 - beta1**steps)
                )
                m_ob = beta1 * m_ob + one_minus_b1 * grad_ob
                v_ob = beta2 * v_ob + one_minus_b2 * grad_ob * grad_ob
                b_o -= lr_t * m_ob / (math.sqrt(v_ob) + epsilon)
                m_ow *= beta1
                m_ow += one_minus_b1 * grad_ow
                v_ow *= beta2
                v_ow += one_minus_b2 * grad_ow * grad_ow
                W_o *= decay
                W_o -= lr_t * m_ow / (np.sqrt(v_ow) + epsilon)
                m_h2b *= beta1
                m_h2b += one_minus_b1 * grad_h2b
                v_h2b *= beta2
                v_h2b += one_minus_b2 * grad_h2b * grad_h2b
                b_h2 -= lr_t * m_h2b / (np.sqrt(v_h2b) + epsilon)
                m_h2w *= beta1
                m_h2w += one_minus_b1 * grad_h2w
                v_h2w *= beta2
                v_h2w += one_minus_b2 * grad_h2w * grad_h2w
                W_h2 *= decay
                W_h2 -= lr_t * m_h2w / (np.sqrt(v_h2w) + epsilon)
                m_hb *= beta1
                m_hb += one_minus_b1 * grad_hb
                v_hb *= beta2
                v_hb += one_minus_b2 * grad_hb * grad_hb
                b_h -= lr_t * m_hb / (np.sqrt(v_hb) + epsilon)
                m_hw *= beta1
                m_hw += one_minus_b1 * grad_hw
                v_hw *= beta2
                v_hw += one_minus_b2 * grad_hw * grad_hw
                W_h *= decay
                W_h -= lr_t * m_hw / (np.sqrt(v_hw) + epsilon)
            epoch_loss += total_loss / count
            batches += 1
        final_loss = epoch_loss / batches
    b_o_box[0] = b_o  # type: ignore[index]
    if opt_arrays is not None:
        m_ob_box[0] = m_ob  # type: ignore[index]
        v_ob_box[0] = v_ob  # type: ignore[index]
    return final_loss, steps


def _fit_numpy(
    model: ai.ValueNetwork,
    examples: Sequence[TrainingExample],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    l2: float,
    rng: random.Random,
    optimizer: AdamOptimizer | None,
) -> float:
    features = np.asarray(
        [example.features for example in examples],
        dtype=np.float64,
    )
    outcomes = np.asarray(
        [example.outcome for example in examples],
        dtype=np.float64,
    )
    weights: list[object] = [
        np.asarray(model.hidden_weights, dtype=np.float64),
        np.asarray(model.hidden_bias, dtype=np.float64),
        np.asarray(model.hidden2_weights, dtype=np.float64),
        np.asarray(model.hidden2_bias, dtype=np.float64),
        np.asarray(model.output_weights, dtype=np.float64),
        [float(model.output_bias)],
    ]
    opt_arrays: list[object] | None = None
    if optimizer is not None:
        opt_arrays = [
            np.asarray(optimizer.m_hidden_w, dtype=np.float64),
            np.asarray(optimizer.v_hidden_w, dtype=np.float64),
            np.asarray(optimizer.m_hidden_b, dtype=np.float64),
            np.asarray(optimizer.v_hidden_b, dtype=np.float64),
            np.asarray(optimizer.m_hidden2_w, dtype=np.float64),
            np.asarray(optimizer.v_hidden2_w, dtype=np.float64),
            np.asarray(optimizer.m_hidden2_b, dtype=np.float64),
            np.asarray(optimizer.v_hidden2_b, dtype=np.float64),
            np.asarray(optimizer.m_output_w, dtype=np.float64),
            np.asarray(optimizer.v_output_w, dtype=np.float64),
            [float(optimizer.m_output_b)],
            [float(optimizer.v_output_b)],
        ]
    final_loss, steps = _fit_numpy_arrays(
        features,
        outcomes,
        weights,
        opt_arrays,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        l2=l2,
        rng=rng,
        beta1=optimizer.beta1 if optimizer is not None else 0.9,
        beta2=optimizer.beta2 if optimizer is not None else 0.999,
        epsilon=optimizer.epsilon if optimizer is not None else 1e-8,
        steps=optimizer.steps if optimizer is not None else 0,
    )
    model.hidden_weights = weights[0].tolist()  # type: ignore[union-attr]
    model.hidden_bias = weights[1].tolist()  # type: ignore[union-attr]
    model.hidden2_weights = weights[2].tolist()  # type: ignore[union-attr]
    model.hidden2_bias = weights[3].tolist()  # type: ignore[union-attr]
    model.output_weights = weights[4].tolist()  # type: ignore[union-attr]
    model.output_bias = float(weights[5][0])  # type: ignore[index]
    if optimizer is not None and opt_arrays is not None:
        optimizer.m_hidden_w = opt_arrays[0].tolist()  # type: ignore[union-attr]
        optimizer.v_hidden_w = opt_arrays[1].tolist()  # type: ignore[union-attr]
        optimizer.m_hidden_b = opt_arrays[2].tolist()  # type: ignore[union-attr]
        optimizer.v_hidden_b = opt_arrays[3].tolist()  # type: ignore[union-attr]
        optimizer.m_hidden2_w = opt_arrays[4].tolist()  # type: ignore[union-attr]
        optimizer.v_hidden2_w = opt_arrays[5].tolist()  # type: ignore[union-attr]
        optimizer.m_hidden2_b = opt_arrays[6].tolist()  # type: ignore[union-attr]
        optimizer.v_hidden2_b = opt_arrays[7].tolist()  # type: ignore[union-attr]
        optimizer.m_output_w = opt_arrays[8].tolist()  # type: ignore[union-attr]
        optimizer.v_output_w = opt_arrays[9].tolist()  # type: ignore[union-attr]
        optimizer.m_output_b = float(opt_arrays[10][0])  # type: ignore[index]
        optimizer.v_output_b = float(opt_arrays[11][0])  # type: ignore[index]
        optimizer.steps = steps
    return final_loss


def fit(
    model: ai.ValueNetwork,
    examples: Sequence[TrainingExample],
    *,
    epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
    rng: random.Random | None = None,
    optimizer: AdamOptimizer | None = None,
) -> float:
    """Update ``model`` in place on labelled positions; return final loss.

    With ``rng=None``, example shuffling is unseeded.  With
    ``optimizer=None``, plain SGD with L2 weight decay is used; otherwise
    its AdamW state is updated across calls (decoupled weight decay).
    Option validation runs first; returns ``0.0`` without updating when
    ``examples`` is empty.

    Raises:
        ValueError: If ``epochs`` or ``batch_size`` is not positive,
            ``learning_rate`` is not positive and finite, ``l2`` is negative
            or non-finite, an example has the wrong feature width,
            non-finite features, or an outcome that is non-finite or outside
            ``[0, 1]``, or ``optimizer`` state has different dimensions from
            ``model``.
    """
    epochs = _validate_positive_int(epochs, "epochs")
    batch_size = _validate_positive_int(batch_size, "batch_size")
    learning_rate = _validate_number(
        learning_rate,
        "learning_rate",
        exclusive_minimum=True,
    )
    l2 = _validate_number(l2, "l2")
    if optimizer is not None and (
        len(optimizer.m_hidden_w) != model.hidden_dim
        or any(len(row) != model.input_dim for row in optimizer.m_hidden_w)
        or len(optimizer.v_hidden_w) != model.hidden_dim
        or any(len(row) != model.input_dim for row in optimizer.v_hidden_w)
        or len(optimizer.m_hidden_b) != model.hidden_dim
        or len(optimizer.v_hidden_b) != model.hidden_dim
        or len(optimizer.m_hidden2_w) != model.hidden_dim
        or any(
            len(row) != model.hidden_dim
            for row in optimizer.m_hidden2_w
        )
        or len(optimizer.v_hidden2_w) != model.hidden_dim
        or any(
            len(row) != model.hidden_dim
            for row in optimizer.v_hidden2_w
        )
        or len(optimizer.m_hidden2_b) != model.hidden_dim
        or len(optimizer.v_hidden2_b) != model.hidden_dim
        or len(optimizer.m_output_w) != model.hidden_dim
        or len(optimizer.v_output_w) != model.hidden_dim
    ):
        raise ValueError("optimizer state does not match model dimensions")
    if not examples:
        return 0.0
    _validate_examples(model, examples)
    if rng is None:
        rng = random.Random()
    default_optimizer = optimizer is None or (
        type(optimizer) is AdamOptimizer
        and type(optimizer).step is _DEFAULT_ADAM_STEP
        and "step" not in optimizer.__dict__
    )
    if (
        _HAS_NUMPY
        and default_optimizer
        and ai.packed_inference_ok(model)
    ):
        return _fit_numpy(
            model,
            examples,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            l2=l2,
            rng=rng,
            optimizer=optimizer,
        )
    order = list(range(len(examples)))
    final_loss = 0.0
    for _ in range(epochs):
        rng.shuffle(order)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            batch = [
                examples[index]
                for index in order[start : start + batch_size]
            ]
            epoch_loss += _batch_step(
                model,
                batch,
                learning_rate=learning_rate,
                l2=l2,
                optimizer=optimizer,
            )
            batches += 1
        final_loss = epoch_loss / batches
    return final_loss


_DEFAULT_FIT = fit


def _accel_results_to_examples(
    moves_out: object,
    features_out: object,
    outcomes_out: object,
    counts: object,
    winners: object,
) -> list[tuple[list[TrainingExample], bool | None]]:
    results: list[tuple[list[TrainingExample], bool | None]] = []
    for game_index in range(len(counts)):  # type: ignore[arg-type]
        count = int(counts[game_index])  # type: ignore[index]
        winner_code = int(winners[game_index])  # type: ignore[index]
        rows = features_out  # type: ignore[assignment]
        outcome_rows = outcomes_out  # type: ignore[assignment]
        game_examples = [
            TrainingExample(
                tuple(rows[game_index, idx].tolist()),
                float(outcome_rows[game_index, idx]),
            )
            for idx in range(count)
        ]
        winner = None if winner_code < 0 else bool(winner_code)
        results.append((game_examples, winner))
    return results


def _self_play_worker_chunk(
    args: tuple[
        dict[str, object],
        list[tuple[int, str | None, str | None]],
        float,
        float,
        float,
        int,
        int,
        float,
    ],
) -> list[tuple[list[TrainingExample], bool | None]]:
    (
        model_dict,
        specs,
        epsilon,
        td_lambda,
        wd,
        depth,
        max_plies,
        temperature,
    ) = args
    model = ai.ValueNetwork.from_dict(model_dict)
    needs_gaps = any(
        white_gap is None or black_gap is None
        for _, white_gap, black_gap in specs
    )
    fast = (
        _HAS_NUMBA
        and _fast_model_ok(model)
        and (not needs_gaps or ai.choose_gaps is _DEFAULT_CHOOSE_GAPS)
    )
    if fast:
        prepared = _prepare_model(model)
        white_files: list[int] = []
        black_files: list[int] = []
        seeds: list[int] = []
        for spec_seed, white_gap, black_gap in specs:
            game_rng = random.Random(spec_seed)
            if white_gap is None or black_gap is None:
                if white_gap is not None or black_gap is not None:
                    fast = False
                    break
                white_gap, black_gap = _fast_choose_gaps_pair(
                    prepared, game_rng, epsilon
                )
            white_files.append(pr.FILES.index(white_gap))
            black_files.append(pr.FILES.index(black_gap))
            seeds.append(int(game_rng.getrandbits(64)))
        if fast:
            result = _simulate_games_accel(
                prepared,
                white_files,
                black_files,
                seeds,
                epsilon,
                td_lambda,
                1.0 - wd,
                depth,
                max_plies,
                parallel=False,
                temperature=temperature,
            )
            return _accel_results_to_examples(*result)
    results: list[tuple[list[TrainingExample], bool | None]] = []
    for spec_seed, white_gap, black_gap in specs:
        game = self_play_game(
            model,
            rng=random.Random(spec_seed),
            epsilon=epsilon,
            td_lambda=td_lambda,
            win_delay_penalty=wd,
            search_depth=depth,
            max_plies=max_plies,
            white_gap=white_gap,
            black_gap=black_gap,
        )
        results.append((list(game.examples), game.winner))
    return results


def train(
    *,
    generations: int = 20,
    games_per_generation: int = 30,
    epochs: int = 1,
    hidden_dim: int = ai.DEFAULT_HIDDEN_DIM,
    learning_rate: float = 0.003,
    lr_end: float | None = None,
    epsilon_start: float = 0.35,
    epsilon_end: float = 0.10,
    exploration: str = "epsilon",
    temperature_start: float = 0.12,
    temperature_end: float = 0.02,
    td_lambda: float = 0.9,
    win_delay_penalty: float = ai.DEFAULT_WIN_DELAY_PENALTY,
    search_depth: int = DEFAULT_TRAIN_SEARCH_DEPTH,
    max_plies: int = 200,
    round_robin_gaps: bool = False,
    ema_decay: float | None = None,
    dedupe_replay: bool = False,
    workers: int = 1,
    batch_size: int = 32,
    l2: float = 1e-4,
    replay_size: int = 20000,
    replay_sample: int = 2000,
    optimizer: str = "adam",
    mirror: bool = True,
    seed: int | None = 42,
    model_path: str | Path | None = None,
    model: ai.ValueNetwork | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 0,
    verbose: bool = False,
) -> tuple[ai.ValueNetwork, list[GenerationStats]]:
    """Train a value network through self-play and return it with history.

    Fresh self-play positions (and their left-right mirrors when ``mirror``
    is true) are appended to a replay buffer capped at ``replay_size``; each
    generation fits on a shuffled sample of at most ``replay_sample`` entries
    from that buffer (bounded by the buffer length) with Adam by default.
    Self-play uses ``self_play_game`` with epsilon annealed linearly from
    ``epsilon_start`` to ``epsilon_end`` and ``search_depth`` (default 1
    ply); ``max_plies`` caps each self-play game.  When ``exploration`` is
    ``"softmax"`` (requiring the Numba self-play path), move selection samples
    from a softmax over root move scores annealed from ``temperature_start``
    to ``temperature_end`` while gap choice still uses ``epsilon``.  Optional
    ``ema_decay`` maintains exponential moving average weights for checkpoints
    and the returned model; ``dedupe_replay`` averages duplicate feature
    targets on the pure-Python replay path.  When
    ``round_robin_gaps`` is true, self-play games cycle through the 32
    canonical gap pairs with a random horizontal mirror per game.  With
    ``workers > 1``, self-play games run in a process pool using a snapshot of
    the current weights; spawned workers require a script entry point (not
    stdin/REPL) and do not inherit in-process monkeypatches.  Non-plain
    models or patched seams fall back to in-process execution.  Targets are
    lambda-returns with ``td_lambda``
    (``1.0`` is Monte Carlo; ``0.0`` is one-step TD), discounted by
    ``1 - win_delay_penalty`` per ply so faster wins score higher.  The
    ``epochs`` parameter controls passes over the sampled replay batch.  Adam
    uses decoupled weight decay (AdamW); SGD adds ``l2`` to gradients.  When
    ``lr_end`` is given, the learning rate follows a cosine schedule from
    ``learning_rate`` to ``lr_end``; otherwise it stays constant.
    If ``model`` is supplied, it is trained in place and ``hidden_dim`` is
    ignored.  If ``model_path`` is supplied, the final weights are saved
    there as JSON.  If ``checkpoint_dir`` is supplied, a snapshot is saved
    there every ``checkpoint_every`` generations as
    ``model_genNNNNNN.json``.  If ``verbose`` is true, an in-place progress
    bar shows generations, loss, epsilon, elapsed time, and estimated time
    remaining (or one line per generation when stdout is not a terminal).

    Raises:
        ValueError: If any option is out of range, ``optimizer`` is not
            ``"adam"`` or ``"sgd"``, ``checkpoint_every`` is invalid, or
            ``model`` has the wrong input width.
        OSError: If a checkpoint directory or model file cannot be written.
    """
    generations = _validate_positive_int(
        generations, "generations"
    )
    games_per_generation = _validate_positive_int(
        games_per_generation, "games_per_generation"
    )
    epochs = _validate_positive_int(epochs, "epochs")
    batch_size = _validate_positive_int(batch_size, "batch_size")
    replay_size = _validate_positive_int(replay_size, "replay_size")
    replay_sample = _validate_positive_int(
        replay_sample, "replay_sample"
    )
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")
    if exploration not in ("epsilon", "softmax"):
        raise ValueError("exploration must be 'epsilon' or 'softmax'")
    temperature_start = _validate_number(
        temperature_start, "temperature_start", exclusive_minimum=True
    )
    temperature_end = _validate_number(
        temperature_end, "temperature_end", exclusive_minimum=True
    )
    if temperature_end > temperature_start:
        raise ValueError("temperatures must satisfy 0 < end <= start")
    if ema_decay is not None:
        ema_decay = _validate_number(
            ema_decay,
            "ema_decay",
            minimum=0.0,
            maximum=1.0,
            exclusive_minimum=True,
            exclusive_maximum=True,
        )
    if not isinstance(dedupe_replay, bool):
        raise ValueError("dedupe_replay must be a boolean")
    learning_rate = _validate_number(
        learning_rate,
        "learning_rate",
        exclusive_minimum=True,
    )
    l2 = _validate_number(l2, "l2")
    epsilon_start = _validate_number(
        epsilon_start, "epsilon_start", maximum=1.0
    )
    epsilon_end = _validate_number(
        epsilon_end, "epsilon_end", maximum=1.0
    )
    if epsilon_end > epsilon_start:
        raise ValueError("epsilons must satisfy 0 <= end <= start <= 1")
    _validate_td_lambda(td_lambda)
    ai.validate_win_delay_penalty(win_delay_penalty)
    ai.validate_search_depth(search_depth)
    max_plies = _validate_positive_int(max_plies, "max_plies")
    if lr_end is not None:
        lr_end = _validate_number(
            lr_end, "lr_end", exclusive_minimum=True
        )
    round_robin_gaps = _validate_round_robin_gaps(round_robin_gaps)
    workers = _validate_workers(workers)
    _check_workers_launchable(workers)
    if not isinstance(mirror, bool):
        raise ValueError("mirror must be a boolean")
    _validate_seed(seed)
    checkpoint_every = _validate_non_negative_int(
        checkpoint_every, "checkpoint_every"
    )
    if checkpoint_dir is not None and checkpoint_every == 0:
        raise ValueError(
            "checkpoint_every must be positive when checkpoint_dir is set"
        )
    if model is not None and model.input_dim != ai.FEATURE_DIM:
        raise ValueError(
            f"model expects {model.input_dim} features, "
            f"expected {ai.FEATURE_DIM}"
        )
    if model is None:
        hidden_dim = _validate_positive_int(hidden_dim, "hidden_dim")
        if hidden_dim > ai.MAX_DIMENSION:
            raise ValueError(
                f"hidden_dim must be <= {ai.MAX_DIMENSION}"
            )
    checkpoint_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    if model is None:
        model = ai.ValueNetwork.create(
            hidden_dim=hidden_dim, seed=seed
        )
    use_fast_batch = (
        _HAS_NUMBA
        and workers == 1
        and self_play_game is _DEFAULT_SELF_PLAY_GAME
        and _fast_model_ok(model)
        and fit is _DEFAULT_FIT
        and not dedupe_replay
        and (round_robin_gaps or ai.choose_gaps is _DEFAULT_CHOOSE_GAPS)
    )
    if exploration == "softmax" and not (
        _HAS_NUMBA
        and _fast_model_ok(model)
        and (
            use_fast_batch
            or (
                workers > 1
                and _workers_pool_ok(model, round_robin_gaps)
            )
        )
    ):
        raise ValueError(
            "exploration='softmax' requires the Numba self-play path "
            "(plain model, default seams, and dedupe_replay=False when "
            "workers=1)"
        )
    tt_pool = (
        _alloc_tt_pool(
            min(int(get_num_threads()), games_per_generation)
            if games_per_generation > 1
            else 1,
            _TT_SIZE if search_depth > 1 else 1,
        )
        if use_fast_batch
        else None
    )
    adam = AdamOptimizer(model) if optimizer == "adam" else None
    buffer: list[TrainingExample] = []
    dedupe_map: dict[ai.Features, list[float]] = {}
    np_buf_feats = (
        np.empty((replay_size, ai.FEATURE_DIM), dtype=np.float64)
        if use_fast_batch
        else None
    )
    np_buf_out = (
        np.empty(replay_size, dtype=np.float64)
        if use_fast_batch
        else None
    )
    np_buf_len = 0
    np_buf_pos = 0
    np_weights: list[object] | None = None
    np_opt: list[object] | None = None
    np_steps = 0
    if use_fast_batch:
        np_weights = [
            np.asarray(model.hidden_weights, dtype=np.float64),
            np.asarray(model.hidden_bias, dtype=np.float64),
            np.asarray(model.hidden2_weights, dtype=np.float64),
            np.asarray(model.hidden2_bias, dtype=np.float64),
            np.asarray(model.output_weights, dtype=np.float64),
            [float(model.output_bias)],
        ]
        if adam is not None:
            np_opt = [
                np.asarray(adam.m_hidden_w, dtype=np.float64),
                np.asarray(adam.v_hidden_w, dtype=np.float64),
                np.asarray(adam.m_hidden_b, dtype=np.float64),
                np.asarray(adam.v_hidden_b, dtype=np.float64),
                np.asarray(adam.m_hidden2_w, dtype=np.float64),
                np.asarray(adam.v_hidden2_w, dtype=np.float64),
                np.asarray(adam.m_hidden2_b, dtype=np.float64),
                np.asarray(adam.v_hidden2_b, dtype=np.float64),
                np.asarray(adam.m_output_w, dtype=np.float64),
                np.asarray(adam.v_output_w, dtype=np.float64),
                [float(adam.m_output_b)],
                [float(adam.v_output_b)],
            ]
    ema_state: list[list[list[float]]] | None = None
    ema_vecs: tuple[list[float], list[float], list[float], float] | None = None
    ema_np: list[object] | None = None
    history: list[GenerationStats] = []
    start_time = time.monotonic()
    stream = sys.stdout
    use_bar = bool(getattr(stream, "isatty", lambda: False)())
    filled_char = empty_char = ""
    line_width = 0
    if verbose and use_bar:
        filled_char, empty_char = _progress_chars(stream)
        line_width = _progress_line_width()
    printed_frame = False
    pool = None
    if workers > 1 and _workers_pool_ok(model, round_robin_gaps):
        from concurrent.futures import ProcessPoolExecutor

        pool = ProcessPoolExecutor(max_workers=workers)
    try:
        for generation in range(generations):
            span = max(1, generations - 1)
            progress = generation / span
            epsilon = epsilon_start + (epsilon_end - epsilon_start) * progress
            epsilon = min(epsilon_start, max(epsilon_end, epsilon))
            if lr_end is None:
                cur_lr = learning_rate
            else:
                cur_lr = lr_end + 0.5 * (learning_rate - lr_end) * (
                    1.0 + math.cos(math.pi * progress)
                )
            cur_temp = (
                temperature_start
                + (temperature_end - temperature_start) * progress
                if exploration == "softmax"
                else 0.0
            )
            examples: list[TrainingExample] = []
            fresh_examples = 0
            white_wins = 0
            black_wins = 0
            draws = 0
            gap_specs: list[tuple[str | None, str | None]] = []
            for game_idx in range(games_per_generation):
                if round_robin_gaps:
                    pairs = ai.CANONICAL_GAP_PAIRS
                    wg, bg = pairs[
                        (generation * games_per_generation + game_idx)
                        % len(pairs)
                    ]
                    if rng.random() < 0.5:
                        files = pr.FILES
                        wg = files[7 - files.index(wg)]
                        bg = files[7 - files.index(bg)]
                    gap_specs.append((wg, bg))
                else:
                    gap_specs.append((None, None))
            if pool is not None:
                model_dict = model.to_dict()
                game_specs = [
                    (rng.getrandbits(32), wg, bg)
                    for wg, bg in gap_specs
                ]
                chunk_size = max(
                    1,
                    (len(game_specs) + workers - 1) // workers,
                )
                chunks = [
                    game_specs[index : index + chunk_size]
                    for index in range(0, len(game_specs), chunk_size)
                ]
                tasks = [
                    (
                        model_dict,
                        chunk,
                        epsilon,
                        td_lambda,
                        win_delay_penalty,
                        search_depth,
                        max_plies,
                        cur_temp,
                    )
                    for chunk in chunks
                ]
                for chunk_results in pool.map(
                    _self_play_worker_chunk, tasks
                ):
                    for game_examples, winner in chunk_results:
                        examples.extend(game_examples)
                        fresh_examples += len(game_examples)
                        if winner is None:
                            draws += 1
                        elif winner:
                            white_wins += 1
                        else:
                            black_wins += 1
            elif use_fast_batch:
                assert np_weights is not None
                assert np_buf_feats is not None
                assert np_buf_out is not None
                prepared = (
                    np_weights[0],
                    np_weights[1],
                    np_weights[2],
                    np_weights[3],
                    np_weights[4],
                    float(np_weights[5][0]),  # type: ignore[index]
                )
                white_files: list[int] = []
                black_files: list[int] = []
                seeds: list[int] = []
                for wg, bg in gap_specs:
                    if wg is None or bg is None:
                        wg, bg = _fast_choose_gaps_pair(
                            prepared, rng, epsilon  # type: ignore[arg-type]
                        )
                    white_files.append(pr.FILES.index(wg))
                    black_files.append(pr.FILES.index(bg))
                    seeds.append(int(rng.getrandbits(64)))
                (
                    _moves_out,
                    features_out,
                    outcomes_out,
                    counts,
                    winners,
                ) = _simulate_games_accel(
                    prepared,  # type: ignore[arg-type]
                    white_files,
                    black_files,
                    seeds,
                    epsilon,
                    td_lambda,
                    1.0 - win_delay_penalty,
                    search_depth,
                    max_plies,
                    parallel=True,
                    temperature=cur_temp,
                    tt_pool=tt_pool,
                )
                for game_index in range(len(seeds)):
                    count = int(counts[game_index])
                    winner_code = int(winners[game_index])
                    fresh_examples += count
                    if winner_code < 0:
                        draws += 1
                    elif winner_code:
                        white_wins += 1
                    else:
                        black_wins += 1
                    if count == 0:
                        continue
                    f_slice = features_out[game_index, :count]
                    o_slice = outcomes_out[game_index, :count]
                    if mirror:
                        f_add = np.concatenate(
                            (f_slice, f_slice[:, _MIRROR_IDX]), axis=0
                        )
                        o_add = np.concatenate((o_slice, o_slice), axis=0)
                    else:
                        f_add = f_slice
                        o_add = o_slice
                    n_add = f_add.shape[0]
                    if n_add >= replay_size:
                        np_buf_feats[:] = f_add[-replay_size:]
                        np_buf_out[:] = o_add[-replay_size:]
                        np_buf_len = replay_size
                        np_buf_pos = 0
                    else:
                        end_pos = np_buf_pos + n_add
                        if end_pos <= replay_size:
                            np_buf_feats[np_buf_pos:end_pos] = f_add
                            np_buf_out[np_buf_pos:end_pos] = o_add
                        else:
                            first_part = replay_size - np_buf_pos
                            np_buf_feats[np_buf_pos:] = f_add[:first_part]
                            np_buf_out[np_buf_pos:] = o_add[:first_part]
                            rem = n_add - first_part
                            np_buf_feats[:rem] = f_add[first_part:]
                            np_buf_out[:rem] = o_add[first_part:]
                        np_buf_pos = end_pos % replay_size
                        np_buf_len = min(replay_size, np_buf_len + n_add)
                sample_n = min(np_buf_len, replay_sample)
                if sample_n == 0:
                    loss = 0.0
                else:
                    idxs = rng.sample(range(np_buf_len), sample_n)
                    loss, np_steps = _fit_numpy_arrays(
                        np_buf_feats[idxs],
                        np_buf_out[idxs],
                        np_weights,
                        np_opt,
                        epochs=epochs,
                        batch_size=batch_size,
                        learning_rate=cur_lr,
                        l2=l2,
                        rng=rng,
                        beta1=adam.beta1 if adam is not None else 0.9,
                        beta2=adam.beta2 if adam is not None else 0.999,
                        epsilon=adam.epsilon if adam is not None else 1e-8,
                        steps=np_steps,
                    )
                if ema_decay is not None:
                    if ema_np is None:
                        ema_np = [
                            np_weights[0].copy(),  # type: ignore[union-attr]
                            np_weights[1].copy(),  # type: ignore[union-attr]
                            np_weights[2].copy(),  # type: ignore[union-attr]
                            np_weights[3].copy(),  # type: ignore[union-attr]
                            np_weights[4].copy(),  # type: ignore[union-attr]
                            float(np_weights[5][0]),  # type: ignore[index]
                        ]
                    else:
                        alpha_e = 1.0 - ema_decay
                        for idx_w in range(5):
                            ema_np[idx_w] *= ema_decay  # type: ignore[operator]
                            ema_np[idx_w] += alpha_e * np_weights[idx_w]  # type: ignore[operator]
                        ema_np[5] = (
                            ema_decay * float(ema_np[5])  # type: ignore[arg-type]
                            + alpha_e * float(np_weights[5][0])  # type: ignore[index]
                        )
            else:
                for wg, bg in gap_specs:
                    game = self_play_game(
                        model,
                        rng=rng,
                        epsilon=epsilon,
                        td_lambda=td_lambda,
                        win_delay_penalty=win_delay_penalty,
                        search_depth=search_depth,
                        max_plies=max_plies,
                        white_gap=wg,
                        black_gap=bg,
                    )
                    examples.extend(game.examples)
                    fresh_examples += len(game.examples)
                    if game.winner is None:
                        draws += 1
                    elif game.winner:
                        white_wins += 1
                    else:
                        black_wins += 1
            if not use_fast_batch:
                if mirror:
                    examples = examples + [
                        TrainingExample(
                            _mirror_features(example.features),
                            example.outcome,
                        )
                        for example in examples
                    ]
                if dedupe_replay:
                    for example in examples:
                        entry = dedupe_map.get(example.features)
                        if entry is None:
                            dedupe_map[example.features] = [
                                example.outcome,
                                1.0,
                            ]
                        else:
                            entry[0] += example.outcome
                            entry[1] += 1.0
                    while len(dedupe_map) > replay_size:
                        dedupe_map.pop(next(iter(dedupe_map)))
                    pool_items = [
                        TrainingExample(feat, total / cnt)
                        for feat, (total, cnt) in dedupe_map.items()
                    ]
                    sample = rng.sample(
                        pool_items, min(len(pool_items), replay_sample)
                    )
                else:
                    buffer.extend(examples)
                    if len(buffer) > replay_size:
                        del buffer[: len(buffer) - replay_size]
                    sample = rng.sample(
                        buffer, min(len(buffer), replay_sample)
                    )
                loss = fit(
                    model,
                    sample,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=cur_lr,
                    l2=l2,
                    rng=rng,
                    optimizer=adam,
                )
                if ema_decay is not None:
                    if ema_state is None:
                        ema_state = [
                            [row[:] for row in model.hidden_weights],
                            [row[:] for row in model.hidden2_weights],
                        ]
                        ema_vecs = (
                            list(model.hidden_bias),
                            list(model.hidden2_bias),
                            list(model.output_weights),
                            model.output_bias,
                        )
                    else:
                        assert ema_vecs is not None
                        alpha_e = 1.0 - ema_decay
                        for r_ema, r_cur in zip(
                            ema_state[0], model.hidden_weights, strict=True
                        ):
                            for i_e in range(len(r_ema)):
                                r_ema[i_e] = (
                                    ema_decay * r_ema[i_e]
                                    + alpha_e * r_cur[i_e]
                                )
                        for r_ema, r_cur in zip(
                            ema_state[1], model.hidden2_weights, strict=True
                        ):
                            for i_e in range(len(r_ema)):
                                r_ema[i_e] = (
                                    ema_decay * r_ema[i_e]
                                    + alpha_e * r_cur[i_e]
                                )
                        for v_ema, v_cur in zip(
                            (ema_vecs[0], ema_vecs[1], ema_vecs[2]),
                            (
                                model.hidden_bias,
                                model.hidden2_bias,
                                model.output_weights,
                            ),
                            strict=True,
                        ):
                            for i_e in range(len(v_ema)):
                                v_ema[i_e] = (
                                    ema_decay * v_ema[i_e]
                                    + alpha_e * v_cur[i_e]
                                )
                        ema_vecs = (
                            ema_vecs[0],
                            ema_vecs[1],
                            ema_vecs[2],
                            ema_decay * ema_vecs[3]
                            + alpha_e * model.output_bias,
                        )
            stats = GenerationStats(
                generation=generation + 1,
                games=games_per_generation,
                examples=fresh_examples,
                loss=loss,
                epsilon=epsilon,
                white_wins=white_wins,
                black_wins=black_wins,
                draws=draws,
            )
            history.append(stats)
            if (
                checkpoint_path is not None
                and stats.generation % checkpoint_every == 0
            ):
                ckpt_target = checkpoint_path / f"model_gen{stats.generation:06d}.json"
                if use_fast_batch and np_weights is not None:
                    src = ema_np if ema_np is not None else np_weights
                    model.hidden_weights = src[0].tolist()  # type: ignore[union-attr]
                    model.hidden_bias = src[1].tolist()  # type: ignore[union-attr]
                    model.hidden2_weights = src[2].tolist()  # type: ignore[union-attr]
                    model.hidden2_bias = src[3].tolist()  # type: ignore[union-attr]
                    model.output_weights = src[4].tolist()  # type: ignore[union-attr]
                    model.output_bias = (
                        float(src[5])  # type: ignore[arg-type]
                        if ema_np is not None
                        else float(src[5][0])  # type: ignore[index]
                    )
                    model.save(ckpt_target)
                elif ema_state is not None and ema_vecs is not None:
                    ema_model = ai.ValueNetwork(
                        input_dim=model.input_dim,
                        hidden_dim=model.hidden_dim,
                        hidden_weights=[row[:] for row in ema_state[0]],
                        hidden_bias=list(ema_vecs[0]),
                        hidden2_weights=[row[:] for row in ema_state[1]],
                        hidden2_bias=list(ema_vecs[1]),
                        output_weights=list(ema_vecs[2]),
                        output_bias=ema_vecs[3],
                    )
                    ema_model.save(ckpt_target)
                else:
                    model.save(ckpt_target)
            if verbose:
                elapsed = time.monotonic() - start_time
                remaining = (
                    elapsed
                    / stats.generation
                    * (generations - stats.generation)
                )
                if use_bar:
                    bar = _render_progress_bar(
                        stats,
                        generations,
                        elapsed,
                        remaining,
                        filled_char=filled_char,
                        empty_char=empty_char,
                    ).ljust(line_width)[:line_width]
                    print(f"\r{bar}", end="", flush=True)
                    printed_frame = True
                else:
                    print(
                        f"gen {stats.generation}/{generations}: "
                        f"examples={stats.examples} "
                        f"loss={stats.loss:.4f} "
                        f"W/B/D={stats.white_wins}/{stats.black_wins}/"
                        f"{stats.draws} "
                        f"epsilon={stats.epsilon:.2f}",
                        flush=True,
                    )
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        if verbose and use_bar and printed_frame:
            print(flush=True)
    if use_fast_batch and np_weights is not None:
        src = ema_np if ema_np is not None else np_weights
        model.hidden_weights = src[0].tolist()  # type: ignore[union-attr]
        model.hidden_bias = src[1].tolist()  # type: ignore[union-attr]
        model.hidden2_weights = src[2].tolist()  # type: ignore[union-attr]
        model.hidden2_bias = src[3].tolist()  # type: ignore[union-attr]
        model.output_weights = src[4].tolist()  # type: ignore[union-attr]
        model.output_bias = (
            float(src[5])  # type: ignore[arg-type]
            if ema_np is not None
            else float(src[5][0])  # type: ignore[index]
        )
        if adam is not None and np_opt is not None:
            adam.m_hidden_w = np_opt[0].tolist()  # type: ignore[union-attr]
            adam.v_hidden_w = np_opt[1].tolist()  # type: ignore[union-attr]
            adam.m_hidden_b = np_opt[2].tolist()  # type: ignore[union-attr]
            adam.v_hidden_b = np_opt[3].tolist()  # type: ignore[union-attr]
            adam.m_hidden2_w = np_opt[4].tolist()  # type: ignore[union-attr]
            adam.v_hidden2_w = np_opt[5].tolist()  # type: ignore[union-attr]
            adam.m_hidden2_b = np_opt[6].tolist()  # type: ignore[union-attr]
            adam.v_hidden2_b = np_opt[7].tolist()  # type: ignore[union-attr]
            adam.m_output_w = np_opt[8].tolist()  # type: ignore[union-attr]
            adam.v_output_w = np_opt[9].tolist()  # type: ignore[union-attr]
            adam.m_output_b = float(np_opt[10][0])  # type: ignore[index]
            adam.v_output_b = float(np_opt[11][0])  # type: ignore[index]
            adam.steps = np_steps
    elif ema_state is not None and ema_vecs is not None:
        model.hidden_weights = ema_state[0]
        model.hidden2_weights = ema_state[1]
        model.hidden_bias = ema_vecs[0]
        model.hidden2_bias = ema_vecs[1]
        model.output_weights = ema_vecs[2]
        model.output_bias = ema_vecs[3]
    if model_path is not None:
        model.save(model_path)
    return model, history


def _progress_line_width() -> int:
    """Return a progress-bar line width that fits the terminal."""
    columns = shutil.get_terminal_size((80, 24)).columns
    return max(1, min(_PROGRESS_LINE_WIDTH, columns - 1))


def _format_duration(seconds: float) -> str:
    """Return seconds as M:SS or H:MM:SS; negative values clamp to 0:00."""
    total_seconds = max(0, int(seconds))
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _progress_chars(stream: object) -> tuple[str, str]:
    """Return progress-bar characters that ``stream``'s encoding supports."""
    encoding = getattr(stream, "encoding", None)
    if not encoding:
        return "#", "-"
    try:
        "█░".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return "#", "-"
    return "█", "░"


def _render_progress_bar(
    stats: GenerationStats,
    total: int,
    elapsed: float,
    remaining: float,
    *,
    width: int = 20,
    filled_char: str = "█",
    empty_char: str = "░",
) -> str:
    """Render one progress-bar frame for ``stats`` out of ``total`` (> 0)."""
    if total <= 0 or width < 0:
        raise ValueError("total must be positive and width non-negative")
    fraction = stats.generation / total
    filled = min(width, max(0, int(width * fraction)))
    bar = filled_char * filled + empty_char * (width - filled)
    return (
        f"[{bar}] {stats.generation}/{total} "
        f"{100.0 * fraction:5.1f}% loss={stats.loss:7.4f} "
        f"eps={stats.epsilon:.2f} "
        f"{_format_duration(elapsed)}<{_format_duration(remaining)}"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Pawn Race self-play value network"
    )
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--hidden-dim", type=int, default=ai.DEFAULT_HIDDEN_DIM
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.003
    )
    parser.add_argument(
        "--lr-end",
        type=float,
        default=None,
        help="final cosine-annealed learning rate (default: constant lr)",
    )
    parser.add_argument("--epsilon-start", type=float, default=0.35)
    parser.add_argument("--epsilon-end", type=float, default=0.10)
    parser.add_argument(
        "--exploration",
        choices=("epsilon", "softmax"),
        default="epsilon",
        help="self-play exploration strategy",
    )
    parser.add_argument("--temperature-start", type=float, default=0.12)
    parser.add_argument("--temperature-end", type=float, default=0.02)
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help="optional EMA decay for weight averaging across generations",
    )
    parser.add_argument(
        "--dedupe-replay",
        action="store_true",
        help="average targets of duplicate feature states (pure-Python path)",
    )
    parser.add_argument("--td-lambda", type=float, default=0.9)
    parser.add_argument(
        "--win-delay-penalty",
        type=float,
        default=ai.DEFAULT_WIN_DELAY_PENALTY,
    )
    parser.add_argument(
        "--search-depth", type=int, default=DEFAULT_TRAIN_SEARCH_DEPTH
    )
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument(
        "--round-robin-gaps",
        action="store_true",
        help="cycle self-play games through the 32 canonical gap pairs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel self-play worker processes",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="directory for periodic model checkpoints",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help=(
            "save a checkpoint every N generations "
            "(requires --checkpoint-dir)"
        ),
    )
    parser.add_argument(
        "--model", type=Path, default=ai.DEFAULT_MODEL_PATH
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for training a model through self-play."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        model, _ = train(
            generations=args.generations,
            games_per_generation=args.games,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            learning_rate=args.learning_rate,
            lr_end=args.lr_end,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            exploration=args.exploration,
            temperature_start=args.temperature_start,
            temperature_end=args.temperature_end,
            ema_decay=args.ema_decay,
            dedupe_replay=args.dedupe_replay,
            td_lambda=args.td_lambda,
            win_delay_penalty=args.win_delay_penalty,
            search_depth=args.search_depth,
            max_plies=args.max_plies,
            round_robin_gaps=args.round_robin_gaps,
            workers=args.workers,
            seed=args.seed,
            model_path=args.model,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_every=args.checkpoint_every,
            verbose=True,
        )
        size = Path(args.model).stat().st_size
    except (OSError, ValueError) as exc:
        print(f"train: {exc}", file=sys.stderr)
        return 1
    print(f"saved {args.model} ({size} bytes, {model.input_dim} inputs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
