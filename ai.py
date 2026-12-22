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

import pawnrace as pr

DEFAULT_MODEL_PATH = Path(__file__).with_name("ai_model.json")
DEFAULT_HIDDEN_DIM = 32
FEATURE_DIM = 84
DEFAULT_SEARCH_DEPTH: int | None = None
DEFAULT_GAP_SEARCH_DEPTH = 2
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
MAX_DIMENSION = 1024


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
    ) -> ValueNetwork | OneLayerValueNetwork:
        """Build a network from the dictionary produced by :meth:`to_dict`.

        Version-2 dictionaries are dispatched to :class:`OneLayerValueNetwork`.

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
    ) -> ValueNetwork | OneLayerValueNetwork:
        """Load a network previously written by :meth:`save`.

        Version-2 and version-3 files are both accepted.

        Raises:
            ValueError: If the JSON is malformed or the feature width does
                not match :data:`FEATURE_DIM`.
            OSError: If the file cannot be read.
        """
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
        if any(
            not math.isfinite(weight)
            for row in self.hidden_weights
            for weight in row
        ) or any(
            not math.isfinite(value)
            for value in (
                *self.hidden_bias,
                *self.output_weights,
                self.output_bias,
            )
        ):
            raise ValueError("model weights must be finite")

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


Model = ValueNetwork | OneLayerValueNetwork


def _model_value(
    model: Model,
    us: int,
    them: int,
    ep: int,
) -> float:
    return model.predict(position_features(us, them, ep))


_DEFAULT_MODEL_PREDICT = ValueNetwork.predict
_DEFAULT_MODEL_FORWARD = ValueNetwork.forward
_DEFAULT_MODEL_FORWARD_LAYERS = ValueNetwork.forward_layers
_DEFAULT_MODEL_PREDICT_PACKED = ValueNetwork._predict_packed
_DEFAULT_MODEL_PACK_INFERENCE = ValueNetwork._pack_inference
_DEFAULT_ONE_LAYER_PREDICT = OneLayerValueNetwork.predict
_DEFAULT_ONE_LAYER_FORWARD = OneLayerValueNetwork.forward
_DEFAULT_ONE_LAYER_PREDICT_PACKED = OneLayerValueNetwork._predict_packed
_DEFAULT_ONE_LAYER_PACK_INFERENCE = OneLayerValueNetwork._pack_inference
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
EXACT_GATE_MIN_PLY = 8
EXACT_GATE_NODE_BUDGET = 20_000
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
                position_features(us, them, ep), packed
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
        backend_discount = getattr(numba_backend, "discount", None)
        if (
            isinstance(backend_discount, (int, float))
            and not isinstance(backend_discount, bool)
            and abs(float(backend_discount) - discount) > 1e-12
        ):
            raise ValueError(
                "numba_backend discount does not match win_delay_penalty"
            )
        backend_model = getattr(numba_backend, "model", None)
        if isinstance(
            backend_model, (ValueNetwork, OneLayerValueNetwork)
        ) and backend_model is not model:
            raise ValueError("numba_backend was built for a different model")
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
        model._predict_packed(position_features(*child), packed),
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
    from numba import njit as _njit
except Exception:  # pragma: no cover - optional acceleration
    _np = None  # type: ignore[assignment]
    _njit = None  # type: ignore[assignment]

_NB_U64 = None
_NB_U64_0 = None
_NB_U64_1 = None
_NB_RANK_8 = None
_NB_TT_SIZE = 0
_NB_PLAY_STACK_DEPTH = 132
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
_NB_HELPERS_READY = False


def _ensure_numba_play_helpers() -> bool:
    """Lazily bind the validated Numba helpers from :mod:`train`."""
    global _NB_U64, _NB_U64_0, _NB_U64_1, _NB_RANK_8, _NB_TT_SIZE
    global _NB_GEN_ORDERED, _NB_APPLY_MOVE, _NB_HAS_LEGAL_MOVE
    global _NB_FILL_FEATURES, _NB_CANONICAL_EP, _NB_HAS_IMMEDIATE_WIN
    global _NB_UNSTOPPABLE_WIN_PLIES, _NB_CHILD_WINDOW, _NB_TT_KEY
    global _NB_ENCODE_MOVE, _NB_MLP2_PREDICT, _NB_MSB64, _NB_MIX64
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
    except AttributeError:
        traceback.print_exc(file=sys.stderr)
        return False
    _NB_HELPERS_READY = True
    return True


if _njit is not None:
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

    @_njit(nogil=True, cache=True)
    def _NB_STATE_HASH(us, them, ep):
        h = (
            us
            ^ (them * _NB_U64(0x9E3779B97F4A7C15))
            ^ (ep * _NB_U64(0xC2B2AE3D27D4EB4F))
        )
        return _NB_MIX64(h)

    @_njit(nogil=True)
    def _NB_EXACT_WIN(
        us, them, ep,
        tt_hash, tt_us, tt_them, tt_ep, tt_flag, tt_move,
        counter, use_unstoppable, control,
    ):
        if control[0] != 0.0:
            return _np.int64(-2)
        counter[0] -= 1
        if counter[0] < 0:
            return _np.int64(-2)
        if us == _NB_U64_0:
            return _np.int64(0)
        ep = _NB_CANONICAL_EP(ep, us)
        if not _NB_HAS_LEGAL_MOVE(us, them, ep):
            return _np.int64(0)
        if _NB_HAS_IMMEDIATE_WIN(us, them):
            return _np.int64(1)
        if use_unstoppable and _NB_UNSTOPPABLE_WIN_PLIES(us, them) == 1:
            return _np.int64(1)
        mask = _NB_U64(tt_hash.shape[0] - 1)
        key = _NB_STATE_HASH(us, them, ep)
        idx = _np.int64(key & mask)
        move_code = _np.int32(-1)
        if tt_flag[idx] != _np.int8(0):
            if (
                tt_us[idx] == us
                and tt_them[idx] == them
                and tt_ep[idx] == ep
            ):
                if tt_flag[idx] == _np.int8(2):
                    return _np.int64(1)
                if tt_flag[idx] == _np.int8(3):
                    return _np.int64(0)
                return _np.int64(-1)
            move_code = tt_move[idx]
        moves = _np.empty((64, 3), dtype=_np.uint64)
        num = _NB_GEN_ORDERED(us, them, ep, moves)
        if num == 0:
            tt_hash[idx] = key
            tt_us[idx] = us
            tt_them[idx] = them
            tt_ep[idx] = ep
            tt_flag[idx] = _np.int8(3)
            tt_move[idx] = _np.int32(-1)
            return _np.int64(0)
        if move_code >= _np.int32(0):
            code = int(move_code)
            target_from = _NB_U64_1 << _NB_U64(code & 63)
            target_to = _NB_U64_1 << _NB_U64((code >> 6) & 63)
            target_flags = _NB_U64((code >> 12) & 7)
            for k in range(num):
                if (
                    moves[k, 0] == target_from
                    and moves[k, 1] == target_to
                    and moves[k, 2] == target_flags
                ):
                    if k != 0:
                        for col in range(3):
                            tmp = moves[0, col]
                            moves[0, col] = moves[k, col]
                            moves[k, col] = tmp
                    break
        has_draw = False
        for k in range(num):
            fb = moves[k, 0]
            tb = moves[k, 1]
            fl = moves[k, 2]
            if tb & _NB_RANK_8:
                tt_hash[idx] = key
                tt_us[idx] = us
                tt_them[idx] = them
                tt_ep[idx] = ep
                tt_flag[idx] = _np.int8(2)
                tt_move[idx] = _NB_ENCODE_MOVE(fb, tb, fl)
                return _np.int64(1)
            c_us, c_them, c_ep = _NB_APPLY_MOVE(
                us, them, ep, fb, tb, fl
            )
            child = _NB_EXACT_WIN(
                c_us, c_them, c_ep,
                tt_hash, tt_us, tt_them, tt_ep, tt_flag, tt_move,
                counter, use_unstoppable, control,
            )
            if child == -2:
                return _np.int64(-2)
            if child == -1:
                tt_hash[idx] = key
                tt_us[idx] = us
                tt_them[idx] = them
                tt_ep[idx] = ep
                tt_flag[idx] = _np.int8(2)
                tt_move[idx] = _NB_ENCODE_MOVE(fb, tb, fl)
                return _np.int64(1)
            if child == 0:
                has_draw = True
        tt_hash[idx] = key
        tt_us[idx] = us
        tt_them[idx] = them
        tt_ep[idx] = ep
        tt_move[idx] = _NB_ENCODE_MOVE(
            moves[0, 0], moves[0, 1], moves[0, 2]
        )
        if has_draw:
            tt_flag[idx] = _np.int8(3)
            return _np.int64(0)
        tt_flag[idx] = _np.int8(1)
        return _np.int64(-1)

    @_njit(nogil=True, cache=True)
    def _NB_LOOKUP_MOVE(
        us, them, ep, tt_hash, tt_us, tt_them, tt_ep, tt_flag, tt_move
    ):
        if us == _NB_U64_0:
            return _np.int32(-1)
        ep = _NB_CANONICAL_EP(ep, us)
        key = _NB_STATE_HASH(us, them, ep)
        idx = _np.int64(key & _NB_U64(tt_hash.shape[0] - 1))
        if tt_flag[idx] != _np.int8(0):
            if (
                tt_us[idx] == us
                and tt_them[idx] == them
                and tt_ep[idx] == ep
            ):
                return tt_move[idx]
        return _np.int32(-1)

    @_njit(nogil=True, cache=True)
    def _NB_SEARCH_ITER(
        root_us,
        root_them,
        root_ep,
        root_depth,
        root_alpha,
        root_beta,
        discount,
        is_2layer,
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
        hint_keys,
        hint_moves,
        control,
        moves_stack,
        scratch_feats,
        scratch_h1,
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
    ):
        mask = _NB_U64(tt_keys.shape[0] - 1)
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
                us = f_us[sp]
                them = f_them[sp]
                ep = _NB_CANONICAL_EP(f_ep[sp], us)
                depth = f_depth[sp]
                alpha = f_alpha[sp]
                beta = f_beta[sp]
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
                    alpha_orig >= 0.0
                    and beta_orig <= 1.0
                    and alpha_orig < beta_orig
                )
                tt_key = _NB_TT_KEY(us, them, ep, depth, discount)
                tt_index = _np.int64(tt_key & mask)
                tt_move_code = _np.int32(-1)
                if not immediate and tt_keys[tt_index] == tt_key:
                    tt_move_code = tt_moves[tt_index]
                    tt_flag = tt_flags[tt_index]
                    tt_value = tt_values[tt_index]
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
                hint_key = _NB_TT_KEY(us, them, ep, 0, discount)
                hint_index = _np.int64(hint_key & mask)
                hint_move_code = _np.int32(-1)
                if not immediate and hint_keys[hint_index] == hint_key:
                    hint_move_code = hint_moves[hint_index]
                proven_lb = 0.0
                if not immediate:
                    win_plies = _NB_UNSTOPPABLE_WIN_PLIES(us, them)
                    if win_plies == 1:
                        if discount == 1.0:
                            result = _NEXTAFTER_1
                            immediate = True
                        else:
                            exponent = win_plies - 1 if win_plies > 1 else 0
                            proven_lb = 0.5 * (1.0 + discount**exponent)
                            if proven_lb >= beta:
                                result = proven_lb
                                immediate = True
                            elif proven_lb > alpha:
                                alpha = proven_lb
                if not immediate and depth <= 0:
                    if not _NB_HAS_LEGAL_MOVE(us, them, ep):
                        result = 0.5
                    else:
                        _NB_FILL_FEATURES(us, them, ep, scratch_feats)
                        if is_2layer:
                            raw = _NB_MLP2_PREDICT(
                                scratch_feats, scratch_h1,
                                W_h, b_h, W_h2, b_h2, W_o, b_o,
                            )
                        else:
                            raw = _NB_MLP1_PREDICT(
                                scratch_feats, W_h, b_h, W_o, b_o
                            )
                        if raw < 1e-12:
                            raw = 1e-12
                        elif raw > _NEXTAFTER_1:
                            raw = _NEXTAFTER_1
                        if proven_lb > raw:
                            result = proven_lb
                        else:
                            if storable:
                                tt_keys[tt_index] = tt_key
                                tt_flags[tt_index] = _np.int8(0)
                                tt_values[tt_index] = raw
                                tt_moves[tt_index] = _np.int32(-1)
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
                num_moves = _NB_GEN_ORDERED(us, them, ep, moves_buf)
                if num_moves == 0:
                    result = 0.5
                    if sp == 0:
                        return result
                    sp -= 1
                    child_value = result
                    have_child = True
                    continue
                move_code = tt_move_code
                if move_code < _np.int32(0):
                    move_code = hint_move_code
                if move_code >= _np.int32(0):
                    code = int(move_code)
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
                # Descend into the first child.
                from_bit = moves_buf[0, 0]
                to_bit = moves_buf[0, 1]
                flags = moves_buf[0, 2]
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
                have_child = False
                continue
            # A child search returned: fold its value into the parent frame ``sp``.
            us = f_us[sp]
            them = f_them[sp]
            ep = _NB_CANONICAL_EP(f_ep[sp], us)
            depth = f_depth[sp]
            alpha = f_alpha[sp]
            beta = f_beta[sp]
            k = f_move_idx[sp]
            moves_buf = moves_stack[sp + 1]
            from_bit = moves_buf[k, 0]
            to_bit = moves_buf[k, 1]
            flags = moves_buf[k, 2]
            c_us, c_them, c_ep = _NB_APPLY_MOVE(
                us, them, ep, from_bit, to_bit, flags
            )
            if child_value < 0.0:
                return -1.0
            if not _NB_HAS_LEGAL_MOVE(c_us, c_them, c_ep):
                value = 0.5
            else:
                value = (
                    1.0 - child_value
                    if is_undisc
                    else half_gap + discount * (1.0 - child_value)
                )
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
                        tt_flag = _np.int8(0)
                    elif best <= alpha_orig:
                        tt_flag = _np.int8(2)
                    elif best >= beta_orig:
                        tt_flag = _np.int8(1)
                    else:
                        tt_flag = _np.int8(0)
                    tt_index = f_tt_index[sp]
                    tt_keys[tt_index] = f_tt_key[sp]
                    tt_flags[tt_index] = tt_flag
                    tt_values[tt_index] = best
                    best_from = f_best_from[sp]
                    best_to = f_best_to[sp]
                    best_flags = f_best_flags[sp]
                    move_code_out = _NB_ENCODE_MOVE(
                        best_from, best_to, best_flags
                    )
                    tt_moves[tt_index] = move_code_out
                    hint_key = _NB_TT_KEY(us, them, ep, 0, discount)
                    hint_index = _np.int64(hint_key & mask)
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
            have_child = False


    @_njit(nogil=True, cache=True)
    def _NB_CHOOSE_PLAY(
        us,
        them,
        ep,
        max_depth,
        discount,
        is_2layer,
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
        hint_keys,
        hint_moves,
        control,
        moves_stack,
        tmp_feats,
        scratch_h1,
    ):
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
        is_undisc = discount == 1.0
        half_gap = 0.5 * (1.0 - discount)
        remaining_bound = _NB_REMAINING_BOUND(us, them)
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
                if to_bit & _NB_RANK_8:
                    value = 1.0
                else:
                    c_us, c_them, c_ep = _NB_APPLY_MOVE(
                        us, them, ep, from_bit, to_bit, flags
                    )
                    low, high = _NB_CHILD_WINDOW(alpha, 1.0, discount)
                    opponent = _NB_SEARCH_ITER(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        is_2layer, W_h, b_h, W_h2, b_h2, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        hint_keys, hint_moves, control,
                        moves_stack, tmp_feats, scratch_h1,
                        f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                        f_alpha_orig, f_beta_orig, f_best, f_best_from,
                        f_best_to, f_best_flags, f_num_moves, f_move_idx,
                        f_tt_key, f_tt_index, f_storable, f_proven_lb,
                    )
                    if opponent < 0.0:
                        aborted = True
                        break
                    if not _NB_HAS_LEGAL_MOVE(c_us, c_them, c_ep):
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
                if alpha >= 1.0:
                    break
            if aborted:
                break
            best_from = moves_buf[local_best, 0]
            best_to = moves_buf[local_best, 1]
            best_flags = moves_buf[local_best, 2]
            completed = _np.int64(depth)
            if local_value >= 1.0 or depth >= remaining_bound:
                break
            if local_best != 0:
                for col in range(3):
                    tmp = moves_buf[0, col]
                    moves_buf[0, col] = moves_buf[local_best, col]
                    moves_buf[local_best, col] = tmp
        return best_from, best_to, best_flags, True, completed


    class NumbaPlayBackend:
        """Persistent Numba tables and cancellation plumbing for one chooser."""

        def __init__(self, model: Model, *, discount: float) -> None:
            """Allocate persistent tables and warm up the compiled kernels.

            ``discount`` must be a finite number in ``(0, 1]``.  One backend is
            intended for one serialized search stream (own turns and pondering are
            coordinated by the owner's table lock); do not search it concurrently.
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
            is_2layer = hasattr(model, "hidden2_weights")
            if int(model.input_dim) != _NB_FEATURE_DIM:
                raise ValueError(
                    f"expected {_NB_FEATURE_DIM} features, got {model.input_dim}"
                )
            self.model = model
            self.is_2layer = is_2layer
            self.discount = float(discount)
            self.W_h = _np.asarray(model.hidden_weights, dtype=_np.float64)
            self.b_h = _np.asarray(model.hidden_bias, dtype=_np.float64)
            if is_2layer:
                self.W_h2 = _np.asarray(model.hidden2_weights, dtype=_np.float64)
                self.b_h2 = _np.asarray(model.hidden2_bias, dtype=_np.float64)
            else:
                self.W_h2 = _np.zeros((1, 1), dtype=_np.float64)
                self.b_h2 = _np.zeros(1, dtype=_np.float64)
            self.W_o = _np.asarray(model.output_weights, dtype=_np.float64)
            self.b_o = float(model.output_bias)
            self.tt_keys = _np.zeros(_NB_TT_SIZE, dtype=_np.uint64)
            self.tt_flags = _np.zeros(_NB_TT_SIZE, dtype=_np.int8)
            self.tt_values = _np.zeros(_NB_TT_SIZE, dtype=_np.float64)
            self.tt_moves = _np.full(_NB_TT_SIZE, -1, dtype=_np.int32)
            self.hint_keys = _np.zeros(_NB_TT_SIZE, dtype=_np.uint64)
            self.hint_moves = _np.full(_NB_TT_SIZE, -1, dtype=_np.int32)
            self.moves_stack = _np.empty(
                (_NB_PLAY_STACK_DEPTH, 64, 3), dtype=_np.uint64
            )
            self.tmp_feats = _np.empty(_NB_FEATURE_DIM, dtype=_np.float64)
            self.scratch_h1 = _np.empty(
                int(self.W_h.shape[0]), dtype=_np.float64
            )
            self.last_completed_depth = 0
            self.last_exact_move = False
            self._exact_tt: tuple[object, ...] | None = None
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
                self.is_2layer,
                self.W_h,
                self.b_h,
                self.W_h2,
                self.b_h2,
                self.W_o,
                self.b_o,
                self.tt_keys,
                self.tt_flags,
                self.tt_values,
                self.tt_moves,
                self.hint_keys,
                self.hint_moves,
                control,
                self.moves_stack,
                self.tmp_feats,
                self.scratch_h1,
            )
            completed_int = int(completed)
            self.last_completed_depth = completed_int
            if not ok:
                return None, completed_int
            return (int(fb), int(tb), int(fl)), completed_int

        def _warmup(self) -> None:
            control = _np.zeros(1, dtype=_np.float64)
            control[0] = 1.0
            self._run_kernel(1 << 8, 1 << 47, 0, 1, control)

        def _warmup_exact(self) -> None:
            """Compile the uncached recursive exact solver off the hot path."""
            try:
                zeros_u = _np.zeros(1, dtype=_np.uint64)
                zeros_f = _np.zeros(1, dtype=_np.int8)
                neg_m = _np.full(1, -1, dtype=_np.int32)
                counter = _np.zeros(1, dtype=_np.int64)
                warm_control = _np.zeros(1, dtype=_np.float64)
                _NB_EXACT_WIN(
                    _NB_U64(1 << 8),
                    _NB_U64(1 << 47),
                    _NB_U64(0),
                    zeros_u,
                    zeros_u,
                    zeros_u,
                    zeros_u,
                    zeros_f,
                    neg_m,
                    counter,
                    True,
                    warm_control,
                )
                _NB_LOOKUP_MOVE(
                    _NB_U64(1 << 8),
                    _NB_U64(1 << 47),
                    _NB_U64(0),
                    zeros_u,
                    zeros_u,
                    zeros_u,
                    zeros_u,
                    zeros_f,
                    neg_m,
                )
            except Exception:
                traceback.print_exc(file=sys.stderr)
            else:
                self.exact_ready = True
            finally:
                self._exact_ready_event.set()

        def _ensure_exact_tt(self) -> tuple[object, ...]:
            if self._exact_tt is None:
                size = 1 << 20
                self._exact_tt = (
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.uint64),
                    _np.zeros(size, dtype=_np.int8),
                    _np.full(size, -1, dtype=_np.int32),
                )
            return self._exact_tt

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
            if (
                isinstance(node_budget, bool)
                or not isinstance(node_budget, int)
                or node_budget < 0
            ):
                raise ValueError(
                    "node_budget must be a non-negative integer"
                )
            if control is None:
                control_arr = _np.zeros(1, dtype=_np.float64)
            else:
                control_arr = control
            if control_arr[0] != 0.0:
                return None
            self._exact_ready_event.wait()
            if not self.exact_ready or control_arr[0] != 0.0:
                return None
            tt_hash, tt_us, tt_them, tt_ep, tt_flag, tt_move = (
                self._ensure_exact_tt()
            )
            counter = _np.zeros(1, dtype=_np.int64)
            counter[0] = min(int(node_budget), (1 << 63) - 1)
            result = int(
                _NB_EXACT_WIN(
                    _NB_U64(us),
                    _NB_U64(them),
                    _NB_U64(ep),
                    tt_hash,
                    tt_us,
                    tt_them,
                    tt_ep,
                    tt_flag,
                    tt_move,
                    counter,
                    True,
                    control_arr,
                )
            )
            if result != 1:
                return None
            moves = pr.generate_moves(us, them, ep)
            if not moves:
                return None
            for move in moves:
                if move[1] & pr.RANK_8:
                    return move
            code = int(
                _NB_LOOKUP_MOVE(
                    _NB_U64(us),
                    _NB_U64(them),
                    _NB_U64(ep),
                    tt_hash,
                    tt_us,
                    tt_them,
                    tt_ep,
                    tt_flag,
                    tt_move,
                )
            )
            if code >= 0:
                move = (
                    1 << (code & 63),
                    1 << ((code >> 6) & 63),
                    (code >> 12) & 7,
                )
                if move in moves:
                    return move
            move = _unstoppable_winning_move(us, them, ep)
            if move is not None and move in moves:
                return move
            return None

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
            optional win-only exact-proof gate (0 disables it).  Sets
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
                if (
                    exact_win_budget > 0
                    and self.exact_ready
                    and control[0] == 0.0
                ):
                    exact_move = self.choose_exact_winning_move(
                        us,
                        them,
                        ep,
                        exact_win_budget,
                        control=control,
                    )
                    if exact_move is not None:
                        self.last_exact_move = True
                        return exact_move
                move, _completed = self._run_kernel(
                    us, them, ep, depth_limit, control
                )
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
    ``exact_gate`` enables the bounded win-only exact-proof gate from about
    ply 8 once the Numba exact kernel is compiled.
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
) -> tuple[str, str]:
    """Choose Black's gap pair over the 32 canonical mirrored openings.

    Shares one TT/memo/hints table across all canonical openings and averages
    each pair with its horizontal mirror for exact left-right symmetry.
    When ``search_depth >= 4``, successive halving screens all 32 canonical
    pairs at depth 2, refines the top 10 at depth 4 (for depths above 4), and
    scores the top finalists at ``search_depth``.
    ``win_delay_penalty`` is applied by deeper searches.

    Raises:
        ValueError: If ``epsilon`` is outside ``[0, 1]``, ``search_depth``
            is not a positive integer, or ``win_delay_penalty`` is outside
            ``[0, 1)``.
    """
    _validate_epsilon(epsilon)
    _validate_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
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
    discount = 1.0 - win_delay_penalty
    tt: _TTTable = {}
    hints: _TTHints = {}
    memo: dict[tuple[int, int, int], float] = {}
    files = pr.FILES
    def _score_pair(
        wg: str, bg: str, depth: int
    ) -> tuple[tuple[str, str], float]:
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        s1 = pr.initial_position(wg, bg)
        s2 = pr.initial_position(mw, mb)
        if depth == 1:
            if packed is not None:
                w1 = model._predict_packed(position_features(*s1), packed)
                w2 = model._predict_packed(position_features(*s2), packed)
            else:
                w1 = evaluate_position(model, *s1)
                w2 = evaluate_position(model, *s2)
        else:
            w1 = _search_core(
                model, packed, *s1, depth, 0.0, 1.0,
                memo, discount, tt, True, hints, use_unstoppable=True,
            )
            w2 = _search_core(
                model, packed, *s2, depth, 0.0, 1.0,
                memo, discount, tt, True, hints, use_unstoppable=True,
            )
        return (wg, bg), 1.0 - 0.5 * (w1 + w2)

    if search_depth >= 4:
        # Successive halving: screen all 32 canonical pairs at depth 2,
        # refine the top 10 at depth 4, then score the top 4 at target depth.
        stages: list[tuple[int, int]] = [(2, 10)]
        if search_depth > 4:
            stages.append((4, 4))
        candidates = list(_CANONICAL_GAP_PAIRS)
        for stage_depth, keep in stages:
            stage_candidates = list(candidates)
            if rng is not None:
                rng.shuffle(stage_candidates)
            stage_scored = [
                _score_pair(wg, bg, stage_depth)
                for wg, bg in stage_candidates
            ]
            stage_scored.sort(key=lambda item: item[1], reverse=True)
            candidates = [pair for pair, _ in stage_scored[:keep]]
    else:
        candidates = list(_CANONICAL_GAP_PAIRS)
    scored = [_score_pair(wg, bg, search_depth) for wg, bg in candidates]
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
) -> pr.GapChooser:
    """Return a ``pawnrace.play_game`` gap callback for Black.

    Evaluates the 32 canonical mirrored openings with a shared transposition
    table and mirror averaging.  ``search_depth`` defaults to
    :data:`DEFAULT_GAP_SEARCH_DEPTH` and invalid values raise ``ValueError``
    immediately.
    """
    _validate_search_depth(search_depth)
    _validate_epsilon(epsilon)
    _validate_win_delay_penalty(win_delay_penalty)

    def gap_chooser() -> str:
        return "".join(
            _choose_gaps_fast(
                model,
                rng=rng,
                epsilon=epsilon,
                search_depth=search_depth,
                win_delay_penalty=win_delay_penalty,
            )
        )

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
        gap_chooser = make_gap_chooser(model)

        def pondering_gap_chooser() -> str:
            choice = gap_chooser()
            if chooser is not None and len(choice) == 2:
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
