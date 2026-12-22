"""Pawn Race value-network engine and gameplay search.

The model is a tiny MLP (version 3 with two hidden layers or version 2 with
one) that maps a normalised position (``us``, ``them``, ``ep``) to the
probability that the side to move wins, in ``[0, 1]``.  Move selection uses
an iterative-deepening alpha-beta search (ten plies by default at play time,
bounded by the move time limit) with principal-variation search, a per-game
transposition table, a move time limit, background pondering on the
opponent's turn, and the network as the leaf evaluator; with
``search_depth=1`` it evaluates every legal successor position and picks the
one with the highest win probability for the mover.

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
FEATURE_DIM = 77
DEFAULT_SEARCH_DEPTH = 10
DEFAULT_GAP_SEARCH_DEPTH = 2
DEFAULT_WIN_DELAY_PENALTY = 0.02
DEFAULT_MOVE_TIME_LIMIT = 3.0
DEFAULT_PONDER_MAX_DEPTH: int | None = None
_UNBOUNDED_PONDER_DEPTH = 1 << 20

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
    own_race_min = 8
    opp_race_min = 8
    own_passed_min = 8
    opp_passed_min = 8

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
            own_max = progress
        passed = not (them & passed_ahead[square])
        if passed:
            own_passed += 1
        if not (occupied & above_same[square]):
            rank = square >> 3
            distance = 7 - rank
            if rank == 1:
                distance -= 1
            if distance < own_race_min:
                own_race_min = distance
            if passed and distance < own_passed_min:
                own_passed_min = distance

    bits = them
    while bits:
        bit = bits & -bits
        bits ^= bit
        square = bit.bit_length() - 1
        progress = opp_prog_tbl[square]
        opp_progress += progress
        if progress > opp_max:
            opp_max = progress
        passed = not (us & passed_behind[square])
        if passed:
            opp_passed += 1
        if not (occupied & below_same[square]):
            rank = square >> 3
            distance = rank
            if rank == 6:
                distance -= 1
            if distance < opp_race_min:
                opp_race_min = distance
            if passed and distance < opp_passed_min:
                opp_passed_min = distance

    occ_down = occupied >> 8
    occ_up = (occupied << 8) & full
    occ_down2 = occupied >> 16
    occ_up2 = (occupied << 16) & full

    own_attacks = ((us & not_file_h) << 9) | ((us & not_file_a) << 7)
    opp_attacks = ((them & not_file_a) >> 9) | ((them & not_file_h) >> 7)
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
    features[53] = (us & rank_7 & ~occ_down).bit_count() * inv_7
    features[54] = (them & rank_2 & ~occ_up).bit_count() * inv_7
    features[55] = ep_flag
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
    return True


_predict_packed_ok = packed_inference_ok
model_value = _model_value


def evaluate_position(
    model: Model, us: int, them: int, ep: int
) -> float:
    """Return the estimated win probability in ``[0, 1]`` for the side to move.

    If the side to move has no pawns or no legal move, the score is ``0.0``.
    Otherwise, if the opponent has no pawns, the score is ``1.0``.
    """
    if us == 0 or not pr.has_legal_move(us, them, ep):
        return 0.0
    if them == 0:
        return 1.0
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
        return 1.0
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
    if opponent == 0.0 and not pr.has_legal_move(c_us, c_them, c_ep):
        return 1.0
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
    negative ``-k`` means forced loss in ``k`` plies.  Pawn Race is a finite
    acyclic DAG with no draws, so memoised search always terminates.
    """
    if control is not None:
        control.tick()
    if us == 0:
        return -1
    ep = _canonical_ep(us, them, ep)
    if them == 0:
        return 1 if pr.has_legal_move(us, them, ep) else -1
    if _has_immediate_win(us, them):
        return 1
    key = (us, them, ep)
    cached = memo.get(key)
    if cached is not None:
        return cached
    moves = _gen_ordered(us, them, ep)
    if not moves:
        memo[key] = -1
        return -1
    best_win = 0
    slowest_loss = 0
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
            memo[key] = 1
            return 1
        child_res = _exact_endgame_plies(
            c_us, c_them, c_ep, memo, control=control
        )
        if child_res < 0:
            win_plies = -child_res + 1
            if best_win == 0 or win_plies < best_win:
                best_win = win_plies
        else:
            loss_plies = child_res + 1
            if loss_plies > slowest_loss:
                slowest_loss = loss_plies
    result = best_win if best_win else -slowest_loss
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
            score_key = (1, -1)
        else:
            child = pr.make_child(us, them, ep, move)
            if not pr.has_legal_move(*child):
                score_key = (1, -1)
            else:
                child_res = _exact_endgame_plies(
                    *child, memo, control=control
                )
                if child_res < 0:
                    # Prefer fastest forced win: (-win_plies) larger is faster.
                    score_key = (1, child_res - 1)
                else:
                    # Prefer slowest forced loss: (loss_plies) larger is slower.
                    score_key = (0, child_res + 1)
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
    """Return a sound upper bound on plies to win via an unstoppable passer.

    Returns ``0`` when no pawn of ``us`` is provably unstoppable or when an
    enemy pawn's geometric minimum distance could beat it.  Because the
    unstoppable pawn itself can always advance, stalemate cannot prevent the
    win.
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
        return 0.0
    ep = _canonical_ep(us, them, ep)
    if them == 0 and not pr.has_legal_move(us, them, ep):
        return 0.0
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
    if them == 0 or _has_immediate_win(us, them):
        if tt is not None and storable:
            if old_entry is None or old_entry[0] != _TT_EXACT:
                _tt_store(tt, tt_key, (_TT_EXACT, 1.0, None))
        return 1.0
    proven_lb = 0.0
    if use_unstoppable:
        win_plies = _unstoppable_win_plies(us, them)
        if win_plies:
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
            return 0.0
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
                _tt_store(tt, tt_key, (_TT_EXACT, 0.0, None))
        return 0.0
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
    ``pvs`` enables principal-variation search, and ``use_unstoppable``
    enables the proven-winner passer floor.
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
        return 1.0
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
    search_depth: int = DEFAULT_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    exact_endgame: bool = False,
    tt: _TTTable | None = None,
    hints: _TTHints | None = None,
    memo: _LeafMemo | None = None,
    time_limit: float | None = None,
    stop_event: threading.Event | None = None,
) -> pr.Move:
    """Pick the legal move with the highest estimated win probability.

    With ``search_depth=1`` every legal successor is scored directly by the
    value network.  Deeper settings run iterative-deepening negamax
    alpha-beta with PVS and a transposition table over the same network:
    each value is the mover's win probability, terminal wins score ``1.0``,
    and leaves are evaluated with the network.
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
    fixed while they are shared).  ``time_limit`` bounds the search in
    seconds: iterative deepening stops before starting or finishing a depth
    past the deadline and returns the best move from the last completed
    depth.  ``stop_event`` cancels the search cooperatively when set.  The
    ``time_limit`` and ``stop_event`` options apply to the deeper search
    path; one-ply evaluation returns immediately without checking them.

    Raises:
        ValueError: If ``epsilon`` is outside ``[0, 1]``, ``search_depth``
            is not a positive integer, ``win_delay_penalty`` is outside
            ``[0, 1)``, ``time_limit`` is not a positive number or None, or
            no legal move exists in the position.
    """
    _validate_epsilon(epsilon)
    _validate_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
    _validate_time_limit(time_limit)
    discount = 1.0 - win_delay_penalty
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
        for depth in range(1, search_depth + 1):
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
                        if opponent == 0.0 and not pr.has_legal_move(*child):
                            value = 1.0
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
            if best_value >= 1.0:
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
        return 1.0
    score = _discounted_value(
        model._predict_packed(position_features(*child), packed),
        discount,
    )
    return min(score, _NEXTAFTER_1)


def _run_ponder_search(
    model: Model,
    state: tuple[int, int, int],
    event: threading.Event,
    search_depth: int,
    win_delay_penalty: float,
    exact_endgame: bool,
    tt: _TTTable,
    hints: _TTHints,
    memo: _LeafMemo,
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
                stop_event=event,
            )
    except _SearchAborted:
        pass
    except Exception:
        traceback.print_exc(file=sys.stderr)


class _GameChooser:
    """Callable per-game move chooser with shared tables and pondering."""

    def __init__(
        self,
        model: Model,
        *,
        rng: random.Random | None,
        epsilon: float,
        search_depth: int,
        win_delay_penalty: float,
        time_limit: float | None,
        ponder: bool,
        ponder_max_depth: int | None,
    ) -> None:
        self.model = model
        self.rng = rng
        self.epsilon = epsilon
        self.search_depth = search_depth
        self.win_delay_penalty = win_delay_penalty
        self.time_limit = time_limit
        self.ponder = ponder
        self.ponder_max_depth = ponder_max_depth
        self.tt: _TTTable = {}
        self.hints: _TTHints = {}
        self.memo: _LeafMemo = {}
        self._lifecycle_lock = threading.Lock()
        self._table_lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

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
        if not self.ponder or self.search_depth <= 1:
            return
        with self._lifecycle_lock:
            if self._closed:
                return
            self._stop_ponder_locked()
            event = threading.Event()
            if self.ponder_max_depth is None:
                ponder_depth = _UNBOUNDED_PONDER_DEPTH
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
                    self.search_depth > 1,
                    self.tt,
                    self.hints,
                    self.memo,
                    self._table_lock,
                ),
                name="pawnrace-ponder",
                daemon=True,
            )
            self._stop_event = event
            self._thread = thread
            thread.start()

    def __call__(self, us: int, them: int, ep: int) -> pr.Move:
        start = time.monotonic()
        self._stop_ponder()
        time_limit = self.time_limit
        if time_limit is not None:
            remaining = time_limit - (time.monotonic() - start)
            time_limit = max(remaining, 1e-3)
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
                exact_endgame=(self.search_depth > 1),
                tt=self.tt,
                hints=self.hints,
                memo=self.memo,
                time_limit=time_limit,
            )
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
    search_depth: int = DEFAULT_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    time_limit: float | None = DEFAULT_MOVE_TIME_LIMIT,
    ponder: bool = True,
    ponder_max_depth: int | None = DEFAULT_PONDER_MAX_DEPTH,
) -> pr.MoveChooser:
    """Return a per-game ``pawnrace.play_game`` callback backed by ``model``.

    The returned chooser keeps its transposition table, move hints and leaf
    memo across all moves of a game, stops any background pondering before
    each own move, and starts pondering on the opponent's turn after each
    move.  ``rng``, ``epsilon``, ``search_depth``, ``win_delay_penalty`` and
    ``time_limit`` are forwarded to :func:`choose_move`; exact endgame solving
    is enabled automatically when ``search_depth > 1``.  ``time_limit`` bounds
    each own-turn search (default :data:`DEFAULT_MOVE_TIME_LIMIT`) except at
    ``search_depth == 1``, where the one-ply evaluation returns immediately.
    ``ponder_max_depth`` optionally caps background iterative deepening; by
    default (``None``) pondering keeps deepening until cancelled or stopped.
    With ``ponder=False`` no background thread starts.  Use the returned
    chooser as a context manager or call ``close()`` to stop pondering when
    the game ends.  Invalid values raise ``ValueError`` immediately.
    """
    _validate_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
    _validate_epsilon(epsilon)
    _validate_time_limit(time_limit)
    if ponder_max_depth is not None:
        _validate_search_depth(ponder_max_depth)
    if not isinstance(ponder, bool):
        raise ValueError("ponder must be a boolean")
    return _GameChooser(
        model,
        rng=rng,
        epsilon=epsilon,
        search_depth=search_depth,
        win_delay_penalty=win_delay_penalty,
        time_limit=time_limit,
        ponder=ponder,
        ponder_max_depth=ponder_max_depth,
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
