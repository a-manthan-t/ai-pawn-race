"""AlphaZero-style self-play value network for Pawn Race.

The model is a tiny one-hidden-layer MLP that maps a normalised position
(``us``, ``them``, ``ep``) to the probability that the side to move wins,
in ``[0, 1]``.  Move selection uses an alpha-beta search (six plies by
default at play time) with the network as the leaf evaluator; with
``search_depth=1`` it evaluates every legal successor position and picks the
one with the highest win probability for the mover.

Training is self-play reinforcement learning: the network plays games
against itself with epsilon-greedy exploration, labels visited positions
with lambda-returns (TD(lambda); lambda=1.0 is Monte Carlo), stores mirrored
positions in a replay buffer, and fits its predictions with AdamW.

Command-line usage::

    python3 ai.py train --generations 20 --games 30 --model ai_model.json
    python3 ai.py play W --model ai_model.json
    python3 ai.py play B --model ai_model.json

When playing Black, the AI also chooses the starting position: it evaluates
all 64 combinations of missing White and Black pawn files from Black's
perspective and announces the best pair.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pawnrace as pr

DEFAULT_MODEL_PATH = Path(__file__).with_name("ai_model.json")
DEFAULT_HIDDEN_DIM = 32
FEATURE_DIM = 77
DEFAULT_SEARCH_DEPTH = 6
DEFAULT_GAP_SEARCH_DEPTH = 2
DEFAULT_WIN_DELAY_PENALTY = 0.02
_PROGRESS_LINE_WIDTH = 78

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


def position_features(us: int, them: int, ep: int) -> Features:
    """Encode a normalised position as a fixed-length feature vector.

    ``us`` is the side to move moving toward rank 8 and ``them`` is the
    opponent moving toward rank 1.  The vector combines per-file pawn
    presence and advancement with material, progress, passed-pawn, promotion
    threat, en passant, and tactical indicators (capturable, hanging,
    blocked, and advanceable pawns, promotion-ready pawns, and race distance).
    """
    occupied = us | them
    features: list[float] = []
    own_present: list[bool] = []
    opp_present: list[bool] = []
    own_stacked = 0
    opp_stacked = 0
    for file_mask in _FILE_MASKS:
        own_file = us & file_mask
        opp_file = them & file_mask
        has_own = bool(own_file)
        has_opp = bool(opp_file)
        own_present.append(has_own)
        opp_present.append(has_opp)
        if own_file & (own_file - 1):
            own_stacked += 1
        if opp_file & (opp_file - 1):
            opp_stacked += 1
        features.append(1.0 if has_own else 0.0)
        features.append(1.0 if has_opp else 0.0)
        if has_own:
            square = own_file.bit_length() - 1
            features.append(_OWN_PROGRESS[square] / 6.0)
        else:
            features.append(0.0)
        if has_opp:
            low_bit = opp_file & -opp_file
            square = low_bit.bit_length() - 1
            features.append(_OPP_PROGRESS[square] / 6.0)
        else:
            features.append(0.0)

    own_isolated = sum(
        1
        for f, present in enumerate(own_present)
        if present
        and not (f > 0 and own_present[f - 1])
        and not (f < 7 and own_present[f + 1])
    )
    opp_isolated = sum(
        1
        for f, present in enumerate(opp_present)
        if present
        and not (f > 0 and opp_present[f - 1])
        and not (f < 7 and opp_present[f + 1])
    )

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

    bits = us
    while bits:
        bit = bits & -bits
        bits ^= bit
        square = bit.bit_length() - 1
        progress = _OWN_PROGRESS[square]
        own_progress += progress
        if progress > own_max:
            own_max = progress
        passed = not (them & _PASSED_AHEAD[square])
        if passed:
            own_passed += 1
        if not (occupied & _ABOVE_SAME_FILE_T[square]):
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
        progress = _OPP_PROGRESS[square]
        opp_progress += progress
        if progress > opp_max:
            opp_max = progress
        passed = not (us & _PASSED_BEHIND[square])
        if passed:
            opp_passed += 1
        if not (occupied & _BELOW_SAME_FILE_T[square]):
            rank = square >> 3
            distance = rank
            if rank == 6:
                distance -= 1
            if distance < opp_race_min:
                opp_race_min = distance
            if passed and distance < opp_passed_min:
                opp_passed_min = distance

    own_promo = (us & pr.RANK_7).bit_count()
    opp_promo = (them & pr.RANK_2).bit_count()
    features.extend(
        (
            own_count / 7.0,
            opp_count / 7.0,
            (own_count - opp_count) / 7.0,
            own_progress / 42.0,
            opp_progress / 42.0,
            (own_progress - opp_progress) / 42.0,
            own_max / 6.0,
            opp_max / 6.0,
            own_passed / 7.0,
            opp_passed / 7.0,
            own_promo / 7.0,
            opp_promo / 7.0,
            1.0 if ep else 0.0,
        )
    )

    own_attacks = (
        ((us & ~pr.FILE_H) << 9) | ((us & ~pr.FILE_A) << 7)
    ) & pr.FULL
    opp_attacks = ((them & ~pr.FILE_A) >> 9) | (
        (them & ~pr.FILE_H) >> 7
    )
    own_capturable = own_attacks & them
    opp_capturable = opp_attacks & us
    own_hanging = opp_capturable & ~own_attacks
    opp_hanging = own_capturable & ~opp_attacks
    own_trade = opp_capturable & own_attacks
    opp_trade = own_capturable & opp_attacks
    own_blocked = us & (occupied >> 8)
    opp_blocked = them & ((occupied << 8) & pr.FULL)
    own_advanceable = us & ~(occupied >> 8)
    opp_advanceable = them & ~((occupied << 8) & pr.FULL)
    own_promo_ready = (
        us & pr.RANK_7 & ~(occupied >> 8)
    ).bit_count()
    opp_promo_ready = (
        them & pr.RANK_2 & ~((occupied << 8) & pr.FULL)
    ).bit_count()
    ep_capture = 0.0
    if ep:
        ep_sources = ((ep & pr.NOT_FILE_H) >> 7) | (
            (ep & pr.NOT_FILE_A) >> 9
        )
        if ep_sources & us:
            ep_capture = 1.0
    own_can_double = bool(
        us
        & pr.RANK_2
        & ~(occupied >> 8)
        & ~(occupied >> 16)
        & pr.FULL
    )
    opp_can_double = bool(
        them
        & pr.RANK_7
        & ~((occupied << 8) & pr.FULL)
        & ~((occupied << 16) & pr.FULL)
    )
    own_race = (own_max + (1 if own_max == 0 and own_can_double else 0)) / 6.0
    opp_race = (opp_max + (1 if opp_max == 0 and opp_can_double else 0)) / 6.0
    own_double = (
        us & pr.RANK_2 & ~(occupied >> 8) & ~(occupied >> 16)
    ).bit_count()
    opp_double = (
        them & pr.RANK_7 & ~(occupied << 8) & ~(occupied << 16)
        & pr.FULL
    ).bit_count()
    own_defended = (us & own_attacks).bit_count()
    opp_defended = (them & opp_attacks).bit_count()
    own_mobility = (
        own_advanceable.bit_count()
        + own_double
        + own_capturable.bit_count()
        + (1 if ep_capture else 0)
    )
    opp_mobility = (
        opp_advanceable.bit_count()
        + opp_double
        + opp_capturable.bit_count()
    )
    own_wins_race = (
        1.0
        if own_race_min <= opp_race_min and own_race_min < 8
        else 0.0
    )
    features.extend(
        (
            own_capturable.bit_count() / 7.0,
            opp_capturable.bit_count() / 7.0,
            own_hanging.bit_count() / 7.0,
            opp_hanging.bit_count() / 7.0,
            own_blocked.bit_count() / 7.0,
            opp_blocked.bit_count() / 7.0,
            own_advanceable.bit_count() / 7.0,
            opp_advanceable.bit_count() / 7.0,
            own_promo_ready / 7.0,
            opp_promo_ready / 7.0,
            ep_capture,
            own_race,
            opp_race,
            own_trade.bit_count() / 7.0,
            opp_trade.bit_count() / 7.0,
            own_defended / 7.0,
            opp_defended / 7.0,
            own_double / 7.0,
            opp_double / 7.0,
            own_race_min / 7.0,
            opp_race_min / 7.0,
            (opp_race_min - own_race_min) / 7.0,
            own_wins_race,
            own_passed_min / 7.0,
            opp_passed_min / 7.0,
            (opp_passed_min - own_passed_min) / 7.0,
            own_mobility / 15.0,
            opp_mobility / 15.0,
            own_stacked / 8.0,
            opp_stacked / 8.0,
            own_isolated / 8.0,
            opp_isolated / 8.0,
        )
    )
    return tuple(features)


def _mirror_features(features: Sequence[float]) -> Features:
    """Mirror the eight per-file feature blocks (a<->h) of a position."""
    mirrored: list[float] = []
    for block in range(7, -1, -1):
        start = block * 4
        mirrored.extend(features[start : start + 4])
    mirrored.extend(features[32:])
    return tuple(mirrored)


def _sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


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
    ) -> ValueNetwork:
        """Create a randomly initialised network.

        Raises:
            ValueError: If ``input_dim`` or ``hidden_dim`` is not positive.
        """
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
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

    def _forward(self, features: Sequence[float]) -> tuple[list[float], float]:
        hidden = [
            math.tanh(bias + math.sumprod(row, features))
            for row, bias in zip(
                self.hidden_weights, self.hidden_bias, strict=True
            )
        ]
        logit = self.output_bias + math.sumprod(
            self.output_weights, hidden
        )
        return hidden, logit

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
        _, logit = self._forward(features)
        return _sigmoid(logit)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable copy of the network weights."""
        return {
            "version": 1,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "hidden_weights": [row[:] for row in self.hidden_weights],
            "hidden_bias": list(self.hidden_bias),
            "output_weights": list(self.output_weights),
            "output_bias": self.output_bias,
        }

    @classmethod
    def from_dict(cls, data: object) -> ValueNetwork:
        """Build a network from the dictionary produced by :meth:`to_dict`.

        Raises:
            ValueError: If required fields are missing or malformed.
        """
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        try:
            version = _as_int(data["version"], "version")
        except KeyError as exc:
            raise ValueError("missing model field: version") from exc
        if version != 1:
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
    def load(cls, path: str | Path) -> ValueNetwork:
        """Load a network previously written by :meth:`save`.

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


def _model_value(model: ValueNetwork, us: int, them: int, ep: int) -> float:
    return model.predict(position_features(us, them, ep))


def evaluate_position(
    model: ValueNetwork, us: int, them: int, ep: int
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


def _score_legal_move(
    model: ValueNetwork,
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
    return min(score, math.nextafter(1.0, 0.0))


def score_move(
    model: ValueNetwork,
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
    model: ValueNetwork, us: int, them: int, ep: int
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


def _validate_td_lambda(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("td_lambda must be a number between 0 and 1")
    try:
        valid = math.isfinite(value) and 0.0 <= value <= 1.0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("td_lambda must be between 0 and 1")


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


def _discounted_value(opponent_value: float, discount: float) -> float:
    """Map opponent value to mover value with a per-ply win-delay discount."""
    if discount == 1.0:
        return 1.0 - opponent_value
    return 0.5 * (1.0 - discount) + discount * (1.0 - opponent_value)


def _child_window(
    alpha: float, beta: float, discount: float
) -> tuple[float, float]:
    if discount == 1.0:
        return 1.0 - beta, 1.0 - alpha
    pivot = 0.5 * (1.0 + discount)
    low = (pivot - beta) / discount
    high = (pivot - alpha) / discount
    low = min(max(low, 0.0), 1.0)
    high = min(max(high, low), 1.0)
    return low, high


def _ordered_moves(moves: Sequence[pr.Move]) -> list[pr.Move]:
    """Order moves for alpha-beta pruning.

    Promotions come first, then captures, then the most advanced quiet
    pushes.  Better ordering sharply reduces the number of leaf evaluations.
    """

    def priority(move: pr.Move) -> tuple[int, int, int]:
        return (
            1 if move[1] & pr.RANK_8 else 0,
            1 if move[2] & (pr.CAPTURE | pr.EN_PASSANT) else 0,
            move[1].bit_length(),
        )

    return sorted(moves, key=priority, reverse=True)


def _canonical_ep(us: int, them: int, ep: int) -> int:
    """Clear an en passant square nobody can legally capture on."""
    if not ep:
        return 0
    sources = ((ep & pr.NOT_FILE_H) >> 7) | ((ep & pr.NOT_FILE_A) >> 9)
    return ep if (sources & us) else 0


def _gen_ordered(us: int, them: int, ep: int) -> list[pr.Move]:
    """Generate legal moves directly in alpha-beta search order."""
    empty = pr.FULL ^ (us | them)
    moves: list[pr.Move] = []
    append = moves.append
    targets = ((us & pr.NOT_FILE_A) << 7) & them
    while targets:
        to = targets & -targets
        targets ^= to
        append((to >> 7, to, pr.CAPTURE))
    targets = ((us & pr.NOT_FILE_H) << 9) & them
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
    quiet = (us << 8) & empty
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


def _search_value(
    model: ValueNetwork,
    us: int,
    them: int,
    ep: int,
    depth: int,
    alpha: float,
    beta: float,
    memo: dict[tuple[int, int, int], float] | None = None,
    discount: float = 1.0,
    tt: dict[tuple[int, int, int], tuple[int, int, float, pr.Move | None]]
    | None = None,
    pvs: bool = True,
) -> float:
    """Return the side-to-move win probability via alpha-beta search.

    ``alpha`` and ``beta`` are bounds from the side to move's perspective.
    The result is exact inside the window and otherwise a fail-soft bound;
    callers pass the transformed child window.  ``tt`` stores depth, bound
    flag, value, and best move per canonical state; ``pvs`` enables
    principal-variation search.
    """
    if us == 0:
        return 0.0
    ep = _canonical_ep(us, them, ep)
    key = (us, them, ep)
    tt_move: pr.Move | None = None
    alpha_orig = alpha
    if tt is not None:
        entry = tt.get(key)
        if entry is not None:
            entry_depth, flag, cached, tt_move = entry
            if entry_depth >= depth:
                if flag == _TT_EXACT:
                    return cached
                if flag == _TT_LOWER:
                    if cached > alpha:
                        alpha = cached
                elif cached < beta:
                    beta = cached
                if alpha >= beta:
                    return cached
    if depth <= 0:
        if not pr.has_legal_move(us, them, ep):
            return 0.0
        if them == 0:
            return 1.0
        if memo is not None:
            cached_leaf = memo.get(key)
            if cached_leaf is not None:
                return cached_leaf
        value = _model_value(model, us, them, ep)
        value = min(max(value, 1e-12), math.nextafter(1.0, 0.0))
        if memo is not None:
            memo[key] = value
        if tt is not None:
            tt[key] = (0, _TT_EXACT, value, None)
        return value
    if them == 0:
        return 1.0
    moves = _gen_ordered(us, them, ep)
    if not moves:
        if tt is not None:
            tt[key] = (depth, _TT_EXACT, 0.0, None)
        return 0.0
    if tt_move is not None and tt_move in moves:
        index = moves.index(tt_move)
        if index:
            moves[0], moves[index] = moves[index], moves[0]
    best = 0.0
    best_move = moves[0]
    first = True
    for move in moves:
        if move[1] & pr.RANK_8:
            value = 1.0
        else:
            child = pr.make_child(us, them, ep, move)
            if not pr.has_legal_move(*child):
                value = 1.0
            elif first or not pvs:
                low, high = _child_window(alpha, beta, discount)
                opponent = _search_value(
                    model,
                    *child,
                    depth - 1,
                    low,
                    high,
                    memo,
                    discount,
                    tt,
                    pvs,
                )
                value = _discounted_value(opponent, discount)
                first = False
            else:
                edge = min(alpha + 1e-12, 1.0)
                low, high = _child_window(alpha, edge, discount)
                opponent = _search_value(
                    model,
                    *child,
                    depth - 1,
                    low,
                    high,
                    memo,
                    discount,
                    tt,
                    pvs,
                )
                value = _discounted_value(opponent, discount)
                if alpha < value < beta:
                    low, high = _child_window(alpha, beta, discount)
                    opponent = _search_value(
                        model,
                        *child,
                        depth - 1,
                        low,
                        high,
                        memo,
                        discount,
                        tt,
                        pvs,
                    )
                    value = _discounted_value(opponent, discount)
        if value > best:
            best = value
            best_move = move
        if value > alpha:
            alpha = value
        if alpha >= beta:
            break
    if tt is not None:
        if best <= alpha_orig:
            flag = _TT_UPPER
        elif best >= beta:
            flag = _TT_LOWER
        else:
            flag = _TT_EXACT
        tt[key] = (depth, flag, best, best_move)
    return best


def _search_child(
    model: ValueNetwork,
    child: tuple[int, int, int],
    depth: int,
    alpha: float,
    beta: float,
    memo: dict[tuple[int, int, int], float] | None,
    discount: float,
    tt: dict[tuple[int, int, int], tuple[int, int, float, pr.Move | None]]
    | None = None,
) -> float:
    low, high = _child_window(alpha, beta, discount)
    return _search_value(
        model, *child, depth, low, high, memo, discount, tt
    )


def _search_move_value(
    model: ValueNetwork,
    us: int,
    them: int,
    ep: int,
    move: pr.Move,
    depth: int,
    alpha: float = 0.0,
    beta: float = 1.0,
    memo: dict[tuple[int, int, int], float] | None = None,
    discount: float = 1.0,
    tt: dict[tuple[int, int, int], tuple[int, int, float, pr.Move | None]]
    | None = None,
) -> float:
    """Return the mover's win probability after legal ``move`` at ``depth``.

    ``move`` must be legal in the position.  ``alpha`` and ``beta`` bound the
    mover's value as in :func:`_search_value`; the result is exact inside the
    window and a bound otherwise.  Non-terminal values are capped below 1.0.
    ``memo`` is passed through to the leaf transposition cache, and
    ``discount`` applies the per-ply win-delay penalty.
    """
    if move[1] & pr.RANK_8:
        return 1.0
    child = pr.make_child(us, them, ep, move)
    if not pr.has_legal_move(*child):
        return 1.0
    opponent = _search_child(
        model, child, depth - 1, alpha, beta, memo, discount, tt
    )
    score = _discounted_value(opponent, discount)
    # Keep non-terminal scores strictly below 1.0 so a saturated model
    # cannot tie with an immediate win.
    return min(score, math.nextafter(1.0, 0.0))


def choose_move(
    model: ValueNetwork,
    us: int,
    them: int,
    ep: int,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int = DEFAULT_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
) -> pr.Move:
    """Pick the legal move with the highest estimated win probability.

    With ``search_depth=1`` every legal successor is scored directly by the
    value network.  Deeper settings run a negamax alpha-beta search over the
    same network: each value is the mover's win probability, terminal wins
    score ``1.0``, and leaves are evaluated with the network.
    ``win_delay_penalty`` discounts values by ``1 - win_delay_penalty`` per
    ply so faster wins score higher.  With probability ``epsilon`` a random
    legal move is played instead, for exploration during self-play.  Ties
    are broken randomly when ``rng`` is supplied.  With ``rng=None`` and
    ``epsilon == 0`` the first highest-scoring move is returned; with
    ``epsilon > 0`` an unseeded RNG is created for exploration and
    tie-breaking.

    Raises:
        ValueError: If ``epsilon`` is outside ``[0, 1]``, ``search_depth``
            is not a positive integer, ``win_delay_penalty`` is outside
            ``[0, 1)``, or no legal move exists in the position.
    """
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")
    _validate_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)
    discount = 1.0 - win_delay_penalty
    moves = pr.generate_moves(us, them, ep)
    if not moves:
        raise ValueError("no legal moves available")
    if epsilon > 0.0:
        rng = random.Random() if rng is None else rng
        if rng.random() < epsilon:
            return rng.choice(moves)
    if search_depth == 1:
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
        for move in ordered:
            if move[1] & pr.RANK_8:
                return move
        tt: dict[
            tuple[int, int, int], tuple[int, int, float, pr.Move | None]
        ] = {}
        memo: dict[tuple[int, int, int], float] = {}
        best_move = ordered[0]
        best_value = -1.0
        for depth in range(1, search_depth + 1):
            if best_move in ordered:
                index = ordered.index(best_move)
                if index:
                    ordered[0], ordered[index] = ordered[index], ordered[0]
            alpha = 0.0
            local_best = ordered[0]
            local_value = -1.0
            for move in ordered:
                if move[1] & pr.RANK_8:
                    value = 1.0
                else:
                    child = pr.make_child(us, them, ep, move)
                    if not pr.has_legal_move(*child):
                        value = 1.0
                    else:
                        low, high = _child_window(alpha, 1.0, discount)
                        opponent = _search_value(
                            model,
                            *child,
                            depth - 1,
                            low,
                            high,
                            memo,
                            discount,
                            tt,
                        )
                        value = _discounted_value(opponent, discount)
                        value = min(value, math.nextafter(1.0, 0.0))
                if value > local_value:
                    local_value = value
                    local_best = move
                if value > alpha:
                    alpha = value
                if alpha >= 1.0:
                    break
            best_move = local_best
            best_value = local_value
            if best_value >= 1.0:
                break
        return best_move


def make_chooser(
    model: ValueNetwork,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int = DEFAULT_SEARCH_DEPTH,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
) -> pr.MoveChooser:
    """Return a ``pawnrace.play_game`` callback backed by ``model``.

    ``search_depth``, ``win_delay_penalty`` and ``epsilon`` are forwarded to
    :func:`choose_move`; invalid values raise ``ValueError`` immediately.
    """
    _validate_search_depth(search_depth)
    _validate_win_delay_penalty(win_delay_penalty)

    def chooser(us: int, them: int, ep: int) -> pr.Move:
        return choose_move(
            model,
            us,
            them,
            ep,
            rng=rng,
            epsilon=epsilon,
            search_depth=search_depth,
            win_delay_penalty=win_delay_penalty,
        )

    return chooser


def _gap_options(gap: str | None) -> str:
    if gap is None:
        return pr.FILES
    if not isinstance(gap, str):
        raise ValueError("gap files must be letters from 'a' to 'h'")
    normalized = gap.lower()
    if normalized not in pr.FILES_SET:
        raise ValueError("gap files must be letters from 'a' to 'h'")
    return normalized


def score_gap_pair(
    model: ValueNetwork,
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
    model: ValueNetwork,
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
    model: ValueNetwork,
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
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")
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


def make_gap_chooser(
    model: ValueNetwork,
    *,
    rng: random.Random | None = None,
    epsilon: float = 0.0,
    search_depth: int = DEFAULT_GAP_SEARCH_DEPTH,
) -> pr.GapChooser:
    """Return a ``pawnrace.play_game`` gap callback for Black.

    ``search_depth`` controls how each opening is scored; it defaults to
    :data:`DEFAULT_GAP_SEARCH_DEPTH` and an invalid value raises
    ``ValueError`` immediately.
    """
    _validate_search_depth(search_depth)

    def gap_chooser() -> str:
        return "".join(
            choose_gaps(
                model,
                rng=rng,
                epsilon=epsilon,
                search_depth=search_depth,
            )
        )

    return gap_chooser


@dataclass(frozen=True)
class TrainingExample:
    """A position and its training target in ``[0, 1]`` for the mover.

    The target is the eventual outcome or a lambda-return bootstrapped from
    the network's own predictions.
    """

    features: Features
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
    model: ValueNetwork,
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

    Raises:
        ValueError: If ``max_plies`` or ``search_depth`` is not a positive
            integer, ``td_lambda`` is not a finite number in ``[0, 1]``,
            ``win_delay_penalty`` is not in ``[0, 1)``, ``epsilon`` is
            outside ``[0, 1]``, or a supplied gap is not a letter from ``a``
            to ``h``.
    """
    if (
        not isinstance(max_plies, int)
        or isinstance(max_plies, bool)
        or max_plies <= 0
    ):
        raise ValueError("max_plies must be a positive integer")
    _validate_search_depth(search_depth)
    _validate_td_lambda(td_lambda)
    _validate_win_delay_penalty(win_delay_penalty)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0 and 1")
    if rng is None:
        rng = random.Random()
    if white_gap is None or black_gap is None:
        white_gap, black_gap = choose_gaps(
            model,
            rng=rng,
            epsilon=epsilon,
            white_gap=white_gap,
            black_gap=black_gap,
        )
    else:
        white_gap = _gap_options(white_gap)
        black_gap = _gap_options(black_gap)
    state = pr.initial_position(white_gap, black_gap)
    turn_white = True
    recorded: list[tuple[Features, bool]] = []
    played: list[pr.Move] = []
    winner: bool | None = None

    for _ in range(max_plies):
        moves = pr.generate_moves(*state)
        if not moves:
            winner = not turn_white
            break
        recorded.append((position_features(*state), turn_white))
        move = choose_move(
            model,
            *state,
            rng=rng,
            epsilon=epsilon,
            search_depth=search_depth,
            win_delay_penalty=win_delay_penalty,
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


@dataclass
class _Gradients:
    """Mean gradients for one :class:`ValueNetwork` parameter set."""

    hidden_weights: list[list[float]]
    hidden_bias: list[float]
    output_weights: list[float]
    output_bias: float


class _AdamOptimizer:
    """AdamW state for a :class:`ValueNetwork` (used while training).

    Weight decay ``l2`` is decoupled from the adaptive gradient update:
    weights are multiplied by ``1 - learning_rate * l2`` each step, while
    biases are not decayed.
    """

    def __init__(
        self,
        model: ValueNetwork,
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
        self.m_output_w = [0.0] * model.hidden_dim
        self.v_output_w = [0.0] * model.hidden_dim
        self.m_output_b = 0.0
        self.v_output_b = 0.0

    def step(
        self,
        model: ValueNetwork,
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
            or len(self.m_output_w) != model.hidden_dim
            or len(self.v_output_w) != model.hidden_dim
        ):
            raise ValueError(
                "optimizer state does not match model dimensions"
            )
        self.steps += 1
        beta1 = self.beta1
        beta2 = self.beta2
        lr_t = (
            learning_rate
            * math.sqrt(1.0 - beta2**self.steps)
            / (1.0 - beta1**self.steps)
        )
        epsilon = self.epsilon
        decay = 1.0 - learning_rate * l2

        def update(
            value: float,
            grad: float,
            m: float,
            v: float,
            *,
            weight_decay: float = 1.0,
        ) -> tuple[float, float, float]:
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad * grad
            value = value * weight_decay - lr_t * m / (
                math.sqrt(v) + epsilon
            )
            return value, m, v

        model.output_bias, self.m_output_b, self.v_output_b = update(
            model.output_bias,
            grads.output_bias,
            self.m_output_b,
            self.v_output_b,
        )
        grad_output_w = grads.output_weights
        grad_hidden_b = grads.hidden_bias
        grad_hidden_w = grads.hidden_weights
        for j in range(model.hidden_dim):
            (
                model.output_weights[j],
                self.m_output_w[j],
                self.v_output_w[j],
            ) = update(
                model.output_weights[j],
                grad_output_w[j],
                self.m_output_w[j],
                self.v_output_w[j],
                weight_decay=decay,
            )
            (
                model.hidden_bias[j],
                self.m_hidden_b[j],
                self.v_hidden_b[j],
            ) = update(
                model.hidden_bias[j],
                grad_hidden_b[j],
                self.m_hidden_b[j],
                self.v_hidden_b[j],
            )
            row = model.hidden_weights[j]
            grad_row = grad_hidden_w[j]
            m_row = self.m_hidden_w[j]
            v_row = self.v_hidden_w[j]
            for i in range(model.input_dim):
                row[i], m_row[i], v_row[i] = update(
                    row[i],
                    grad_row[i],
                    m_row[i],
                    v_row[i],
                    weight_decay=decay,
                )


def _batch_step(
    model: ValueNetwork,
    batch: Sequence[TrainingExample],
    *,
    learning_rate: float,
    l2: float,
    optimizer: _AdamOptimizer | None = None,
) -> float:
    input_dim = model.input_dim
    hidden_dim = model.hidden_dim
    total_loss = 0.0
    hidden_rows: list[list[float]] = []
    deltas: list[float] = []

    for example in batch:
        hidden, logit = model._forward(example.features)
        probability = _sigmoid(logit)
        clamped = min(max(probability, 1e-12), 1.0 - 1e-12)
        total_loss -= (
            example.outcome * math.log(clamped)
            + (1.0 - example.outcome) * math.log(1.0 - clamped)
        )
        deltas.append(probability - example.outcome)
        hidden_rows.append(hidden)

    count = len(batch)
    features_cols = [
        [example.features[i] for example in batch]
        for i in range(input_dim)
    ]
    grad_output_b = math.fsum(deltas)
    grad_output_w = [0.0] * hidden_dim
    grad_hidden_b = [0.0] * hidden_dim
    grad_hidden_w = [[0.0] * input_dim for _ in range(hidden_dim)]
    for j in range(hidden_dim):
        out_weight = model.output_weights[j]
        grad_w = 0.0
        grad_b = 0.0
        hidden_deltas = [0.0] * count
        for index in range(count):
            activation = hidden_rows[index][j]
            delta = deltas[index]
            grad_w += delta * activation
            hidden_delta = (
                delta * out_weight * (1.0 - activation * activation)
            )
            grad_b += hidden_delta
            hidden_deltas[index] = hidden_delta
        grad_output_w[j] = grad_w
        grad_hidden_b[j] = grad_b
        grad_row = grad_hidden_w[j]
        for i in range(input_dim):
            grad_row[i] = math.sumprod(hidden_deltas, features_cols[i])

    mean = 1.0 / count
    if optimizer is None:
        model.output_bias -= learning_rate * (grad_output_b * mean)
        for j in range(hidden_dim):
            model.output_weights[j] -= learning_rate * (
                grad_output_w[j] * mean + l2 * model.output_weights[j]
            )
            model.hidden_bias[j] -= learning_rate * (
                grad_hidden_b[j] * mean
            )
            row_weights = model.hidden_weights[j]
            row_grad = grad_hidden_w[j]
            model.hidden_weights[j] = [
                weight - learning_rate * (grad * mean + l2 * weight)
                for weight, grad in zip(row_weights, row_grad, strict=True)
            ]
    else:
        optimizer.step(
            model,
            _Gradients(
                hidden_weights=[
                    [grad * mean for grad in row]
                    for row in grad_hidden_w
                ],
                hidden_bias=[grad * mean for grad in grad_hidden_b],
                output_weights=[grad * mean for grad in grad_output_w],
                output_bias=grad_output_b * mean,
            ),
            learning_rate=learning_rate,
            l2=l2,
        )
    return total_loss / count


def fit(
    model: ValueNetwork,
    examples: Sequence[TrainingExample],
    *,
    epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
    rng: random.Random | None = None,
    optimizer: _AdamOptimizer | None = None,
) -> float:
    """Update ``model`` in place on labelled positions; return final loss.

    With ``rng=None``, example shuffling is unseeded.  With
    ``optimizer=None``, plain SGD with L2 weight decay is used; otherwise
    its AdamW state is updated across calls (decoupled weight decay).
    Returns ``0.0`` without updating when ``examples`` is empty.

    Raises:
        ValueError: If ``epochs`` or ``batch_size`` is not positive,
            ``learning_rate`` is not positive and finite, ``l2`` is negative
            or non-finite, an example has the wrong feature width,
            non-finite features, or an outcome that is non-finite or outside
            ``[0, 1]``, or ``optimizer`` state has different dimensions from
            ``model``.
    """
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(l2) or l2 < 0.0:
        raise ValueError("l2 must be non-negative and finite")
    if not examples:
        return 0.0
    for example in examples:
        if (
            len(example.features) != model.input_dim
            or not all(math.isfinite(value) for value in example.features)
        ):
            raise ValueError(
                "training features must be finite and match the model"
            )
        if (
            not math.isfinite(example.outcome)
            or not 0.0 <= example.outcome <= 1.0
        ):
            raise ValueError("training outcomes must be finite and in [0, 1]")
    if rng is None:
        rng = random.Random()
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


def train(
    *,
    generations: int = 20,
    games_per_generation: int = 30,
    epochs: int = 1,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    learning_rate: float = 0.003,
    epsilon_start: float = 0.35,
    epsilon_end: float = 0.10,
    td_lambda: float = 0.9,
    win_delay_penalty: float = DEFAULT_WIN_DELAY_PENALTY,
    batch_size: int = 32,
    l2: float = 1e-4,
    replay_size: int = 20000,
    replay_sample: int = 2000,
    optimizer: str = "adam",
    mirror: bool = True,
    seed: int | None = 42,
    model_path: str | Path | None = None,
    model: ValueNetwork | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 0,
    verbose: bool = False,
) -> tuple[ValueNetwork, list[GenerationStats]]:
    """Train a value network through self-play and return it with history.

    Fresh self-play positions (and their left-right mirrors when ``mirror``
    is true) are appended to a replay buffer capped at ``replay_size``; each
    generation fits on a shuffled sample of at most ``replay_sample`` entries
    from that buffer (bounded by the buffer length) with Adam by default.
    Targets are lambda-returns with ``td_lambda`` (``1.0`` is Monte Carlo;
    ``0.0`` is one-step TD), discounted by ``1 - win_delay_penalty`` per ply
    so faster wins score higher.  The ``epochs`` parameter controls passes
    over the sampled replay batch.  Adam uses decoupled weight decay
    (AdamW); SGD adds ``l2`` to gradients.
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
    if generations <= 0 or games_per_generation <= 0:
        raise ValueError(
            "generations and games_per_generation must be positive"
        )
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if replay_size <= 0 or replay_sample <= 0:
        raise ValueError("replay_size and replay_sample must be positive")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(l2) or l2 < 0.0:
        raise ValueError("l2 must be non-negative and finite")
    if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
        raise ValueError("epsilons must satisfy 0 <= end <= start <= 1")
    _validate_td_lambda(td_lambda)
    _validate_win_delay_penalty(win_delay_penalty)
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be non-negative")
    if checkpoint_dir is not None and checkpoint_every == 0:
        raise ValueError(
            "checkpoint_every must be positive when checkpoint_dir is set"
        )
    if model is not None and model.input_dim != FEATURE_DIM:
        raise ValueError(
            f"model expects {model.input_dim} features, "
            f"expected {FEATURE_DIM}"
        )
    if model is None and hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    checkpoint_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    if model is None:
        model = ValueNetwork.create(
            hidden_dim=hidden_dim, seed=seed
        )
    adam = _AdamOptimizer(model) if optimizer == "adam" else None
    buffer: list[TrainingExample] = []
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
    try:
        for generation in range(generations):
            span = max(1, generations - 1)
            epsilon = epsilon_start + (
                epsilon_end - epsilon_start
            ) * (generation / span)
            epsilon = min(epsilon_start, max(epsilon_end, epsilon))
            examples: list[TrainingExample] = []
            fresh_examples = 0
            white_wins = 0
            black_wins = 0
            draws = 0
            for _ in range(games_per_generation):
                game = self_play_game(
                    model,
                    rng=rng,
                    epsilon=epsilon,
                    td_lambda=td_lambda,
                    win_delay_penalty=win_delay_penalty,
                )
                examples.extend(game.examples)
                fresh_examples += len(game.examples)
                if game.winner is None:
                    draws += 1
                elif game.winner:
                    white_wins += 1
                else:
                    black_wins += 1
            if mirror:
                examples = examples + [
                    TrainingExample(
                        _mirror_features(example.features),
                        example.outcome,
                    )
                    for example in examples
                ]
            buffer.extend(examples)
            if len(buffer) > replay_size:
                del buffer[: len(buffer) - replay_size]
            sample = rng.sample(buffer, min(len(buffer), replay_sample))
            loss = fit(
                model,
                sample,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                l2=l2,
                rng=rng,
                optimizer=adam,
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
                model.save(
                    checkpoint_path
                    / f"model_gen{stats.generation:06d}.json"
                )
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
        if verbose and use_bar and printed_frame:
            print(flush=True)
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
        description="Pawn Race self-play value network"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="train a model through self-play"
    )
    train_parser.add_argument("--generations", type=int, default=20)
    train_parser.add_argument("--games", type=int, default=30)
    train_parser.add_argument("--epochs", type=int, default=1)
    train_parser.add_argument(
        "--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM
    )
    train_parser.add_argument(
        "--learning-rate", type=float, default=0.003
    )
    train_parser.add_argument("--td-lambda", type=float, default=0.9)
    train_parser.add_argument(
        "--win-delay-penalty",
        type=float,
        default=DEFAULT_WIN_DELAY_PENALTY,
    )
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="directory for periodic model checkpoints",
    )
    train_parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help=(
            "save a checkpoint every N generations "
            "(requires --checkpoint-dir)"
        ),
    )
    train_parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH
    )

    play_parser = subparsers.add_parser(
        "play", help="play one protocol game using a saved model"
    )
    play_parser.add_argument("colour", type=str.upper, choices=("W", "B"))
    play_parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for training and protocol play."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        try:
            model, _ = train(
                generations=args.generations,
                games_per_generation=args.games,
                epochs=args.epochs,
                hidden_dim=args.hidden_dim,
                learning_rate=args.learning_rate,
                td_lambda=args.td_lambda,
                win_delay_penalty=args.win_delay_penalty,
                seed=args.seed,
                model_path=args.model,
                checkpoint_dir=args.checkpoint_dir,
                checkpoint_every=args.checkpoint_every,
                verbose=True,
            )
            size = Path(args.model).stat().st_size
        except (OSError, ValueError) as exc:
            print(f"ai: {exc}", file=sys.stderr)
            return 1
        print(f"saved {args.model} ({size} bytes, {model.input_dim} inputs)")
        return 0
    try:
        model = ValueNetwork.load(args.model)
        pr.play_game(
            args.colour,
            sys.stdin,
            sys.stdout,
            chooser=make_chooser(model),
            gap_chooser=make_gap_chooser(model),
        )
    except (OSError, ValueError) as exc:
        print(f"ai: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
