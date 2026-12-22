"""One-hidden-layer (84->32->1) Pawn Race value network and fast trainer.

Reuses the bitboard, feature extraction, move generation, and transposition
table helpers from :mod:`train` while adapting the MLP forward/backward passes,
AdamW optimizer, and Numba search/self-play kernels for a single hidden layer.

This module lives solely inside ``research-findings/scale_2k/`` and never
modifies any project source file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange

# Ensure project root is importable when running as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import ai
import pawnrace as pr
import train

MODEL_VERSION_1LAYER = 2
_FEATURE_DIM = ai.FEATURE_DIM
_TT_SIZE = train._TT_SIZE  # 1 << 19
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_MIRROR_IDX = train._MIRROR_IDX

# Reuse validated Numba helpers from train.py.
_msb64 = train._msb64
_has_legal_move_nb = train._has_legal_move_nb
_fill_features_nb = train._fill_features_nb
_splitmix64 = train._splitmix64
_rand_float = train._rand_float
_tt_key_nb = train._tt_key_nb
_encode_move_nb = train._encode_move_nb
_gen_moves_nb = train._gen_moves_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_canonical_ep_nb = train._canonical_ep_nb
_has_immediate_win_nb = train._has_immediate_win_nb
_unstoppable_win_plies_nb = train._unstoppable_win_plies_nb
_child_window_nb = train._child_window_nb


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
        input_dim: int = ai.FEATURE_DIM,
        hidden_dim: int = ai.DEFAULT_HIDDEN_DIM,
        seed: int | None = None,
    ) -> OneLayerValueNetwork:
        """Create a Xavier-initialised 1-hidden-layer network."""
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
        if (
            any(
                not math.isfinite(w)
                for row in self.hidden_weights
                for w in row
            )
            or any(
                not math.isfinite(v)
                for v in (
                    *self.hidden_bias,
                    *self.output_weights,
                    self.output_bias,
                )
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

    def forward(self, features: Sequence[float]) -> tuple[list[float], float]:
        """Return hidden activations and output logit."""
        hidden = [
            math.tanh(bias + math.sumprod(row, features))
            for row, bias in zip(
                self.hidden_weights, self.hidden_bias, strict=True
            )
        ]
        logit = self.output_bias + math.sumprod(self.output_weights, hidden)
        return hidden, logit

    def predict(self, features: Sequence[float]) -> float:
        """Return estimated side-to-move win probability."""
        if len(features) != self.input_dim:
            raise ValueError(
                f"expected {self.input_dim} features, got {len(features)}"
            )
        _, logit = self.forward(features)
        return ai.sigmoid(logit)

    def to_dict(self) -> dict[str, object]:
        """Serialise model weights with version=2 and layers=1."""
        return {
            "version": MODEL_VERSION_1LAYER,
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
        """Load a 1-hidden-layer network from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("model data must contain a JSON object")
        version = int(data["version"])
        if version != MODEL_VERSION_1LAYER or data.get("layers", 1) != 1:
            raise ValueError(f"unsupported 1-layer model version: {version}")
        model = cls(
            input_dim=int(data["input_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            hidden_weights=[
                [float(x) for x in row] for row in data["hidden_weights"]
            ],
            hidden_bias=[float(x) for x in data["hidden_bias"]],
            output_weights=[float(x) for x in data["output_weights"]],
            output_bias=float(data["output_bias"]),
        )
        model._validate()
        return model

    def save(self, path: str | Path) -> None:
        """Atomically write compact JSON weights to ``path``."""
        self._validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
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
        """Load a 1-hidden-layer model from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls.from_dict(data)
        if model.input_dim != ai.FEATURE_DIM:
            raise ValueError(
                f"model expects {model.input_dim} features, "
                f"expected {ai.FEATURE_DIM}"
            )
        return model


@njit(fastmath=True, cache=True)
def _mlp1_predict_buf_nb(feats, W_h, b_h, W_o, b_o):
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


# Omit cache=True on recursive Numba functions and their callers (Numba 0.68.1).
@njit
def _search_fast_1l_nb(
    us,
    them,
    ep,
    depth,
    alpha,
    beta,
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
    stack_idx,
    scratch_feats,
):
    if us == _U64_0:
        return 0.0
    ep = _canonical_ep_nb(ep, us)
    if them == _U64_0 and not _has_legal_move_nb(us, them, ep):
        return 0.0
    if beta <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return 1.0
    if them == _U64_0 or _has_immediate_win_nb(us, them):
        return 1.0
    alpha_orig = alpha
    beta_orig = beta
    storable = (
        alpha_orig >= 0.0 and beta_orig <= 1.0 and alpha_orig < beta_orig
    )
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
        raw = _mlp1_predict_buf_nb(scratch_feats, W_h, b_h, W_o, b_o)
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
        target_from = _U64_1 << _U64(code & 63)
        target_to = _U64_1 << _U64((code >> 6) & 63)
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
                opponent = _search_fast_1l_nb(
                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                    W_h, b_h, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves,
                    moves_stack, stack_idx + 1, scratch_feats,
                )
                if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                    value = 1.0
                elif is_undisc:
                    value = 1.0 - opponent
                else:
                    value = half_gap + discount * (1.0 - opponent)
                first = False
            else:
                edge = alpha + 1e-12
                if edge > 1.0:
                    edge = 1.0
                if edge <= alpha:
                    low, high = _child_window_nb(alpha, beta, discount)
                    opponent = _search_fast_1l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, stack_idx + 1, scratch_feats,
                    )
                    if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                        value = 1.0
                    elif is_undisc:
                        value = 1.0 - opponent
                    else:
                        value = half_gap + discount * (1.0 - opponent)
                else:
                    low, high = _child_window_nb(alpha, edge, discount)
                    opponent = _search_fast_1l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, stack_idx + 1, scratch_feats,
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
                            opponent = _search_fast_1l_nb(
                                c_us, c_them, c_ep, depth - 1, low, high, discount,
                                W_h, b_h, W_o, b_o,
                                tt_keys, tt_flags, tt_values, tt_moves,
                                moves_stack, stack_idx + 1, scratch_feats,
                            )
                            if opponent == 0.0 and not _has_legal_move_nb(c_us, c_them, c_ep):
                                value = 1.0
                            elif is_undisc:
                                value = 1.0 - opponent
                            else:
                                value = half_gap + discount * (1.0 - opponent)
            if value > _NEXTAFTER_1:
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
        tt_moves[tt_index] = _encode_move_nb(best_from, best_to, best_flags)
    return best


@njit
def _search_value_1l_nb(
    us,
    them,
    ep,
    depth,
    alpha,
    beta,
    discount,
    W_h,
    b_h,
    W_o,
    b_o,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
):
    stack_depth = depth + 2 if depth > 0 else 2
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    scratch_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
    return _search_fast_1l_nb(
        us, them, ep, depth, alpha, beta, discount,
        W_h, b_h, W_o, b_o,
        tt_keys, tt_flags, tt_values, tt_moves,
        moves_stack, 0, scratch_feats,
    )


@njit
def _simulate_one_1l(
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
    W_o,
    b_o,
    features_out,
    outcomes_out,
    game_index,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
):
    white = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_file))
    black = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_file))
    us = white
    them = black
    ep = _U64_0
    turn_white = True
    winner_code = -1
    last_turn_white = True
    count = 0
    moves_buf = np.empty((64, 3), dtype=np.uint64)
    best_idx = np.empty(64, dtype=np.int64)
    move_scores = np.empty(64, dtype=np.float64)
    state_values = np.empty(max_plies, dtype=np.float64)
    tmp_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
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
        _fill_features_nb(us, them, ep, features_out[game_index, ply])
        state_values[ply] = _mlp1_predict_buf_nb(
            features_out[game_index, ply], W_h, b_h, W_o, b_o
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
                        value = _mlp1_predict_buf_nb(
                            tmp_feats, W_h, b_h, W_o, b_o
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
                    opponent = _search_fast_1l_nb(
                        c_us, c_them, c_ep, search_depth - 1, low, high,
                        discount, W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, 0, tmp_feats,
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
                    else max(
                        min(0.015, temperature), temperature * 0.4
                    )
                )
                total_w = 0.0
                for k in range(num_moves):
                    w = math.exp(
                        (move_scores[k] - best_score) / eff_tau
                    )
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
        if to_bit & _RANK_8:
            winner_code = 1 if turn_white else 0
            break
        us, them, ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
        if not _has_legal_move_nb(us, them, ep):
            winner_code = 1 if turn_white else 0
            break
        turn_white = not turn_white

    if count > 0:
        if winner_code < 0:
            final_outcome = 0.5
        else:
            winner_white = winner_code == 1
            final_outcome = 1.0 if last_turn_white == winner_white else 0.0
        returns = np.empty(count, dtype=np.float64)
        returns[count - 1] = 2.0 * final_outcome - 1.0
        for idx in range(count - 2, -1, -1):
            next_q = 2.0 * state_values[idx + 1] - 1.0
            returns[idx] = -discount * (
                (1.0 - td_lambda) * next_q + td_lambda * returns[idx + 1]
            )
        for idx in range(count):
            outcomes_out[game_index, idx] = 0.5 * (1.0 + returns[idx])
    return count, winner_code


@njit(parallel=True)
def _simulate_games_parallel_1l(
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
    W_o,
    b_o,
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
            count, winner_code = _simulate_one_1l(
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
                W_o,
                b_o,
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


def _fit_numpy_arrays_1l(
    features: np.ndarray,
    outcomes: np.ndarray,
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
    """Perform SGD or AdamW updates for a 1-hidden-layer MLP."""
    W_h, b_h, W_o, b_o_box = weights
    b_o = float(b_o_box[0])
    if opt_arrays is not None:
        m_hw, v_hw, m_hb, v_hb, m_ow, v_ow, m_ob_box, v_ob_box = opt_arrays
        m_ob = float(m_ob_box[0])
        v_ob = float(v_ob_box[0])
    order = list(range(len(features)))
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
            batch_features = features[indices]
            batch_outcomes = outcomes[indices]
            hidden = np.tanh(batch_features @ W_h.T + b_h)
            logits = hidden @ W_o + b_o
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
            grad_ow = (delta @ hidden) * mean
            grad_ob = float(np.sum(delta)) * mean
            d1 = (delta[:, None] * W_o[None, :]) * (1.0 - hidden * hidden)
            grad_hb = np.sum(d1, axis=0) * mean
            grad_hw = (d1.T @ batch_features) * mean
            if opt_arrays is None:
                W_o -= learning_rate * (grad_ow + l2 * W_o)
                b_o -= learning_rate * grad_ob
                W_h -= learning_rate * (grad_hw + l2 * W_h)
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
    b_o_box[0] = b_o
    if opt_arrays is not None:
        m_ob_box[0] = m_ob
        v_ob_box[0] = v_ob
    return final_loss, steps


def train_1layer(
    *,
    generations: int = 2000,
    games_per_generation: int = 40,
    epochs: int = 1,
    hidden_dim: int = 32,
    learning_rate: float = 0.005,
    lr_end: float | None = 0.0003,
    epsilon_start: float = 0.35,
    epsilon_end: float = 0.05,
    exploration: str = "epsilon",
    temperature_start: float = 0.10,
    temperature_end: float = 0.015,
    ema_decay: float | None = None,
    td_lambda: float = 0.9,
    win_delay_penalty: float = 0.0,
    search_depth: int = 1,
    max_plies: int = 200,
    round_robin_gaps: bool = True,
    batch_size: int = 32,
    l2: float = 1e-4,
    replay_size: int = 20000,
    replay_sample: int = 2000,
    optimizer: str = "adam",
    mirror: bool = True,
    seed: int = 42,
    model: OneLayerValueNetwork | None = None,
    model_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 500,
    log_every: int = 100,
) -> tuple[OneLayerValueNetwork, list[dict[str, object]]]:
    """Train a 1-hidden-layer value network with Numba self-play."""
    if generations <= 0:
        raise ValueError("generations must be a positive integer")
    if games_per_generation <= 0:
        raise ValueError("games_per_generation must be a positive integer")
    if replay_size <= 0 or replay_sample <= 0:
        raise ValueError("replay sizes must be positive")
    if search_depth <= 0:
        raise ValueError("search_depth must be a positive integer")
    if optimizer not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")
    if exploration not in ("epsilon", "softmax"):
        raise ValueError("exploration must be 'epsilon' or 'softmax'")
    if (
        temperature_end <= 0.0
        or temperature_end > temperature_start
        or temperature_start <= 0.0
    ):
        raise ValueError("temperatures must satisfy 0 < end <= start")
    if not (0.0 <= win_delay_penalty < 1.0):
        raise ValueError("win_delay_penalty must be in [0, 1)")
    if ema_decay is not None and not (0.0 < ema_decay < 1.0):
        raise ValueError("ema_decay must be in (0, 1)")
    checkpoint_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    if model is None:
        model = OneLayerValueNetwork.create(hidden_dim=hidden_dim, seed=seed)
    elif model.input_dim != ai.FEATURE_DIM:
        raise ValueError(
            f"model expects {model.input_dim} features, "
            f"expected {ai.FEATURE_DIM}"
        )
    hidden_dim = model.hidden_dim
    n_threads = (
        min(int(get_num_threads()), games_per_generation)
        if games_per_generation > 1
        else 1
    )
    tt_size = _TT_SIZE if search_depth > 1 else 1
    tt_pool = train._alloc_tt_pool(n_threads, tt_size)

    np_buf_feats = np.empty((replay_size, ai.FEATURE_DIM), dtype=np.float64)
    np_buf_out = np.empty(replay_size, dtype=np.float64)
    np_buf_len = 0
    np_buf_pos = 0
    np_weights: list[object] = [
        np.asarray(model.hidden_weights, dtype=np.float64),
        np.asarray(model.hidden_bias, dtype=np.float64),
        np.asarray(model.output_weights, dtype=np.float64),
        [float(model.output_bias)],
    ]
    np_opt: list[object] | None = None
    if optimizer == "adam":
        np_opt = [
            np.zeros((hidden_dim, ai.FEATURE_DIM), dtype=np.float64),
            np.zeros((hidden_dim, ai.FEATURE_DIM), dtype=np.float64),
            np.zeros(hidden_dim, dtype=np.float64),
            np.zeros(hidden_dim, dtype=np.float64),
            np.zeros(hidden_dim, dtype=np.float64),
            np.zeros(hidden_dim, dtype=np.float64),
            [0.0],
            [0.0],
        ]
    np_steps = 0
    ema_weights: list[object] | None = None
    alloc_plies = min(max_plies, train.MAX_GAME_PLIES)
    features_out = np.empty(
        (games_per_generation, alloc_plies, ai.FEATURE_DIM), dtype=np.float64
    )
    outcomes_out = np.empty(
        (games_per_generation, alloc_plies), dtype=np.float64
    )
    counts = np.empty(games_per_generation, dtype=np.int64)
    winners = np.empty(games_per_generation, dtype=np.int8)
    discount = 1.0 - win_delay_penalty
    history: list[dict[str, object]] = []
    start_time = time.monotonic()

    print(
        f"Starting 1-layer training: gens={generations}, "
        f"games/gen={games_per_generation}, depth={search_depth}, "
        f"hidden={hidden_dim}, threads={n_threads}, tt_size={tt_size}",
        flush=True,
    )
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
        white_files: list[int] = []
        black_files: list[int] = []
        seeds: list[int] = []
        pairs = ai.CANONICAL_GAP_PAIRS
        files = pr.FILES
        for game_idx in range(games_per_generation):
            if round_robin_gaps:
                wg, bg = pairs[
                    (generation * games_per_generation + game_idx) % len(pairs)
                ]
                if rng.random() < 0.5:
                    wg = files[7 - files.index(wg)]
                    bg = files[7 - files.index(bg)]
            else:
                wg = files[rng.randrange(8)]
                bg = files[rng.randrange(8)]
            white_files.append(files.index(wg))
            black_files.append(files.index(bg))
            seeds.append(int(rng.getrandbits(64)))

        if search_depth > 1:
            tt_pool[0].fill(0)

        _simulate_games_parallel_1l(
            np.asarray(seeds, dtype=np.uint64),
            np.asarray(white_files, dtype=np.int64),
            np.asarray(black_files, dtype=np.int64),
            float(epsilon),
            float(cur_temp),
            float(td_lambda),
            float(discount),
            int(search_depth),
            int(alloc_plies),
            np_weights[0],
            np_weights[1],
            np_weights[2],
            float(np_weights[3][0]),
            features_out,
            outcomes_out,
            counts,
            winners,
            *tt_pool,
        )

        fresh_examples = 0
        white_wins = 0
        black_wins = 0
        draws = 0
        for game_index in range(games_per_generation):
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
            loss, np_steps = _fit_numpy_arrays_1l(
                np_buf_feats[idxs],
                np_buf_out[idxs],
                np_weights,
                np_opt,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=cur_lr,
                l2=l2,
                rng=rng,
                steps=np_steps,
            )
        if ema_decay is not None:
            alpha_e = 1.0 - ema_decay
            if ema_weights is None:
                ema_weights = [
                    np_weights[0].copy(),
                    np_weights[1].copy(),
                    np_weights[2].copy(),
                    float(np_weights[3][0]),
                ]
            else:
                for idx_w in range(3):
                    ema_weights[idx_w] *= ema_decay
                    ema_weights[idx_w] += alpha_e * np_weights[idx_w]
                ema_weights[3] = (
                    ema_decay * float(ema_weights[3])
                    + alpha_e * float(np_weights[3][0])
                )

        gen_num = generation + 1
        rec = {
            "generation": gen_num,
            "games": games_per_generation,
            "examples": fresh_examples,
            "loss": loss,
            "epsilon": epsilon,
            "temperature": cur_temp,
            "lr": cur_lr,
            "white_wins": white_wins,
            "black_wins": black_wins,
            "draws": draws,
        }
        history.append(rec)

        if (
            checkpoint_path is not None
            and checkpoint_every > 0
            and gen_num % checkpoint_every == 0
        ):
            if ema_weights is not None:
                model.hidden_weights = ema_weights[0].tolist()
                model.hidden_bias = ema_weights[1].tolist()
                model.output_weights = ema_weights[2].tolist()
                model.output_bias = float(ema_weights[3])
            else:
                model.hidden_weights = np_weights[0].tolist()
                model.hidden_bias = np_weights[1].tolist()
                model.output_weights = np_weights[2].tolist()
                model.output_bias = float(np_weights[3][0])
            ckpt_target = checkpoint_path / f"model_gen{gen_num:06d}.json"
            model.save(ckpt_target)

        if log_every > 0 and (gen_num == 1 or gen_num % log_every == 0 or gen_num == generations):
            elapsed = time.monotonic() - start_time
            eta = elapsed / gen_num * (generations - gen_num)
            print(
                f"gen {gen_num:4d}/{generations}: examples={fresh_examples:4d} "
                f"loss={loss:.4f} W/B/D={white_wins:2d}/{black_wins:2d}/{draws} "
                f"eps={epsilon:.3f} temp={cur_temp:.3f} lr={cur_lr:.5f} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    if ema_weights is not None:
        model.hidden_weights = ema_weights[0].tolist()
        model.hidden_bias = ema_weights[1].tolist()
        model.output_weights = ema_weights[2].tolist()
        model.output_bias = float(ema_weights[3])
    else:
        model.hidden_weights = np_weights[0].tolist()
        model.hidden_bias = np_weights[1].tolist()
        model.output_weights = np_weights[2].tolist()
        model.output_bias = float(np_weights[3][0])
    if model_path is not None:
        model.save(model_path)
    return model, history


def main() -> int:
    """Command-line entry point for 1-layer Numba training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=2000)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--search-depth", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--lr-end", type=float, default=0.0003)
    parser.add_argument("--epsilon-start", type=float, default=0.35)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument(
        "--exploration", choices=("epsilon", "softmax"), default="epsilon"
    )
    parser.add_argument("--temperature-start", type=float, default=0.10)
    parser.add_argument("--temperature-end", type=float, default=0.015)
    parser.add_argument("--ema-decay", type=float, default=None)
    parser.add_argument("--replay-size", type=int, default=20000)
    parser.add_argument("--replay-sample", type=int, default=2000)
    parser.add_argument("--win-delay-penalty", type=float, default=0.0)
    parser.add_argument("--init-model", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    model_path = run_dir / "model.json"

    init_model = (
        OneLayerValueNetwork.load(args.init_model)
        if args.init_model is not None
        else None
    )
    t0 = time.monotonic()
    model, history = train_1layer(
        generations=args.generations,
        games_per_generation=args.games,
        epochs=1,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        lr_end=args.lr_end,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        exploration=args.exploration,
        temperature_start=args.temperature_start,
        temperature_end=args.temperature_end,
        ema_decay=args.ema_decay,
        td_lambda=0.9,
        win_delay_penalty=args.win_delay_penalty,
        search_depth=args.search_depth,
        round_robin_gaps=True,
        batch_size=32,
        l2=1e-4,
        replay_size=args.replay_size,
        replay_sample=args.replay_sample,
        optimizer="adam",
        mirror=True,
        seed=args.seed,
        model=init_model,
        model_path=model_path,
        checkpoint_dir=ckpt_dir,
        checkpoint_every=args.checkpoint_every,
        log_every=args.log_every,
    )
    wall = time.monotonic() - t0
    total_examples = sum(int(h["examples"]) for h in history)
    total_games = sum(int(h["games"]) for h in history)
    total_w = sum(int(h["white_wins"]) for h in history)
    total_b = sum(int(h["black_wins"]) for h in history)
    total_d = sum(int(h["draws"]) for h in history)
    last_50_loss = sum(float(h["loss"]) for h in history[-50:]) / min(50, len(history))

    summary = {
        "run_name": args.run_name,
        "arch": f"1layer_{_FEATURE_DIM}_{model.hidden_dim}_1",
        "search_depth": args.search_depth,
        "generations": args.generations,
        "games_per_generation": args.games,
        "total_games": total_games,
        "total_examples_fresh": total_examples,
        "total_examples_with_mirror": total_examples * 2,
        "wall_seconds": wall,
        "final_loss": float(history[-1]["loss"]),
        "last_50_mean_loss": last_50_loss,
        "white_wins": total_w,
        "black_wins": total_b,
        "draws": total_d,
        "numba_threads": int(get_num_threads()),
        "learning_rate": args.learning_rate,
        "lr_end": args.lr_end,
        "epsilon_start": args.epsilon_start,
        "epsilon_end": args.epsilon_end,
        "exploration": args.exploration,
        "temperature_start": args.temperature_start,
        "temperature_end": args.temperature_end,
        "ema_decay": args.ema_decay,
        "replay_size": args.replay_size,
        "replay_sample": args.replay_sample,
        "win_delay_penalty": args.win_delay_penalty,
        "init_model": str(args.init_model) if args.init_model else None,
        "model_path": str(model_path),
        "checkpoints_dir": str(ckpt_dir),
        "checkpoints": sorted(str(p) for p in ckpt_dir.glob("model_gen*.json")),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (run_dir / "history.json").write_text(
        json.dumps(history, separators=(",", ":")), encoding="utf-8"
    )
    print(f"DONE {args.run_name}: wall={wall:.2f}s final_loss={summary['final_loss']:.4f} total_examples={total_examples}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
