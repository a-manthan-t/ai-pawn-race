"""Verify numerical parity of 1-layer and 2-layer Numba kernels vs pure Python."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for p in (str(_REPO_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import pawnrace as pr
import train
import train_1layer as t1


def sample_positions(n: int = 250, seed: int = 123) -> list[tuple[int, int, int]]:
    rng = random.Random(seed)
    positions: list[tuple[int, int, int]] = []
    # Include all 32 canonical opening positions.
    for wg, bg in ai.CANONICAL_GAP_PAIRS:
        positions.append(pr.initial_position(wg, bg))
    # Play random games to collect middlegames, endgames, captures, EP, etc.
    while len(positions) < n:
        wg = rng.choice(pr.FILES)
        bg = rng.choice(pr.FILES)
        state = pr.initial_position(wg, bg)
        for _ in range(rng.randint(1, 50)):
            moves = pr.generate_moves(*state)
            if not moves:
                break
            move = rng.choice(moves)
            if move[1] & pr.RANK_8:
                break
            state = pr.make_child(*state, move)
            positions.append(state)
            if len(positions) >= n:
                break
    return positions[:n]


def check_features(positions: list[tuple[int, int, int]]) -> None:
    feats = np.empty(77, dtype=np.float64)
    max_diff = 0.0
    for us, them, ep in positions:
        ref = np.asarray(ai.position_features(us, them, ep), dtype=np.float64)
        t1._fill_features_nb(np.uint64(us), np.uint64(them), np.uint64(ep), feats)
        diff = float(np.max(np.abs(feats - ref)))
        if diff > max_diff:
            max_diff = diff
    print(f"[OK] _fill_features_nb vs ai.position_features ({len(positions)} pos): max_diff={max_diff:.3e}")
    assert max_diff < 1e-14, f"feature mismatch: {max_diff}"


def check_1layer_predict(positions: list[tuple[int, int, int]]) -> None:
    model = t1.OneLayerValueNetwork.create(hidden_dim=32, seed=42)
    packed = model._pack_inference()
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    feats = np.empty(77, dtype=np.float64)
    max_nb = 0.0
    max_pk = 0.0
    for us, them, ep in positions:
        ref_f = ai.position_features(us, them, ep)
        ref = model.predict(ref_f)
        pk = model._predict_packed(ref_f, packed)
        t1._fill_features_nb(np.uint64(us), np.uint64(them), np.uint64(ep), feats)
        nb = float(t1._mlp1_predict_buf_nb(feats, W_h, b_h, W_o, b_o))
        max_pk = max(max_pk, abs(pk - ref))
        max_nb = max(max_nb, abs(nb - ref))
    print(
        f"[OK] 1-layer predict ({len(positions)} pos): "
        f"packed max_diff={max_pk:.3e}, numba max_diff={max_nb:.3e}"
    )
    assert max_pk < 1e-14
    assert max_nb < 1e-12


def check_1layer_grad_and_adam(positions: list[tuple[int, int, int]]) -> None:
    rng = random.Random(7)
    batch_pos = positions[:32]
    features = [ai.position_features(*p) for p in batch_pos]
    outcomes = [rng.random() for _ in batch_pos]

    m_py = t1.OneLayerValueNetwork.create(hidden_dim=32, seed=42)
    m_np = t1.OneLayerValueNetwork.from_dict(m_py.to_dict())

    # Pure-Python reference gradient + AdamW step.
    in_dim, h_dim = m_py.input_dim, m_py.hidden_dim
    grad_hw = [[0.0] * in_dim for _ in range(h_dim)]
    grad_hb = [0.0] * h_dim
    grad_ow = [0.0] * h_dim
    grad_ob = 0.0
    total_loss = 0.0
    for feat, y in zip(features, outcomes, strict=True):
        h, logit = m_py.forward(feat)
        p = ai.sigmoid(logit)
        c = min(max(p, 1e-12), 1.0 - 1e-12)
        total_loss -= y * math.log(c) + (1.0 - y) * math.log(1.0 - c)
        delta = p - y
        grad_ob += delta
        for j in range(h_dim):
            grad_ow[j] += delta * h[j]
            d1 = delta * m_py.output_weights[j] * (1.0 - h[j] * h[j])
            grad_hb[j] += d1
            for i in range(in_dim):
                grad_hw[j][i] += d1 * feat[i]
    n = len(batch_pos)
    ref_loss = total_loss / n
    grad_ob /= n
    grad_ow = [g / n for g in grad_ow]
    grad_hb = [g / n for g in grad_hb]
    grad_hw = [[g / n for g in row] for row in grad_hw]

    # Single AdamW step (step=1, beta1=0.9, beta2=0.999, eps=1e-8).
    lr, l2, b1, b2, eps = 0.005, 1e-4, 0.9, 0.999, 1e-8
    lr_t = lr * math.sqrt(1.0 - b2) / (1.0 - b1)
    decay = 1.0 - lr * l2
    m_py.output_bias -= lr_t * ((1.0 - b1) * grad_ob) / (math.sqrt((1.0 - b2) * grad_ob**2) + eps)
    for j in range(h_dim):
        g = grad_ow[j]
        m_py.output_weights[j] = m_py.output_weights[j] * decay - lr_t * ((1.0 - b1) * g) / (math.sqrt((1.0 - b2) * g**2) + eps)
        g = grad_hb[j]
        m_py.hidden_bias[j] -= lr_t * ((1.0 - b1) * g) / (math.sqrt((1.0 - b2) * g**2) + eps)
        for i in range(in_dim):
            g = grad_hw[j][i]
            m_py.hidden_weights[j][i] = m_py.hidden_weights[j][i] * decay - lr_t * ((1.0 - b1) * g) / (math.sqrt((1.0 - b2) * g**2) + eps)

    # NumPy step.
    np_w = [
        np.asarray(m_np.hidden_weights, dtype=np.float64),
        np.asarray(m_np.hidden_bias, dtype=np.float64),
        np.asarray(m_np.output_weights, dtype=np.float64),
        [float(m_np.output_bias)],
    ]
    np_opt = [
        np.zeros((h_dim, in_dim), dtype=np.float64),
        np.zeros((h_dim, in_dim), dtype=np.float64),
        np.zeros(h_dim, dtype=np.float64),
        np.zeros(h_dim, dtype=np.float64),
        np.zeros(h_dim, dtype=np.float64),
        np.zeros(h_dim, dtype=np.float64),
        [0.0],
        [0.0],
    ]
    np_loss, steps = t1._fit_numpy_arrays_1l(
        np.asarray(features, dtype=np.float64),
        np.asarray(outcomes, dtype=np.float64),
        np_w,
        np_opt,
        epochs=1,
        batch_size=32,
        learning_rate=lr,
        l2=l2,
        rng=random.Random(0),
        steps=0,
    )
    assert steps == 1
    diff_loss = abs(np_loss - ref_loss)
    diff_hw = float(np.max(np.abs(np_w[0] - np.asarray(m_py.hidden_weights))))
    diff_hb = float(np.max(np.abs(np_w[1] - np.asarray(m_py.hidden_bias))))
    diff_ow = float(np.max(np.abs(np_w[2] - np.asarray(m_py.output_weights))))
    diff_ob = abs(np_w[3][0] - m_py.output_bias)
    print(
        f"[OK] 1-layer grad+AdamW: loss_diff={diff_loss:.3e}, "
        f"W_h={diff_hw:.3e}, b_h={diff_hb:.3e}, W_o={diff_ow:.3e}, b_o={diff_ob:.3e}"
    )
    assert max(diff_loss, diff_hw, diff_hb, diff_ow, diff_ob) < 1e-13


def _py_search_1l(model, us, them, ep, depth, alpha, beta):
    if us == 0:
        return 0.0
    ep = ai._canonical_ep(us, them, ep)
    if them == 0 and not pr.has_legal_move(us, them, ep):
        return 0.0
    if beta <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return 1.0
    if them == 0 or ai._has_immediate_win(us, them):
        return 1.0
    if ai._unstoppable_win_plies(us, them):
        return 1.0
    if depth <= 0:
        if not pr.has_legal_move(us, them, ep):
            return 0.0
        raw = model.predict(ai.position_features(us, them, ep))
        return min(max(raw, 1e-12), math.nextafter(1.0, 0.0))
    moves = ai._gen_ordered(us, them, ep)
    if not moves:
        return 0.0
    best = 0.0
    for move in moves:
        if move[1] & pr.RANK_8:
            val = 1.0
        else:
            c = pr.make_child(us, them, ep, move)
            opp = _py_search_1l(model, *c, depth - 1, 1.0 - beta, 1.0 - alpha)
            if opp == 0.0 and not pr.has_legal_move(*c):
                val = 1.0
            else:
                val = min(1.0 - opp, math.nextafter(1.0, 0.0))
        if val > best:
            best = val
        if val > alpha:
            alpha = val
        if alpha >= beta or best >= 1.0:
            break
    return best


def check_search_parity(positions: list[tuple[int, int, int]]) -> None:
    test_pos = positions[:24]
    # 1-layer search parity
    m1 = t1.OneLayerValueNetwork.create(hidden_dim=32, seed=42)
    W_h = np.asarray(m1.hidden_weights, dtype=np.float64)
    b_h = np.asarray(m1.hidden_bias, dtype=np.float64)
    W_o = np.asarray(m1.output_weights, dtype=np.float64)
    b_o = float(m1.output_bias)
    tk, tf, tv, tm = train._alloc_tt_pool(1, 1 << 16)
    max_1l = 0.0
    for depth in (1, 3):
        tk[0].fill(0)
        for us, them, ep in test_pos:
            ref = _py_search_1l(m1, us, them, ep, depth, 0.0, 1.0)
            nb = float(
                t1._search_value_1l_nb(
                    np.uint64(us), np.uint64(them), np.uint64(ep),
                    depth, 0.0, 1.0, 1.0,
                    W_h, b_h, W_o, b_o,
                    tk[0], tf[0], tv[0], tm[0],
                )
            )
            max_1l = max(max_1l, abs(nb - ref))
    print(f"[OK] 1-layer search parity (d1, d3, {len(test_pos)} pos): max_diff={max_1l:.3e}")
    assert max_1l < 1e-12, f"1-layer search mismatch: {max_1l}"

    # 2-layer search parity vs ai._search_value
    m2 = ai.ValueNetwork.load(_REPO_ROOT / "ai_model.json")
    prep = train._prepare_model(m2)
    max_2l = 0.0
    for depth in (1, 3):
        tk[0].fill(0)
        for us, them, ep in test_pos:
            ref = ai._search_value(m2, us, them, ep, depth, 0.0, 1.0, discount=1.0)
            nb = float(
                train._search_value_nb(
                    np.uint64(us), np.uint64(them), np.uint64(ep),
                    depth, 0.0, 1.0, 1.0,
                    *prep,
                    tk[0], tf[0], tv[0], tm[0],
                )
            )
            max_2l = max(max_2l, abs(nb - ref))
    print(f"[OK] 2-layer search parity vs ai._search_value (d1, d3, {len(test_pos)} pos): max_diff={max_2l:.3e}")
    assert max_2l < 1e-12, f"2-layer search mismatch: {max_2l}"


def main() -> int:
    positions = sample_positions(300)
    check_features(positions)
    check_1layer_predict(positions)
    check_1layer_grad_and_adam(positions)
    check_search_parity(positions)
    print("ALL PARITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
