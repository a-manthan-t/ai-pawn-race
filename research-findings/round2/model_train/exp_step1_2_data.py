"""Steps 1 & 2: Stalemate/draw rule audit, dataset generation, and error analysis.

Writes outputs solely under research-findings/round2/model_train/.
Does NOT modify any project source file.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUT_DIR / "numba_cache"))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from numba import njit, prange

import ai
import pawnrace as pr
import train

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_FEATURE_DIM = ai.FEATURE_DIM
_TT_SIZE = 1 << 18

_has_legal_move_nb = train._has_legal_move_nb
_fill_features_nb = train._fill_features_nb
_splitmix64 = train._splitmix64
_rand_float = train._rand_float
_tt_key_nb = train._tt_key_nb
_encode_move_nb = train._encode_move_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_canonical_ep_nb = train._canonical_ep_nb
_has_immediate_win_nb = train._has_immediate_win_nb
_unstoppable_win_plies_nb = train._unstoppable_win_plies_nb
_child_window_nb = train._child_window_nb


@njit(fastmath=True, cache=True)
def _mlp1_tanh_nb(feats, W_h, b_h, W_o, b_o):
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


@njit
def _search_1l_nb(
    us,
    them,
    ep,
    depth,
    alpha,
    beta,
    discount,
    draw_val,  # 0.5 for NEW rule, 0.0 for OLD rule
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
        return draw_val
    ep = _canonical_ep_nb(ep, us)
    if not _has_legal_move_nb(us, them, ep):
        return draw_val
    if beta <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return 1.0
    if them == _U64_0:
        if _has_immediate_win_nb(us, them):
            return 1.0
        # Under new rule, them==0 is NOT an instant win unless we can promote.
        if draw_val == 0.0:
            return 1.0
        return draw_val
    if _has_immediate_win_nb(us, them):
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
        _fill_features_nb(us, them, ep, scratch_feats)
        raw = _mlp1_tanh_nb(scratch_feats, W_h, b_h, W_o, b_o)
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
        return draw_val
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
            if not _has_legal_move_nb(c_us, c_them, c_ep):
                value = 0.5 if draw_val == 0.5 else 1.0
            elif first:
                low, high = _child_window_nb(alpha, beta, discount)
                opponent = _search_1l_nb(
                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                    draw_val, W_h, b_h, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves,
                    moves_stack, stack_idx + 1, scratch_feats,
                )
                value = (
                    1.0 - opponent
                    if is_undisc
                    else half_gap + discount * (1.0 - opponent)
                )
                first = False
            else:
                edge = alpha + 1e-12
                if edge > 1.0:
                    edge = 1.0
                low, high = _child_window_nb(alpha, edge, discount)
                opponent = _search_1l_nb(
                    c_us, c_them, c_ep, depth - 1, low, high, discount,
                    draw_val, W_h, b_h, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves,
                    moves_stack, stack_idx + 1, scratch_feats,
                )
                value = (
                    1.0 - opponent
                    if is_undisc
                    else half_gap + discount * (1.0 - opponent)
                )
                if alpha < value < beta:
                    low, high = _child_window_nb(alpha, beta, discount)
                    opponent = _search_1l_nb(
                        c_us, c_them, c_ep, depth - 1, low, high, discount,
                        draw_val, W_h, b_h, W_o, b_o,
                        tt_keys, tt_flags, tt_values, tt_moves,
                        moves_stack, stack_idx + 1, scratch_feats,
                    )
                    value = (
                        1.0 - opponent
                        if is_undisc
                        else half_gap + discount * (1.0 - opponent)
                    )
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
def _play_batch(
    seeds,
    white_files,
    black_files,
    search_depth,
    temperature,
    temp_plies,
    draw_val,
    max_plies,
    W_h,
    b_h,
    W_o,
    b_o,
    out_us,
    out_them,
    out_ep,
    out_feats,
    out_dval,
    out_netval,
    out_counts,
    out_winners,
    out_end_reason,  # 0=promo, 1=stalemate, 2=no_pawns, 3=max_plies
):
    n_games = seeds.shape[0]
    tt_keys = np.zeros(_TT_SIZE, dtype=np.uint64)
    tt_flags = np.zeros(_TT_SIZE, dtype=np.int8)
    tt_values = np.zeros(_TT_SIZE, dtype=np.float64)
    tt_moves = np.full(_TT_SIZE, -1, dtype=np.int32)
    moves_buf = np.empty((64, 3), dtype=np.uint64)
    move_scores = np.empty(64, dtype=np.float64)
    best_idx = np.empty(64, dtype=np.int64)
    tmp_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
    moves_stack = np.empty((search_depth + 4, 64, 3), dtype=np.uint64)
    discount = 1.0

    for g in range(n_games):
        if g % 64 == 0:
            tt_keys.fill(_U64_0)
        seed = seeds[g]
        wf = white_files[g]
        bf = black_files[g]
        white = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + wf))
        black = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + bf))
        us = white
        them = black
        ep = _U64_0
        turn_white = True
        winner_code = -1  # -1=draw, 1=white, 0=black
        reason = 3
        count = 0

        for ply in range(max_plies):
            if us == _U64_0:
                reason = 2
                winner_code = -1 if draw_val == 0.5 else (0 if turn_white else 1)
                break
            num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
            if num_moves == 0:
                reason = 1
                winner_code = -1 if draw_val == 0.5 else (0 if turn_white else 1)
                break
            ep_c = _canonical_ep_nb(ep, us)
            out_us[g, ply] = us
            out_them[g, ply] = them
            out_ep[g, ply] = ep_c
            _fill_features_nb(us, them, ep_c, out_feats[g, ply])
            nv = _mlp1_tanh_nb(out_feats[g, ply], W_h, b_h, W_o, b_o)
            out_netval[g, ply] = nv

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
                else:
                    c_us, c_them, c_ep = _apply_move_nb(
                        us, them, ep_c, from_bit, to_bit, flags
                    )
                    if not _has_legal_move_nb(c_us, c_them, c_ep):
                        score = 0.5 if draw_val == 0.5 else 1.0
                    else:
                        opp = _search_1l_nb(
                            c_us, c_them, c_ep, search_depth - 1, 0.0, 1.0,
                            discount, draw_val, W_h, b_h, W_o, b_o,
                            tt_keys, tt_flags, tt_values, tt_moves,
                            moves_stack, 0, tmp_feats,
                        )
                        score = 1.0 - opp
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
            out_dval[g, ply] = best_score
            count = ply + 1

            if temperature > 0.0 and ply < temp_plies and not promo_found and best_score < 1.0:
                total_w = 0.0
                for k in range(num_moves):
                    w = math.exp((move_scores[k] - best_score) / temperature)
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
                reason = 0
                break
            us, them, ep = _apply_move_nb(us, them, ep_c, from_bit, to_bit, flags)
            if not _has_legal_move_nb(us, them, ep):
                reason = 2 if us == _U64_0 else 1
                winner_code = -1 if draw_val == 0.5 else (1 if turn_white else 0)
                break
            turn_white = not turn_white

        out_counts[g] = count
        out_winners[g] = winner_code
        out_end_reason[g] = reason


@njit(parallel=True)
def _label_depth_parallel(
    us_arr,
    them_arr,
    ep_arr,
    depth,
    draw_val,
    W_h,
    b_h,
    W_o,
    b_o,
    out_vals,
    n_threads,
):
    n = us_arr.shape[0]
    for tid in prange(n_threads):
        tt_keys = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_flags = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves = np.full(_TT_SIZE, -1, dtype=np.int32)
        moves_stack = np.empty((depth + 4, 64, 3), dtype=np.uint64)
        tmp_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
        for i in range(tid, n, n_threads):
            if (i // n_threads) % 128 == 0:
                tt_keys.fill(_U64_0)
            out_vals[i] = _search_1l_nb(
                us_arr[i], them_arr[i], ep_arr[i], depth, 0.0, 1.0,
                1.0, draw_val, W_h, b_h, W_o, b_o,
                tt_keys, tt_flags, tt_values, tt_moves,
                moves_stack, 0, tmp_feats,
            )


def load_model_arrays(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    return (
        np.asarray(d["hidden_weights"], dtype=np.float64),
        np.asarray(d["hidden_bias"], dtype=np.float64),
        np.asarray(d["output_weights"], dtype=np.float64),
        float(d["output_bias"]),
    )


def metrics_np(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    p = np.clip(pred, 1e-12, 1.0 - 1e-12)
    t = target
    bce = -float(np.mean(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)))
    mse = float(np.mean((pred - t) ** 2))
    decisive = t != 0.5
    if np.any(decisive):
        sign_err = float(np.mean((pred[decisive] >= 0.5) != (t[decisive] > 0.5)))
    else:
        sign_err = float("nan")
    return {"bce": bce, "mse": mse, "sign_err": sign_err, "n": int(len(t))}


def main() -> None:
    model_path = REPO_ROOT / "ai_model.json"
    W_h, b_h, W_o, b_o = load_model_arrays(model_path)

    # ---- Step 1: Rule mismatch audit (1024 fast d3 games, NEW vs OLD rule) ----
    n_games = 1024
    max_plies = 80
    rng = np.random.default_rng(2026)
    wf = np.repeat(np.arange(8, dtype=np.int64), 8)
    bf = np.tile(np.arange(8, dtype=np.int64), 8)
    white_files = np.tile(wf, n_games // 64)
    black_files = np.tile(bf, n_games // 64)
    seeds_base = rng.integers(1, (1 << 62), size=n_games, dtype=np.uint64)

    def run_rule(draw_val: float, temp: float, temp_plies: int):
        out_us = np.zeros((n_games, max_plies), dtype=np.uint64)
        out_them = np.zeros((n_games, max_plies), dtype=np.uint64)
        out_ep = np.zeros((n_games, max_plies), dtype=np.uint64)
        out_feats = np.zeros((n_games, max_plies, _FEATURE_DIM), dtype=np.float64)
        out_dval = np.zeros((n_games, max_plies), dtype=np.float64)
        out_netval = np.zeros((n_games, max_plies), dtype=np.float64)
        out_counts = np.zeros(n_games, dtype=np.int64)
        out_winners = np.zeros(n_games, dtype=np.int8)
        out_reason = np.zeros(n_games, dtype=np.int8)
        t0 = time.monotonic()
        _play_batch(
            seeds_base, white_files, black_files, 3, temp, temp_plies,
            draw_val, max_plies, W_h, b_h, W_o, b_o,
            out_us, out_them, out_ep, out_feats, out_dval, out_netval,
            out_counts, out_winners, out_reason,
        )
        dt = time.monotonic() - t0
        return {
            "us": out_us, "them": out_them, "ep": out_ep,
            "feats": out_feats, "dval": out_dval, "netval": out_netval,
            "counts": out_counts, "winners": out_winners, "reason": out_reason,
            "wall_s": dt,
        }

    # Warmup
    _ = run_rule(0.5, 0.08, 10)
    print("=== Step 1: Rule mismatch audit (1024 d3 games, all 64 gaps x 16, tau=0.08 plies<10) ===", flush=True)
    res_new = run_rule(0.5, 0.08, 10)
    res_old = run_rule(0.0, 0.08, 10)
    for name, res in [("NEW (draw=0.5)", res_new), ("OLD (loss=0.0)", res_old)]:
        w = int(np.sum(res["winners"] == 1))
        b = int(np.sum(res["winners"] == 0))
        d = int(np.sum(res["winners"] == -1))
        r0 = int(np.sum(res["reason"] == 0))
        r1 = int(np.sum(res["reason"] == 1))
        r2 = int(np.sum(res["reason"] == 2))
        r3 = int(np.sum(res["reason"] == 3))
        mean_ply = float(np.mean(res["counts"]))
        print(
            f"  {name}: W={w} B={b} D={d} ({100*d/n_games:.2f}% draws) "
            f"| end: promo={r0} stalemate={r1} no_pawns={r2} max={r3} "
            f"| mean_plies={mean_ply:.1f} wall={res['wall_s']:.2f}s",
            flush=True,
        )

    # Also test greedy d3 (tau=0.0) under NEW rule on 1024 games? Or 256 games (4 per gap)
    res_new_greedy = run_rule(0.5, 0.0, 0)
    w = int(np.sum(res_new_greedy["winners"] == 1))
    b = int(np.sum(res_new_greedy["winners"] == 0))
    d = int(np.sum(res_new_greedy["winners"] == -1))
    r1 = int(np.sum(res_new_greedy["reason"] == 1))
    r2 = int(np.sum(res_new_greedy["reason"] == 2))
    print(
        f"  NEW (greedy d3, tau=0): W={w} B={b} D={d} ({100*d/n_games:.2f}% draws) "
        f"| stalemate={r1} no_pawns={r2} mean_plies={np.mean(res_new_greedy['counts']):.1f}",
        flush=True,
    )

    # ---- Step 2: Flatten NEW-rule dataset (tau=0.08, plies<10) ----
    us_list, them_list, ep_list = [], [], []
    feats_list, d3_list, net_list = [], [], []
    ply_list, gid_list, outcome_list, wf_list, bf_list, reason_list = [], [], [], [], [], []
    for g in range(n_games):
        c = int(res_new["counts"][g])
        wc = int(res_new["winners"][g])
        rs = int(res_new["reason"][g])
        for p in range(c):
            us_list.append(res_new["us"][g, p])
            them_list.append(res_new["them"][g, p])
            ep_list.append(res_new["ep"][g, p])
            feats_list.append(res_new["feats"][g, p])
            d3_list.append(res_new["dval"][g, p])
            net_list.append(res_new["netval"][g, p])
            ply_list.append(p)
            gid_list.append(g)
            wf_list.append(white_files[g])
            bf_list.append(black_files[g])
            reason_list.append(rs)
            if wc < 0:
                outcome_list.append(0.5)
            else:
                turn_white = (p % 2 == 0)
                outcome_list.append(1.0 if (turn_white == (wc == 1)) else 0.0)

    us_arr = np.asarray(us_list, dtype=np.uint64)
    them_arr = np.asarray(them_list, dtype=np.uint64)
    ep_arr = np.asarray(ep_list, dtype=np.uint64)
    feats_arr = np.asarray(feats_list, dtype=np.float32)
    d3_arr = np.asarray(d3_list, dtype=np.float32)
    net_arr = np.asarray(net_list, dtype=np.float32)
    ply_arr = np.asarray(ply_list, dtype=np.int32)
    gid_arr = np.asarray(gid_list, dtype=np.int32)
    outcome_arr = np.asarray(outcome_list, dtype=np.float32)
    wf_arr = np.asarray(wf_list, dtype=np.int8)
    bf_arr = np.asarray(bf_list, dtype=np.int8)
    reason_arr = np.asarray(reason_list, dtype=np.int8)

    N = len(outcome_arr)
    print(f"\nDataset: {N} positions from {n_games} games (mean {N/n_games:.1f} plies/game)", flush=True)
    print(f"  outcome counts: win={np.sum(outcome_arr==1)}, draw={np.sum(outcome_arr==0.5)}, loss={np.sum(outcome_arr==0)}", flush=True)
    print(f"  ply<=8 count: {np.sum(ply_arr <= 8)}", flush=True)

    # Check neuron saturation of ai_model.json on this dataset
    H = np.tanh(feats_arr.astype(np.float64) @ W_h.T + b_h)
    sat99 = float(np.mean(np.abs(H) > 0.99))
    sat95 = float(np.mean(np.abs(H) > 0.95))
    dead_neurons = int(np.sum(np.std(H, axis=0) < 0.1))
    print(
        f"  ai_model.json hidden saturation: |tanh|>0.95 = {100*sat95:.1f}%, "
        f"|tanh|>0.99 = {100*sat99:.1f}%, low-std neurons(<0.1)={dead_neurons}/32",
        flush=True,
    )

    # Stratified d6 search labeling on plies 0..8 (ALL) + sampled later plies?
    # Let's check speed on 1000 positions first, then label up to 10k or all plies 0..10.
    ply_0_10_idx = np.where(ply_arr <= 10)[0]
    rng_py = np.random.default_rng(777)
    # Sample 4000 from ply<=10 and 2000 from ply>10 (Wait: let's time 512 first!)
    sample_test = ply_0_10_idx[:256]
    d6_test = np.empty(len(sample_test), dtype=np.float64)
    _label_depth_parallel(
        us_arr[sample_test], them_arr[sample_test], ep_arr[sample_test],
        6, 0.5, W_h, b_h, W_o, b_o, d6_test, 2,
    )
    t0 = time.monotonic()
    _label_depth_parallel(
        us_arr[sample_test], them_arr[sample_test], ep_arr[sample_test],
        6, 0.5, W_h, b_h, W_o, b_o, d6_test, 2,
    )
    dt_256 = time.monotonic() - t0
    rate = len(sample_test) / max(dt_256, 1e-6)
    print(f"  d6 label speed (2 threads): {rate:.1f} pos/s ({1000/rate:.2f} ms/pos)", flush=True)

    # Target budget ~15s for d6 labels -> choose count dynamically capped at N
    # Prefer ALL plies 0..8 + sample of rest (or all if fast enough).
    target_n = min(N, max(2048, int(rate * 20)))
    ply_0_8_idx = np.where(ply_arr <= 8)[0]
    if len(ply_0_8_idx) <= target_n:
        rest_idx = np.where(ply_arr > 8)[0]
        extra_n = min(len(rest_idx), target_n - len(ply_0_8_idx))
        extra_sel = rng_py.choice(rest_idx, size=extra_n, replace=False) if extra_n > 0 else np.array([], dtype=np.int64)
        d6_idx = np.sort(np.concatenate([ply_0_8_idx, extra_sel]))
    else:
        d6_idx = np.sort(rng_py.choice(ply_0_8_idx, size=target_n, replace=False))
    print(f"  Labeling {len(d6_idx)} positions at d6 (est {len(d6_idx)/rate:.1f}s)...", flush=True)
    d6_vals = np.empty(len(d6_idx), dtype=np.float64)
    t0 = time.monotonic()
    _label_depth_parallel(
        us_arr[d6_idx], them_arr[d6_idx], ep_arr[d6_idx],
        6, 0.5, W_h, b_h, W_o, b_o, d6_vals, 2,
    )
    dt_d6 = time.monotonic() - t0
    print(f"  d6 labeling done in {dt_d6:.1f}s ({len(d6_idx)/dt_d6:.1f} pos/s)", flush=True)
    d6_full = np.full(N, np.nan, dtype=np.float32)
    d6_full[d6_idx] = d6_vals.astype(np.float32)

    # Error analysis of shipped ai_model.json
    print("\n=== Step 2: Error analysis of ai_model.json (vs NEW-rule game outcome) ===", flush=True)
    all_m = metrics_np(net_arr, outcome_arr)
    print(f"  ALL (n={all_m['n']}): BCE={all_m['bce']:.4f} MSE={all_m['mse']:.4f} sign_err={100*all_m['sign_err']:.2f}%", flush=True)

    print("  By ply bucket:", flush=True)
    ply_report = {}
    for lo, hi in [(0, 2), (3, 5), (6, 8), (9, 12), (13, 18), (19, 80)]:
        mask = (ply_arr >= lo) & (ply_arr <= hi)
        if np.any(mask):
            m = metrics_np(net_arr[mask], outcome_arr[mask])
            d_frac = float(np.mean(outcome_arr[mask] == 0.5))
            ply_report[f"{lo}-{hi}"] = {**m, "draw_frac": d_frac}
            print(f"    ply {lo:2d}-{hi:2d} (n={m['n']:5d}, draw={100*d_frac:4.1f}%): BCE={m['bce']:.4f} MSE={m['mse']:.4f} sign_err={100*m['sign_err']:.2f}%", flush=True)

    # By outcome
    print("  By outcome:", flush=True)
    out_report = {}
    for name, val in [("win=1.0", 1.0), ("draw=0.5", 0.5), ("loss=0.0", 0.0)]:
        mask = outcome_arr == val
        if np.any(mask):
            m = metrics_np(net_arr[mask], outcome_arr[mask])
            bias = float(np.mean(net_arr[mask] - val))
            out_report[name] = {**m, "mean_pred": float(np.mean(net_arr[mask])), "bias": bias}
            print(f"    {name:8s} (n={m['n']:5d}): BCE={m['bce']:.4f} MSE={m['mse']:.4f} mean_pred={np.mean(net_arr[mask]):.3f}", flush=True)

    # By outcome on plies 0-8
    print("  By outcome (plies 0-8):", flush=True)
    m08 = metrics_np(net_arr[ply_arr <= 8], outcome_arr[ply_arr <= 8])
    print(f"    plies 0-8 ALL (n={m08['n']}): BCE={m08['bce']:.4f} MSE={m08['mse']:.4f} sign_err={100*m08['sign_err']:.2f}%", flush=True)
    for name, val in [("win=1.0", 1.0), ("draw=0.5", 0.5), ("loss=0.0", 0.0)]:
        mask = (ply_arr <= 8) & (outcome_arr == val)
        if np.any(mask):
            m = metrics_np(net_arr[mask], outcome_arr[mask])
            print(f"    {name:8s} (n={m['n']:5d}): BCE={m['bce']:.4f} MSE={m['mse']:.4f} mean_pred={np.mean(net_arr[mask]):.3f}", flush=True)

    # By total pawn count
    total_pawns = np.round((feats_arr[:, 32] + feats_arr[:, 33]) * 7.0).astype(np.int32)
    print("  By total pawns:", flush=True)
    for lo, hi in [(1, 4), (5, 8), (9, 11), (12, 14)]:
        mask = (total_pawns >= lo) & (total_pawns <= hi)
        if np.any(mask):
            m = metrics_np(net_arr[mask], outcome_arr[mask])
            df = float(np.mean(outcome_arr[mask] == 0.5))
            print(f"    pawns {lo:2d}-{hi:2d} (n={m['n']:5d}, draw={100*df:4.1f}%): BCE={m['bce']:.4f} MSE={m['mse']:.4f} sign_err={100*m['sign_err']:.2f}%", flush=True)

    # By passed pawn total
    total_passed = np.round((feats_arr[:, 40] + feats_arr[:, 41]) * 7.0).astype(np.int32)
    print("  By total passed pawns:", flush=True)
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 14)]:
        mask = (total_passed >= lo) & (total_passed <= hi)
        if np.any(mask):
            m = metrics_np(net_arr[mask], outcome_arr[mask])
            df = float(np.mean(outcome_arr[mask] == 0.5))
            print(f"    passed {lo:2d}-{hi:2d} (n={m['n']:5d}, draw={100*df:4.1f}%): BCE={m['bce']:.4f} MSE={m['mse']:.4f} sign_err={100*m['sign_err']:.2f}%", flush=True)

    # By gap structure (|white_gap - black_gap|)
    gap_diff = np.abs(wf_arr.astype(np.int32) - bf_arr.astype(np.int32))
    print("  By gap distance (plies 0-8):", flush=True)
    for name, mask in [
        ("same (d=0)", (ply_arr <= 8) & (gap_diff == 0)),
        ("adj  (d=1)", (ply_arr <= 8) & (gap_diff == 1)),
        ("near (d=2)", (ply_arr <= 8) & (gap_diff == 2)),
        ("far (d>=3)", (ply_arr <= 8) & (gap_diff >= 3)),
    ]:
        if np.any(mask):
            m = metrics_np(net_arr[mask], outcome_arr[mask])
            df = float(np.mean(outcome_arr[mask] == 0.5))
            print(f"    {name:10s} (n={m['n']:5d}, draw={100*df:4.1f}%): BCE={m['bce']:.4f} MSE={m['mse']:.4f} sign_err={100*m['sign_err']:.2f}%", flush=True)

    # Check ai_model.json vs d6 target on plies 0-8
    d6_mask_08 = (ply_arr <= 8) & np.isfinite(d6_full)
    if np.any(d6_mask_08):
        m_d6 = metrics_np(net_arr[d6_mask_08], d6_full[d6_mask_08])
        m_d6_vs_out = metrics_np(d6_full[d6_mask_08], outcome_arr[d6_mask_08])
        m_net_vs_out = metrics_np(net_arr[d6_mask_08], outcome_arr[d6_mask_08])
        print(
            f"\n  d6 vs net on plies 0-8 (n={m_d6['n']}): "
            f"net-vs-d6 BCE={m_d6['bce']:.4f} MSE={m_d6['mse']:.4f} | "
            f"d6-vs-out BCE={m_d6_vs_out['bce']:.4f} MSE={m_d6_vs_out['mse']:.4f} sign={100*m_d6_vs_out['sign_err']:.2f}% | "
            f"net-vs-out BCE={m_net_vs_out['bce']:.4f} MSE={m_net_vs_out['mse']:.4f} sign={100*m_net_vs_out['sign_err']:.2f}%",
            flush=True,
        )

    # Train/val split by game_id (80/20, balanced across gap pairs: 12-13 train / 3-4 val per gap)
    game_is_val = np.zeros(n_games, dtype=bool)
    for g in range(n_games):
        if (g // 64) % 5 == 4:  # 3 of 16 reps per gap pair? Wait: 4, 9, 14 => 3/16 = 18.75%
            game_is_val[g] = True
    is_val = game_is_val[gid_arr]
    print(f"\nSplit: train={np.sum(~is_val)} pos ({np.sum(~game_is_val)} games), val={np.sum(is_val)} pos ({np.sum(game_is_val)} games)", flush=True)
    print(f"  val plies 0-8: {np.sum(is_val & (ply_arr <= 8))}, val with d6: {np.sum(is_val & np.isfinite(d6_full))}", flush=True)

    # Check actual draw game stalemate/empty positions error of ai_model.json
    draw_pos_mask = outcome_arr == 0.5
    if np.any(draw_pos_mask):
        pred_on_draw = net_arr[draw_pos_mask]
        extreme_err = float(np.mean(np.abs(pred_on_draw - 0.5) > 0.35))
        print(f"  On draw-outcome positions (n={len(pred_on_draw)}): mean_pred={np.mean(pred_on_draw):.3f}, std={np.std(pred_on_draw):.3f}, |pred-0.5|>0.35 = {100*extreme_err:.1f}%", flush=True)

    # Check how often actual legal positions with 0 pawns or near-stalemate occur
    # Save dataset
    np.savez_compressed(
        OUT_DIR / "dataset.npz",
        us=us_arr,
        them=them_arr,
        ep=ep_arr,
        feats=feats_arr,
        outcome=outcome_arr,
        d3=d3_arr,
        d6=d6_full,
        net=net_arr,
        ply=ply_arr,
        gid=gid_arr,
        wf=wf_arr,
        bf=bf_arr,
        reason=reason_arr,
        is_val=is_val,
    )

    summary = {
        "rule_audit": {
            "new_tau008": {
                "W": int(np.sum(res_new["winners"] == 1)),
                "B": int(np.sum(res_new["winners"] == 0)),
                "D": int(np.sum(res_new["winners"] == -1)),
                "stalemate": int(np.sum(res_new["reason"] == 1)),
                "no_pawns": int(np.sum(res_new["reason"] == 2)),
                "mean_plies": float(np.mean(res_new["counts"])),
            },
            "old_tau008": {
                "W": int(np.sum(res_old["winners"] == 1)),
                "B": int(np.sum(res_old["winners"] == 0)),
                "D": int(np.sum(res_old["winners"] == -1)),
                "stalemate": int(np.sum(res_old["reason"] == 1)),
                "no_pawns": int(np.sum(res_old["reason"] == 2)),
                "mean_plies": float(np.mean(res_old["counts"])),
            },
            "new_greedy": {
                "W": int(np.sum(res_new_greedy["winners"] == 1)),
                "B": int(np.sum(res_new_greedy["winners"] == 0)),
                "D": int(np.sum(res_new_greedy["winners"] == -1)),
                "stalemate": int(np.sum(res_new_greedy["reason"] == 1)),
                "no_pawns": int(np.sum(res_new_greedy["reason"] == 2)),
                "mean_plies": float(np.mean(res_new_greedy["counts"])),
            },
        },
        "saturation": {
            "gt_095": sat95,
            "gt_099": sat99,
            "low_std_neurons": dead_neurons,
        },
        "shipped_all": all_m,
        "shipped_0_8": m08,
        "by_ply": ply_report,
        "by_outcome": out_report,
        "d6_labeled": int(len(d6_idx)),
        "d6_rate_pos_per_s": float(len(d6_idx) / max(dt_d6, 1e-6)),
    }
    (OUT_DIR / "step1_2_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved dataset.npz and step1_2_results.json to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
