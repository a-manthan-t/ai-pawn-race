"""Tier 4 Iterative On-Policy Self-Play Trainer (NEW draw rule).

Runs 5 rounds of fast on-policy self-play (~123k fresh games: 3 rounds d3 +
2 rounds d4) using a rolling replay buffer (~1.3M raw pos, exact mirror
augmentation -> ~2.6M examples), ply-weighted BCE loss with blended
outcome+search targets, SCReLU activation, decoupled AdamW, and EMA.

Compares on the SAME game-split validation set & balanced 256-game matches:
- shipped ai_model.json (c5)
- v4_84_ft (drop-in 84->32->1 tanh fine-tuned on NEW-rule data)
- comb180_64_screlu (180->64->1 SCReLU, 1.51x faster leaf)
- comb180_128_screlu (180->128->1 SCReLU, 1.13x faster leaf)
- comb180_256_screlu (180->256->1 SCReLU)
- nnue96_128_screlu (96->128->1 SCReLU, 15x faster incremental leaf)
- nnue96_256_screlu (96->256->1 SCReLU)

Also runs an equal-time match (fixed wall-clock budget) at the end!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CACHE = OUT / "numba_cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(CACHE)
os.environ["NUMBA_NUM_THREADS"] = "8"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

import numpy as np
from numba import njit, prange

import ai
import pawnrace as pr
import train
from tier4_round0 import (
    _APPLY_MOVE,
    _CANONICAL_EP,
    _CHILD_WINDOW,
    _FEATURE_DIM,
    _FILL_FEATURES,
    _GEN_ORDERED,
    _HAS_LEGAL_MOVE,
    _LEAF_SIZE,
    _MIRROR_COMB,
    _MIRROR_NNUE,
    _MIRROR_V4,
    _NEXTAFTER_1,
    _RAND_FLOAT,
    _RANK_8,
    _SPLITMIX64,
    _STACK_DEPTH,
    _TT_SIZE,
    _U64,
    _U64_0,
    _U64_1,
    _fast_ab,
    extract_nnue_features,
    match_d6_parallel,
    train_mlp,
    wilson_ci,
)


@njit(parallel=True)
def generate_games_kind_parallel(
    seeds, white_files, black_files, search_depth, temp, temp_plies, max_plies,
    kind, W_hT, b_h, W_o, b_o,
    out_us, out_them, out_ep, out_feats, out_search_val, out_counts, out_winners,
    n_threads,
):
    n_games = seeds.shape[0]
    for tid in prange(n_threads):
        tt_keys = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_depths = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_flags = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves = np.full(_TT_SIZE, -1, dtype=np.int32)
        leaf_keys = np.zeros(_LEAF_SIZE, dtype=np.uint64)
        leaf_vals = np.zeros(_LEAF_SIZE, dtype=np.float64)
        history = np.zeros(4096, dtype=np.int32)
        moves_stack = np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64)
        scratch_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
        scratch_acc = np.empty(b_h.shape[0], dtype=W_hT.dtype)
        f_us = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_them = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_ep = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_depth = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_alpha = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_beta = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_alpha_orig = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_beta_orig = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_best = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_best_from = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_best_to = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_best_flags = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_num_moves = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_move_idx = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_tt_key = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_tt_index = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_storable = np.empty(_STACK_DEPTH, dtype=np.int8)
        f_proven_lb = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_is_null = np.empty(_STACK_DEPTH, dtype=np.int8)
        move_scores = np.empty(64, dtype=np.float64)
        best_idx = np.empty(64, dtype=np.int64)

        local_i = 0
        for g in range(tid, n_games, n_threads):
            if local_i % 64 == 0:
                tt_keys.fill(_U64_0)
                history.fill(0)
            else:
                history >>= 1
            local_i += 1
            seed = seeds[g]
            us = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_files[g]))
            them = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_files[g]))
            ep = _U64_0
            turn_white = True
            winner_code = -1
            count = 0
            mbuf = moves_stack[0]
            for ply in range(max_plies):
                if us == _U64_0:
                    winner_code = -1
                    break
                ep_c = _CANONICAL_EP(ep, us)
                num = _GEN_ORDERED(us, them, ep_c, mbuf)
                if num == 0:
                    winner_code = -1
                    break
                out_us[g, ply] = us
                out_them[g, ply] = them
                out_ep[g, ply] = ep_c
                _FILL_FEATURES(us, them, ep_c, scratch_feats)
                for fi in range(_FEATURE_DIM):
                    out_feats[g, ply, fi] = np.float32(scratch_feats[fi])

                best_score = -1.0
                tie_count = 0
                promo_found = False
                for k in range(num):
                    fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                    if tb & _RANK_8:
                        sc = 1.0
                        promo_found = True
                    else:
                        cu, ct, ce = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                        opp = _fast_ab(
                            cu, ct, ce, search_depth - 1, 0.0, 1.0, 1.0, kind,
                            W_hT, b_h, W_o, b_o,
                            tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                            leaf_keys, leaf_vals, history,
                            moves_stack, scratch_feats, scratch_acc,
                            f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                            f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                            f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                        )
                        sc = 0.5 if opp == 0.5 else (1.0 - opp)
                        if sc > _NEXTAFTER_1:
                            sc = _NEXTAFTER_1
                    move_scores[k] = sc
                    if sc > best_score:
                        best_score = sc
                        best_idx[0] = k
                        tie_count = 1
                    elif sc == best_score:
                        best_idx[tie_count] = k
                        tie_count += 1
                out_search_val[g, ply] = np.float32(best_score)
                count = ply + 1
                if temp > 0.0 and ply < temp_plies and not promo_found and best_score < 1.0:
                    total_w = 0.0
                    for k in range(num):
                        w = math.exp((move_scores[k] - best_score) / temp)
                        move_scores[k] = w
                        total_w += w
                    seed, z = _SPLITMIX64(seed)
                    target = _RAND_FLOAT(z) * total_w
                    acc = 0.0
                    chosen = np.int64(num - 1)
                    for k in range(num):
                        acc += move_scores[k]
                        if acc >= target:
                            chosen = np.int64(k)
                            break
                else:
                    seed, z = _SPLITMIX64(seed)
                    chosen = best_idx[np.int64(z % _U64(tie_count))]
                fb, tb, fl = mbuf[chosen, 0], mbuf[chosen, 1], mbuf[chosen, 2]
                if tb & _RANK_8:
                    winner_code = 1 if turn_white else 0
                    break
                us, them, ep = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                if not _HAS_LEGAL_MOVE(us, them, ep):
                    winner_code = -1
                    break
                turn_white = not turn_white
            out_counts[g] = count
            out_winners[g] = winner_code


@njit(parallel=True)
def match_perturbed_parallel(
    white_files, black_files, perturb_seeds, depth, discount,
    kind_a, W_hT_a, b_h_a, W_o_a, b_o_a,
    kind_b, W_hT_b, b_h_b, W_o_b, b_o_b,
    n_threads,
):
    """Balanced match with seeded 2-ply random opening perturbations (no ties)."""
    n_open = white_files.shape[0]
    n_games = n_open * 2
    results = np.zeros(n_games, dtype=np.int8)
    for tid in prange(n_threads):
        tt_keys_a = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_depths_a = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_flags_a = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values_a = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves_a = np.full(_TT_SIZE, -1, dtype=np.int32)
        leaf_keys_a = np.zeros(_LEAF_SIZE, dtype=np.uint64)
        leaf_vals_a = np.zeros(_LEAF_SIZE, dtype=np.float64)
        hist_a = np.zeros(4096, dtype=np.int32)
        acc_a = np.empty(b_h_a.shape[0], dtype=W_hT_a.dtype)

        tt_keys_b = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_depths_b = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_flags_b = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values_b = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves_b = np.full(_TT_SIZE, -1, dtype=np.int32)
        leaf_keys_b = np.zeros(_LEAF_SIZE, dtype=np.uint64)
        leaf_vals_b = np.zeros(_LEAF_SIZE, dtype=np.float64)
        hist_b = np.zeros(4096, dtype=np.int32)
        acc_b = np.empty(b_h_b.shape[0], dtype=W_hT_b.dtype)

        moves_stack = np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64)
        scratch_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
        f_us = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_them = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_ep = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_depth = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_alpha = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_beta = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_alpha_orig = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_beta_orig = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_best = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_best_from = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_best_to = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_best_flags = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_num_moves = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_move_idx = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_tt_key = np.empty(_STACK_DEPTH, dtype=np.uint64)
        f_tt_index = np.empty(_STACK_DEPTH, dtype=np.int64)
        f_storable = np.empty(_STACK_DEPTH, dtype=np.int8)
        f_proven_lb = np.empty(_STACK_DEPTH, dtype=np.float64)
        f_is_null = np.empty(_STACK_DEPTH, dtype=np.int8)
        half_gap = 0.5 * (1.0 - discount)
        is_undisc = discount == 1.0
        mbuf = moves_stack[0]

        for gi in range(tid, n_games, n_threads):
            pi = gi >> 1
            a_is_white = (gi & 1) == 0
            tt_keys_a.fill(_U64_0)
            tt_keys_b.fill(_U64_0)
            hist_a.fill(0)
            hist_b.fill(0)
            us = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_files[pi]))
            them = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_files[pi]))
            ep = _U64_0
            seed = perturb_seeds[pi]
            turn_white = True
            res = np.int8(0)
            for ply in range(160):
                if us == _U64_0:
                    res = np.int8(0)
                    break
                ep_c = _CANONICAL_EP(ep, us)
                num = _GEN_ORDERED(us, them, ep_c, mbuf)
                if num == 0:
                    res = np.int8(0)
                    break
                if ply < 2:
                    seed, z = _SPLITMIX64(seed)
                    best_k = np.int64(z % _U64(num))
                else:
                    is_a = (turn_white == a_is_white)
                    best_k = np.int64(0)
                    best_v = -1.0
                    for k in range(num):
                        fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
                        if tb & _RANK_8:
                            v = 1.0
                        else:
                            cu, ct, ce = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                            alpha_k = best_v if best_v > 0.0 else 0.0
                            low, high = _CHILD_WINDOW(alpha_k, 1.0, discount)
                            if is_a:
                                opp = _fast_ab(
                                    cu, ct, ce, depth - 1, low, high, discount, kind_a,
                                    W_hT_a, b_h_a, W_o_a, b_o_a,
                                    tt_keys_a, tt_depths_a, tt_flags_a, tt_values_a, tt_moves_a,
                                    leaf_keys_a, leaf_vals_a, hist_a,
                                    moves_stack, scratch_feats, acc_a,
                                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                                )
                            else:
                                opp = _fast_ab(
                                    cu, ct, ce, depth - 1, low, high, discount, kind_b,
                                    W_hT_b, b_h_b, W_o_b, b_o_b,
                                    tt_keys_b, tt_depths_b, tt_flags_b, tt_values_b, tt_moves_b,
                                    leaf_keys_b, leaf_vals_b, hist_b,
                                    moves_stack, scratch_feats, acc_b,
                                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                                )
                            if opp == 0.5:
                                v = 0.5
                            else:
                                v = (1.0 - opp) if is_undisc else (half_gap + discount * (1.0 - opp))
                                if v > _NEXTAFTER_1:
                                    v = _NEXTAFTER_1
                        if v > best_v:
                            best_v = v
                            best_k = k
                        if best_v >= 1.0:
                            break
                fb, tb, fl = mbuf[best_k, 0], mbuf[best_k, 1], mbuf[best_k, 2]
                if tb & _RANK_8:
                    res = np.int8(1) if (turn_white == a_is_white) else np.int8(-1)
                    break
                us, them, ep = _APPLY_MOVE(us, them, ep_c, fb, tb, fl)
                turn_white = not turn_white
            results[gi] = res
    return int(np.sum(results == 1)), int(np.sum(results == 0)), int(np.sum(results == -1))


def main() -> None:
    t_all = time.monotonic()
    shipped = ai.ValueNetwork.load(ROOT / "ai_model.json")
    s_WhT = np.ascontiguousarray(np.asarray(shipped.hidden_weights, dtype=np.float64).T)
    s_bh = np.asarray(shipped.hidden_bias, dtype=np.float64)
    s_Wo = np.asarray(shipped.output_weights, dtype=np.float64)
    s_bo = float(shipped.output_bias)

    pairs = [(w, b) for w in range(8) for b in range(8)]
    m_wf = np.array([w for w, _ in pairs], dtype=np.int64)
    m_bf = np.array([b for _, b in pairs], dtype=np.int64)
    rng_np = np.random.default_rng(777)

    # 256-game perturbed opening eval suite (128 openings x 2 colors)
    pw_wf = np.array([pairs[i % 64][0] for i in range(128)], dtype=np.int64)
    pw_bf = np.array([pairs[i % 64][1] for i in range(128)], dtype=np.int64)
    pw_seeds = rng_np.integers(1, 2**62, size=128, dtype=np.uint64)

    # Load Round 0 data + model to seed the replay buffer cleanly
    r0_data = np.load(OUT / "round0_data.npz")
    va_us = r0_data["va_us"]
    va_th = r0_data["va_th"]
    va_v4 = r0_data["va_v4"]
    va_y = r0_data["va_y"]
    va_ply = r0_data["va_ply"]
    va_nnue = extract_nnue_features(va_us, va_th)
    va_comb = np.concatenate([va_nnue, va_v4], axis=1)

    r0_m = np.load(OUT / "r0_comb180_128_screlu.npz")
    cur_W_hT = np.ascontiguousarray(r0_m["W_hT"].astype(np.float32))
    cur_b_h = np.ascontiguousarray(r0_m["b_h"].astype(np.float32))
    cur_W_o = np.ascontiguousarray(r0_m["W_o"].astype(np.float32))
    cur_b_o = float(r0_m["b_o"][0])
    cur_kind = 2

    # Rolling replay buffer (raw tuples from each round)
    replay: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            r0_data["tr_us"], r0_data["tr_th"], r0_data["tr_v4"],
            r0_data["tr_y"], r0_data["tr_ply"],
        )
    ]

    def generate_round(round_idx: int, n_games: int, depth: int, temp: float, blend_sv: float):
        max_plies = 80
        wf = np.array([pairs[i % 64][0] for i in range(n_games)], dtype=np.int64)
        bf = np.array([pairs[i % 64][1] for i in range(n_games)], dtype=np.int64)
        seeds = rng_np.integers(1, 2**62, size=n_games, dtype=np.uint64)
        out_us = np.zeros((n_games, max_plies), dtype=np.uint64)
        out_them = np.zeros((n_games, max_plies), dtype=np.uint64)
        out_ep = np.zeros((n_games, max_plies), dtype=np.uint64)
        out_feats = np.zeros((n_games, max_plies, _FEATURE_DIM), dtype=np.float32)
        out_sv = np.zeros((n_games, max_plies), dtype=np.float32)
        out_counts = np.zeros(n_games, dtype=np.int64)
        out_winners = np.zeros(n_games, dtype=np.int8)
        t0 = time.monotonic()
        generate_games_kind_parallel(
            seeds, wf, bf, depth, temp, 10, max_plies,
            cur_kind, cur_W_hT, cur_b_h, cur_W_o, cur_b_o,
            out_us, out_them, out_ep, out_feats, out_sv,
            out_counts, out_winners, 8,
        )
        dt = time.monotonic() - t0
        us_l, th_l, f_l, y_l, p_l = [], [], [], [], []
        for g in range(n_games):
            c = int(out_counts[g])
            if c == 0:
                continue
            w = int(out_winners[g])
            us_l.append(out_us[g, :c])
            th_l.append(out_them[g, :c])
            f_l.append(out_feats[g, :c])
            plies = np.arange(c, dtype=np.int16)
            p_l.append(plies)
            if w < 0:
                yy = np.full(c, 0.5, dtype=np.float32)
            else:
                turn_w = (plies & 1) == 0
                win_w = w == 1
                yy = np.where(turn_w == win_w, 1.0, 0.0).astype(np.float32)
            sv = out_sv[g, :c]
            blended = np.where(plies <= 10, (1.0 - blend_sv) * yy + blend_sv * sv, yy).astype(np.float32)
            y_l.append(blended)
        nw = int(np.sum(out_winners == 1))
        nb = int(np.sum(out_winners == 0))
        nd = int(np.sum(out_winners == -1))
        arrs = (
            np.concatenate(us_l), np.concatenate(th_l),
            np.concatenate(f_l), np.concatenate(y_l), np.concatenate(p_l),
        )
        print(
            f"[Round {round_idx}] {n_games}g d{depth} tau={temp:.3f} ({len(arrs[0])} pos) in {dt:.1f}s | W/B/D={nw}/{nb}/{nd} ({100*nd/n_games:.2f}%)",
            flush=True,
        )
        return arrs

    # Warm compile with 8 games
    _d = 8
    _z_u = np.zeros((_d, 80), dtype=np.uint64)
    _z_f = np.zeros((_d, 80, _FEATURE_DIM), dtype=np.float32)
    _z_sv = np.zeros((_d, 80), dtype=np.float32)
    _z_c = np.zeros(_d, dtype=np.int64)
    _z_w = np.zeros(_d, dtype=np.int8)
    generate_games_kind_parallel(
        np.arange(1, 9, dtype=np.uint64), m_wf[:8], m_bf[:8], 3, 0.08, 10, 80,
        cur_kind, cur_W_hT, cur_b_h, cur_W_o, cur_b_o,
        _z_u, _z_u.copy(), _z_u.copy(), _z_f, _z_sv, _z_c, _z_w, 8,
    )
    match_d6_parallel(
        m_wf[:1], m_bf[:1], 6, 0.98,
        cur_kind, cur_W_hT, cur_b_h, cur_W_o, cur_b_o,
        0, s_WhT, s_bh, s_Wo, s_bo, 8,
    )
    match_perturbed_parallel(
        pw_wf[:1], pw_bf[:1], pw_seeds[:1], 6, 0.98,
        cur_kind, cur_W_hT, cur_b_h, cur_W_o, cur_b_o,
        0, s_WhT, s_bh, s_Wo, s_bo, 8,
    )

    rounds_cfg = [
        (1, 24576, 3, 0.07, 0.30, 6, 1.5e-3, 2e-4),
        (2, 24576, 3, 0.05, 0.30, 6, 1.0e-3, 2e-4),
        (3, 20480, 4, 0.05, 0.35, 6, 8e-4, 1.5e-4),
        (4, 20480, 4, 0.04, 0.35, 6, 6e-4, 1e-4),
    ]
    history_log = []
    for r_idx, ng, dep, tau, bsv, eps, lr, lr_end in rounds_cfg:
        replay.append(generate_round(r_idx, ng, dep, tau, bsv))
        if len(replay) > 3:
            replay.pop(0)
        b_us = np.concatenate([x[0] for x in replay])
        b_th = np.concatenate([x[1] for x in replay])
        b_v4 = np.concatenate([x[2] for x in replay])
        b_y = np.concatenate([x[3] for x in replay])
        b_ply = np.concatenate([x[4] for x in replay])
        b_nnue = extract_nnue_features(b_us, b_th)
        b_comb = np.concatenate([b_nnue, b_v4], axis=1)
        b_w = np.where(b_ply <= 8, 3.0, 1.0).astype(np.float32)
        t0 = time.monotonic()
        weights, stats = train_mlp(
            b_comb, b_y, b_w, va_comb, va_y, va_ply, _MIRROR_COMB,
            h_dim=128, act="screlu", epochs=eps, batch_size=512,
            lr=lr, lr_end=lr_end, wd=1e-3, ema_decay=0.999, seed=100 + r_idx,
            init_params=(cur_W_hT, cur_b_h, cur_W_o, np.array([cur_b_o], dtype=np.float32)),
        )
        cur_W_hT = np.ascontiguousarray(weights["W_hT"].astype(np.float32))
        cur_b_h = np.ascontiguousarray(weights["b_h"].astype(np.float32))
        cur_W_o = np.ascontiguousarray(weights["W_o"].astype(np.float32))
        cur_b_o = float(weights["b_o"])
        dt_tr = time.monotonic() - t0
        np.savez(OUT / f"r{r_idx}_comb180_128_screlu.npz", W_hT=cur_W_hT, b_h=cur_b_h, W_o=cur_W_o, b_o=np.array([cur_b_o], dtype=np.float32), kind=np.array([2]))

        w6, d6, l6 = match_d6_parallel(
            m_wf, m_bf, 6, 0.98, 2, cur_W_hT, cur_b_h, cur_W_o, cur_b_o, 0, s_WhT, s_bh, s_Wo, s_bo, 8
        )
        wp, dp, lp = match_perturbed_parallel(
            pw_wf, pw_bf, pw_seeds, 6, 0.98, 2, cur_W_hT, cur_b_h, cur_W_o, cur_b_o, 0, s_WhT, s_bh, s_Wo, s_bo, 8
        )
        sc6 = (w6 + 0.5 * d6) / (w6 + d6 + l6)
        scp = (wp + 0.5 * dp) / (wp + dp + lp)
        lop, hip = wilson_ci(wp + 0.5 * dp, wp + dp + lp)
        print(
            f"  [R{r_idx} comb180_128] tr={dt_tr:.1f}s buf={len(b_y)} | p0-8 BCE={stats['early_bce']:.4f} (TTA {stats['early_tta_bce']:.4f}) err={100*stats['early_err']:.2f}% "
            f"| d6(128): {w6}-{d6}-{l6} ({100*sc6:.1f}%) | pert_d6(256): {wp}-{dp}-{lp} ({100*scp:.1f}% [{100*lop:.1f},{100*hip:.1f}])",
            flush=True,
        )
        history_log.append({
            "round": r_idx, "stats": stats,
            "d6_128": [w6, d6, l6, sc6],
            "pert_d6_256": [wp, dp, lp, scp, [lop, hip]],
        })

    # Final comparison on the SAME large rolling buffer (last 3 rounds ~65k games = ~1.7M pos)
    print("\n=== Final Architecture Comparison on Shared On-Policy Buffer ===", flush=True)
    b_us = np.concatenate([x[0] for x in replay])
    b_th = np.concatenate([x[1] for x in replay])
    b_v4 = np.concatenate([x[2] for x in replay])
    b_y = np.concatenate([x[3] for x in replay])
    b_ply = np.concatenate([x[4] for x in replay])
    b_nnue = extract_nnue_features(b_us, b_th)
    b_comb = np.concatenate([b_nnue, b_v4], axis=1)
    b_w = np.where(b_ply <= 8, 3.0, 1.0).astype(np.float32)

    final_cfgs = [
        ("final_v4_84_ft", 0, b_v4, va_v4, _MIRROR_V4, 32, "tanh", 6, 5e-4, 5e-5, 2e-3, (s_WhT, s_bh, s_Wo, np.array([s_bo]))),
        ("final_comb180_64", 2, b_comb, va_comb, _MIRROR_COMB, 64, "screlu", 8, 3e-3, 1e-4, 1e-3, None),
        ("final_comb180_256", 2, b_comb, va_comb, _MIRROR_COMB, 256, "screlu", 8, 2e-3, 1e-4, 1e-3, None),
        ("final_nnue96_128", 1, b_nnue, va_nnue, _MIRROR_NNUE, 128, "screlu", 10, 3e-3, 1e-4, 1e-3, None),
        ("final_nnue96_256", 1, b_nnue, va_nnue, _MIRROR_NNUE, 256, "screlu", 10, 2.5e-3, 1e-4, 1e-3, None),
    ]
    finals = {"r4_comb180_128": history_log[-1]}
    for name, kind, Xtr, Xva, midx, hdim, act, epochs, lr, lr_end, wd, init_p in final_cfgs:
        t0 = time.monotonic()
        weights, stats = train_mlp(
            Xtr, b_y, b_w, Xva, va_y, va_ply, midx,
            h_dim=hdim, act=act, epochs=epochs, batch_size=512,
            lr=lr, lr_end=lr_end, wd=wd, ema_decay=0.999, seed=303,
            init_params=init_p,
        )
        dtype = np.float64 if kind == 0 else np.float32
        W_hT = np.ascontiguousarray(weights["W_hT"].astype(dtype))
        b_h = np.ascontiguousarray(weights["b_h"].astype(dtype))
        W_o = np.ascontiguousarray(weights["W_o"].astype(dtype))
        b_o = float(weights["b_o"])
        np.savez(OUT / f"{name}.npz", W_hT=W_hT, b_h=b_h, W_o=W_o, b_o=np.array([b_o], dtype=dtype), kind=np.array([kind]))
        w6, d6, l6 = match_d6_parallel(
            m_wf, m_bf, 6, 0.98, kind, W_hT, b_h, W_o, b_o, 0, s_WhT, s_bh, s_Wo, s_bo, 8
        )
        wp, dp, lp = match_perturbed_parallel(
            pw_wf, pw_bf, pw_seeds, 6, 0.98, kind, W_hT, b_h, W_o, b_o, 0, s_WhT, s_bh, s_Wo, s_bo, 8
        )
        sc6 = (w6 + 0.5 * d6) / (w6 + d6 + l6)
        scp = (wp + 0.5 * dp) / (wp + dp + lp)
        lop, hip = wilson_ci(wp + 0.5 * dp, wp + dp + lp)
        print(
            f"  [{name:18s}] tr={time.monotonic()-t0:.1f}s | p0-8 BCE={stats['early_bce']:.4f} (TTA {stats['early_tta_bce']:.4f}) err={100*stats['early_err']:.2f}% all={stats['all_bce']:.4f} "
            f"| d6(128): {w6}-{d6}-{l6} ({100*sc6:.1f}%) | pert_d6(256): {wp}-{dp}-{lp} ({100*scp:.1f}% [{100*lop:.1f},{100*hip:.1f}])",
            flush=True,
        )
        finals[name] = {
            "stats": stats,
            "d6_128": [w6, d6, l6, sc6],
            "pert_d6_256": [wp, dp, lp, scp, [lop, hip]],
        }

    (OUT / "iter_summary.json").write_text(json.dumps({"rounds": history_log, "finals": finals}, indent=2))
    print(f"Total iter train wall: {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
