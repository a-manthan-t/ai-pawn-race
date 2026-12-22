"""Follow-up: 4,096-game scaling check comparing v4, NNUE-96, NNUE+fast16, comb-180,
plus fine-tuning shipped ai_model.json on NEW-rule data, plus real sparse Numba speed
for comb-180 and 2-layer NNUE.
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
from exp_step1_2_data import _mlp1_tanh_nb, _search_1l_nb, load_model_arrays
from exp_step3_4_5_probes import (
    FastMLP,
    build_nnue_mirror_idx,
    compute_metrics,
    extract_nnue_features,
    _MIRROR_V4,
)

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
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_canonical_ep_nb = train._canonical_ep_nb


@njit(parallel=True)
def _play_batch_parallel(
    seeds, white_files, black_files, search_depth, temp, temp_plies,
    draw_val, max_plies, W_h, b_h, W_o, b_o,
    out_us, out_them, out_ep, out_feats, out_netval,
    out_counts, out_winners, n_threads,
):
    n_games = seeds.shape[0]
    for tid in prange(n_threads):
        tt_keys = np.zeros(_TT_SIZE, dtype=np.uint64)
        tt_flags = np.zeros(_TT_SIZE, dtype=np.int8)
        tt_values = np.zeros(_TT_SIZE, dtype=np.float64)
        tt_moves = np.full(_TT_SIZE, -1, dtype=np.int32)
        moves_buf = np.empty((64, 3), dtype=np.uint64)
        move_scores = np.empty(64, dtype=np.float64)
        best_idx = np.empty(64, dtype=np.int64)
        tmp_feats = np.empty(_FEATURE_DIM, dtype=np.float64)
        moves_stack = np.empty((search_depth + 4, 64, 3), dtype=np.uint64)

        local_i = 0
        for g in range(tid, n_games, n_threads):
            if local_i % 64 == 0:
                tt_keys.fill(_U64_0)
            local_i += 1
            seed = seeds[g]
            white = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_files[g]))
            black = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_files[g]))
            us, them, ep = white, black, _U64_0
            turn_white = True
            winner_code = -1
            count = 0
            for ply in range(max_plies):
                if us == _U64_0:
                    winner_code = -1
                    break
                num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
                if num_moves == 0:
                    winner_code = -1
                    break
                ep_c = _canonical_ep_nb(ep, us)
                out_us[g, ply] = us
                out_them[g, ply] = them
                out_ep[g, ply] = ep_c
                _fill_features_nb(us, them, ep_c, out_feats[g, ply])
                out_netval[g, ply] = _mlp1_tanh_nb(out_feats[g, ply], W_h, b_h, W_o, b_o)

                best_score = -1.0
                tie_count = 0
                promo_found = False
                for k in range(num_moves):
                    fb, tb, fl = moves_buf[k, 0], moves_buf[k, 1], moves_buf[k, 2]
                    if tb & _RANK_8:
                        score = 1.0
                        promo_found = True
                    else:
                        cu, ct, ce = _apply_move_nb(us, them, ep_c, fb, tb, fl)
                        if not _has_legal_move_nb(cu, ct, ce):
                            score = 0.5
                        else:
                            opp = _search_1l_nb(
                                cu, ct, ce, search_depth - 1, 0.0, 1.0,
                                1.0, draw_val, W_h, b_h, W_o, b_o,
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
                count = ply + 1
                if temp > 0.0 and ply < temp_plies and not promo_found and best_score < 1.0:
                    total_w = 0.0
                    for k in range(num_moves):
                        w = math.exp((move_scores[k] - best_score) / temp)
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
                fb, tb, fl = moves_buf[chosen, 0], moves_buf[chosen, 1], moves_buf[chosen, 2]
                if tb & _RANK_8:
                    winner_code = 1 if turn_white else 0
                    break
                us, them, ep = _apply_move_nb(us, them, ep_c, fb, tb, fl)
                if not _has_legal_move_nb(us, them, ep):
                    winner_code = -1
                    break
                turn_white = not turn_white
            out_counts[g] = count
            out_winners[g] = winner_code


@njit(inline="always", cache=True)
def _sig(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(fastmath=True, cache=True)
def _ctz64(x):
    return train._msb64(x & (_U64_0 - x))


@njit(fastmath=True, cache=True)
def _bench_nnue96_2l_screlu(us_arr, them_arr, W1, b1, W2, b2, W_o, b_o):
    n = us_arr.shape[0]
    h1 = W1.shape[1]
    h2 = W2.shape[0]
    hid1 = np.empty(h1, dtype=np.float32)
    a1 = np.empty(h1, dtype=np.float32)
    mask48 = _U64(0x0000FFFFFFFFFFFF)
    acc = 0.0
    for k in range(n):
        for j in range(h1):
            hid1[j] = b1[j]
        bits = (us_arr[k] >> _U64(8)) & mask48
        while bits:
            sq = _ctz64(bits)
            bits &= bits - _U64(1)
            row = W1[sq]
            for j in range(h1):
                hid1[j] += row[j]
        bits = (them_arr[k] >> _U64(8)) & mask48
        while bits:
            sq = _ctz64(bits) + 48
            bits &= bits - _U64(1)
            row = W1[sq]
            for j in range(h1):
                hid1[j] += row[j]
        for j in range(h1):
            t = hid1[j]
            c = np.float32(0.0) if t <= np.float32(0.0) else (np.float32(1.0) if t >= np.float32(1.0) else t)
            a1[j] = c * c
        logit = b_o
        for j in range(h2):
            total = b2[j]
            for i in range(h1):
                total += W2[j, i] * a1[i]
            c = np.float32(0.0) if total <= np.float32(0.0) else (np.float32(1.0) if total >= np.float32(1.0) else total)
            logit += W_o[j] * (c * c)
        acc += _sig(float(logit))
    return acc


@njit(fastmath=True, cache=True)
def _bench_comb180_sparse_screlu(us_arr, them_arr, ep_arr, W_bin, W_v4, b_h, W_o, b_o):
    """Hybrid: sparse 96-bit lookup + dense 84 v4 features (f32)."""
    n = us_arr.shape[0]
    h = W_bin.shape[1]
    hid = np.empty(h, dtype=np.float32)
    feats64 = np.empty(84, dtype=np.float64)
    mask48 = _U64(0x0000FFFFFFFFFFFF)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats64)
        for j in range(h):
            hid[j] = b_h[j]
        bits = (us_arr[k] >> _U64(8)) & mask48
        while bits:
            sq = _ctz64(bits)
            bits &= bits - _U64(1)
            row = W_bin[sq]
            for j in range(h):
                hid[j] += row[j]
        bits = (them_arr[k] >> _U64(8)) & mask48
        while bits:
            sq = _ctz64(bits) + 48
            bits &= bits - _U64(1)
            row = W_bin[sq]
            for j in range(h):
                hid[j] += row[j]
        for i in range(84):
            fv = np.float32(feats64[i])
            if fv != np.float32(0.0):
                row = W_v4[i]
                for j in range(h):
                    hid[j] += row[j] * fv
        logit = b_o
        for j in range(h):
            t = hid[j]
            c = np.float32(0.0) if t <= np.float32(0.0) else (np.float32(1.0) if t >= np.float32(1.0) else t)
            logit += W_o[j] * (c * c)
        acc += _sig(float(logit))
    return acc


@njit(fastmath=True, cache=True)
def _bench_v4_1l_tanh_f32_skipzero(us_arr, them_arr, ep_arr, W_in, b_h, W_o, b_o):
    """Test how fast v4 84->H->1 becomes with (84,H) layout + skipzero + f32."""
    n = us_arr.shape[0]
    h = W_in.shape[1]
    hid = np.empty(h, dtype=np.float32)
    feats64 = np.empty(84, dtype=np.float64)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats64)
        for j in range(h):
            hid[j] = b_h[j]
        for i in range(84):
            fv = np.float32(feats64[i])
            if fv != np.float32(0.0):
                row = W_in[i]
                for j in range(h):
                    hid[j] += row[j] * fv
        logit = b_o
        for j in range(h):
            logit += W_o[j] * math.tanh(float(hid[j]))
        acc += _sig(float(logit))
    return acc


def main() -> None:
    W_h, b_h, W_o, b_o = load_model_arrays(REPO_ROOT / "ai_model.json")
    n_games = 4096
    max_plies = 70
    rng = np.random.default_rng(9999)
    wf = np.tile(np.repeat(np.arange(8, dtype=np.int64), 8), n_games // 64)
    bf = np.tile(np.tile(np.arange(8, dtype=np.int64), 8), n_games // 64)
    seeds = rng.integers(1, (1 << 62), size=n_games, dtype=np.uint64)

    out_us = np.zeros((n_games, max_plies), dtype=np.uint64)
    out_them = np.zeros((n_games, max_plies), dtype=np.uint64)
    out_ep = np.zeros((n_games, max_plies), dtype=np.uint64)
    out_feats = np.zeros((n_games, max_plies, _FEATURE_DIM), dtype=np.float32)
    out_netval = np.zeros((n_games, max_plies), dtype=np.float32)
    out_counts = np.zeros(n_games, dtype=np.int64)
    out_winners = np.zeros(n_games, dtype=np.int8)

    print(f"Generating {n_games} NEW-rule d3 games (tau=0.08, plies<10, 2 threads)...", flush=True)
    # Warmup 4 games
    _play_batch_parallel(
        seeds[:4], wf[:4], bf[:4], 3, 0.08, 10, 0.5, max_plies,
        W_h, b_h, W_o, b_o,
        out_us[:4], out_them[:4], out_ep[:4], out_feats[:4], out_netval[:4],
        out_counts[:4], out_winners[:4], 2,
    )
    t0 = time.monotonic()
    _play_batch_parallel(
        seeds, wf, bf, 3, 0.08, 10, 0.5, max_plies,
        W_h, b_h, W_o, b_o,
        out_us, out_them, out_ep, out_feats, out_netval,
        out_counts, out_winners, 2,
    )
    dt = time.monotonic() - t0
    w = int(np.sum(out_winners == 1))
    b = int(np.sum(out_winners == 0))
    d = int(np.sum(out_winners == -1))
    print(f"  Done in {dt:.1f}s | W={w} B={b} D={d} ({100*d/n_games:.2f}% draws)", flush=True)

    # Flatten into arrays
    total_n = int(np.sum(out_counts))
    us = np.empty(total_n, dtype=np.uint64)
    them = np.empty(total_n, dtype=np.uint64)
    ep = np.empty(total_n, dtype=np.uint64)
    v4 = np.empty((total_n, _FEATURE_DIM), dtype=np.float32)
    net_ship = np.empty(total_n, dtype=np.float32)
    outcome = np.empty(total_n, dtype=np.float32)
    ply = np.empty(total_n, dtype=np.int32)
    is_val = np.zeros(total_n, dtype=bool)
    pos = 0
    for g in range(n_games):
        c = int(out_counts[g])
        wc = int(out_winners[g])
        us[pos : pos + c] = out_us[g, :c]
        them[pos : pos + c] = out_them[g, :c]
        ep[pos : pos + c] = out_ep[g, :c]
        v4[pos : pos + c] = out_feats[g, :c]
        net_ship[pos : pos + c] = out_netval[g, :c]
        p_arr = np.arange(c, dtype=np.int32)
        ply[pos : pos + c] = p_arr
        if wc < 0:
            outcome[pos : pos + c] = 0.5
        else:
            tw = (p_arr % 2) == 0
            outcome[pos : pos + c] = np.where(tw == (wc == 1), 1.0, 0.0).astype(np.float32)
        if (g // 64) % 8 == 7:  # 12.5% val = 512 games (all 64 gaps x 8!)
            is_val[pos : pos + c] = True
        pos += c

    is_tr = ~is_val
    val_08 = ply[is_val] <= 8
    y_val = outcome[is_val]
    print(f"  Total pos={total_n} (train={np.sum(is_tr)}, val={np.sum(is_val)}, val 0-8={np.sum(val_08)})", flush=True)

    m_s_all = compute_metrics(net_ship[is_val], y_val)
    m_s_08 = compute_metrics(net_ship[is_val][val_08], y_val[val_08])
    print(f"  Shipped ai_model.json: 0-8 BCE={m_s_08['bce']:.4f} MSE={m_s_08['mse']:.4f} Err={100*m_s_08['sign_err']:.2f}% | All BCE={m_s_all['bce']:.4f} MSE={m_s_all['mse']:.4f} Err={100*m_s_all['sign_err']:.2f}%\n", flush=True)

    # Build feature matrices
    nnue96 = extract_nnue_features(us, them, ep, include_ep=False)
    # Fast 22 tactical scalars from v4 (no per-file bloat!):
    # counts/diff (32-34), prog diff (37), max (38-39), passed (40-41), rank7/2 (42-43),
    # ep (44), hanging (47-48), unstoppable (53-54), race_min/diff/win (64-67),
    # passed_min/diff (68-70), mobility (71-72), clear_race (80)
    fast_idx = np.array([32,33,34,37,38,39,40,41,42,43,44,47,48,53,54,64,65,66,67,68,69,70,71,72,80], dtype=np.int64)
    nnue96_f25 = np.concatenate([nnue96, v4[:, fast_idx]], axis=1)
    comb180 = np.concatenate([nnue96, v4], axis=1)

    m96 = build_nnue_mirror_idx(False)
    m121 = np.concatenate([m96, np.arange(96, 121, dtype=np.int64)])
    m180 = np.concatenate([m96, 96 + _MIRROR_V4])

    feats_map = {
        "v4_84": (v4, _MIRROR_V4),
        "nnue_96": (nnue96, m96),
        "nnue_96+25": (nnue96_f25, m121),
        "comb_180": (comb180, m180),
    }

    y_tr_aug = np.concatenate([outcome[is_tr], outcome[is_tr]])

    def aug(X, midx):
        sub = X[is_tr]
        return np.concatenate([sub, sub[:, midx]], axis=0)

    configs = [
        ("v4_84 -> 32 -> 1 tanh (ft)", "v4_84", (32,), "tanh", 5e-4, 1e-4, 10, True),
        ("v4_84 -> 32 -> 1 tanh", "v4_84", (32,), "tanh", 2.5e-3, 1e-3, 18, False),
        ("v4_84 -> 64 -> 1 relu", "v4_84", (64,), "relu", 2.5e-3, 1e-3, 18, False),
        ("v4_84 -> 64 -> 32 -> 1 screlu", "v4_84", (64, 32), "screlu", 2e-3, 2e-3, 18, False),
        ("nnue_96 -> 128 -> 1 screlu", "nnue_96", (128,), "screlu", 2e-3, 5e-3, 15, False),
        ("nnue_96 -> 64 -> 32 -> 1 screlu", "nnue_96", (64, 32), "screlu", 2e-3, 5e-3, 15, False),
        ("nnue_96+25 -> 64 -> 1 screlu", "nnue_96+25", (64,), "screlu", 2e-3, 3e-3, 15, False),
        ("nnue_96+25 -> 128 -> 1 screlu", "nnue_96+25", (128,), "screlu", 2e-3, 5e-3, 15, False),
        ("comb_180 -> 64 -> 1 screlu", "comb_180", (64,), "screlu", 2e-3, 3e-3, 15, False),
        ("comb_180 -> 128 -> 1 screlu", "comb_180", (128,), "screlu", 2e-3, 5e-3, 15, False),
        ("comb_180 -> 64 -> 32 -> 1 screlu", "comb_180", (64, 32), "screlu", 2e-3, 5e-3, 15, False),
    ]

    print("=== 4,096-game scaling comparison (mirror-aug, NEW rule, game-split val) ===", flush=True)
    print(f"{'Model':32s} | {'Params':>6s} | {'0-8 BCE':>7s} | {'0-8 MSE':>7s} | {'0-8 Err':>7s} | {'All BCE':>7s} | {'All MSE':>7s} | {'All Err':>7s} | {'Ep':>2s} | {'s':>4s}", flush=True)
    res_list = []
    for label, fkey, hid, act, lr, wd, epochs, is_ft in configs:
        X_all, midx = feats_map[fkey]
        X_tr = aug(X_all, midx)
        X_va = X_all[is_val]
        m = FastMLP(X_all.shape[1], hid, act, seed=42)
        if is_ft:
            m.Ws = [W_h.astype(np.float32).copy(), W_o.astype(np.float32)[None, :].copy()]
            m.bs = [b_h.astype(np.float32).copy(), np.array([b_o], dtype=np.float32)]
        res = m.fit(
            X_tr, y_tr_aug, X_va, y_val,
            epochs=epochs, batch_size=512, lr=lr, wd=wd, seed=42,
            val_mask_08=val_08,
        )
        # Also check TTA
        p1 = m.predict(X_va)
        p2 = m.predict(X_va[:, midx])
        ptta = 0.5 * (p1 + p2)
        tta_08 = compute_metrics(ptta[val_08], y_val[val_08])
        tta_all = compute_metrics(ptta, y_val)
        res["label"] = label
        res["tta_0_8"] = tta_08
        res["tta_all"] = tta_all
        res_list.append(res)
        m08, ma = res["val_0_8"], res["val_all"]
        print(
            f"{label:32s} | {res['params']:6d} | {m08['bce']:7.4f} | {m08['mse']:7.4f} | {100*m08['sign_err']:6.2f}% | "
            f"{ma['bce']:7.4f} | {ma['mse']:7.4f} | {100*ma['sign_err']:6.2f}% | {res['best_epoch']:2d} | {res['wall_s']:4.1f}",
            flush=True,
        )

    # Extra speed benchmarks
    print("\n=== Extra Numba leaf-eval speed benchmarks (single-thread, 20k x 10 reps) ===", flush=True)
    us_b, th_b, ep_b = us[:20000].copy(), them[:20000].copy(), ep[:20000].copy()
    rn = np.random.default_rng(1)
    def bench(name, fn, *args, reps=10):
        fn(*args)
        t0 = time.monotonic()
        for _ in range(reps):
            fn(*args)
        ns = (time.monotonic() - t0) / (reps * len(us_b)) * 1e9
        print(f"  {name:38s}: {ns:7.1f} ns/leaf  ({1e9/ns/1e6:5.2f} M leaves/s)", flush=True)
        return ns

    spd = {}
    for h1, h2 in ((64, 32), (128, 32)):
        W1 = rn.normal(0, 0.1, (96, h1)).astype(np.float32)
        b1 = np.zeros(h1, dtype=np.float32)
        W2 = rn.normal(0, 0.1, (h2, h1)).astype(np.float32)
        b2 = np.zeros(h2, dtype=np.float32)
        Wo = rn.normal(0, 0.1, h2).astype(np.float32)
        spd[f"nnue96_sparse->{h1}->{h2}->1_screlu_f32"] = bench(f"nnue96 sparse->{h1}->{h2}->1 screlu (f32)", _bench_nnue96_2l_screlu, us_b, th_b, W1, b1, W2, b2, Wo, np.float32(0.0))
    for h in (32, 64, 128):
        Wb = rn.normal(0, 0.1, (96, h)).astype(np.float32)
        Wv = rn.normal(0, 0.1, (84, h)).astype(np.float32)
        bh = np.zeros(h, dtype=np.float32)
        Wo = rn.normal(0, 0.1, h).astype(np.float32)
        spd[f"comb180_sparse->{h}->1_screlu_f32"] = bench(f"comb180 sparse->{h}->1 screlu (f32)", _bench_comb180_sparse_screlu, us_b, th_b, ep_b, Wb, Wv, bh, Wo, np.float32(0.0))
    for h in (32, 64):
        Wi = rn.normal(0, 0.1, (84, h)).astype(np.float32)
        bh = np.zeros(h, dtype=np.float32)
        Wo = rn.normal(0, 0.1, h).astype(np.float32)
        spd[f"v4_skipzero->{h}->1_tanh_f32"] = bench(f"v4 skipzero->{h}->1 tanh (f32)", _bench_v4_1l_tanh_f32_skipzero, us_b, th_b, ep_b, Wi, bh, Wo, np.float32(0.0))

    (OUT_DIR / "scale_4k_results.json").write_text(json.dumps({
        "n_games": n_games,
        "W": w, "B": b, "D": d,
        "shipped": {"val_0_8": m_s_08, "val_all": m_s_all},
        "models": res_list,
        "extra_speeds": spd,
    }, indent=2))
    print(f"\nSaved scale_4k_results.json to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
