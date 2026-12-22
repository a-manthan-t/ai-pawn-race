"""Tier 4 10k-Generation (400,000 total games) On-Policy Self-Play Trainer.

Continues from the 106,496 games (~2,662 gens) completed in Round 0-4 and
generates 293,504 additional NEW-rule games (184,320 d3 + 109,184 d4) to reach
EXACTLY 400,000 total games (= 10,000 generations at 40 games/gen).

Trains on-policy with comb180_256 (warm-started from final_comb180_256) and
also trains final comb180_128_10k, comb180_256_10k, and nnue96_256_10k on the
same final ~2.4M-position rolling buffer for a clean apples-to-apples shootout.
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
CKPT = OUT / "ckpt_10k"
CKPT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "numba_cache"
CACHE.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(CACHE)
os.environ["NUMBA_NUM_THREADS"] = "8"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

import numpy as np

import ai
import pawnrace as pr
from tier4_round0 import (
    _FEATURE_DIM,
    _MIRROR_COMB,
    _MIRROR_NNUE,
    extract_nnue_features,
    match_d6_parallel,
    train_mlp,
    wilson_ci,
)
from tier4_iter_train import (
    generate_games_kind_parallel,
    match_perturbed_parallel,
)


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
    rng_np = np.random.default_rng(202610)

    pw_wf = np.array([pairs[i % 64][0] for i in range(128)], dtype=np.int64)
    pw_bf = np.array([pairs[i % 64][1] for i in range(128)], dtype=np.int64)
    pw_seeds = rng_np.integers(1, 2**62, size=128, dtype=np.uint64)

    r0_data = np.load(OUT / "round0_data.npz")
    va_us = r0_data["va_us"]
    va_th = r0_data["va_th"]
    va_v4 = r0_data["va_v4"]
    va_y = r0_data["va_y"]
    va_ply = r0_data["va_ply"]
    va_nnue = extract_nnue_features(va_us, va_th)
    va_comb = np.concatenate([va_nnue, va_v4], axis=1)

    # Start generator from r4_comb180_128 (fast d3/d4 self-play), then switch to comb180_256 for final d4 rounds.
    m128_0 = np.load(OUT / "r4_comb180_128_screlu.npz")
    g128_W = np.ascontiguousarray(m128_0["W_hT"].astype(np.float32))
    g128_bh = np.ascontiguousarray(m128_0["b_h"].astype(np.float32))
    g128_Wo = np.ascontiguousarray(m128_0["W_o"].astype(np.float32))
    g128_bo = float(m128_0["b_o"][0])

    m256_0 = np.load(OUT / "final_comb180_256.npz")
    g256_W = np.ascontiguousarray(m256_0["W_hT"].astype(np.float32))
    g256_bh = np.ascontiguousarray(m256_0["b_h"].astype(np.float32))
    g256_Wo = np.ascontiguousarray(m256_0["W_o"].astype(np.float32))
    g256_bo = float(m256_0["b_o"][0])

    # Cap rolling buffer to ~2.4M positions for fast fits & safe RAM.
    MAX_BUF_POS = 2_400_000
    replay: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
        (r0_data["tr_us"], r0_data["tr_th"], r0_data["tr_v4"], r0_data["tr_y"], r0_data["tr_ply"])
    ]
    total_games = 106_496  # from Rounds 0-4

    def generate_round(round_idx: int, n_games: int, depth: int, temp: float, blend_sv: float, W, bh, Wo, bo):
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
            2, W, bh, Wo, bo,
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
            f"[R{round_idx:02d}] +{n_games}g d{depth} tau={temp:.3f} ({len(arrs[0])} pos) in {dt:.1f}s | W/B/D={nw}/{nb}/{nd} ({100*nd/n_games:.2f}%)",
            flush=True,
        )
        return arrs

    # Warmup
    _d = 8
    _z_u = np.zeros((_d, 80), dtype=np.uint64)
    _z_f = np.zeros((_d, 80, _FEATURE_DIM), dtype=np.float32)
    _z_sv = np.zeros((_d, 80), dtype=np.float32)
    _z_c = np.zeros(_d, dtype=np.int64)
    _z_w = np.zeros(_d, dtype=np.int8)
    generate_games_kind_parallel(
        np.arange(1, 9, dtype=np.uint64), m_wf[:8], m_bf[:8], 3, 0.05, 10, 80,
        2, g128_W, g128_bh, g128_Wo, g128_bo,
        _z_u, _z_u.copy(), _z_u.copy(), _z_f, _z_sv, _z_c, _z_w, 8,
    )
    match_d6_parallel(m_wf[:1], m_bf[:1], 6, 0.98, 2, g128_W, g128_bh, g128_Wo, g128_bo, 0, s_WhT, s_bh, s_Wo, s_bo, 8)
    match_perturbed_parallel(pw_wf[:1], pw_bf[:1], pw_seeds[:1], 6, 0.98, 2, g128_W, g128_bh, g128_Wo, g128_bo, 0, s_WhT, s_bh, s_Wo, s_bo, 8)

    # 184,320 d3 + 109,184 d4 = 293,504 -> total EXACTLY 400,000 games (10,000 generations!)
    schedule = [
        # (round, n_games, depth, temp, blend_sv, epochs, lr, lr_end, gen_model)
        (5, 36864, 3, 0.060, 0.30, 3, 8e-4, 2e-4, "128"),
        (6, 36864, 3, 0.055, 0.30, 3, 7e-4, 1.5e-4, "128"),
        (7, 36864, 3, 0.050, 0.30, 3, 6e-4, 1.5e-4, "128"),
        (8, 36864, 3, 0.045, 0.30, 3, 5e-4, 1e-4, "128"),
        (9, 36864, 3, 0.040, 0.30, 3, 5e-4, 1e-4, "128"),
        (10, 36395, 4, 0.040, 0.35, 4, 5e-4, 1e-4, "128"),
        (11, 36395, 4, 0.035, 0.35, 4, 4e-4, 8e-5, "128"),
        (12, 36394, 4, 0.030, 0.35, 4, 3e-4, 5e-5, "256"),
    ]

    log_rows = []
    for r_idx, ng, dep, tau, bsv, eps, lr, lr_end, gmod in schedule:
        if gmod == "256":
            arrs = generate_round(r_idx, ng, dep, tau, bsv, g256_W, g256_bh, g256_Wo, g256_bo)
        else:
            arrs = generate_round(r_idx, ng, dep, tau, bsv, g128_W, g128_bh, g128_Wo, g128_bo)
        total_games += ng
        replay.append(arrs)
        while sum(len(x[0]) for x in replay) > MAX_BUF_POS and len(replay) > 1:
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
        # Update 128-wide
        w128, st128 = train_mlp(
            b_comb, b_y, b_w, va_comb, va_y, va_ply, _MIRROR_COMB,
            h_dim=128, act="screlu", epochs=eps, batch_size=512,
            lr=lr, lr_end=lr_end, wd=1e-3, ema_decay=0.999, seed=200 + r_idx,
            init_params=(g128_W, g128_bh, g128_Wo, np.array([g128_bo], dtype=np.float32)),
        )
        g128_W = np.ascontiguousarray(w128["W_hT"].astype(np.float32))
        g128_bh = np.ascontiguousarray(w128["b_h"].astype(np.float32))
        g128_Wo = np.ascontiguousarray(w128["W_o"].astype(np.float32))
        g128_bo = float(w128["b_o"])

        # Update 256-wide
        w256, st256 = train_mlp(
            b_comb, b_y, b_w, va_comb, va_y, va_ply, _MIRROR_COMB,
            h_dim=256, act="screlu", epochs=eps, batch_size=512,
            lr=lr * 0.85, lr_end=lr_end, wd=1e-3, ema_decay=0.999, seed=300 + r_idx,
            init_params=(g256_W, g256_bh, g256_Wo, np.array([g256_bo], dtype=np.float32)),
        )
        g256_W = np.ascontiguousarray(w256["W_hT"].astype(np.float32))
        g256_bh = np.ascontiguousarray(w256["b_h"].astype(np.float32))
        g256_Wo = np.ascontiguousarray(w256["W_o"].astype(np.float32))
        g256_bo = float(w256["b_o"])
        dt_tr = time.monotonic() - t0

        np.savez(CKPT / f"r{r_idx:02d}_comb180_128.npz", W_hT=g128_W, b_h=g128_bh, W_o=g128_Wo, b_o=np.array([g128_bo], dtype=np.float32), kind=np.array([2]))
        np.savez(CKPT / f"r{r_idx:02d}_comb180_256.npz", W_hT=g256_W, b_h=g256_bh, W_o=g256_Wo, b_o=np.array([g256_bo], dtype=np.float32), kind=np.array([2]))

        w128_p, d128_p, l128_p = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, 6, 0.98, 2, g128_W, g128_bh, g128_Wo, g128_bo, 0, s_WhT, s_bh, s_Wo, s_bo, 8)
        w256_p, d256_p, l256_p = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, 6, 0.98, 2, g256_W, g256_bh, g256_Wo, g256_bo, 0, s_WhT, s_bh, s_Wo, s_bo, 8)
        sc128 = (w128_p + 0.5 * d128_p) / 256.0
        sc256 = (w256_p + 0.5 * d256_p) / 256.0
        gens = total_games / 40.0
        print(
            f"  [total={total_games}g ({gens:.0f} gens)] buf={len(b_y)} tr={dt_tr:.1f}s | "
            f"128: p0-8={st128['early_tta_bce']:.4f} all={st128['all_bce']:.4f} pert_d6={w128_p}-{d128_p}-{l128_p} ({100*sc128:.1f}%) | "
            f"256: p0-8={st256['early_tta_bce']:.4f} all={st256['all_bce']:.4f} pert_d6={w256_p}-{d256_p}-{l256_p} ({100*sc256:.1f}%)",
            flush=True,
        )
        log_rows.append({
            "round": r_idx, "total_games": total_games, "gens_equiv": gens,
            "128": {"stats": st128, "pert_d6_256": [w128_p, d128_p, l128_p, sc128]},
            "256": {"stats": st256, "pert_d6_256": [w256_p, d256_p, l256_p, sc256]},
        })

    # Also train pure nnue96_256 on the final 10k-gen rolling buffer
    print("\n=== Training pure nnue96_256 on final 10k buffer ===", flush=True)
    b_us = np.concatenate([x[0] for x in replay])
    b_th = np.concatenate([x[1] for x in replay])
    b_ply = np.concatenate([x[4] for x in replay])
    b_y = np.concatenate([x[3] for x in replay])
    b_nnue = extract_nnue_features(b_us, b_th)
    b_w = np.where(b_ply <= 8, 3.0, 1.0).astype(np.float32)
    nn_init = np.load(OUT / "final_nnue96_256.npz")
    wn, stn = train_mlp(
        b_nnue, b_y, b_w, va_nnue, va_y, va_ply, _MIRROR_NNUE,
        h_dim=256, act="screlu", epochs=6, batch_size=512,
        lr=8e-4, lr_end=5e-5, wd=1e-3, ema_decay=0.999, seed=909,
        init_params=(nn_init["W_hT"].astype(np.float32), nn_init["b_h"].astype(np.float32), nn_init["W_o"].astype(np.float32), np.array([float(nn_init["b_o"][0])], dtype=np.float32)),
    )
    gn_W = np.ascontiguousarray(wn["W_hT"].astype(np.float32))
    gn_bh = np.ascontiguousarray(wn["b_h"].astype(np.float32))
    gn_Wo = np.ascontiguousarray(wn["W_o"].astype(np.float32))
    gn_bo = float(wn["b_o"])
    np.savez(CKPT / "final_nnue96_256_10k.npz", W_hT=gn_W, b_h=gn_bh, W_o=gn_Wo, b_o=np.array([gn_bo], dtype=np.float32), kind=np.array([1]))

    # Final multi-depth shootout (d6/d7/d8, 128g canon + 256g perturbed)
    print("\n=== FINAL 10k-GEN SHOOTOUT vs c5_shipped ===", flush=True)
    cands = {
        "comb180_128_10k": (2, g128_W, g128_bh, g128_Wo, g128_bo),
        "comb180_256_10k": (2, g256_W, g256_bh, g256_Wo, g256_bo),
        "nnue96_256_10k": (1, gn_W, gn_bh, gn_Wo, gn_bo),
    }
    shootout = {}
    for depth in (6, 7, 8):
        shootout[f"d{depth}"] = {}
        for name, (k, W, bh, Wo, bo) in cands.items():
            wc, dc, lc = match_d6_parallel(m_wf, m_bf, depth, 0.98, k, W, bh, Wo, bo, 0, s_WhT, s_bh, s_Wo, s_bo, 8)
            wp, dp, lp = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, depth, 0.98, k, W, bh, Wo, bo, 0, s_WhT, s_bh, s_Wo, s_bo, 8)
            scc = (wc + 0.5 * dc) / 128.0
            scp = (wp + 0.5 * dp) / 256.0
            lo, hi = wilson_ci(wp + 0.5 * dp, 256)
            print(f"  d{depth} {name:16s} vs c5: canon={wc}-{dc}-{lc} ({100*scc:.1f}%) | pert256={wp}-{dp}-{lp} ({100*scp:.1f}% [{100*lo:.1f},{100*hi:.1f}])", flush=True)
            shootout[f"d{depth}"][name] = {"canon": [wc, dc, lc, scc], "pert256": [wp, dp, lp, scp, [lo, hi]]}

    print("\n=== FINAL 10k-GEN HEAD-TO-HEAD (pert256) ===", flush=True)
    h2h = {}
    for a, b in (("comb180_256_10k", "comb180_128_10k"), ("comb180_256_10k", "nnue96_256_10k"), ("comb180_128_10k", "nnue96_256_10k")):
        ka, Wa, bha, Woa, boa = cands[a]
        kb, Wb, bhb, Wob, bob = cands[b]
        w6, d6, l6 = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, 6, 0.98, ka, Wa, bha, Woa, boa, kb, Wb, bhb, Wob, bob, 8)
        w7, d7, l7 = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, 7, 0.98, ka, Wa, bha, Woa, boa, kb, Wb, bhb, Wob, bob, 8)
        sc6 = (w6 + 0.5 * d6) / 256.0
        sc7 = (w7 + 0.5 * d7) / 256.0
        print(f"  {a:16s} vs {b:16s}: d6={w6}-{d6}-{l6} ({100*sc6:.1f}%) | d7={w7}-{d7}-{l7} ({100*sc7:.1f}%)", flush=True)
        h2h[f"{a}_vs_{b}"] = {"d6": [w6, d6, l6, sc6], "d7": [w7, d7, l7, sc7]}

    # Also compare 10k vs 2.6k (r4/final)
    print("\n=== 10k-GEN vs 2.6k-GEN (pert256) ===", flush=True)
    old128 = np.load(OUT / "r4_comb180_128_screlu.npz")
    old256 = np.load(OUT / "final_comb180_256.npz")
    for label, new_t, old_d in (
        ("comb180_128", cands["comb180_128_10k"], old128),
        ("comb180_256", cands["comb180_256_10k"], old256),
    ):
        kn, Wn, bhn, Won, bon = new_t
        w6, d6, l6 = match_perturbed_parallel(
            pw_wf, pw_bf, pw_seeds, 6, 0.98, kn, Wn, bhn, Won, bon,
            2, old_d["W_hT"].astype(np.float32), old_d["b_h"].astype(np.float32), old_d["W_o"].astype(np.float32), float(old_d["b_o"][0]), 8,
        )
        w7, d7, l7 = match_perturbed_parallel(
            pw_wf, pw_bf, pw_seeds, 7, 0.98, kn, Wn, bhn, Won, bon,
            2, old_d["W_hT"].astype(np.float32), old_d["b_h"].astype(np.float32), old_d["W_o"].astype(np.float32), float(old_d["b_o"][0]), 8,
        )
        print(f"  {label}_10k vs 2.6k: d6={w6}-{d6}-{l6} ({100*(w6+0.5*d6)/256:.1f}%) | d7={w7}-{d7}-{l7} ({100*(w7+0.5*d7)/256:.1f}%)", flush=True)

    (OUT / "summary_10k.json").write_text(json.dumps({
        "total_games": total_games,
        "gens_equiv": total_games / 40.0,
        "log": log_rows,
        "nnue96_256_stats": stn,
        "shootout": shootout,
        "h2h": h2h,
        "wall_s": time.monotonic() - t_all,
    }, indent=2))
    print(f"Total 10k training wall: {time.monotonic()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
