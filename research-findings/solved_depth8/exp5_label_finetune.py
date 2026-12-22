"""Experiment 5: offline fine-tune ablation on exp2 self-play positions.

Tests label quality (exact W/L labels for exactly-solved positions) and
replay filtering (drop solved positions) on value calibration and exports
models for d6 match evaluation.

Uses exp2_d3_t003.npz positions (512 games, depth 3 softmax temp 0.03).
Train/val split by game index (val = every 4th game).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SNAP))
import ai
import train
import train_1layer as t1

MODEL_PATH = SNAP / "ai_model.json"
MIDX = train._MIRROR_IDX


def bce(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def predict_weights(weights, feats):
    W_h = weights[0]
    b_h = weights[1]
    W_o = weights[2]
    b_o = float(weights[3][0])
    h = np.tanh(feats @ W_h.T + b_h)
    logits = h @ W_o + b_o
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "results" / "exp2_d3_t003.npz")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "exp5_models")
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--replay-sample", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-end", type=float, default=0.0001)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    d = np.load(args.data)
    counts = d["counts"]
    n = len(counts); maxp = d["us"].shape[1]
    valid = np.arange(maxp)[None, :] < counts[:, None]
    er = d["exact_res"]
    features = d["features"]
    outcomes = d["outcomes"]
    ply = np.broadcast_to(np.arange(maxp)[None, :], (n, maxp))
    solved = valid & (er >= 0)
    exact_y = (er == 1).astype(np.float64)
    # Split by game index
    val_games = np.array([i % 4 == 0 for i in range(n)])
    # Build flat train / val pools (via valid mask)
    def flatten(game_mask, include_mask):
        gidx, pidx = np.where(valid & include_mask & game_mask[:, None])
        return gidx, pidx
    train_g, train_p = flatten(~val_games, np.ones_like(valid))
    val_g, val_p = flatten(val_games, np.ones_like(valid))
    train_f = features[train_g, train_p]
    train_o = outcomes[train_g, train_p]
    train_solved = solved[train_g, train_p]
    train_y = exact_y[train_g, train_p]
    train_ply = ply[train_g, train_p]
    val_f = features[val_g, val_p]
    val_o = outcomes[val_g, val_p]
    val_solved = solved[val_g, val_p]
    val_y = exact_y[val_g, val_p]
    val_ply = ply[val_g, val_p]
    print("train", train_f.shape, "val", val_f.shape,
          "val solved", int(val_solved.sum()), flush=True)

    # Mirror training pool
    pool_f = np.concatenate((train_f, train_f[:, MIDX]), axis=0)
    pool_o = np.concatenate((train_o, train_o), axis=0)
    pool_solved = np.concatenate((train_solved, train_solved), axis=0)
    pool_y = np.concatenate((train_y, train_y), axis=0)
    pool_ply = np.concatenate((train_ply, train_ply), axis=0)

    # Precompute sampling indices for paired comparison across variants
    rng_idx = random.Random(args.seed)
    n_steps = args.generations
    # Only include samples from pools that contain each variant's mask; for
    # comparability use the full pool and mask targets.
    sample_lists = [
        rng_idx.sample(range(len(pool_f)), min(args.replay_sample, len(pool_f)))
        for _ in range(n_steps)
    ]

    variants = {
        "shipped": None,
        "td_all": {"filter": "all", "exact": False},
        "exact_all": {"filter": "all", "exact": True},
        "exact_tail12": {"filter": "all", "exact": "tail12"},
        "pre_only_td": {"filter": "pre", "exact": False},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    cal_val = {
        "solved": val_solved,
        "val_y": val_y,
        "val_ply": val_ply,
    }
    for name, cfg in variants.items():
        model = t1.OneLayerValueNetwork.load(MODEL_PATH)
        np_weights = [
            np.asarray(model.hidden_weights, dtype=np.float64),
            np.asarray(model.hidden_bias, dtype=np.float64),
            np.asarray(model.output_weights, dtype=np.float64),
            [float(model.output_bias)],
        ]
        hidden = int(np_weights[0].shape[0])
        np_opt = [
            np.zeros((hidden, 77), dtype=np.float64),
            np.zeros((hidden, 77), dtype=np.float64),
            np.zeros(hidden, dtype=np.float64),
            np.zeros(hidden, dtype=np.float64),
            np.zeros(hidden, dtype=np.float64),
            np.zeros(hidden, dtype=np.float64),
            [0.0], [0.0],
        ]
        rng_fit = random.Random(args.seed + 17)
        steps = 0
        if cfg is not None:
            # Optional pre filter: restrict training pool to unsolved positions
            if cfg["filter"] == "pre":
                keep = ~pool_solved
                idx_map = np.where(keep)[0]
            else:
                idx_map = np.arange(len(pool_f))
            for gen in range(n_steps):
                progress = gen / max(1, n_steps - 1)
                lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (
                    1 + math.cos(math.pi * progress)
                )
                # Sample from the full paired sample list, then restrict
                base_idx = np.asarray(sample_lists[gen], dtype=np.int64)
                if cfg["filter"] == "pre":
                    # resample uniformly from pre-only pool (paired seeds still)
                    local = rng_fit.sample(range(len(idx_map)), min(args.replay_sample, len(idx_map)))
                    sel = idx_map[np.asarray(local, dtype=np.int64)]
                else:
                    sel = base_idx
                f_batch = pool_f[sel]
                if cfg["exact"] is True:
                    tgt = np.where(pool_solved[sel], pool_y[sel], pool_o[sel])
                elif cfg["exact"] == "tail12":
                    mask = pool_solved[sel] & (pool_ply[sel] >= 12)
                    tgt = np.where(mask, pool_y[sel], pool_o[sel])
                else:
                    tgt = pool_o[sel]
                loss, steps = t1._fit_numpy_arrays_1l(
                    f_batch, tgt, np_weights, np_opt,
                    epochs=1, batch_size=32, learning_rate=lr, l2=1e-4,
                    rng=rng_fit, steps=steps,
                )
        # evaluate calibration
        pv = predict_weights(np_weights, val_f)
        p_sol = pv[val_solved]
        y_sol = val_y[val_solved]
        metrics = {
            "bce_exact_solved": float(bce(p_sol, y_sol).mean()),
            "mse_exact_solved": float(((p_sol - y_sol) ** 2).mean()),
            "sign_err_solved": float(((p_sol > 0.5) != (y_sol > 0.5)).mean()),
            "bce_vs_td_all": float(bce(pv, val_o).mean()),
        }
        # early solved (ply 8-12) metrics
        em = val_solved & (val_ply >= 8) & (val_ply <= 12)
        if em.any():
            pv_em = pv[em]; y_em = val_y[em]
            metrics["bce_exact_early812"] = float(bce(pv_em, y_em).mean())
            metrics["mse_exact_early812"] = float(((pv_em - y_em) ** 2).mean())
            metrics["sign_err_early812"] = float(((pv_em > 0.5) != (y_em > 0.5)).mean())
        summary[name] = metrics
        if cfg is not None:
            path = args.out_dir / f"{name}.json"
            out_model = t1.OneLayerValueNetwork(
                input_dim=77,
                hidden_dim=int(np_weights[0].shape[0]),
                hidden_weights=np_weights[0].tolist(),
                hidden_bias=np_weights[1].tolist(),
                output_weights=np_weights[2].tolist(),
                output_bias=float(np_weights[3][0]),
            )
            out_model.save(path)
            summary[name]["model_path"] = str(path)
        print(name, json.dumps(metrics), flush=True)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
