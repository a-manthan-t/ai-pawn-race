"""Experiment 2: training-like self-play (depth 3 softmax / depth 1 epsilon)
position distribution, cheap solvedness detectors, and exact-solvability
analysis.

Generates fresh games with the snapshot shipped model (1-layer), then solves
every visited position with the exact win/loss solver under a node budget.
Writes a summary JSON and a compact npz of per-position labels.

Usage (run when CPU idle for timing accuracy):
  NUMBA_NUM_THREADS=8 .venv/bin/python exp2_training_games.py \
      --games 512 --depth 3 --temperature 0.03 --out results/exp2_d3_t003
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SNAP))

import ai
import pawnrace as pr
import sim_lib as sl
import analyze_lib as al

MODEL_PATH = SNAP / "ai_model.json"


def _wilson(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / denom
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (100 * (c - h), 100 * (c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.03)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--budget", type=int, default=200_000)
    ap.add_argument("--max-plies", type=int, default=64)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "exp2_d3_t003")
    args = ap.parse_args()

    t0 = time.monotonic()
    data = sl.simulate_games(
        MODEL_PATH,
        games=args.games,
        seed=args.seed,
        depth=args.depth,
        epsilon=args.epsilon,
        temperature=args.temperature,
        td_lambda=0.9,
        discount=1.0,
        max_plies=args.max_plies,
        threads=args.threads,
    )
    gen_time = time.monotonic() - t0
    counts = data["counts"]
    n = int(counts.shape[0])
    maxp = int(counts.max())
    print(f"generated {n} games in {gen_time:.2f}s, mean plies {counts.mean():.2f}, max {maxp}", flush=True)

    t0 = time.monotonic()
    res, nodes = al.analyze_games(
        data, budget=args.budget, threads=args.threads, tt_size=1 << 18
    )
    ana_time = time.monotonic() - t0
    print(f"analyzed in {ana_time:.2f}s", flush=True)

    valid = np.arange(data["us"].shape[1])[None, :] < counts[:, None]
    plies_all = np.arange(data["us"].shape[1])[None, :]
    # Restrict outputs to max count (compact)
    slc = slice(0, maxp)
    counts_c = counts
    valid = plies_all[:, slc] < counts[:, None]
    arrays = {
        "us": data["us"][:, slc],
        "them": data["them"][:, slc],
        "ep": data["ep"][:, slc],
        "moves": data["moves"][:, slc],
        "features": data["features"][:, slc],
        "values": data["values"][:, slc],
        "outcomes": data["outcomes"][:, slc],
        "root_scores": data["root_scores"][:, slc],
        "num_moves": data["num_moves"][:, slc],
        "pawns": data["pawns"][:, slc],
        "counts": counts,
        "winners": data["winners"],
        "white_files": data["white_files"],
        "black_files": data["black_files"],
        "exact_res": res[:, slc],
        "exact_nodes": nodes[:, slc],
    }
    np.savez_compressed(args.out.with_suffix(".npz"), **arrays)

    total_plies = int(counts.sum())
    summary = {
        "games": n,
        "depth": args.depth,
        "temperature": args.temperature,
        "epsilon": args.epsilon,
        "seed": args.seed,
        "budget": args.budget,
        "gen_seconds": gen_time,
        "analyze_seconds": ana_time,
        "total_plies": total_plies,
        "mean_plies": float(counts.mean()),
        "median_plies": float(np.median(counts)),
        "exact_solved_fraction": float((res[:, slc][valid] >= 0).mean()),
    }
    er = res[:, slc]
    en = nodes[:, slc]
    for budget in (2_000, 5_000, 20_000, 50_000, 100_000, 200_000):
        solved = (er >= 0) & (en <= budget)
        summary[f"solved_frac_{budget}"] = float(solved[valid].mean())
        # per-game first ply after which every remaining position is solvable
        firsts = []
        for i in range(n):
            c = int(counts_c[i])
            row = solved[i, :c]
            bad = np.where(~row)[0]
            first = 0 if len(bad) == 0 else int(bad[-1] + 1)
            if first < c:
                firsts.append((first, c))
        summary[f"all_after_first_count_{budget}"] = len(firsts)
        summary[f"mean_first_all_solved_ply_{budget}"] = (
            float(np.mean([f for f, _ in firsts])) if firsts else None
        )
        summary[f"post_decision_fraction_{budget}"] = (
            float(sum(c - f for f, c in firsts) / total_plies) if firsts else 0.0
        )
        summary[f"games_solved_at_ply0_{budget}"] = int(
            sum(int(counts_c[i]) == 0 or solved[i, 0] for i in range(n))
        )

    # Per-ply breakdown
    by_ply = {}
    for ply in range(maxp):
        m = valid[:, ply]
        if not m.any():
            continue
        pv = data["values"][m, ply]
        po = data["outcomes"][m, ply]
        pe = er[m, ply]
        pn = en[m, ply]
        bce = -(po * np.log(np.clip(pv, 1e-12, 1 - 1e-12)) + (1 - po) * np.log(np.clip(1 - pv, 1e-12, 1 - 1e-12)))
        by_ply[str(ply)] = {
            "count": int(m.sum()),
            "mean_pawns": float(data["pawns"][m, ply].mean()),
            "mean_moves": float(data["num_moves"][m, ply].mean()),
            "mean_root_score": float(data["root_scores"][m, ply].mean()),
            "frac_root_score_ge_099": float((data["root_scores"][m, ply] >= 0.99).mean()),
            "frac_root_score_ge_0999": float((data["root_scores"][m, ply] >= 0.999).mean()),
            "mean_static_value": float(pv.mean()),
            "mean_abs_value_minus_05": float(np.abs(pv - 0.5).mean()),
            "mean_bce_static": float(bce.mean()),
            "exact_solved_frac": float((pe >= 0).mean()),
            "exact_solved_frac_20k": float(((pe >= 0) & (pn <= 20_000)).mean()),
            "mean_exact_nodes": float(pn[(pe >= 0)].mean()) if (pe >= 0).any() else None,
        }
    summary["by_ply"] = by_ply

    # Cheap detector quality for "exact solvable within budget 20k" over plies>=6
    solved20 = (er >= 0) & (en <= 20_000)
    mask = valid & (plies_all[:, slc] >= 0)
    labels = solved20[mask].astype(np.int32)
    from_metrics = {}
    def evaluate(name, pred):
        pred = pred.astype(bool)
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        tn = int((~pred & (labels == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        from_metrics[name] = {
            "precision": prec, "recall": rec,
            "accuracy": (tp + tn) / max(1, len(labels)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    rs = data["root_scores"][:, slc][mask]
    pv = data["values"][:, slc][mask]
    pw = data["pawns"][:, slc][mask]
    plyv = np.broadcast_to(plies_all[:, slc], (n, maxp))[mask]
    evaluate("root_score>=0.99", rs >= 0.99)
    evaluate("root_score>=0.999", rs >= 0.999)
    evaluate("root_score>=nextafter1", rs >= math.nextafter(1.0, 0.0))
    evaluate("pawn_count<=8", pw <= 8)
    evaluate("pawn_count<=6", pw <= 6)
    evaluate("ply>=10", plyv >= 10)
    evaluate("ply>=12", plyv >= 12)
    evaluate("static |v-0.5|>=0.4", np.abs(pv - 0.5) >= 0.4)
    summary["detector_metrics_solved_20k"] = from_metrics

    # Loss / target error by solvedness (20k)
    tgt = data["outcomes"][:, slc]
    val = data["values"][:, slc]
    bce_all = -(tgt * np.log(np.clip(val, 1e-12, 1 - 1e-12)) + (1 - tgt) * np.log(np.clip(1 - val, 1e-12, 1 - 1e-12)))
    grad_proxy = val * (1 - val) * np.abs(val - tgt)
    for tag, m in (("pre", valid & ~solved20), ("post", valid & solved20), ("post_solved", valid & (er >= 0))):
        summary[f"bce_{tag}"] = float(bce_all[m].mean()) if m.any() else None
        summary[f"grad_proxy_mean_{tag}"] = float(grad_proxy[m].mean()) if m.any() else None
        summary[f"grad_proxy_sum_{tag}"] = float(grad_proxy[m].sum())
        summary[f"n_{tag}"] = int(m.sum())
    # Exact-label agreement: sign of target vs exact result on solved positions
    exact_mask = valid & (er >= 0)
    tgt_sign = (tgt[exact_mask] > 0.5).astype(np.int8)
    exact_sign = (er[exact_mask] == 1).astype(np.int8)
    summary["target_sign_agrees_exact_frac"] = float((tgt_sign == exact_sign).mean())
    stat_sign = (val[exact_mask] > 0.5).astype(np.int8)
    summary["static_sign_agrees_exact_frac"] = float((stat_sign == exact_sign).mean())

    args.out.with_suffix("").with_name(args.out.name + "_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("by_ply",)}, indent=2))


if __name__ == "__main__":
    main()
