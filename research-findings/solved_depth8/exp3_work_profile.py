"""Deterministic search-work distribution across game phases (depth 3).

Uses the instrumented Numba search kernel in work_lib to count recursion nodes
and MLP leaf evaluations per ply, clearing the transposition table every 40
games to mimic train_1layer generations.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SNAP))
import work_lib as wl

BANDS = [(0, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 32), (32, 64)]

def summarize(d, maxp=64):
    counts = d["counts"]
    n = len(counts)
    valid = np.arange(maxp)[None, :] < counts[:, None]
    nodes = d["nodes"][valid].astype(np.int64)
    leaves = d["leaves"][valid].astype(np.int64)
    plies = np.broadcast_to(np.arange(maxp)[None, :], (n, maxp))[valid]
    out = {
        "games": int(n), "mean_plies": float(counts.mean()),
        "total_nodes": int(nodes.sum()), "total_leaves": int(leaves.sum()),
        "bands": {},
        "by_ply": {},
    }
    for lo, hi in BANDS:
        m = (plies >= lo) & (plies < hi)
        out["bands"][f"{lo}-{hi}"] = {
            "plies": int(m.sum()),
            "nodes": int(nodes[m].sum()),
            "leaves": int(leaves[m].sum()),
            "nodes_frac": float(nodes[m].sum() / max(1, nodes.sum())),
            "leaves_frac": float(leaves[m].sum() / max(1, leaves.sum())),
            "mean_nodes": float(nodes[m].mean()) if m.any() else 0.0,
            "mean_leaves": float(leaves[m].mean()) if m.any() else 0.0,
        }
    for p in range(int(counts.max())):
        m = plies == p
        if not m.any():
            continue
        out["by_ply"][str(p)] = {
            "count": int(m.sum()),
            "mean_nodes": float(nodes[m].mean()),
            "mean_leaves": float(leaves[m].mean()),
            "nodes_frac": float(nodes[m].sum() / max(1, nodes.sum())),
            "leaves_frac": float(leaves[m].sum() / max(1, leaves.sum())),
        }
    return out

def main():
    model = str(SNAP / "ai_model.json")
    results = {}
    for temp in (0.03, 0.10):
        for depth in (3,):
            d = wl.run_profile(
                model, games=1024, depth=depth, temperature=temp,
                epsilon=0.05, threads=4, max_plies=64, clear_every=40,
            )
            results[f"d{depth}_t{temp}"] = summarize(d)
    # also depth1 for reference
    d = wl.run_profile(model, games=1024, depth=1, temperature=0.0, epsilon=0.1,
                       threads=4, max_plies=64, clear_every=40)
    results["d1_eps010"] = summarize(d)
    out = HERE / "results" / "exp3_work_profile.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for k, v in results.items():
        print(k, "mean_plies", round(v["mean_plies"], 2), "nodes", v["total_nodes"], "leaves", v["total_leaves"])
        for b, r in v["bands"].items():
            print(f"  {b:>6}: nodes {100*r['nodes_frac']:5.1f}% leaves {100*r['leaves_frac']:5.1f}% mean_leaves {r['mean_leaves']:.1f}")

if __name__ == "__main__":
    main()
