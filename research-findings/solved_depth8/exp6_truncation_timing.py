"""Measure cost/benefit of exact-solve self-play truncation at training recipe
(depth 3 softmax temp 0.03, 40-game generations, TT cleared per generation,
exact-solve TT persistent across generations).

Reports CPU/wall time, examples produced, games solved/truncated, and exact
solver node counts for several (min_ply, node_budget) settings.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SNAP))
import ai, train, sim_lib as sl

MODEL = str(SNAP / "ai_model.json")

def run_variant(model, W_h, b_h, W_o, b_o, games, seed, depth, temp, eps, threads,
                maxp, budget, min_ply, ex_pool=None, reps=2):
    n = games
    arr = {
        "us": np.zeros((n, maxp), dtype=np.uint64),
        "them": np.zeros((n, maxp), dtype=np.uint64),
        "ep": np.zeros((n, maxp), dtype=np.uint64),
        "moves": np.zeros((n, maxp, 3), dtype=np.uint64),
        "features": np.zeros((n, maxp, 77), dtype=np.float64),
        "values": np.zeros((n, maxp), dtype=np.float64),
        "outcomes": np.zeros((n, maxp), dtype=np.float64),
        "root_scores": np.zeros((n, maxp), dtype=np.float64),
        "num_moves": np.zeros((n, maxp), dtype=np.int64),
        "pawns": np.zeros((n, maxp), dtype=np.int64),
        "solved_ply": np.full(n, -1, dtype=np.int64),
        "exact_nodes": np.zeros(n, dtype=np.int64),
        "counts": np.zeros(n, dtype=np.int64),
        "winners": np.zeros(n, dtype=np.int8),
    }
    wf, bf, seeds = sl.make_openings(games, seed)
    tt = train._alloc_tt_pool(threads, 1 << 19)
    if ex_pool is None:
        ex_pool = sl.alloc_exact_pool(threads, 1 << 18)
    # warm compile
    best = None
    for r in range(reps):
        # persistent exact TT across generations: do NOT clear ex_pool flags
        t0 = time.monotonic(); c0 = time.process_time()
        for start in range(0, n, 40):
            stop = min(n, start + 40)
            tt[0].fill(0)
            sl.simulate_parallel_nb(
                seeds[start:stop], wf[start:stop], bf[start:stop],
                float(eps), float(temp), 0.9, 1.0, int(depth), maxp,
                int(budget), int(min_ply),
                W_h, b_h, W_o, b_o,
                arr["us"][start:stop], arr["them"][start:stop], arr["ep"][start:stop],
                arr["moves"][start:stop], arr["features"][start:stop],
                arr["values"][start:stop], arr["outcomes"][start:stop],
                arr["root_scores"][start:stop], arr["num_moves"][start:stop],
                arr["pawns"][start:stop], arr["solved_ply"][start:stop],
                arr["exact_nodes"][start:stop], arr["counts"][start:stop],
                arr["winners"][start:stop],
                *tt, *ex_pool,
            )
        wall = time.monotonic() - t0; cpu = time.process_time() - c0
        rec = {"wall": wall, "cpu": cpu}
        if best is None or cpu < best["cpu"]:
            best = rec
        # save stats from last run
        best["counts"] = arr["counts"].copy()
        best["solved_ply"] = arr["solved_ply"].copy()
        best["exact_nodes"] = arr["exact_nodes"].copy()
    counts = best["counts"]
    return {
        "budget": budget, "min_ply": min_ply,
        "cpu_seconds_min": best["cpu"], "wall_seconds_min": best["wall"],
        "ms_per_game_cpu": 1000 * best["cpu"] / n,
        "fresh_examples": int(counts.sum()),
        "mean_plies": float(counts.mean()),
        "solved_frac": float((best["solved_ply"] >= 0).mean()),
        "mean_solved_ply": float(best["solved_ply"][best["solved_ply"] >= 0].mean()) if (best["solved_ply"] >= 0).any() else None,
        "mean_exact_nodes_per_game": float(best["exact_nodes"].mean()),
    }

def main():
    model = ai.ValueNetwork.load(MODEL)
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    games = 512; threads = 2
    # warm compile everything
    sl.simulate_games(MODEL, games=40, seed=1, depth=3, temperature=0.03, epsilon=0.05,
                      max_plies=64, threads=1)
    rows = []
    # baseline with fresh persistent ex_pool
    rows.append(run_variant(model, W_h, b_h, W_o, b_o, games, 7, 3, 0.03, 0.05, threads,
                            64, 0, 0, ex_pool=sl.alloc_exact_pool(threads, 1 << 18), reps=2))
    for budget, min_ply in [(500, 10), (2000, 10), (5000, 8), (2000, 12)]:
        # persistent exact TT across generations within the run
        rows.append(run_variant(model, W_h, b_h, W_o, b_o, games, 7, 3, 0.03, 0.05, threads,
                                64, budget, min_ply, ex_pool=sl.alloc_exact_pool(threads, 1 << 18), reps=2))
    # also measure baseline again with fresh tt after exact runs for drift check
    rows.append(run_variant(model, W_h, b_h, W_o, b_o, games, 7, 3, 0.03, 0.05, threads,
                            64, 0, 0, ex_pool=sl.alloc_exact_pool(threads, 1 << 18), reps=2))
    out = HERE / "results" / "exp6_truncation_timing.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(r)

if __name__ == "__main__":
    main()
