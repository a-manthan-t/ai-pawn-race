"""Experiment 3: training compute distribution across game phases.

Measures:
  A. self-play simulation wall time as a function of a max_plies cap on the
     same 2048 games (depth 3 softmax temp 0.03, shipped 1-layer model), using
     preallocated outputs and identical openings/seeds; marginal cost per ply
     band gives the compute distribution across game phases.
  B. one-generation training split: self-play simulation time vs NumPy fit
     time for replay_sample=2000, epochs=1, batch_size=32 (shipped recipe).

Usage:
  NUMBA_NUM_THREADS=4 .venv/bin/python exp3_compute.py --out results/exp3_compute
"""
from __future__ import annotations

import argparse
import json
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
import train
import train_1layer as t1
import sim_lib as sl

MODEL_PATH = SNAP / "ai_model.json"


def _make_arrays(n, maxp):
    return {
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.03)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "exp3_compute")
    args = ap.parse_args()

    model = ai.ValueNetwork.load(MODEL_PATH)
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    wf, bf, seeds = sl.make_openings(args.games, args.seed)
    maxp = 128
    arr = _make_arrays(args.games, maxp)
    tt = train._alloc_tt_pool(args.threads, 1 << 19)
    ex_pool = sl.alloc_exact_pool(args.threads, 1 << 18)

    def run_cap(cap):
        arr["counts"].fill(0)
        arr["winners"].fill(-1)
        arr["solved_ply"].fill(-1)
        arr["exact_nodes"].fill(0)
        tt[0].fill(0)
        ex_pool[4].fill(0)
        t0 = time.monotonic()
        c0 = time.process_time()
        sl.simulate_parallel_nb(
            seeds, wf, bf,
            float(args.epsilon), float(args.temperature),
            0.9, 1.0, int(args.depth), int(cap), 0, 0,
            W_h, b_h, W_o, b_o,
            arr["us"], arr["them"], arr["ep"], arr["moves"],
            arr["features"], arr["values"], arr["outcomes"],
            arr["root_scores"], arr["num_moves"], arr["pawns"],
            arr["solved_ply"], arr["exact_nodes"],
            arr["counts"], arr["winners"],
            *tt, *ex_pool,
        )
        return time.monotonic() - t0, time.process_time() - c0, arr["counts"].copy()

    # Warm compilation
    run_cap(8)
    t_full, c_full, counts_full = run_cap(maxp)
    caps = [0, 4, 8, 12, 16, 20, 24, 32, 48, maxp]
    rows = []
    for cap in caps:
        tw, tc, c = run_cap(cap)
        plies_exec = int(np.minimum(counts_full, cap).sum())
        rows.append({"cap": cap, "wall": tw, "cpu": tc, "plies": plies_exec,
                     "ms_per_ply_cpu": 1000 * tc / max(1, plies_exec),
                     "mean_count": float(c.mean())})
    full_plies = int(counts_full.sum())
    bands = [(0, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 32), (32, 128)]
    by_cap = {r["cap"]: r for r in rows}
    base_cpu = by_cap[0]["cpu"]
    for r in rows:
        r["cpu_minus_base"] = r["cpu"] - base_cpu
    band_rows = []
    for lo, hi in bands:
        t_lo = by_cap[lo]["cpu"] if lo in by_cap else 0.0
        p_lo = int(np.minimum(counts_full, lo).sum()) if lo > 0 else 0
        t_hi = by_cap[hi]["cpu"] if hi in by_cap else by_cap[maxp]["cpu"]
        p_hi = int(np.minimum(counts_full, hi).sum())
        dpl = p_hi - p_lo
        dt = t_hi - t_lo
        band_rows.append({
            "band": f"{lo}-{hi}",
            "plies": dpl,
            "cpu_seconds": dt,
            "frac_time": dt / by_cap[maxp]["cpu"] if by_cap[maxp]["cpu"] else None,
            "us_per_ply": 1e6 * dt / max(1, dpl),
        })
    total = by_cap[maxp]
    summary = {
        "games": args.games,
        "depth": args.depth,
        "temperature": args.temperature,
        "threads": args.threads,
        "full_wall_seconds": total["wall"],
        "full_cpu_seconds": total["cpu"],
        "base_cpu_seconds": base_cpu,
        "full_plies": full_plies,
        "ms_per_game_cpu": 1000 * total["cpu"] / args.games,
        "rows": rows,
        "bands": band_rows,
        "mean_game_plies": float(counts_full.mean()),
    }

    # B. One-generation split: self-play (40 games) vs fit (2000 examples)
    n_gen_games = 40
    arr40 = _make_arrays(n_gen_games, maxp)
    wf40, bf40, seeds40 = sl.make_openings(n_gen_games, 11)
    tt2 = train._alloc_tt_pool(args.threads, 1 << 19)
    ex2 = sl.alloc_exact_pool(args.threads, 1 << 18)

    def gen40():
        arr40["counts"].fill(0)
        tt2[0].fill(0)
        t0 = time.monotonic()
        sl.simulate_parallel_nb(
            seeds40, wf40, bf40,
            float(args.epsilon), float(args.temperature),
            0.9, 1.0, int(args.depth), maxp, 0, 0,
            W_h, b_h, W_o, b_o,
            arr40["us"], arr40["them"], arr40["ep"], arr40["moves"],
            arr40["features"], arr40["values"], arr40["outcomes"],
            arr40["root_scores"], arr40["num_moves"], arr40["pawns"],
            arr40["solved_ply"], arr40["exact_nodes"],
            arr40["counts"], arr40["winners"],
            *tt2, *ex2,
        )
        return time.monotonic() - t0

    gen40()  # warm
    reps = 20
    sim_times = []
    gen_features = []
    gen_outcomes = []
    for _ in range(reps):
        sim_times.append(gen40())
        # collect flat features/outcomes
        fs, os_ = [], []
        for g in range(n_gen_games):
            c = int(arr40["counts"][g])
            fs.append(arr40["features"][g, :c])
            os_.append(arr40["outcomes"][g, :c])
        gen_features.append(np.concatenate(fs, axis=0))
        gen_outcomes.append(np.concatenate(os_, axis=0))

    # Fit benchmark: 2000 shuffled mirrored examples, AdamW 1 epoch bs32 lr=0.0002
    one_layer = t1.OneLayerValueNetwork.load(MODEL_PATH)
    np_weights = [
        np.asarray(one_layer.hidden_weights, dtype=np.float64),
        np.asarray(one_layer.hidden_bias, dtype=np.float64),
        np.asarray(one_layer.output_weights, dtype=np.float64),
        [float(one_layer.output_bias)],
    ]
    hidden_dim = int(np_weights[0].shape[0])
    np_opt = [
        np.zeros((hidden_dim, 77), dtype=np.float64),
        np.zeros((hidden_dim, 77), dtype=np.float64),
        np.zeros(hidden_dim, dtype=np.float64),
        np.zeros(hidden_dim, dtype=np.float64),
        np.zeros(hidden_dim, dtype=np.float64),
        np.zeros(hidden_dim, dtype=np.float64),
        [0.0],
        [0.0],
    ]
    import random
    rng = random.Random(123)
    fit_times = []
    steps = 0
    # mirror idx function: use train._MIRROR_IDX
    midx = train._MIRROR_IDX
    for r in range(reps):
        f = gen_features[r]
        o = gen_outcomes[r]
        if len(f):
            f2 = np.concatenate((f, f[:, midx]), axis=0)
            o2 = np.concatenate((o, o), axis=0)
        else:
            f2, o2 = f, o
        if len(f2) == 0:
            continue
        idx = rng.sample(range(len(f2)), min(2000, len(f2)))
        t0 = time.monotonic()
        loss, steps = t1._fit_numpy_arrays_1l(
            f2[idx], o2[idx], np_weights, np_opt,
            epochs=1, batch_size=32, learning_rate=0.0002, l2=1e-4,
            rng=rng, steps=steps,
        )
        fit_times.append(time.monotonic() - t0)
    summary["one_generation"] = {
        "games": n_gen_games,
        "sim_seconds_mean": float(np.mean(sim_times)),
        "sim_seconds_median": float(np.median(sim_times)),
        "fit_seconds_mean": float(np.mean(fit_times)),
        "fit_seconds_median": float(np.median(fit_times)),
        "fresh_examples_per_gen_mean": float(np.mean([len(x) for x in gen_outcomes])),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
