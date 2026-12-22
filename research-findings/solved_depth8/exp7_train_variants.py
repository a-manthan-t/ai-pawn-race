"""Experiment 7: short online self-play training A/B (shipped c_replay_long
recipe continuation) comparing baseline untruncated self-play against exact-
solve truncation with exact terminal labels.

Usage:
  NUMBA_NUM_THREADS=2 .venv/bin/python exp7_train_variants.py \
      --variant baseline --gens 300 --seed 201 --out-dir results/exp7_baseline
  NUMBA_NUM_THREADS=2 .venv/bin/python exp7_train_variants.py \
      --variant trunc --solve-budget 500 --min-ply 10 --gens 300 --seed 201 \
      --out-dir results/exp7_trunc
"""
from __future__ import annotations
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SNAP))
import ai, pawnrace as pr, train, train_1layer as t1, sim_lib as sl

MODEL = SNAP / "ai_model.json"
MIDX = train._MIRROR_IDX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("baseline", "trunc"), required=True)
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed", type=int, default=201)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--solve-budget", type=int, default=500)
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--lr-end", type=float, default=0.0002)
    ap.add_argument("--temperature-start", type=float, default=0.10)
    ap.add_argument("--temperature-end", type=float, default=0.015)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--replay-size", type=int, default=100000)
    ap.add_argument("--replay-sample", type=int, default=2000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = t1.OneLayerValueNetwork.load(MODEL)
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
    rng = random.Random(args.seed)
    tt = train._alloc_tt_pool(args.threads, 1 << 19)
    ex_pool = sl.alloc_exact_pool(args.threads, 1 << 18)
    maxp = 64
    n_games = args.games
    arr = {
        "us": np.zeros((n_games, maxp), dtype=np.uint64),
        "them": np.zeros((n_games, maxp), dtype=np.uint64),
        "ep": np.zeros((n_games, maxp), dtype=np.uint64),
        "moves": np.zeros((n_games, maxp, 3), dtype=np.uint64),
        "features": np.zeros((n_games, maxp, 77), dtype=np.float64),
        "values": np.zeros((n_games, maxp), dtype=np.float64),
        "outcomes": np.zeros((n_games, maxp), dtype=np.float64),
        "root_scores": np.zeros((n_games, maxp), dtype=np.float64),
        "num_moves": np.zeros((n_games, maxp), dtype=np.int64),
        "pawns": np.zeros((n_games, maxp), dtype=np.int64),
        "solved_ply": np.full(n_games, -1, dtype=np.int64),
        "exact_nodes": np.zeros(n_games, dtype=np.int64),
        "counts": np.zeros(n_games, dtype=np.int64),
        "winners": np.zeros(n_games, dtype=np.int8),
    }
    buf_f = np.empty((args.replay_size, 77), dtype=np.float64)
    buf_o = np.empty(args.replay_size, dtype=np.float64)
    buf_len = 0; buf_pos = 0
    ema = None
    steps = 0
    history = []
    budget = args.solve_budget if args.variant == "trunc" else 0
    min_ply = args.min_ply if args.variant == "trunc" else 0
    pairs = ai.CANONICAL_GAP_PAIRS
    files = pr.FILES
    t0 = time.monotonic()
    for gen in range(args.gens):
        progress = gen / max(1, args.gens - 1)
        lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1 + math.cos(math.pi * progress))
        temp = args.temperature_start + (args.temperature_end - args.temperature_start) * progress
        wf = np.zeros(n_games, dtype=np.int64); bf = np.zeros(n_games, dtype=np.int64)
        seeds = np.zeros(n_games, dtype=np.uint64)
        for idx in range(n_games):
            wg, bg = pairs[(gen * n_games + idx) % len(pairs)]
            if rng.random() < 0.5:
                wg = files[7 - files.index(wg)]
                bg = files[7 - files.index(bg)]
            wf[idx] = files.index(wg); bf[idx] = files.index(bg)
            seeds[idx] = rng.getrandbits(64)
        tt[0].fill(0)
        arr["counts"].fill(0); arr["winners"].fill(-1); arr["solved_ply"].fill(-1); arr["exact_nodes"].fill(0)
        tg = time.monotonic()
        sl.simulate_parallel_nb(
            seeds, wf, bf, float(args.epsilon), float(temp), 0.9, 1.0, 3, maxp,
            int(budget), int(min_ply),
            np_weights[0], np_weights[1], np_weights[2], float(np_weights[3][0]),
            arr["us"], arr["them"], arr["ep"], arr["moves"], arr["features"],
            arr["values"], arr["outcomes"], arr["root_scores"], arr["num_moves"],
            arr["pawns"], arr["solved_ply"], arr["exact_nodes"],
            arr["counts"], arr["winners"], *tt, *ex_pool,
        )
        sim_s = time.monotonic() - tg
        fresh = 0
        for g in range(n_games):
            c = int(arr["counts"][g])
            if c == 0: continue
            fresh += c
            f = arr["features"][g, :c]; o = arr["outcomes"][g, :c]
            f_add = np.concatenate((f, f[:, MIDX]), axis=0)
            o_add = np.concatenate((o, o), axis=0)
            n_add = f_add.shape[0]
            if n_add >= args.replay_size:
                buf_f[:] = f_add[-args.replay_size:]; buf_o[:] = o_add[-args.replay_size:]
                buf_len = args.replay_size; buf_pos = 0
            else:
                end = buf_pos + n_add
                if end <= args.replay_size:
                    buf_f[buf_pos:end] = f_add; buf_o[buf_pos:end] = o_add
                else:
                    first = args.replay_size - buf_pos
                    buf_f[buf_pos:] = f_add[:first]; buf_o[buf_pos:] = o_add[:first]
                    rem = n_add - first
                    buf_f[:rem] = f_add[first:]; buf_o[:rem] = o_add[first:]
                buf_pos = end % args.replay_size
                buf_len = min(args.replay_size, buf_len + n_add)
        sample_n = min(buf_len, args.replay_sample)
        if sample_n == 0:
            loss = 0.0
        else:
            idxs = rng.sample(range(buf_len), sample_n)
            tf = time.monotonic()
            loss, steps = t1._fit_numpy_arrays_1l(
                buf_f[idxs], buf_o[idxs], np_weights, np_opt,
                epochs=1, batch_size=32, learning_rate=lr, l2=1e-4,
                rng=rng, steps=steps,
            )
            fit_s = time.monotonic() - tf
        # EMA
        if ema is None:
            ema = [np_weights[0].copy(), np_weights[1].copy(), np_weights[2].copy(), float(np_weights[3][0])]
        else:
            a = 1.0 - args.ema_decay
            for i in range(3):
                ema[i] *= args.ema_decay; ema[i] += a * np_weights[i]
            ema[3] = args.ema_decay * ema[3] + a * float(np_weights[3][0])
        solved_games = int((arr["solved_ply"] >= 0).sum())
        solved_plies = arr["solved_ply"][arr["solved_ply"] >= 0]
        rec = {
            "gen": gen + 1, "loss": float(loss), "fresh": fresh,
            "sim_s": sim_s, "fit_s": fit_s if sample_n else 0.0,
            "solved_games": solved_games,
            "mean_solved_ply": float(solved_plies.mean()) if len(solved_plies) else None,
            "mean_exact_nodes": float(arr["exact_nodes"][arr["solved_ply"] >= 0].mean()) if solved_games else 0.0,
        }
        history.append(rec)
        if (gen + 1) % 50 == 0 or gen == 0:
            print(f"gen {gen+1}/{args.gens} loss={loss:.4f} fresh={fresh} sim={sim_s:.3f}s fit={(fit_s if sample_n else 0):.3f}s solved={solved_games}/{n_games} ply={rec['mean_solved_ply']}", flush=True)
    wall = time.monotonic() - t0
    out_model = t1.OneLayerValueNetwork(
        input_dim=77, hidden_dim=hidden,
        hidden_weights=ema[0].tolist(), hidden_bias=ema[1].tolist(),
        output_weights=ema[2].tolist(), output_bias=float(ema[3]),
    )
    model_path = args.out_dir / "model.json"
    out_model.save(model_path)
    last50 = float(np.mean([h["loss"] for h in history[-50:]]))
    summary = {
        "args": vars(args) | {"out_dir": str(args.out_dir)},
        "wall_seconds": wall,
        "total_fresh": sum(h["fresh"] for h in history),
        "total_sim_s": sum(h["sim_s"] for h in history),
        "total_fit_s": sum(h["fit_s"] for h in history),
        "final_loss": history[-1]["loss"],
        "last50_loss": last50,
        "mean_solved_games": float(np.mean([h["solved_games"] for h in history])),
        "model_path": str(model_path),
    }
    (args.out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
