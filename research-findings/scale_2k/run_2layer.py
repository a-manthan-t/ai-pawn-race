"""Runner for 2-layer (77->32->32->1) training via unmodified train.train()."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import train


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=2000)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--search-depth", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    model_path = run_dir / "model.json"

    n_threads = int(train.get_num_threads()) if train._HAS_NUMBA else 1
    print(
        f"Starting 2-layer training via train.train(): run={args.run_name}, "
        f"gens={args.generations}, games/gen={args.games}, "
        f"depth={args.search_depth}, hidden={args.hidden_dim}, "
        f"threads={n_threads}, tt_size={train._TT_SIZE}",
        flush=True,
    )
    t0 = time.monotonic()
    _model, history = train.train(
        generations=args.generations,
        games_per_generation=args.games,
        epochs=1,
        hidden_dim=args.hidden_dim,
        learning_rate=0.005,
        lr_end=0.0003,
        epsilon_start=0.35,
        epsilon_end=0.05,
        td_lambda=0.9,
        win_delay_penalty=0.0,
        search_depth=args.search_depth,
        round_robin_gaps=True,
        batch_size=32,
        l2=1e-4,
        replay_size=20000,
        replay_sample=2000,
        optimizer="adam",
        mirror=True,
        seed=args.seed,
        model_path=model_path,
        checkpoint_dir=ckpt_dir,
        checkpoint_every=args.checkpoint_every,
        verbose=False,
    )
    wall = time.monotonic() - t0
    hist_dicts = [
        {
            "generation": h.generation,
            "games": h.games,
            "examples": h.examples,
            "loss": h.loss,
            "epsilon": h.epsilon,
            "white_wins": h.white_wins,
            "black_wins": h.black_wins,
            "draws": h.draws,
        }
        for h in history
    ]
    total_examples = sum(h.examples for h in history)
    total_games = sum(h.games for h in history)
    total_w = sum(h.white_wins for h in history)
    total_b = sum(h.black_wins for h in history)
    total_d = sum(h.draws for h in history)
    last_50_loss = sum(h.loss for h in history[-50:]) / min(50, len(history))

    summary = {
        "run_name": args.run_name,
        "arch": "2layer_77_32_32_1",
        "search_depth": args.search_depth,
        "generations": args.generations,
        "games_per_generation": args.games,
        "total_games": total_games,
        "total_examples_fresh": total_examples,
        "total_examples_with_mirror": total_examples * 2,
        "wall_seconds": wall,
        "final_loss": float(history[-1].loss),
        "last_50_mean_loss": last_50_loss,
        "white_wins": total_w,
        "black_wins": total_b,
        "draws": total_d,
        "numba_threads": n_threads,
        "model_path": str(model_path),
        "checkpoints_dir": str(ckpt_dir),
        "checkpoints": sorted(str(p) for p in ckpt_dir.glob("model_gen*.json")),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (run_dir / "history.json").write_text(
        json.dumps(hist_dicts, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"DONE {args.run_name}: wall={wall:.2f}s "
        f"final_loss={summary['final_loss']:.4f} "
        f"total_examples={total_examples}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
