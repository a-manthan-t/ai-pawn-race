"""Follow-up evaluation: full 64-opening (128g) d4/d6 vs shipped + d6 round-robin.

Runs matches in parallel across 4 processes (NUMBA_NUM_THREADS=1 each) and
saves results to eval_deep.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for p in (str(_REPO_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _run_match_worker(args: tuple[str, str, str, str, int, int]) -> dict[str, object]:
    a_name, a_path, b_name, b_path, depth, n_games = args
    os.environ["NUMBA_NUM_THREADS"] = "1"
    import train
    import eval_all as ea

    a = ea.load_any_model(Path(a_path), name=a_name)
    b = ea.load_any_model(Path(b_path), name=b_name)
    tt_a = train._alloc_tt_pool(1, ea._TT_SIZE)
    tt_b = train._alloc_tt_pool(1, ea._TT_SIZE)
    aw, bw, d, dt = ea.play_match(a, b, depth, n_games, tt_a, tt_b)
    pct = 100.0 * aw / (aw + bw) if (aw + bw) else 0.0
    return {
        "a": a_name,
        "b": b_name,
        "depth": depth,
        "games": n_games,
        "a_wins": aw,
        "b_wins": bw,
        "draws": d,
        "a_win_pct": pct,
        "seconds": dt,
    }


def _wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (100.0 * (center - half), 100.0 * (center + half))


def main() -> int:
    base = _HERE
    shipped = str(_REPO_ROOT / "ai_model.json")
    run_names = ["d1_2layer", "d3_2layer", "d1_1layer", "d3_1layer"]
    paths = {rn: str(base / rn / "model.json") for rn in run_names}

    tasks: list[tuple[str, str, str, str, int, int]] = []
    # Full 128g (all 64 distinct gap pairs x 2 colors) at d4 and d6 vs shipped
    for depth in (4, 6):
        for rn in run_names:
            tasks.append((rn, paths[rn], "shipped_v3", shipped, depth, 128))
    # d6 round-robin (64g per pair = all 32 canonical pairs x 2 colors)
    for i in range(len(run_names)):
        for j in range(i + 1, len(run_names)):
            a, b = run_names[i], run_names[j]
            tasks.append((a, paths[a], b, paths[b], 6, 64))
    # d6 round-robin also check mirror half? 64g already covers all 32 canonical pairs x 2 colors.
    # Also check d3_2layer vs d3_1layer & d1_2layer at d6 with 128g for crisp comparison!
    tasks.append(("d3_2layer", paths["d3_2layer"], "d3_1layer", paths["d3_1layer"], 6, 128))
    tasks.append(("d1_2layer", paths["d1_2layer"], "d3_1layer", paths["d3_1layer"], 6, 128))
    tasks.append(("d1_2layer", paths["d1_2layer"], "d3_2layer", paths["d3_2layer"], 6, 128))

    t0 = time.monotonic()
    results: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_run_match_worker, tasks):
            lo, hi = _wilson_ci(int(res["a_wins"]), int(res["games"]))
            res["ci95_lo"] = lo
            res["ci95_hi"] = hi
            results.append(res)
            print(
                f"d{res['depth']} {res['a']:10s} vs {res['b']:10s} "
                f"({res['games']:3d}g): {res['a_wins']:3d}-{res['b_wins']:3d} "
                f"({res['a_win_pct']:5.1f}%, 95% CI [{lo:4.1f}, {hi:4.1f}]) "
                f"[{res['seconds']:.2f}s]",
                flush=True,
            )
    wall = time.monotonic() - t0
    out_path = base / "eval_deep.json"
    out_path.write_text(
        json.dumps({"wall_seconds": wall, "matches": results}, indent=2),
        encoding="utf-8",
    )
    print(f"DONE eval_deep in {wall:.1f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
