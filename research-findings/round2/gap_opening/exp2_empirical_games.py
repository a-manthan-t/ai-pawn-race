from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUT_DIR / "numba_cache"))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pawnrace as pr
import ai


def play_game_nb(
    w_backend: ai.NumbaPlayBackend,
    b_backend: ai.NumbaPlayBackend,
    wg: str,
    bg: str,
    *,
    w_depth: int | None = 6,
    b_depth: int | None = 6,
    w_time: float | None = None,
    b_time: float | None = None,
    w_exact_budget: int = 0,
    b_exact_budget: int = 0,
    forced_w_move: tuple[int, int, int] | None = None,
    max_plies: int = 120,
    clear_tt: bool = False,
) -> tuple[float, int]:
    """Return (black_score, plies) where black_score is 1.0 (B win), 0.5 (draw), 0.0 (W win)."""
    if clear_tt:
        w_backend.tt_keys.fill(0)
        w_backend.hint_keys.fill(0)
        b_backend.tt_keys.fill(0)
        b_backend.hint_keys.fill(0)
    state = pr.initial_position(wg, bg)
    turn_white = True
    for ply in range(max_plies):
        moves = pr.generate_moves(*state)
        if not moves:
            return 0.5, ply
        if ply == 0 and forced_w_move is not None:
            move = forced_w_move
        elif turn_white:
            move = w_backend.choose_move(
                *state,
                max_depth=w_depth,
                time_limit=w_time,
                stop_event=None,
                exact_win_budget=w_exact_budget,
            )
        else:
            move = b_backend.choose_move(
                *state,
                max_depth=b_depth,
                time_limit=b_time,
                stop_event=None,
                exact_win_budget=b_exact_budget,
            )
        if move[1] & pr.RANK_8:
            return (0.0 if turn_white else 1.0), ply + 1
        state = pr.make_child(*state, move)
        if not pr.has_legal_move(*state):
            return 0.5, ply + 1
        turn_white = not turn_white
    return 0.5, max_plies


def score_white_first_moves(
    backend: ai.NumbaPlayBackend, wg: str, bg: str, depth: int = 4
) -> list[tuple[tuple[int, int, int], float]]:
    """Return [(move, white_score), ...] sorted best-for-White first."""
    max_stack = backend.moves_stack.shape[0]
    f_us = np.empty(max_stack, dtype=np.uint64)
    f_them = np.empty(max_stack, dtype=np.uint64)
    f_ep = np.empty(max_stack, dtype=np.uint64)
    f_depth = np.empty(max_stack, dtype=np.int64)
    f_alpha = np.empty(max_stack, dtype=np.float64)
    f_beta = np.empty(max_stack, dtype=np.float64)
    f_alpha_orig = np.empty(max_stack, dtype=np.float64)
    f_beta_orig = np.empty(max_stack, dtype=np.float64)
    f_best = np.empty(max_stack, dtype=np.float64)
    f_best_from = np.empty(max_stack, dtype=np.uint64)
    f_best_to = np.empty(max_stack, dtype=np.uint64)
    f_best_flags = np.empty(max_stack, dtype=np.uint64)
    f_num_moves = np.empty(max_stack, dtype=np.int64)
    f_move_idx = np.empty(max_stack, dtype=np.int64)
    f_tt_key = np.empty(max_stack, dtype=np.uint64)
    f_tt_index = np.empty(max_stack, dtype=np.int64)
    f_storable = np.empty(max_stack, dtype=np.int8)
    f_proven_lb = np.empty(max_stack, dtype=np.float64)
    control = np.zeros(1, dtype=np.float64)

    state = pr.initial_position(wg, bg)
    moves = pr.generate_moves(*state)
    scored: list[tuple[tuple[int, int, int], float]] = []
    half_gap = 0.5 * (1.0 - backend.discount)
    for m in moves:
        child = pr.make_child(*state, m)
        if not pr.has_legal_move(*child):
            w_val = 0.5
        else:
            opp = float(
                ai._NB_SEARCH_ITER(
                    np.uint64(child[0]),
                    np.uint64(child[1]),
                    np.uint64(child[2]),
                    np.int64(depth - 1),
                    0.0,
                    1.0,
                    np.float64(backend.discount),
                    backend.is_2layer,
                    backend.W_h,
                    backend.b_h,
                    backend.W_h2,
                    backend.b_h2,
                    backend.W_o,
                    backend.b_o,
                    backend.tt_keys,
                    backend.tt_flags,
                    backend.tt_values,
                    backend.tt_moves,
                    backend.hint_keys,
                    backend.hint_moves,
                    control,
                    backend.moves_stack,
                    backend.tmp_feats,
                    backend.scratch_h1,
                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                    f_alpha_orig, f_beta_orig, f_best, f_best_from,
                    f_best_to, f_best_flags, f_num_moves, f_move_idx,
                    f_tt_key, f_tt_index, f_storable, f_proven_lb,
                )
            )
            w_val = half_gap + backend.discount * (1.0 - opp)
        scored.append((m, w_val))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def main() -> None:
    model = ai.ValueNetwork.load(REPO_ROOT / "ai_model.json")
    discount = 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY
    t0 = time.perf_counter()
    w_backend = ai.NumbaPlayBackend(model, discount=discount)
    b_backend = ai.NumbaPlayBackend(model, discount=discount)
    w_backend._exact_ready_event.wait()
    b_backend._exact_ready_event.wait()
    print(f"Backends ready in {time.perf_counter() - t0:.2f}s (warm cache)")

    # Part A: All 32 canonical pairs across 6 (W_depth, B_depth) pairs + print da/dh/bh/bd
    depth_configs = [
        (5, 5), (6, 6), (7, 7), (8, 8), (6, 7), (7, 6),
    ]
    print("\n=== Part A: All 32 canonical pairs across depth matrix ===")
    t0 = time.perf_counter()
    pair_depth_scores: dict[str, dict[str, float]] = {}
    pair_depth_plies: dict[str, list[int]] = {}
    for wg, bg in ai.CANONICAL_GAP_PAIRS:
        key = wg + bg
        pair_depth_scores[key] = {}
        pair_depth_plies[key] = []
        for wd, bd in depth_configs:
            bscore, plies = play_game_nb(
                w_backend, b_backend, wg, bg,
                w_depth=wd, b_depth=bd, clear_tt=False,
            )
            pair_depth_scores[key][f"w{wd}b{bd}"] = bscore
            pair_depth_plies[key].append(plies)
    elapsed_a = time.perf_counter() - t0
    print(f"Part A done: {32 * len(depth_configs)} games in {elapsed_a:.2f}s")

    # Summary sorted by average Black score
    avg_a = {
        k: sum(v.values()) / len(v) for k, v in pair_depth_scores.items()
    }
    ranked_a = sorted(avg_a.items(), key=lambda x: (-x[1], x[0]))
    print("Top 10 (Part A avg B score):", [(k, round(v, 3)) for k, v in ranked_a[:10]])
    print("Bot 5  (Part A avg B score):", [(k, round(v, 3)) for k, v in ranked_a[-5:]])
    for probe in ("da", "dh", "bh", "bd", "be", "af", "ag", "cc", "aa", "bb", "bf", "dd", "cb"):
        print(f"  probe {probe}: avg={avg_a[probe]:.3f} detail={pair_depth_scores[probe]}")
    overall_b_a = sum(avg_a.values()) / len(avg_a)
    print(f"Overall mean Black score across all 32 pairs (Part A): {overall_b_a:.3f}")

    # Part B: Opening diversity — White's top-4 first moves per canonical pair at d6 vs d6
    print("\n=== Part B: All 32 pairs x White top-4 first moves (d6 vs d6) ===")
    t0 = time.perf_counter()
    pair_top4_scores: dict[str, list[dict[str, object]]] = {}
    for wg, bg in ai.CANONICAL_GAP_PAIRS:
        key = wg + bg
        w_moves = score_white_first_moves(w_backend, wg, bg, depth=4)[:4]
        entries = []
        for move, w_eval in w_moves:
            san = pr.format_move(move, by_white=True)
            bscore, plies = play_game_nb(
                w_backend, b_backend, wg, bg,
                w_depth=6, b_depth=6, forced_w_move=move, clear_tt=False,
            )
            entries.append({"move": san, "w_eval_d4": round(w_eval, 5), "b_score": bscore, "plies": plies})
        pair_top4_scores[key] = entries
    elapsed_b = time.perf_counter() - t0
    print(f"Part B done: {32 * 4} games in {elapsed_b:.2f}s")
    top4_summary = {}
    for k, entries in pair_top4_scores.items():
        scores = [float(e["b_score"]) for e in entries]
        top4_summary[k] = {
            "mean": sum(scores) / len(scores),
            "min": min(scores),  # worst case for Black (White picks best!)
            "max": max(scores),
        }
    ranked_b = sorted(top4_summary.items(), key=lambda x: (-x[1]["min"], -x[1]["mean"], x[0]))
    print("Top 10 (Part B min-then-mean B score):", [(k, round(v["min"], 3), round(v["mean"], 3)) for k, v in ranked_b[:10]])

    # Part C: Strong-White deep match on union of interesting pairs
    # Load exp1 results if available
    candidates: list[str] = []
    exp1_path = OUT_DIR / "exp1_results.json"
    if exp1_path.exists():
        exp1 = json.loads(exp1_path.read_text())
        for label in ("py_d2_scores",):
            if label in exp1:
                top3 = [k for k, _ in sorted(exp1[label].items(), key=lambda x: -x[1])[:3]]
                candidates.extend(top3)
        for label in ("d4_id", "d6_id", "d7_id", "d8_id"):
            if label in exp1.get("nb_results", {}):
                top4 = [k for k, _ in sorted(exp1["nb_results"][label].items(), key=lambda x: -x[1])[:4]]
                candidates.extend(top4)
        if "cur_d2_choice" in exp1:
            candidates.append(exp1["cur_d2_choice"])
        if "cur_d4_choice" in exp1:
            candidates.append(exp1["cur_d4_choice"])
    # Also add Part A top 5 and bottom 2
    candidates.extend([k for k, _ in ranked_a[:5]])
    candidates.extend([k for k, _ in ranked_a[-2:]])
    # Deduplicate preserving order
    seen = set()
    uniq_cands = []
    for k in candidates:
        if k not in seen:
            seen.add(k)
            uniq_cands.append(k)
    print(f"\n=== Part C: Strong-White evaluation on {len(uniq_cands)} candidate pairs: {uniq_cands} ===")

    # Test against White at d8, d9, and timed 0.15s / 0.30s (with exact gate 50000!)
    # Black at d8 and timed 0.15s / 0.30s (and exact gate 50000)
    strong_configs = [
        ("d7_d7", {"w_depth": 7, "b_depth": 7}),
        ("d8_d8", {"w_depth": 8, "b_depth": 8}),
        ("d9_d9", {"w_depth": 9, "b_depth": 9}),
        ("d9_d7", {"w_depth": 9, "b_depth": 7}),
        ("d7_d9", {"w_depth": 7, "b_depth": 9}),
        ("d10_d8", {"w_depth": 10, "b_depth": 8}),
        ("t0.15_t0.15_exact", {"w_depth": None, "b_depth": None, "w_time": 0.15, "b_time": 0.15, "w_exact_budget": 50000, "b_exact_budget": 50000}),
        ("t0.30_t0.15_exact", {"w_depth": None, "b_depth": None, "w_time": 0.30, "b_time": 0.15, "w_exact_budget": 50000, "b_exact_budget": 50000}),
    ]
    part_c: dict[str, dict[str, float]] = {}
    t0 = time.perf_counter()
    for k in uniq_cands:
        wg, bg = k[0], k[1]
        part_c[k] = {}
        row = []
        for cname, kw in strong_configs:
            bscore, plies = play_game_nb(w_backend, b_backend, wg, bg, clear_tt=True, **kw)
            part_c[k][cname] = bscore
            row.append(f"{cname}={bscore:.1f}({plies})")
        avg_c = sum(part_c[k].values()) / len(part_c[k])
        print(f"  {k}: avg={avg_c:.3f} | " + " ".join(row))
    print(f"Part C done in {time.perf_counter() - t0:.2f}s")

    # Save JSON
    out = {
        "depth_configs": [f"w{wd}b{bd}" for wd, bd in depth_configs],
        "part_a_scores": pair_depth_scores,
        "part_a_plies": pair_depth_plies,
        "part_a_avg": avg_a,
        "part_a_time": elapsed_a,
        "part_b_top4": pair_top4_scores,
        "part_b_summary": top4_summary,
        "part_b_time": elapsed_b,
        "part_c_candidates": uniq_cands,
        "part_c_configs": [c[0] for c in strong_configs],
        "part_c_scores": part_c,
    }
    (OUT_DIR / "exp2_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_DIR / 'exp2_results.json'}")


if __name__ == "__main__":
    main()
