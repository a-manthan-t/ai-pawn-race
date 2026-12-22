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


def rankdata(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = rankdata(a), rankdata(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return 0.0 if (da == 0.0 or db == 0.0) else num / (da * db)


def pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5
    db = sum((y - mb) ** 2 for y in b) ** 0.5
    return 0.0 if (da == 0.0 or db == 0.0) else num / (da * db)


def make_scorer(backend: ai.NumbaPlayBackend):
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

    def score_pos(us: int, them: int, ep: int, depth: int) -> float:
        control[0] = 0.0
        return float(
            ai._NB_SEARCH_ITER(
                np.uint64(us), np.uint64(them), np.uint64(ep),
                np.int64(depth), 0.0, 1.0, np.float64(backend.discount),
                backend.is_2layer, backend.W_h, backend.b_h,
                backend.W_h2, backend.b_h2, backend.W_o, backend.b_o,
                backend.tt_keys, backend.tt_flags, backend.tt_values, backend.tt_moves,
                backend.hint_keys, backend.hint_moves, control,
                backend.moves_stack, backend.tmp_feats, backend.scratch_h1,
                f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                f_alpha_orig, f_beta_orig, f_best, f_best_from,
                f_best_to, f_best_flags, f_num_moves, f_move_idx,
                f_tt_key, f_tt_index, f_storable, f_proven_lb,
            )
        )

    def score_pair(wg: str, bg: str, depth: int) -> float:
        files = pr.FILES
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        w1 = score_pos(*pr.initial_position(wg, bg), depth)
        w2 = score_pos(*pr.initial_position(mw, mb), depth)
        return 1.0 - 0.5 * (w1 + w2)

    return score_pos, score_pair


def play_game_nb(
    w_backend: ai.NumbaPlayBackend,
    b_backend: ai.NumbaPlayBackend,
    wg: str, bg: str,
    *,
    w_depth: int, b_depth: int,
    forced_w_move: tuple[int, int, int] | None = None,
    forced_b_move: tuple[int, int, int] | None = None,
    max_plies: int = 120,
) -> float:
    state = pr.initial_position(wg, bg)
    turn_white = True
    for ply in range(max_plies):
        moves = pr.generate_moves(*state)
        if not moves:
            return 0.5
        if ply == 0 and forced_w_move is not None:
            move = forced_w_move
        elif ply == 1 and forced_b_move is not None:
            move = forced_b_move
        elif turn_white:
            move = w_backend.choose_move(*state, max_depth=w_depth, time_limit=None, stop_event=None)
        else:
            move = b_backend.choose_move(*state, max_depth=b_depth, time_limit=None, stop_event=None)
        if move[1] & pr.RANK_8:
            return 0.0 if turn_white else 1.0
        state = pr.make_child(*state, move)
        if not pr.has_legal_move(*state):
            return 0.5
        turn_white = not turn_white
    return 0.5


def top_k_moves(score_pos, state, depth: int, discount: float, k: int):
    moves = pr.generate_moves(*state)
    half_gap = 0.5 * (1.0 - discount)
    scored = []
    for m in moves:
        child = pr.make_child(*state, m)
        if not pr.has_legal_move(*child):
            val = 0.5
        else:
            opp = score_pos(*child, depth - 1)
            val = half_gap + discount * (1.0 - opp)
        scored.append((m, val))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [m for m, _ in scored[:k]]


def main() -> None:
    exp1 = json.loads((OUT_DIR / "exp1_results.json").read_text())
    exp2 = json.loads((OUT_DIR / "exp2_results.json").read_text())
    nb = exp1["nb_results"]
    pairs = [wg + bg for wg, bg in ai.CANONICAL_GAP_PAIRS]

    # Combined empirical Black win rate per pair: Part A (6 games) + Part B (4 games) = 10 games
    emp_a = [exp2["part_a_avg"][k] for k in pairs]
    emp_b_mean = [exp2["part_b_summary"][k]["mean"] for k in pairs]
    emp_b_min = [exp2["part_b_summary"][k]["min"] for k in pairs]
    emp_10 = [0.6 * a + 0.4 * b for a, b in zip(emp_a, emp_b_mean)]
    emp_10_map = dict(zip(pairs, emp_10))

    print("=== Correlations of depth evaluations vs empirical Black score (all 32 pairs) ===")
    for d in (1, 2, 3, 4, 5, 6, 7, 8):
        vec = [nb[f"d{d}_id"][k] for k in pairs]
        r_a = spearman(vec, emp_a)
        r_b = spearman(vec, emp_b_mean)
        r_10 = spearman(vec, emp_10)
        p_10 = pearson(vec, emp_10)
        top1 = max(nb[f"d{d}_id"].items(), key=lambda x: x[1])[0]
        print(f"  d{d}: rho_partA={r_a:+.3f} | rho_partB={r_b:+.3f} | rho_10g={r_10:+.3f} (r={p_10:+.3f}) | top1={top1} (emp10={emp_10_map[top1]:.3f}, partA={exp2['part_a_avg'][top1]:.3f})")

    # Empirical ranking summary by white_gap and black_gap
    print("\n=== Mean empirical Black score (10g/pair) by WHITE gap and BLACK gap ===")
    by_wg = {f: [] for f in "abcd"}
    by_bg = {f: [] for f in "abcdefgh"}
    for k in pairs:
        by_wg[k[0]].append(emp_10_map[k])
        by_bg[k[1]].append(emp_10_map[k])
    print("  By White gap:", {f: round(sum(v)/len(v), 3) for f, v in by_wg.items() if v})
    print("  By Black gap:", {f: round(sum(v)/len(v), 3) for f, v in by_bg.items() if v})

    # Same for d8 model eval
    by_wg_d8 = {f: [] for f in "abcd"}
    by_bg_d8 = {f: [] for f in "abcdefgh"}
    for k in pairs:
        by_wg_d8[k[0]].append(nb["d8_id"][k])
        by_bg_d8[k[1]].append(nb["d8_id"][k])
    print("  By White gap (d8 eval):", {f: round(sum(v)/len(v), 3) for f, v in by_wg_d8.items() if v})
    print("  By Black gap (d8 eval):", {f: round(sum(v)/len(v), 3) for f, v in by_bg_d8.items() if v})

    # Full 32-pair table combined
    print("\n=== FULL 32-PAIR TABLE (sorted by empirical 10g Black score) ===")
    ranked_emp = sorted(pairs, key=lambda k: (-emp_10_map[k], -nb["d8_id"][k], k))
    print("Pair |  d2   |  d4   |  d6   |  d7   |  d8   | empA6 | empB4 | B4min | emp10 | partC")
    for k in ranked_emp:
        pc = exp2["part_c_scores"].get(k)
        pc_str = f"{sum(pc.values())/len(pc):.3f}" if pc else "  -  "
        print(
            f"{k:4s} | {nb['d2_id'][k]:.3f} | {nb['d4_id'][k]:.3f} | {nb['d6_id'][k]:.3f} | "
            f"{nb['d7_id'][k]:.3f} | {nb['d8_id'][k]:.3f} | {exp2['part_a_avg'][k]:.3f} | "
            f"{exp2['part_b_summary'][k]['mean']:.3f} | {exp2['part_b_summary'][k]['min']:.3f} | "
            f"{emp_10_map[k]:.3f} | {pc_str}"
        )

    # Check successive halving schedules using Numba backend (actual timing!)
    model = ai.ValueNetwork.load(REPO_ROOT / "ai_model.json")
    discount = 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY
    b_nb = ai.NumbaPlayBackend(model, discount=discount)
    w_nb = ai.NumbaPlayBackend(model, discount=discount)
    score_pos, score_pair = make_scorer(b_nb)

    print("\n=== Successive halving recall & wall-clock time (Numba backend) ===")
    schedules = [
        ("all32_d2", [(2, 32)]),
        ("all32_d4", [(4, 32)]),
        ("all32_d5", [(5, 32)]),
        ("cur_halve_d6 (32@d2->10@d4->4@d6)", [(2, 10), (4, 4), (6, 4)]),
        ("cur_halve_d7 (32@d2->10@d4->4@d7)", [(2, 10), (4, 4), (7, 4)]),
        ("cur_halve_d8 (32@d2->10@d4->4@d8)", [(2, 10), (4, 4), (8, 4)]),
        ("wide_halve_d6 (32@d4->12@d5->6@d6)", [(4, 12), (5, 6), (6, 6)]),
        ("wide_halve_d7 (32@d4->12@d5->6@d6->3@d7)", [(4, 12), (5, 6), (6, 3), (7, 3)]),
        ("wide_halve_d8 (32@d4->16@d5->6@d6->3@d8)", [(4, 16), (5, 6), (6, 3), (8, 3)]),
    ]
    halving_out = {}
    for name, stages in schedules:
        b_nb.tt_keys.fill(0)
        b_nb.hint_keys.fill(0)
        cands = list(ai.CANONICAL_GAP_PAIRS)
        t0 = time.perf_counter()
        last_scored = []
        for depth, keep in stages:
            last_scored = [(wg + bg, score_pair(wg, bg, depth)) for wg, bg in cands]
            last_scored.sort(key=lambda x: x[1], reverse=True)
            cands = [(p[0], p[1]) for p, _ in last_scored[:keep]]
        elapsed = time.perf_counter() - t0
        winner = last_scored[0][0]
        kept_str = [p for p, _ in last_scored[:4]]
        halving_out[name] = {"time": elapsed, "winner": winner, "top4": kept_str}
        print(f"  {name:42s}: {elapsed:6.3f}s | winner={winner} (emp10={emp_10_map[winner]:.3f}) | finalists={kept_str}")

    # Branching head-to-head on key candidate gaps (2 mirrors x top-3 W replies x top-2 B replies = 12 games/pair @ d6 vs d6!)
    # Gives a clean, low-noise 12-game opening strength estimate for key pairs
    probe_pairs = ["da", "dh", "bh", "bd", "bf", "cc", "dd", "be", "af", "ag", "aa", "de", "bb", "cb"]
    print(f"\n=== Expanded 16-game opening suite (2 mirrors x top-4 W x top-2 B, d6 vs d6) on {len(probe_pairs)} pairs ===")
    b_nb.tt_keys.fill(0); b_nb.hint_keys.fill(0)
    w_nb.tt_keys.fill(0); w_nb.hint_keys.fill(0)
    files = pr.FILES
    suite_res = {}
    t0 = time.perf_counter()
    for p in probe_pairs:
        wg, bg = p[0], p[1]
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        scores = []
        for g_w, g_b in ((wg, bg), (mw, mb)):
            s0 = pr.initial_position(g_w, g_b)
            w_moves = top_k_moves(score_pos, s0, 4, discount, 4)
            for wm in w_moves:
                s1 = pr.make_child(*s0, wm)
                b_moves = top_k_moves(score_pos, s1, 4, discount, 2)
                for bm in b_moves:
                    sc = play_game_nb(w_nb, b_nb, g_w, g_b, w_depth=6, b_depth=6, forced_w_move=wm, forced_b_move=bm)
                    scores.append(sc)
        mean_sc = sum(scores) / len(scores)
        wins = sum(1 for s in scores if s == 1.0)
        draws = sum(1 for s in scores if s == 0.5)
        losses = sum(1 for s in scores if s == 0.0)
        suite_res[p] = {"mean": mean_sc, "W": wins, "D": draws, "L": losses, "n": len(scores)}
    elapsed_suite = time.perf_counter() - t0
    print(f"Suite done in {elapsed_suite:.2f}s ({len(probe_pairs)*16} games)")
    for p, r in sorted(suite_res.items(), key=lambda x: -x[1]["mean"]):
        print(f"  {p}: B_score={r['mean']:.3f} (B_win={r['W']}, draw={r['D']}, W_win={r['L']}) | d2={nb['d2_id'][p]:.3f} d8={nb['d8_id'][p]:.3f}")

    # Also test same suite at d7 vs d7 for top 5 + da + cb!
    top_check = ["da", "dh", "bd", "cc", "aa", "af", "bf", "ag", "cb"]
    print(f"\n=== d7 vs d7 8-game suite (2 mirrors x top-2 W x top-2 B) on {len(top_check)} pairs ===")
    suite_d7 = {}
    t0 = time.perf_counter()
    for p in top_check:
        wg, bg = p[0], p[1]
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        scores = []
        for g_w, g_b in ((wg, bg), (mw, mb)):
            s0 = pr.initial_position(g_w, g_b)
            w_moves = top_k_moves(score_pos, s0, 4, discount, 2)
            for wm in w_moves:
                s1 = pr.make_child(*s0, wm)
                b_moves = top_k_moves(score_pos, s1, 4, discount, 2)
                for bm in b_moves:
                    sc = play_game_nb(w_nb, b_nb, g_w, g_b, w_depth=7, b_depth=7, forced_w_move=wm, forced_b_move=bm)
                    scores.append(sc)
        mean_sc = sum(scores) / len(scores)
        wins = sum(1 for s in scores if s == 1.0)
        draws = sum(1 for s in scores if s == 0.5)
        losses = sum(1 for s in scores if s == 0.0)
        suite_d7[p] = {"mean": mean_sc, "W": wins, "D": draws, "L": losses, "n": len(scores)}
    print(f"d7 suite done in {time.perf_counter() - t0:.2f}s")
    for p, r in sorted(suite_d7.items(), key=lambda x: -x[1]["mean"]):
        print(f"  {p}: B_score={r['mean']:.3f} (B_win={r['W']}, draw={r['D']}, W_win={r['L']})")

    out = {
        "emp_10": emp_10_map,
        "halving": halving_out,
        "suite_d6_16g": suite_res,
        "suite_d7_8g": suite_d7,
    }
    (OUT_DIR / "exp3_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_DIR / 'exp3_results.json'}")


if __name__ == "__main__":
    main()
