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
    ra = rankdata(a)
    rb = rankdata(b)
    n = len(a)
    ma = sum(ra) / n
    mb = sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    if da == 0.0 or db == 0.0:
        return 0.0
    return num / (da * db)


def make_numba_scorer(backend: ai.NumbaPlayBackend):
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
        val = ai._NB_SEARCH_ITER(
            np.uint64(us),
            np.uint64(them),
            np.uint64(ep),
            np.int64(depth),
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
        return float(val)

    def score_pair_black(wg: str, bg: str, depth: int, mirror_avg: bool = True) -> float:
        s1 = pr.initial_position(wg, bg)
        w1 = score_pos(*s1, depth)
        if not mirror_avg:
            return 1.0 - w1
        files = pr.FILES
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        s2 = pr.initial_position(mw, mb)
        w2 = score_pos(*s2, depth)
        return 1.0 - 0.5 * (w1 + w2)

    return score_pos, score_pair_black


def score_all_python(model, depth: int) -> tuple[dict[str, float], float]:
    packed = model._pack_inference() if ai.packed_inference_ok(model) else None
    discount = 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY
    tt = {}
    hints = {}
    memo = {}
    files = pr.FILES
    scores = {}
    t0 = time.perf_counter()
    for wg, bg in ai.CANONICAL_GAP_PAIRS:
        mw, mb = files[7 - files.index(wg)], files[7 - files.index(bg)]
        s1 = pr.initial_position(wg, bg)
        s2 = pr.initial_position(mw, mb)
        w1 = ai._search_core(model, packed, *s1, depth, 0.0, 1.0, memo, discount, tt, True, hints, use_unstoppable=True)
        w2 = ai._search_core(model, packed, *s2, depth, 0.0, 1.0, memo, discount, tt, True, hints, use_unstoppable=True)
        scores[wg + bg] = 1.0 - 0.5 * (w1 + w2)
    elapsed = time.perf_counter() - t0
    return scores, elapsed


def main() -> None:
    model = ai.ValueNetwork.load(REPO_ROOT / "ai_model.json")
    print(f"Loaded model: input_dim={model.input_dim}, hidden={len(model.hidden_weights)}x{len(model.hidden_weights[0])}, has_h2={hasattr(model, 'hidden2_weights')}")
    print(f"Canonical pairs: {len(ai.CANONICAL_GAP_PAIRS)}")
    print(f"DEFAULT_GAP_SEARCH_DEPTH={ai.DEFAULT_GAP_SEARCH_DEPTH}, DEFAULT_WIN_DELAY_PENALTY={ai.DEFAULT_WIN_DELAY_PENALTY}, DEFAULT_MOVE_TIME_LIMIT={ai.DEFAULT_MOVE_TIME_LIMIT}")

    # 1. Pure Python current _choose_gaps_fast at d2 and d4 (with halving)
    t0 = time.perf_counter()
    cur_d2_choice = ai._choose_gaps_fast(model, search_depth=2)
    t_cur_d2 = time.perf_counter() - t0
    print(f"\nPure Python _choose_gaps_fast(depth=2): choice={''.join(cur_d2_choice)} in {t_cur_d2:.4f}s")

    t0 = time.perf_counter()
    cur_d4_choice = ai._choose_gaps_fast(model, search_depth=4)
    t_cur_d4 = time.perf_counter() - t0
    print(f"Pure Python _choose_gaps_fast(depth=4, halving 32->10): choice={''.join(cur_d4_choice)} in {t_cur_d4:.4f}s")

    py_d2_scores, t_py_d2 = score_all_python(model, 2)
    py_d2_ranked = sorted(py_d2_scores.items(), key=lambda x: (-x[1], x[0]))
    print(f"Pure Python all-32 d2 time: {t_py_d2:.4f}s")
    print("Pure Python d2 top 5:", [(k, round(v, 5)) for k, v in py_d2_ranked[:5]])
    print("Pure Python d2 bot 5:", [(k, round(v, 5)) for k, v in py_d2_ranked[-5:]])

    # Time pure Python d4 on a single pair (first pair) to estimate full 32x cost
    packed = model._pack_inference() if ai.packed_inference_ok(model) else None
    discount = 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY
    t0 = time.perf_counter()
    wg, bg = ai.CANONICAL_GAP_PAIRS[0]
    mw, mb = pr.FILES[7 - pr.FILES.index(wg)], pr.FILES[7 - pr.FILES.index(bg)]
    _tt, _h, _m = {}, {}, {}
    ai._search_core(model, packed, *pr.initial_position(wg, bg), 4, 0.0, 1.0, _m, discount, _tt, True, _h, use_unstoppable=True)
    ai._search_core(model, packed, *pr.initial_position(mw, mb), 4, 0.0, 1.0, _m, discount, _tt, True, _h, use_unstoppable=True)
    t_py_d4_one = time.perf_counter() - t0
    print(f"Pure Python d4 single pair ({wg}{bg}+mirror): {t_py_d4_one:.4f}s (est 32 pairs ~{t_py_d4_one*32:.1f}s)")

    # 2. Numba backend warmup
    t0 = time.perf_counter()
    backend = ai.NumbaPlayBackend(model, discount=discount)
    backend._exact_ready_event.wait()
    t_warmup = time.perf_counter() - t0
    print(f"\nNumbaPlayBackend init + warmup (incl exact): {t_warmup:.3f}s")

    score_pos, score_pair_black = make_numba_scorer(backend)
    # Warm up _NB_SEARCH_ITER directly
    _ = score_pair_black("a", "a", 1, mirror_avg=True)

    # Clear TT between depth runs? Actually measure both fresh-TT and persistent-TT (ID)
    nb_results: dict[str, dict[str, float]] = {}
    nb_times: dict[str, float] = {}
    nb_single_times: dict[str, float] = {}

    # Fresh TT per depth vs ID
    for depth in (1, 2, 3, 4, 5, 6, 7):
        backend.tt_keys.fill(0)
        backend.hint_keys.fill(0)
        t0 = time.perf_counter()
        scores = {}
        for wg, bg in ai.CANONICAL_GAP_PAIRS:
            scores[wg + bg] = score_pair_black(wg, bg, depth, mirror_avg=True)
        elapsed = time.perf_counter() - t0
        nb_results[f"d{depth}_fresh"] = scores
        nb_times[f"d{depth}_fresh"] = elapsed
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        print(f"Numba d{depth} (fresh TT, all 32 mirror-avg): {elapsed:.4f}s | top3={[(k, round(v, 5)) for k, v in ranked[:3]]} | bot3={[(k, round(v, 5)) for k, v in ranked[-3:]]}")

    # Iterative deepening shared TT: d1->d2->...->d8
    backend.tt_keys.fill(0)
    backend.hint_keys.fill(0)
    cum_t = 0.0
    for depth in (1, 2, 3, 4, 5, 6, 7, 8):
        t0 = time.perf_counter()
        scores = {}
        for wg, bg in ai.CANONICAL_GAP_PAIRS:
            scores[wg + bg] = score_pair_black(wg, bg, depth, mirror_avg=True)
        elapsed = time.perf_counter() - t0
        cum_t += elapsed
        nb_results[f"d{depth}_id"] = scores
        nb_times[f"d{depth}_id"] = elapsed
        nb_times[f"d{depth}_id_cum"] = cum_t
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        print(f"Numba d{depth} (ID shared TT): {elapsed:.4f}s (cum {cum_t:.4f}s) | top3={[(k, round(v, 5)) for k, v in ranked[:3]]} | bot3={[(k, round(v, 5)) for k, v in ranked[-3:]]}")
        if cum_t > 60.0:
            print("Stopping ID sweep (cum > 60s)")
            break

    # Verify Numba d2 matches Pure Python d2
    max_diff_d2 = max(abs(py_d2_scores[k] - nb_results["d2_fresh"][k]) for k in py_d2_scores)
    print(f"\nParity check |Py d2 - Numba d2| max diff = {max_diff_d2:.2e}")

    # Check non-mirror-averaged vs mirror-averaged at d6
    backend.tt_keys.fill(0)
    backend.hint_keys.fill(0)
    t0 = time.perf_counter()
    d6_single = {}
    for wg, bg in ai.CANONICAL_GAP_PAIRS:
        d6_single[wg + bg] = score_pair_black(wg, bg, 6, mirror_avg=False)
    t_d6_single = time.perf_counter() - t0
    d6_mirror_diff = max(abs(d6_single[k] - nb_results["d6_fresh"][k]) for k in d6_single)
    print(f"Numba d6 single-side (no mirror): {t_d6_single:.4f}s | max |single - mirror_avg| = {d6_mirror_diff:.2e}")

    # Check discount=1.0 (no win delay penalty) at d6 & d8 (via fresh backend)
    backend_u = ai.NumbaPlayBackend(model, discount=1.0)
    backend_u._exact_ready_event.wait()
    _, score_pair_u = make_numba_scorer(backend_u)
    undisc_results = {}
    for depth in (2, 4, 6, 7):
        t0 = time.perf_counter()
        scores = {}
        for wg, bg in ai.CANONICAL_GAP_PAIRS:
            scores[wg + bg] = score_pair_u(wg, bg, depth, mirror_avg=True)
        elapsed = time.perf_counter() - t0
        undisc_results[f"d{depth}_u"] = scores
        nb_times[f"d{depth}_u"] = elapsed
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        print(f"Numba d{depth} (discount=1.0, ID TT): {elapsed:.4f}s | top3={[(k, round(v, 5)) for k, v in ranked[:3]]}")

    # Check Spearman correlations against deepest available ID depth
    pairs = [wg + bg for wg, bg in ai.CANONICAL_GAP_PAIRS]
    ref_key = "d8_id" if "d8_id" in nb_results else "d7_id"
    ref_vec = [nb_results[ref_key][k] for k in pairs]
    print(f"\n=== Spearman correlation vs {ref_key} ===")
    for key in sorted(nb_results.keys()):
        vec = [nb_results[key][k] for k in pairs]
        rho = spearman(vec, ref_vec)
        top1 = max(nb_results[key].items(), key=lambda x: x[1])[0]
        top3_k = {k for k, _ in sorted(nb_results[key].items(), key=lambda x: -x[1])[:3]}
        top3_ref = {k for k, _ in sorted(nb_results[ref_key].items(), key=lambda x: -x[1])[:3]}
        top5_k = {k for k, _ in sorted(nb_results[key].items(), key=lambda x: -x[1])[:5]}
        top5_ref = {k for k, _ in sorted(nb_results[ref_key].items(), key=lambda x: -x[1])[:5]}
        print(f"  {key:10s}: rho={rho:+.4f} | top1={top1} (in ref top3? {top1 in top3_ref}) | top3_overlap={len(top3_k & top3_ref)}/3 | top5_overlap={len(top5_k & top5_ref)}/5")

    # Save JSON
    out = {
        "cur_d2_choice": "".join(cur_d2_choice),
        "cur_d4_choice": "".join(cur_d4_choice),
        "t_cur_d2": t_cur_d2,
        "t_cur_d4": t_cur_d4,
        "t_py_d2_all32": t_py_d2,
        "t_py_d4_one_pair": t_py_d4_one,
        "t_nb_warmup": t_warmup,
        "py_d2_scores": py_d2_scores,
        "nb_results": nb_results,
        "undisc_results": undisc_results,
        "nb_times": nb_times,
        "d6_mirror_diff": d6_mirror_diff,
        "max_diff_d2": max_diff_d2,
    }
    (OUT_DIR / "exp1_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_DIR / 'exp1_results.json'}")


if __name__ == "__main__":
    main()
