"""Parity and extraction-cost benchmark for baseline vs candidate features."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for p in (str(_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import candidates as cand
import train
import pawnrace as pr
sys.path.insert(0, str(_ROOT / "research-findings" / "scale_2k"))
import train_1layer as t1

_U64 = np.uint64
_U64_0 = _U64(0)
_NOT_A = _U64(pr.NOT_FILE_A)
_NOT_H = _U64(pr.NOT_FILE_H)
_OWN_PROGRESS_NP = np.array(ai.OWN_PROGRESS, dtype=np.int64)


@njit(cache=True)
def _fill_top3_nb(us, them, ep, out):
    train._fill_features_nb(us, them, ep, out)
    own_attacks = ((us & _NOT_H) << _U64(9)) | ((us & _NOT_A) << _U64(7))
    opp_attacks = ((them & _NOT_A) >> _U64(9)) | ((them & _NOT_H) >> _U64(7))
    attacked = us & opp_attacks
    best = np.int64(0)
    bits = attacked
    while bits:
        bit = bits & (_U64_0 - bits)
        bits ^= bit
        sq = train._msb64(bit)
        p = _OWN_PROGRESS_NP[sq]
        if p > best:
            best = p
    out[53] = 1.0 if cand._unstoppable_nb(us, them) else 0.0
    out[54] = 1.0 if cand._unstoppable_nb(
        cand._flip64(them), cand._flip64(us)
    ) else 0.0
    out[55] = best * (1.0 / 6.0)


@njit(cache=True)
def _bench_top3_nb(us_arr, them_arr, ep_arr, out):
    for i in range(us_arr.shape[0]):
        _fill_top3_nb(us_arr[i], them_arr[i], ep_arr[i], out[i])


@njit(cache=True)
def _bench_leaf_top3_nb(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o, out):
    feats = np.empty(77, dtype=np.float64)
    for i in range(us_arr.shape[0]):
        _fill_top3_nb(us_arr[i], them_arr[i], ep_arr[i], feats)
        out[i] = t1._mlp1_predict_buf_nb(feats, W_h, b_h, W_o, b_o)


def top3_python(us, them, ep):
    own_attacks = ((us & pr.NOT_FILE_H) << 9) | ((us & pr.NOT_FILE_A) << 7)
    opp_attacks = ((them & pr.NOT_FILE_A) >> 9) | ((them & pr.NOT_FILE_H) >> 7)
    attacked = us & opp_attacks
    best = 0
    bits = attacked
    while bits:
        bit = bits & -bits
        bits ^= bit
        p = ai.OWN_PROGRESS[bit.bit_length() - 1]
        if p > best:
            best = p
    return (
        1.0 if ai._unstoppable_win_plies(us, them) > 0 else 0.0,
        1.0 if ai._unstoppable_win_plies(pr.flip(them), pr.flip(us)) > 0 else 0.0,
        best / 6.0,
    )



@njit(cache=True)
def _bench_base_nb(us_arr, them_arr, ep_arr, out):
    for i in range(us_arr.shape[0]):
        train._fill_features_nb(us_arr[i], them_arr[i], ep_arr[i], out[i])


@njit(cache=True)
def _bench_v4_nb(us_arr, them_arr, ep_arr, out):
    for i in range(us_arr.shape[0]):
        cand._fill_base_nb_direct(us_arr[i], them_arr[i], ep_arr[i], out[i])


@njit(cache=True)
def _bench_leaf_base_nb(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o, out):
    feats = np.empty(77, dtype=np.float64)
    for i in range(us_arr.shape[0]):
        train._fill_features_nb(us_arr[i], them_arr[i], ep_arr[i], feats)
        out[i] = t1._mlp1_predict_buf_nb(feats, W_h, b_h, W_o, b_o)


@njit(cache=True)
def _bench_leaf_v4_nb(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o, out):
    feats = np.empty(101, dtype=np.float64)
    for i in range(us_arr.shape[0]):
        cand._fill_base_nb_direct(us_arr[i], them_arr[i], ep_arr[i], feats)
        out[i] = t1._mlp1_predict_buf_nb(feats, W_h, b_h, W_o, b_o)


def main():
    d = np.load(_HERE / "flat_d3_rand4.npz")
    n_all = len(d["us"])
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(n_all, size=min(5000, n_all), replace=False)
    us = np.ascontiguousarray(d["us"][sample_idx], dtype=np.uint64)
    them = np.ascontiguousarray(d["them"][sample_idx], dtype=np.uint64)
    ep = np.ascontiguousarray(d["ep"][sample_idx], dtype=np.uint64)
    base_store = d["base"][sample_idx]
    cand_store = d["cand"][sample_idx]

    # parity checks
    max_base_diff = 0.0
    max_cand_diff = 0.0
    max_v4_diff = 0.0
    tmp_c = np.empty(cand.N_CANDIDATES, dtype=np.float64)
    tmp_all = np.empty(cand.FEATURE_DIM_V4, dtype=np.float64)
    for i in range(500):
        u, t, e = int(us[i]), int(them[i]), int(ep[i])
        py_c = np.asarray(cand.candidate_features(u, t, e), dtype=np.float64)
        cand._fill_candidates_nb(us[i], them[i], ep[i], tmp_c)
        max_cand_diff = max(max_cand_diff, float(np.max(np.abs(py_c - tmp_c))))
        py_b = np.asarray(ai.position_features(u, t, e), dtype=np.float64)
        max_base_diff = max(max_base_diff, float(np.max(np.abs(py_b - base_store[i]))))
        cand._fill_base_nb_direct(us[i], them[i], ep[i], tmp_all)
        max_v4_diff = max(max_v4_diff, float(np.max(np.abs(
            np.concatenate([py_b, py_c]) - tmp_all
        ))))

    # benchmark feature extraction 100k positions (tile sample)
    reps = 20  # 5000 * 20 = 100k
    us_big = np.tile(us[:5000], reps)
    them_big = np.tile(them[:5000], reps)
    ep_big = np.tile(ep[:5000], reps)
    n = len(us_big)
    out77 = np.empty((n, 77), dtype=np.float64)
    out101 = np.empty((n, 101), dtype=np.float64)
    _bench_base_nb(us_big[:16], them_big[:16], ep_big[:16], out77[:16])
    _bench_v4_nb(us_big[:16], them_big[:16], ep_big[:16], out101[:16])

    def best_time(fn, reps_time=3):
        times = []
        for _ in range(reps_time):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return min(times) * 1000.0  # ms per 100k

    t_base_nb = best_time(lambda: _bench_base_nb(us_big, them_big, ep_big, out77))
    t_v4_nb = best_time(lambda: _bench_v4_nb(us_big, them_big, ep_big, out101))
    out77_top3 = np.empty((n, 77), dtype=np.float64)
    _bench_top3_nb(us_big[:16], them_big[:16], ep_big[:16], out77_top3[:16])
    t_top3_nb = best_time(lambda: _bench_top3_nb(us_big, them_big, ep_big, out77_top3))

    model = ai.ValueNetwork.load(_ROOT / "ai_model.json")
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    W_h4 = np.zeros((W_h.shape[0], 101), dtype=np.float64)
    W_h4[:, :77] = W_h
    leaf_base = np.empty(n, dtype=np.float64)
    leaf_v4 = np.empty(n, dtype=np.float64)
    _bench_leaf_base_nb(us_big[:16], them_big[:16], ep_big[:16], W_h, b_h, W_o, b_o, leaf_base[:16])
    _bench_leaf_v4_nb(us_big[:16], them_big[:16], ep_big[:16], W_h4, b_h, W_o, b_o, leaf_v4[:16])
    t_leaf_base_nb = best_time(lambda: _bench_leaf_base_nb(
        us_big, them_big, ep_big, W_h, b_h, W_o, b_o, leaf_base))
    t_leaf_v4_nb = best_time(lambda: _bench_leaf_v4_nb(
        us_big, them_big, ep_big, W_h4, b_h, W_o, b_o, leaf_v4))
    leaf_top3 = np.empty(n, dtype=np.float64)
    _bench_leaf_top3_nb(us_big[:16], them_big[:16], ep_big[:16], W_h, b_h, W_o, b_o, leaf_top3[:16])
    t_leaf_top3_nb = best_time(lambda: _bench_leaf_top3_nb(
        us_big, them_big, ep_big, W_h, b_h, W_o, b_o, leaf_top3))

    # pure Python feature extraction on 5000 positions
    n_py = 5000
    us_py = [int(x) for x in us[:n_py]]
    them_py = [int(x) for x in them[:n_py]]
    ep_py = [int(x) for x in ep[:n_py]]
    t0 = time.perf_counter()
    for u, t, e in zip(us_py, them_py, ep_py):
        ai.position_features(u, t, e)
    t_py_base = (time.perf_counter() - t0) * (100000 / n_py) * 1000.0
    t0 = time.perf_counter()
    for u, t, e in zip(us_py, them_py, ep_py):
        ai.position_features(u, t, e)
        cand.candidate_features(u, t, e)
    t_py_v4 = (time.perf_counter() - t0) * (100000 / n_py) * 1000.0
    t0 = time.perf_counter()
    for u, t, e in zip(us_py, them_py, ep_py):
        ai.position_features(u, t, e)
        top3_python(u, t, e)
    t_py_top3 = (time.perf_counter() - t0) * (100000 / n_py) * 1000.0

    res = {
        "positions_parity_checked": 500,
        "max_abs_diff": {
            "base_features_stored_vs_ai_position_features": max_base_diff,
            "candidate_numba_vs_python": max_cand_diff,
            "combined_direct_vs_python": max_v4_diff,
        },
        "extraction_ms_per_100k": {
            "numba_base_77": round(t_base_nb, 2),
            "numba_combined_101_with_extra_24": round(t_v4_nb, 2),
            "numba_extra_overhead_pct": round(100 * (t_v4_nb - t_base_nb) / t_base_nb, 1),
            "numba_top3_replacing_duplicates_77": round(t_top3_nb, 2),
            "numba_top3_extra_overhead_pct": round(100 * (t_top3_nb - t_base_nb) / t_base_nb, 1),
            "pure_python_base_77": round(t_py_base, 1),
            "pure_python_top3_replace_77": round(t_py_top3, 1),
            "pure_python_top3_extra_overhead_pct": round(100 * (t_py_top3 - t_py_base) / t_py_base, 1),
            "pure_python_base_plus_candidates_24": round(t_py_v4, 1),
            "pure_python_extra_overhead_pct": round(100 * (t_py_v4 - t_py_base) / t_py_base, 1),
        },
        "numba_full_leaf_ms_per_100k": {
            "base_77_to_32_to_1": round(t_leaf_base_nb, 2),
            "top3_replace_77_to_32_to_1": round(t_leaf_top3_nb, 2),
            "top3_extra_overhead_pct": round(100 * (t_leaf_top3_nb - t_leaf_base_nb) / t_leaf_base_nb, 1),
            "combined_101_to_32_to_1": round(t_leaf_v4_nb, 2),
            "extra_overhead_pct": round(100 * (t_leaf_v4_nb - t_leaf_base_nb) / t_leaf_base_nb, 1),
        },
        "note": "Numba benchmark single-threaded, script-local compiled kernels; pure Python uses ai.position_features + candidates.candidate_features; the combined Numba kernel recomputes base and candidate loops separately (upper bound; integration can share work).",
    }
    (_HERE / "bench_features.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
