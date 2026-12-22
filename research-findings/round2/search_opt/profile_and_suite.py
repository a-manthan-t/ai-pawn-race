"""Generate benchmark suite, check model mirror symmetry, and profile hot components."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/Users/manthan/Desktop/ai-pawn-race")
OUT = ROOT / "research-findings" / "round2" / "search_opt"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))

import numpy as np
from numba import njit
import pawnrace as pr
import ai
import train

assert ai._ensure_numba_play_helpers()


@njit(inline="always")
def mirror64(x):
    # Reverse bits within each byte (horizontal mirror: file f <-> 7 - f).
    x = ((x & np.uint64(0x5555555555555555)) << np.uint64(1)) | (
        (x >> np.uint64(1)) & np.uint64(0x5555555555555555)
    )
    x = ((x & np.uint64(0x3333333333333333)) << np.uint64(2)) | (
        (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    x = ((x & np.uint64(0x0F0F0F0F0F0F0F0F)) << np.uint64(4)) | (
        (x >> np.uint64(4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    )
    return x


def py_mirror64(x: int) -> int:
    out = 0
    for r in range(8):
        byte = (x >> (8 * r)) & 0xFF
        rev = 0
        for f in range(8):
            if byte & (1 << f):
                rev |= 1 << (7 - f)
        out |= rev << (8 * r)
    return out


def generate_suite(model, count=48):
    """Create 48 diverse positions across opening (ply 0-4), midgame (ply 8-18), tactical (ply 20-32)."""
    rng_seed = 42
    import random
    rng = random.Random(rng_seed)
    positions = []
    seen = set()

    # 12 canonical openings (ply 0)
    step = len(ai.CANONICAL_GAP_PAIRS) / 12.0
    for i in range(12):
        wg, bg = ai.CANONICAL_GAP_PAIRS[int(i * step)]
        st = pr.initial_position(wg, bg)
        key = st
        if key not in seen:
            seen.add(key)
            positions.append({"us": st[0], "them": st[1], "ep": st[2], "bucket": "opening", "ply": 0, "gaps": wg + bg})

    # Play semi-random/model-guided games to get midgame & late positions
    def add_from_games(target_bucket, min_ply, max_ply, n_want, eps):
        added = 0
        g_idx = 0
        while added < n_want and g_idx < 200:
            wg, bg = ai.CANONICAL_GAP_PAIRS[g_idx % len(ai.CANONICAL_GAP_PAIRS)]
            g_idx += 1
            us, them, ep = pr.initial_position(wg, bg)
            ply = 0
            candidates = []
            while ply < 50:
                moves = pr.generate_moves(us, them, ep)
                if not moves:
                    break
                if any(m[1] & pr.RANK_8 for m in moves):
                    break
                if min_ply <= ply <= max_ply and (us, them, ep) not in seen:
                    pawns = us.bit_count() + them.bit_count()
                    if pawns >= 5:
                        candidates.append((us, them, ep, ply, pawns))
                if rng.random() < eps:
                    m = rng.choice(moves)
                else:
                    # 1-ply model move
                    m = ai.choose_move(model, us, them, ep, search_depth=1, time_limit=None)
                us, them, ep = pr.make_child(us, them, ep, m)
                ply += 1
            if candidates:
                st = rng.choice(candidates)
                key = (st[0], st[1], st[2])
                if key not in seen:
                    seen.add(key)
                    positions.append({
                        "us": st[0], "them": st[1], "ep": st[2],
                        "bucket": target_bucket, "ply": st[3], "pawns": st[4],
                        "gaps": wg + bg,
                    })
                    added += 1

    add_from_games("early_mid", 6, 12, 12, 0.25)
    add_from_games("midgame", 14, 22, 12, 0.15)
    add_from_games("endgame", 24, 38, 12, 0.10)
    return positions


def check_symmetry(model, positions):
    diffs = []
    for p in positions:
        us, them, ep = p["us"], p["them"], p["ep"]
        mus, mthem, mep = py_mirror64(us), py_mirror64(them), py_mirror64(ep)
        v1 = ai.evaluate_position(model, us, them, ep)
        v2 = ai.evaluate_position(model, mus, mthem, mep)
        diffs.append(abs(v1 - v2))
    diffs.sort()
    print(f"Mirror symmetry |v(s) - v(mirror(s))| across {len(positions)} positions:")
    print(f"  min={diffs[0]:.6e}, median={diffs[len(diffs)//2]:.6e}, max={diffs[-1]:.6e}, mean={sum(diffs)/len(diffs):.6e}")


@njit
def bench_components(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o, reps):
    n = us_arr.shape[0]
    feats = np.empty(84, dtype=np.float64)
    moves = np.empty((64, 3), dtype=np.uint64)
    acc = 0.0
    for _ in range(reps):
        for i in range(n):
            train._fill_features_nb(us_arr[i], them_arr[i], ep_arr[i], feats)
            acc += feats[0]
    t_fill = acc
    acc2 = 0.0
    for _ in range(reps):
        for i in range(n):
            acc2 += ai._NB_MLP1_PREDICT(feats, W_h, b_h, W_o, b_o)
    return t_fill, acc2


@njit
def bench_fill(us_arr, them_arr, ep_arr, feats, reps):
    acc = 0.0
    n = us_arr.shape[0]
    for _ in range(reps):
        for i in range(n):
            train._fill_features_nb(us_arr[i], them_arr[i], ep_arr[i], feats)
            acc += feats[53] + feats[54]
    return acc


@njit
def bench_mlp(feats, W_h, b_h, W_o, b_o, n, reps):
    acc = 0.0
    for _ in range(reps):
        for i in range(n):
            acc += ai._NB_MLP1_PREDICT(feats, W_h, b_h, W_o, b_o)
    return acc


@njit
def bench_gen(us_arr, them_arr, ep_arr, moves, reps):
    acc = np.int64(0)
    n = us_arr.shape[0]
    for _ in range(reps):
        for i in range(n):
            acc += train._gen_ordered_nb(us_arr[i], them_arr[i], ep_arr[i], moves)
    return acc


@njit
def bench_unstoppable(us_arr, them_arr, reps):
    acc = np.int64(0)
    n = us_arr.shape[0]
    for _ in range(reps):
        for i in range(n):
            acc += train._unstoppable_win_plies_nb(us_arr[i], them_arr[i])
    return acc


@njit
def bench_ttkey(us_arr, them_arr, ep_arr, reps):
    acc = np.uint64(0)
    n = us_arr.shape[0]
    for _ in range(reps):
        for i in range(n):
            acc ^= train._tt_key_nb(us_arr[i], them_arr[i], ep_arr[i], 5, 0.98)
    return acc


@njit
def bench_simple_key(us_arr, them_arr, ep_arr, reps):
    acc = np.uint64(0)
    n = us_arr.shape[0]
    for _ in range(reps):
        for i in range(n):
            acc ^= ai._NB_STATE_HASH(us_arr[i], them_arr[i], ep_arr[i])
    return acc


@njit
def bench_has_legal(us_arr, them_arr, ep_arr, reps):
    acc = np.int64(0)
    n = us_arr.shape[0]
    for _ in range(reps):
        for i in range(n):
            if train._has_legal_move_nb(us_arr[i], them_arr[i], ep_arr[i]):
                acc += 1
    return acc


def main():
    model = ai.ValueNetwork.load(ROOT / "ai_model.json")
    positions = generate_suite(model, 48)
    suite_path = OUT / "suite_48.json"
    suite_path.write_text(json.dumps(positions, indent=2))
    print(f"Saved {len(positions)} positions to {suite_path}")
    by_bucket = {}
    for p in positions:
        by_bucket[p["bucket"]] = by_bucket.get(p["bucket"], 0) + 1
    print("Buckets:", by_bucket)
    check_symmetry(model, positions)

    us_arr = np.array([p["us"] for p in positions], dtype=np.uint64)
    them_arr = np.array([p["them"] for p in positions], dtype=np.uint64)
    ep_arr = np.array([p["ep"] for p in positions], dtype=np.uint64)
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    feats = np.empty(84, dtype=np.float64)
    moves = np.empty((64, 3), dtype=np.uint64)

    # Warmup
    bench_fill(us_arr, them_arr, ep_arr, feats, 10)
    bench_mlp(feats, W_h, b_h, W_o, b_o, len(positions), 10)
    bench_gen(us_arr, them_arr, ep_arr, moves, 10)
    bench_unstoppable(us_arr, them_arr, 10)
    bench_ttkey(us_arr, them_arr, ep_arr, 10)
    bench_simple_key(us_arr, them_arr, ep_arr, 10)
    bench_has_legal(us_arr, them_arr, ep_arr, 10)

    reps = 5000
    n_ops = len(positions) * reps
    print(f"\nComponent microbenchmarks ({n_ops:,} calls each):")
    for name, fn in [
        ("_fill_features_nb", lambda: bench_fill(us_arr, them_arr, ep_arr, feats, reps)),
        ("_NB_MLP1_PREDICT", lambda: bench_mlp(feats, W_h, b_h, W_o, b_o, len(positions), reps)),
        ("_gen_ordered_nb", lambda: bench_gen(us_arr, them_arr, ep_arr, moves, reps)),
        ("_unstoppable_win_plies_nb", lambda: bench_unstoppable(us_arr, them_arr, reps)),
        ("_tt_key_nb (with frexp)", lambda: bench_ttkey(us_arr, them_arr, ep_arr, reps)),
        ("_NB_STATE_HASH (no frexp)", lambda: bench_simple_key(us_arr, them_arr, ep_arr, reps)),
        ("_has_legal_move_nb", lambda: bench_has_legal(us_arr, them_arr, ep_arr, reps)),
    ]:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        ns = dt / n_ops * 1e9
        print(f"  {name:28s}: {ns:6.1f} ns/call  ({dt*1000:.1f} ms)")


if __name__ == "__main__":
    main()
