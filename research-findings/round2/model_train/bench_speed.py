"""Benchmark Numba leaf-eval throughput (ns/leaf) across architectures and sparse NNUE."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUT_DIR / "numba_cache"))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from numba import njit

import train

_U64 = np.uint64
_U64_0 = _U64(0)
_fill_features_nb = train._fill_features_nb


@njit(inline="always", cache=True)
def _sig(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@njit(fastmath=True, cache=True)
def _bench_v4_1l_tanh(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o):
    n = us_arr.shape[0]
    h_dim = W_h.shape[0]
    in_dim = W_h.shape[1]
    feats = np.empty(in_dim, dtype=np.float32)
    feats64 = np.empty(in_dim, dtype=np.float64)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats64)
        for i in range(in_dim):
            feats[i] = np.float32(feats64[i])
        logit = b_o
        for j in range(h_dim):
            total = b_h[j]
            for i in range(in_dim):
                total += W_h[j, i] * feats[i]
            logit += W_o[j] * math.tanh(total)
        acc += _sig(logit)
    return acc


@njit(fastmath=True, cache=True)
def _bench_v4_1l_tanh_f64(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o):
    n = us_arr.shape[0]
    h_dim = W_h.shape[0]
    in_dim = W_h.shape[1]
    feats = np.empty(in_dim, dtype=np.float64)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats)
        logit = b_o
        for j in range(h_dim):
            total = b_h[j]
            for i in range(in_dim):
                total += W_h[j, i] * feats[i]
            logit += W_o[j] * math.tanh(total)
        acc += _sig(logit)
    return acc


@njit(fastmath=True, cache=True)
def _bench_v4_1l_screlu(us_arr, them_arr, ep_arr, W_h, b_h, W_o, b_o):
    n = us_arr.shape[0]
    h_dim = W_h.shape[0]
    in_dim = W_h.shape[1]
    feats = np.empty(in_dim, dtype=np.float64)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats)
        logit = b_o
        for j in range(h_dim):
            total = b_h[j]
            for i in range(in_dim):
                total += W_h[j, i] * feats[i]
            if total <= 0.0:
                c = 0.0
            elif total >= 1.0:
                c = 1.0
            else:
                c = total
            logit += W_o[j] * (c * c)
        acc += _sig(logit)
    return acc


@njit(fastmath=True, cache=True)
def _bench_v4_2l_screlu(us_arr, them_arr, ep_arr, W1, b1, W2, b2, W_o, b_o):
    n = us_arr.shape[0]
    h1 = W1.shape[0]
    h2 = W2.shape[0]
    in_dim = W1.shape[1]
    feats = np.empty(in_dim, dtype=np.float64)
    a1 = np.empty(h1, dtype=np.float64)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats)
        for j in range(h1):
            total = b1[j]
            for i in range(in_dim):
                total += W1[j, i] * feats[i]
            if total <= 0.0:
                c = 0.0
            elif total >= 1.0:
                c = 1.0
            else:
                c = total
            a1[j] = c * c
        logit = b_o
        for j in range(h2):
            total = b2[j]
            for i in range(h1):
                total += W2[j, i] * a1[i]
            if total <= 0.0:
                c = 0.0
            elif total >= 1.0:
                c = 1.0
            else:
                c = total
            logit += W_o[j] * (c * c)
        acc += _sig(logit)
    return acc


@njit(fastmath=True, cache=True)
def _bench_v4_2l_tanh(us_arr, them_arr, ep_arr, W1, b1, W2, b2, W_o, b_o):
    n = us_arr.shape[0]
    h1 = W1.shape[0]
    h2 = W2.shape[0]
    in_dim = W1.shape[1]
    feats = np.empty(in_dim, dtype=np.float64)
    a1 = np.empty(h1, dtype=np.float64)
    acc = 0.0
    for k in range(n):
        _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats)
        for j in range(h1):
            total = b1[j]
            for i in range(in_dim):
                total += W1[j, i] * feats[i]
            a1[j] = math.tanh(total)
        logit = b_o
        for j in range(h2):
            total = b2[j]
            for i in range(h1):
                total += W2[j, i] * a1[i]
            logit += W_o[j] * math.tanh(total)
        acc += _sig(logit)
    return acc


@njit(fastmath=True, cache=True)
def _ctz64(x):
    # Count trailing zeros via LSB bit trick + msb
    lsb = x & (_U64_0 - x)
    return train._msb64(lsb)


@njit(fastmath=True, cache=True)
def _bench_nnue96_sparse_screlu(us_arr, them_arr, W_in, b_h, W_o, b_o):
    """Sparse 96-bit NNUE: W_in has shape (96, H) for contiguous row loads!"""
    n = us_arr.shape[0]
    h_dim = W_in.shape[1]
    hidden = np.empty(h_dim, dtype=np.float32)
    acc = 0.0
    mask48 = _U64(0x0000FFFFFFFFFFFF)
    for k in range(n):
        for j in range(h_dim):
            hidden[j] = b_h[j]
        bits = (us_arr[k] >> _U64(8)) & mask48
        while bits:
            sq = _ctz64(bits)
            bits &= bits - _U64(1)
            row = W_in[sq]
            for j in range(h_dim):
                hidden[j] += row[j]
        bits = (them_arr[k] >> _U64(8)) & mask48
        while bits:
            sq = _ctz64(bits) + 48
            bits &= bits - _U64(1)
            row = W_in[sq]
            for j in range(h_dim):
                hidden[j] += row[j]
        logit = b_o
        for j in range(h_dim):
            t = hidden[j]
            if t <= np.float32(0.0):
                c = np.float32(0.0)
            elif t >= np.float32(1.0):
                c = np.float32(1.0)
            else:
                c = t
            logit += W_o[j] * (c * c)
        acc += _sig(float(logit))
    return acc


@njit(fastmath=True, cache=True)
def _bench_nnue96_inc_screlu(us_arr, them_arr, W_in, b_h, W_o, b_o):
    """Approximate incremental-accumulator cost (only 2-3 feature flips per ply!)."""
    n = us_arr.shape[0]
    h_dim = W_in.shape[1]
    hidden = np.empty(h_dim, dtype=np.float32)
    for j in range(h_dim):
        hidden[j] = b_h[j]
    acc = 0.0
    for k in range(n):
        # Typical quiet move: 1 sub + 1 add (2 rows touched)
        i0 = k % 48
        i1 = (k + 8) % 48
        for j in range(h_dim):
            hidden[j] += W_in[i1, j] - W_in[i0, j]
        logit = b_o
        for j in range(h_dim):
            t = hidden[j]
            if t <= np.float32(0.0):
                c = np.float32(0.0)
            elif t >= np.float32(1.0):
                c = np.float32(1.0)
            else:
                c = t
            logit += W_o[j] * (c * c)
        acc += _sig(float(logit))
    return acc


def main() -> None:
    data = np.load(OUT_DIR / "dataset.npz")
    us = data["us"][:20000].copy()
    them = data["them"][:20000].copy()
    ep = data["ep"][:20000].copy()
    n = len(us)
    rng = np.random.default_rng(0)

    def bench(name, fn, *args, reps=10):
        fn(*args)  # warmup/compile
        t0 = time.monotonic()
        for _ in range(reps):
            _ = fn(*args)
        dt = time.monotonic() - t0
        ns = (dt / (reps * n)) * 1e9
        print(f"  {name:34s}: {ns:7.1f} ns/leaf  ({1e9/ns/1e6:5.2f} M leaves/s)", flush=True)
        return ns

    out = {}
    print(f"=== Numba leaf-eval speed benchmark (N={n} real positions x 10 reps, single-thread) ===", flush=True)
    for h in (32, 64, 128):
        Wh = rng.normal(0, 0.1, (h, 84)).astype(np.float64)
        bh = np.zeros(h, dtype=np.float64)
        Wo = rng.normal(0, 0.1, h).astype(np.float64)
        out[f"v4_84->{h}->1_tanh_f64"] = bench(f"v4 84->{h}->1 tanh (f64)", _bench_v4_1l_tanh_f64, us, them, ep, Wh, bh, Wo, 0.0)
    for h in (64, 128):
        Wh = rng.normal(0, 0.1, (h, 84)).astype(np.float64)
        bh = np.zeros(h, dtype=np.float64)
        Wo = rng.normal(0, 0.1, h).astype(np.float64)
        out[f"v4_84->{h}->1_screlu_f64"] = bench(f"v4 84->{h}->1 screlu (f64)", _bench_v4_1l_screlu, us, them, ep, Wh, bh, Wo, 0.0)
    for h1, h2 in ((64, 32), (64, 64)):
        W1 = rng.normal(0, 0.1, (h1, 84)).astype(np.float64)
        b1 = np.zeros(h1, dtype=np.float64)
        W2 = rng.normal(0, 0.1, (h2, h1)).astype(np.float64)
        b2 = np.zeros(h2, dtype=np.float64)
        Wo = rng.normal(0, 0.1, h2).astype(np.float64)
        out[f"v4_84->{h1}->{h2}->1_tanh_f64"] = bench(f"v4 84->{h1}->{h2}->1 tanh (f64)", _bench_v4_2l_tanh, us, them, ep, W1, b1, W2, b2, Wo, 0.0)
        out[f"v4_84->{h1}->{h2}->1_screlu_f64"] = bench(f"v4 84->{h1}->{h2}->1 screlu (f64)", _bench_v4_2l_screlu, us, them, ep, W1, b1, W2, b2, Wo, 0.0)
    for h in (32, 64, 128, 256):
        Win = rng.normal(0, 0.1, (96, h)).astype(np.float32)
        bh = np.zeros(h, dtype=np.float32)
        Wo = rng.normal(0, 0.1, h).astype(np.float32)
        out[f"nnue96_sparse->{h}->1_screlu_f32"] = bench(f"nnue96 sparse->{h}->1 screlu (f32)", _bench_nnue96_sparse_screlu, us, them, Win, bh, Wo, np.float32(0.0))
        out[f"nnue96_inc->{h}->1_screlu_f32"] = bench(f"nnue96 incr->{h}->1 screlu (f32)", _bench_nnue96_inc_screlu, us, them, Win, bh, Wo, np.float32(0.0))

    # Also measure bare _fill_features_nb overhead!
    @njit(fastmath=True, cache=True)
    def _bench_feats_only(us_arr, them_arr, ep_arr):
        feats = np.empty(84, dtype=np.float64)
        acc = 0.0
        for k in range(us_arr.shape[0]):
            _fill_features_nb(us_arr[k], them_arr[k], ep_arr[k], feats)
            acc += feats[34]
        return acc

    out["v4_fill_features_only"] = bench("v4 _fill_features_nb only", _bench_feats_only, us, them, ep)
    (OUT_DIR / "speed_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved speed_results.json to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
