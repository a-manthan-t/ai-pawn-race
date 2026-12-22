"""Equal-time, fixed-depth (d6/d7/d8), and leaf-speed benchmark for Tier 4 winners."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "8"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

import numpy as np
from numba import njit

import ai
import pawnrace as pr
from tier4_round0 import (
    _APPLY_MOVE,
    _CANONICAL_EP,
    _FEATURE_DIM,
    _FILL_FEATURES,
    _GEN_ORDERED,
    _LEAF_SIZE,
    _NEXTAFTER_1,
    _RANK_8,
    _STACK_DEPTH,
    _TT_SIZE,
    _U64,
    _U64_0,
    _U64_1,
    _fast_ab,
    _leaf_eval_kind,
    match_d6_parallel,
    wilson_ci,
)
from tier4_iter_train import match_perturbed_parallel


@njit(nogil=True)
def bench_leaf_speed(kind, W_hT, b_h, W_o, b_o, us_arr, th_arr, ep_arr, reps):
    n = us_arr.shape[0]
    feats = np.empty(_FEATURE_DIM, dtype=np.float64)
    acc = np.empty(b_h.shape[0], dtype=W_hT.dtype)
    total = 0.0
    for _ in range(reps):
        for i in range(n):
            total += _leaf_eval_kind(kind, us_arr[i], th_arr[i], ep_arr[i], feats, W_hT, b_h, W_o, b_o, acc)
    return total


def timed_ab_move(us, them, ep, time_s, discount, kind, W_hT, b_h, W_o, b_o, state):
    (
        tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
        leaf_keys, leaf_vals, history, moves_stack, scratch_feats, scratch_acc,
        f_us, f_them, f_ep, f_depth, f_alpha, f_beta, f_alpha_orig, f_beta_orig,
        f_best, f_best_from, f_best_to, f_best_flags, f_num_moves, f_move_idx,
        f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
    ) = state
    half_gap = 0.5 * (1.0 - discount)
    is_undisc = discount == 1.0
    mbuf = moves_stack[0]
    num = _GEN_ORDERED(_U64(us), _U64(them), _CANONICAL_EP(_U64(ep), _U64(us)), mbuf)
    ep_c = _CANONICAL_EP(_U64(ep), _U64(us))
    if num == 0:
        return None, 0
    best_k = 0
    completed = 0
    deadline = time.monotonic() + time_s
    rem_bound = int(ai._NB_REMAINING_BOUND(_U64(us), _U64(them)))
    history >>= 1
    for depth in range(1, rem_bound + 1):
        if depth > 1 and time.monotonic() >= deadline:
            break
        local_best = 0
        local_v = -1.0
        for k in range(num):
            if depth > 1 and time.monotonic() >= deadline:
                return (int(mbuf[best_k, 0]), int(mbuf[best_k, 1]), int(mbuf[best_k, 2])), completed
            fb, tb, fl = mbuf[k, 0], mbuf[k, 1], mbuf[k, 2]
            if tb & _RANK_8:
                v = 1.0
            else:
                cu, ct, ce = _APPLY_MOVE(_U64(us), _U64(them), ep_c, fb, tb, fl)
                alpha_k = local_v if local_v > 0.0 else 0.0
                low, high = ai._NB_CHILD_WINDOW(alpha_k, 1.0, discount)
                opp = _fast_ab(
                    cu, ct, ce, depth - 1, low, high, discount, kind,
                    W_hT, b_h, W_o, b_o,
                    tt_keys, tt_depths, tt_flags, tt_values, tt_moves,
                    leaf_keys, leaf_vals, history,
                    moves_stack, scratch_feats, scratch_acc,
                    f_us, f_them, f_ep, f_depth, f_alpha, f_beta,
                    f_alpha_orig, f_beta_orig, f_best, f_best_from, f_best_to, f_best_flags,
                    f_num_moves, f_move_idx, f_tt_key, f_tt_index, f_storable, f_proven_lb, f_is_null,
                )
                if opp == 0.5:
                    v = 0.5
                else:
                    v = (1.0 - opp) if is_undisc else (half_gap + discount * (1.0 - opp))
                    if v > _NEXTAFTER_1:
                        v = _NEXTAFTER_1
            if v > local_v:
                local_v = v
                local_best = k
            if local_v >= 1.0:
                break
        best_k = local_best
        completed = depth
        if local_v >= 1.0:
            break
    return (int(mbuf[best_k, 0]), int(mbuf[best_k, 1]), int(mbuf[best_k, 2])), completed


def make_state(h_dim, dtype):
    return (
        np.zeros(_TT_SIZE, dtype=np.uint64),
        np.zeros(_TT_SIZE, dtype=np.int8),
        np.zeros(_TT_SIZE, dtype=np.int8),
        np.zeros(_TT_SIZE, dtype=np.float64),
        np.full(_TT_SIZE, -1, dtype=np.int32),
        np.zeros(_LEAF_SIZE, dtype=np.uint64),
        np.zeros(_LEAF_SIZE, dtype=np.float64),
        np.zeros(4096, dtype=np.int32),
        np.empty((_STACK_DEPTH, 64, 3), dtype=np.uint64),
        np.empty(_FEATURE_DIM, dtype=np.float64),
        np.empty(h_dim, dtype=dtype),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.int64),
        np.empty(_STACK_DEPTH, dtype=np.float64),
        np.empty(_STACK_DEPTH, dtype=np.float64),
        np.empty(_STACK_DEPTH, dtype=np.float64),
        np.empty(_STACK_DEPTH, dtype=np.float64),
        np.empty(_STACK_DEPTH, dtype=np.float64),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.int64),
        np.empty(_STACK_DEPTH, dtype=np.int64),
        np.empty(_STACK_DEPTH, dtype=np.uint64),
        np.empty(_STACK_DEPTH, dtype=np.int64),
        np.empty(_STACK_DEPTH, dtype=np.int8),
        np.empty(_STACK_DEPTH, dtype=np.float64),
        np.empty(_STACK_DEPTH, dtype=np.int8),
    )


def main():
    shipped = ai.ValueNetwork.load(ROOT / "ai_model.json")
    c5 = (
        0,
        np.ascontiguousarray(np.asarray(shipped.hidden_weights, dtype=np.float64).T),
        np.asarray(shipped.hidden_bias, dtype=np.float64),
        np.asarray(shipped.output_weights, dtype=np.float64),
        float(shipped.output_bias),
    )

    def load_npz(fname):
        d = np.load(OUT / fname)
        k = int(d["kind"][0])
        dt = np.float64 if k == 0 else np.float32
        return (
            k,
            np.ascontiguousarray(d["W_hT"].astype(dt)),
            np.ascontiguousarray(d["b_h"].astype(dt)),
            np.ascontiguousarray(d["W_o"].astype(dt)),
            float(d["b_o"][0]),
        )

    cands = {
        "c5_shipped": c5,
        "comb180_128": load_npz("r4_comb180_128_screlu.npz"),
        "comb180_256": load_npz("final_comb180_256.npz"),
        "nnue96_256": load_npz("final_nnue96_256.npz"),
    }

    r0 = np.load(OUT / "round0_data.npz")
    us_s = np.ascontiguousarray(r0["va_us"][:10000])
    th_s = np.ascontiguousarray(r0["va_th"][:10000])
    ep_s = np.ascontiguousarray(r0["va_ep"][:10000])

    print("=== Leaf-eval Speed (10k real pos x 20 reps) ===")
    for name, (k, WhT, bh, Wo, bo) in cands.items():
        bench_leaf_speed(k, WhT, bh, Wo, bo, us_s[:10], th_s[:10], ep_s[:10], 1)
        t0 = time.monotonic()
        bench_leaf_speed(k, WhT, bh, Wo, bo, us_s, th_s, ep_s, 20)
        dt = time.monotonic() - t0
        ns = (dt / (len(us_s) * 20)) * 1e9
        n_params = WhT.size + bh.size + Wo.size + 1
        print(f"  {name:14s}: {ns:6.1f} ns/leaf ({n_params:6d} params, ~{n_params*10/1024:.0f} KB JSON)")

    pairs = [(w, b) for w in range(8) for b in range(8)]
    m_wf = np.array([w for w, _ in pairs], dtype=np.int64)
    m_bf = np.array([b for _, b in pairs], dtype=np.int64)
    rng = np.random.default_rng(999)
    pw_wf = np.array([pairs[i % 64][0] for i in range(128)], dtype=np.int64)
    pw_bf = np.array([pairs[i % 64][1] for i in range(128)], dtype=np.int64)
    pw_seeds = rng.integers(1, 2**62, size=128, dtype=np.uint64)

    print("\n=== Fixed-Depth Matches vs c5_shipped (128g canon + 256g perturbed) ===")
    for depth in (6, 7, 8):
        for name in ("comb180_128", "comb180_256", "nnue96_256"):
            ka, Wa, bha, Woa, boa = cands[name]
            kb, Wb, bhb, Wob, bob = c5
            wc, dc, lc = match_d6_parallel(m_wf, m_bf, depth, 0.98, ka, Wa, bha, Woa, boa, kb, Wb, bhb, Wob, bob, 8)
            scc = (wc + 0.5 * dc) / (wc + dc + lc)
            wp, dp, lp = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, depth, 0.98, ka, Wa, bha, Woa, boa, kb, Wb, bhb, Wob, bob, 8)
            scp = (wp + 0.5 * dp) / (wp + dp + lp)
            lo, hi = wilson_ci(wp + 0.5 * dp, wp + dp + lp)
            print(f"  d{depth} {name:12s} vs c5: canon={wc}-{dc}-{lc} ({100*scc:.1f}%) | pert256={wp}-{dp}-{lp} ({100*scp:.1f}% [{100*lo:.1f},{100*hi:.1f}])", flush=True)

    print("\n=== Head-to-Head Between Top 3 (d6 + d7, 256g perturbed) ===")
    for a, b in (("comb180_256", "comb180_128"), ("comb180_256", "nnue96_256"), ("comb180_128", "nnue96_256")):
        ka, Wa, bha, Woa, boa = cands[a]
        kb, Wb, bhb, Wob, bob = cands[b]
        w6, d6, l6 = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, 6, 0.98, ka, Wa, bha, Woa, boa, kb, Wb, bhb, Wob, bob, 8)
        w7, d7, l7 = match_perturbed_parallel(pw_wf, pw_bf, pw_seeds, 7, 0.98, ka, Wa, bha, Woa, boa, kb, Wb, bhb, Wob, bob, 8)
        sc6 = (w6 + 0.5 * d6) / (w6 + d6 + l6)
        sc7 = (w7 + 0.5 * d7) / (w7 + d7 + l7)
        print(f"  {a:12s} vs {b:12s}: d6={w6}-{d6}-{l6} ({100*sc6:.1f}%) | d7={w7}-{d7}-{l7} ({100*sc7:.1f}%)", flush=True)

    print("\n=== Equal-Time Match (0.05s/move, 64g = 32 canon x 2 colors) ===")
    canon_pairs = ai._CANONICAL_GAP_PAIRS
    for a, b in (("comb180_256", "c5_shipped"), ("comb180_128", "c5_shipped"), ("nnue96_256", "c5_shipped")):
        ka, Wa, bha, Woa, boa = cands[a]
        kb, Wb, bhb, Wob, bob = cands[b]
        wins = draws = losses = 0
        da_sum = db_sum = da_n = db_n = 0
        for wg, bg in canon_pairs:
            for a_white in (True, False):
                sa = make_state(bha.shape[0], Wa.dtype)
                sb = make_state(bhb.shape[0], Wb.dtype)
                us, them, ep = pr.initial_position(wg, bg)
                tw = True
                res = 0
                for ply in range(120):
                    if us == 0 or not pr.has_legal_move(us, them, ep):
                        res = 0
                        break
                    is_a = (tw == a_white)
                    if is_a:
                        mv, cd = timed_ab_move(us, them, ep, 0.05, 0.98, ka, Wa, bha, Woa, boa, sa)
                        if ply < 8:
                            da_sum += cd
                            da_n += 1
                    else:
                        mv, cd = timed_ab_move(us, them, ep, 0.05, 0.98, kb, Wb, bhb, Wob, bob, sb)
                        if ply < 8:
                            db_sum += cd
                            db_n += 1
                    if mv is None:
                        res = 0
                        break
                    if mv[1] & pr.RANK_8:
                        res = 1 if is_a else -1
                        break
                    us, them, ep = pr.make_child(us, them, ep, mv)
                    tw = not tw
                if res == 1: wins += 1
                elif res == 0: draws += 1
                else: losses += 1
        n = wins + draws + losses
        sc = (wins + 0.5 * draws) / n
        lo, hi = wilson_ci(wins + 0.5 * draws, n)
        print(f"  {a:12s} vs {b:12s} @0.05s: {wins}-{draws}-{losses} ({100*sc:.1f}% [{100*lo:.1f},{100*hi:.1f}]) | p0-7 depth {da_sum/max(1,da_n):.2f} vs {db_sum/max(1,db_n):.2f}", flush=True)


if __name__ == "__main__":
    main()
