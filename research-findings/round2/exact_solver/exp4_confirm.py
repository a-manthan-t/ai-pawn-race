"""Confirmation matches: d5, d6, d7, and 50ms/move time-limited + hybrid solver.

Also checks true shipped-gate (base_w_p8_20k) vs improved gate across depths
to confirm the strength gain isn't specific to d6.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "numba_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE_DIR))
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np

import ai
import pawnrace as pr
import solvers
import exp2b_optimized_solvers as opt

MODEL_PATH = ROOT / "ai_model.json"


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (0.0, 100.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1))


class FastPlayer:
    def __init__(self, model, name: str, mode: str, min_ply: int = 8,
                 budget: int = 20_000, depth: int | None = 6,
                 time_limit: float | None = None):
        self.name = name
        self.mode = mode  # nogate | base_win | v3_wd | dfpn_fast_win | hybrid_wd
        self.min_ply = min_ply
        self.budget = budget
        self.depth = depth
        self.time_limit = time_limit
        self.backend = ai._make_numba_backend(model, 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY)
        self.buf = solvers.SolverBuffers(tt_bits=20)
        # Extra DF-PN 1-bucket arrays
        sz = 1 << 20
        self.d_wpn = np.zeros(sz, dtype=np.int32)
        self.d_wdn = np.zeros(sz, dtype=np.int32)
        self.d_lpn = np.zeros(sz, dtype=np.int32)
        self.d_ldn = np.zeros(sz, dtype=np.int32)
        self.d_valid = np.zeros(sz, dtype=np.int8)
        self.d_us = np.zeros(sz, dtype=np.uint64)
        self.d_them = np.zeros(sz, dtype=np.uint64)
        self.d_ep = np.zeros(sz, dtype=np.uint64)
        self.exact_attempts = 0
        self.exact_wins = 0
        self.exact_draws = 0
        self.exact_draw_saves = 0
        self.exact_time_s = 0.0
        self.search_time_s = 0.0
        self.total_moves = 0

    def reset_game(self):
        b = self.backend
        b.tt_keys.fill(0)
        b.tt_flags.fill(0)
        b.tt_values.fill(0.0)
        b.tt_moves.fill(-1)
        b.hint_keys.fill(0)
        b.hint_moves.fill(-1)
        self.buf.clear_tt()
        self.d_valid.fill(0)

    def _run_dfpn_fast_kind(self, us, them, ep, kind, cap, eps=2):
        return opt.dfpn_fast_kind(
            np.uint64(us), np.uint64(them), np.uint64(ep), np.int8(kind),
            self.d_us, self.d_them, self.d_ep,
            self.d_wpn, self.d_wdn, self.d_lpn, self.d_ldn, self.d_valid,
            np.int64(cap), np.int32(eps),
            self.buf.moves_stack, self.buf.c_pn_stack, self.buf.c_dn_stack,
            self.buf.c_us_stack, self.buf.c_them_stack, self.buf.c_ep_stack,
            self.buf.s_us, self.buf.s_them, self.buf.s_ep,
            self.buf.s_kind, self.buf.s_th_pn, self.buf.s_th_dn,
            self.buf.s_num, self.buf.s_best_idx,
        )

    def _search(self, us, them, ep):
        t0 = time.perf_counter()
        if self.time_limit is not None:
            # Cap iterative deepening at remaining_bound (Tier 1 win from solved_depth8!)
            rem = int(ai._NB_REMAINING_BOUND(np.uint64(us), np.uint64(them)))
            mv = self.backend.choose_move(
                us, them, ep,
                max_depth=rem, time_limit=self.time_limit,
                stop_event=None, exact_win_budget=0,
            )
        else:
            ctrl = np.zeros(1, dtype=np.float64)
            mv, _ = self.backend._run_kernel(us, them, ep, self.depth, ctrl)
        self.search_time_s += time.perf_counter() - t0
        return mv

    def choose(self, us, them, ep, ply):
        self.total_moves += 1
        if self.mode == "nogate" or ply < self.min_ply:
            return self._search(us, them, ep)

        self.exact_attempts += 1
        t0 = time.perf_counter()
        res = -2
        mc = -1
        if self.mode == "base_win":
            res, _, mc = self.buf.run_baseline(us, them, ep, self.budget)
        elif self.mode == "v3_wd":
            res, _, mc = self.buf.run_v3(us, them, ep, self.budget, True, True, True)
        elif self.mode == "dfpn_fast_win":
            st, _, mc = self._run_dfpn_fast_kind(us, them, ep, 0, self.budget, 2)
            res = 1 if st == 1 else (-3 if st == 0 else -2)
        elif self.mode == "hybrid_wd":
            # Fast iterative v3 pass first (50k ~ 6ms); if unresolved, lean DF-PN!
            res, n1, mc = self.buf.run_v3(us, them, ep, min(50_000, self.budget), True, True, True)
            if res == -2 and self.budget > n1:
                st, n2, mc2 = self._run_dfpn_fast_kind(us, them, ep, 0, self.budget - n1, 2)
                if st == 1:
                    res, mc = 1, int(mc2)
                elif st == 0 and self.budget - n1 - n2 > 0:
                    st2, _, mc3 = self._run_dfpn_fast_kind(us, them, ep, 1, self.budget - n1 - n2, 2)
                    if st2 == 1:
                        res = -1
                    elif st2 == 0:
                        res, mc = 0, int(mc3)
        else:
            raise ValueError(self.mode)
        self.exact_time_s += time.perf_counter() - t0

        if res == 1:
            self.exact_wins += 1
            mv = solvers.decode_move(mc)
            if mv is not None and mv in pr.generate_moves(us, them, ep):
                return mv
            for m in pr.generate_moves(us, them, ep):
                if m[1] & pr.RANK_8:
                    return m

        mv = self._search(us, them, ep)

        # Sound draw-preserving override: if position is proven drawn (res==0),
        # verify whether search's chosen move loses; if so, play the proven drawing move!
        if res == 0 and self.mode.endswith("_wd") and mc >= 0:
            self.exact_draws += 1
            if not (mv[1] & pr.RANK_8):
                cu, ct, ce = pr.make_child(us, them, ep, mv)
                # Check child quickly (is opponent now winning?)
                cres, _, _ = self.buf.run_v3(cu, ct, ce, 100_000, True, True, True)
                if cres == 1:
                    dmv = solvers.decode_move(mc)
                    if dmv is not None and dmv in pr.generate_moves(us, them, ep):
                        self.exact_draw_saves += 1
                        return dmv
        return mv


def play_match(pA: FastPlayer, pB: FastPlayer, n_openings: int = 32):
    openings = ai._CANONICAL_GAP_PAIRS[:n_openings]
    wins = draws = losses = 0
    total_plies = 0
    t0 = time.monotonic()
    for wg, bg in openings:
        for a_is_white in (True, False):
            us, them, ep = pr.initial_position(wg, bg)
            pA.reset_game()
            pB.reset_game()
            ply = 0
            white_to_move = True
            winner = 0
            while True:
                if not us or not pr.has_legal_move(us, them, ep):
                    winner = 0
                    break
                cur = pA if (white_to_move == a_is_white) else pB
                mv = cur.choose(us, them, ep, ply)
                if mv[1] & pr.RANK_8:
                    winner = 1 if white_to_move else -1
                    break
                us, them, ep = pr.make_child(us, them, ep, mv)
                white_to_move = not white_to_move
                ply += 1
            total_plies += ply + 1
            if winner == 0:
                draws += 1
            elif (winner == 1) == a_is_white:
                wins += 1
            else:
                losses += 1
    n = wins + draws + losses
    score = wins + 0.5 * draws
    ci = wilson_ci(score, n)
    dt = time.monotonic() - t0
    print(
        f"{pA.name:24s} vs {pB.name:20s} | "
        f"{wins}W-{draws}D-{losses}L ({100*score/n:5.1f}%, CI [{ci[0]}, {ci[1]}]) | "
        f"{dt:5.1f}s | A_ex={pA.exact_wins}w/{pA.exact_draws}d(save={pA.exact_draw_saves}) "
        f"exT={pA.exact_time_s:.2f}s srchT={pA.search_time_s:.2f}s"
    )
    return {
        "a": pA.name, "b": pB.name,
        "wins": wins, "draws": draws, "losses": losses, "n": n,
        "score_pct": round(100.0 * score / n, 2), "ci_95": list(ci),
        "elapsed_s": round(dt, 2),
        "a_exact_wins": pA.exact_wins, "a_exact_draws": pA.exact_draws,
        "a_draw_saves": pA.exact_draw_saves,
        "a_exact_s": round(pA.exact_time_s, 3), "a_search_s": round(pA.search_time_s, 3),
        "b_exact_s": round(pB.exact_time_s, 3), "b_search_s": round(pB.search_time_s, 3),
    }


def main():
    model = ai.ValueNetwork.load(MODEL_PATH)
    # Warmup
    w = FastPlayer(model, "w", "base_win")
    w.buf.run_baseline(1 << 8, 1 << 47, 0, 10)
    w.buf.run_v3(1 << 8, 1 << 47, 0, 10, True, True, True)
    w._run_dfpn_fast_kind(1 << 8, 1 << 47, 0, 0, 10, 2)

    results = []
    # 1. d5, d6, d7 confirmation vs current shipped gate (base_w_p8_20k)
    for d in (5, 6, 7):
        pA = FastPlayer(model, f"v3_wd_p5_500k_d{d}", "v3_wd", min_ply=5, budget=500_000, depth=d)
        pB = FastPlayer(model, f"base_p8_20k_d{d}", "base_win", min_ply=8, budget=20_000, depth=d)
        results.append(play_match(pA, pB, n_openings=32))

    # 2. Hybrid (v3 50k -> dfpn_fast 450k) & dfpn_fast_win at d6 vs shipped gate
    pA = FastPlayer(model, "dfpn_fast_p5_400k_d6", "dfpn_fast_win", min_ply=5, budget=400_000, depth=6)
    pB = FastPlayer(model, "base_p8_20k_d6", "base_win", min_ply=8, budget=20_000, depth=6)
    results.append(play_match(pA, pB, n_openings=32))

    pA = FastPlayer(model, "hybrid_wd_p5_500k_d6", "hybrid_wd", min_ply=5, budget=500_000, depth=6)
    pB = FastPlayer(model, "base_p8_20k_d6", "base_win", min_ply=8, budget=20_000, depth=6)
    results.append(play_match(pA, pB, n_openings=32))

    # 3. Time-limited 0.05s/move (16 canonical openings x 2 = 32 games -> quick check ~20-30s)
    pA = FastPlayer(model, "hybrid_wd_p5_500k_50ms", "hybrid_wd", min_ply=5, budget=500_000, depth=None, time_limit=0.05)
    pB = FastPlayer(model, "base_p8_20k_50ms", "base_win", min_ply=8, budget=20_000, depth=None, time_limit=0.05)
    results.append(play_match(pA, pB, n_openings=16))

    (HERE / "matches_confirm.json").write_text(json.dumps(results, indent=2))
    print("Saved matches_confirm.json")


if __name__ == "__main__":
    main()
