"""Step 5b: Balanced d6 matches comparing exact-gate strategies.

Compares against current shipped exact-gate baseline (ai._NB_EXACT_WIN, win-only,
min_ply=8, budget=20k, per-game persistent TT):
1. base_nogate vs base_gate20k (how much does current exact gate help?)
2. improved (v3_all or dfpn_wld, draw-preserving, earlier min_ply, larger budget) vs base_gate20k
3. win-only vs draw-preserving (at same solver/budget/min_ply)

All matches use 32 canonical openings x 2 colors x 2 repeats = 128 games (or 64 games
for quick ablation).
Note: For fair comparison, both players clear search TT each game and use their own
persistent per-game exact TT.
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

MODEL_PATH = ROOT / "ai_model.json"


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (0.0, 100.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1))


class Player:
    def __init__(self, model, name: str, mode: str, min_ply: int = 8,
                 budget: int = 20_000, depth: int = 6, tt_bits: int = 20):
        self.name = name
        self.mode = mode  # nogate | base_win | v1_win | v1_wd | v3_win | v3_wd | dfpn_win | dfpn_wd
        self.min_ply = min_ply
        self.budget = budget
        self.depth = depth
        self.backend = ai._make_numba_backend(model, 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY)
        self.buf = solvers.SolverBuffers(tt_bits=tt_bits)
        self.exact_attempts = 0
        self.exact_wins = 0
        self.exact_draws = 0
        self.exact_draw_overrides = 0
        self.exact_time_s = 0.0
        self.search_time_s = 0.0

    def reset_game(self):
        b = self.backend
        b.tt_keys.fill(0)
        b.tt_flags.fill(0)
        b.tt_values.fill(0.0)
        b.tt_moves.fill(-1)
        b.hint_keys.fill(0)
        b.hint_moves.fill(-1)
        self.buf.clear_tt()

    def _search_move_and_score(self, us: int, them: int, ep: int):
        ctrl = np.zeros(1, dtype=np.float64)
        t0 = time.perf_counter()
        move, completed = self.backend._run_kernel(us, them, ep, self.depth, ctrl)
        self.search_time_s += time.perf_counter() - t0
        cep = ai._canonical_ep(us, them, ep)
        key = int(
            ai._NB_TT_KEY(
                np.uint64(us),
                np.uint64(them),
                np.uint64(cep),
                np.int64(completed),
                np.float64(self.backend.discount),
            )
        )
        idx = key & (self.backend.tt_keys.shape[0] - 1)
        score = float(self.backend.tt_values[idx]) if int(self.backend.tt_keys[idx]) == key else 0.5
        return move, score

    def choose(self, us: int, them: int, ep: int, ply: int):
        if self.mode == "nogate" or ply < self.min_ply:
            move, _ = self._search_move_and_score(us, them, ep)
            return move

        self.exact_attempts += 1
        t0 = time.perf_counter()
        if self.mode == "base_win":
            res, _, mc = self.buf.run_baseline(us, them, ep, self.budget)
        elif self.mode in ("v1_win", "v1_wd"):
            res, _, mc = self.buf.run_v1(us, them, ep, self.budget, True, True)
        elif self.mode in ("v3_win", "v3_wd"):
            res, _, mc = self.buf.run_v3(us, them, ep, self.budget, True, True, True)
        elif self.mode == "dfpn_win":
            res, _, mc = self.buf.run_dfpn_win(us, them, ep, self.budget, True, True, 1)
        elif self.mode == "dfpn_wd":
            res, _, mc = self.buf.run_dfpn_wld(us, them, ep, self.budget, True, True, 1)
        else:
            raise ValueError(self.mode)
        self.exact_time_s += time.perf_counter() - t0

        if res == 1:
            self.exact_wins += 1
            mv = solvers.decode_move(mc)
            if mv is not None:
                moves = pr.generate_moves(us, them, ep)
                if mv in moves:
                    return mv
            # Immediate win fallback
            for m in pr.generate_moves(us, them, ep):
                if m[1] & pr.RANK_8:
                    return m

        # Search move (needed for non-win or draw-preserving check)
        move, score = self._search_move_and_score(us, them, ep)

        if res == 0 and self.mode.endswith("_wd"):
            self.exact_draws += 1
            # Draw-preserving fallback: if main search thinks it's losing (< 0.5)
            # OR unconditionally check if search's move loses!
            # Check search score < 0.5 first (cheaper, doesn't perturb winning/tied heuristics).
            if score < 0.5:
                mv = solvers.decode_move(mc)
                if mv is not None:
                    moves = pr.generate_moves(us, them, ep)
                    if mv in moves:
                        self.exact_draw_overrides += 1
                        return mv
        return move


def play_match(pA: Player, pB: Player, n_openings: int = 32):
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
        f"{pA.name:22s} vs {pB.name:18s} | "
        f"{wins}W-{draws}D-{losses}L ({100*score/n:5.1f}%, CI [{ci[0]}, {ci[1]}]) | "
        f"plies={total_plies/n:.1f} | {dt:.2f}s | "
        f"A_ex={pA.exact_wins}w/{pA.exact_draws}d(ovr={pA.exact_draw_overrides})/{pA.exact_attempts} ({pA.exact_time_s:.2f}s)"
    )
    return {
        "a": pA.name, "b": pB.name,
        "wins": wins, "draws": draws, "losses": losses,
        "n": n, "score_pct": round(100.0 * score / n, 2),
        "ci_95": list(ci),
        "mean_plies": round(total_plies / n, 2),
        "elapsed_s": round(dt, 2),
        "a_exact": {
            "attempts": pA.exact_attempts, "wins": pA.exact_wins,
            "draws": pA.exact_draws, "draw_overrides": pA.exact_draw_overrides,
            "exact_time_s": round(pA.exact_time_s, 3),
            "search_time_s": round(pA.search_time_s, 3),
        },
        "b_exact": {
            "attempts": pB.exact_attempts, "wins": pB.exact_wins,
            "draws": pB.exact_draws, "draw_overrides": pB.exact_draw_overrides,
            "exact_time_s": round(pB.exact_time_s, 3),
            "search_time_s": round(pB.search_time_s, 3),
        },
    }


def main():
    model = ai.ValueNetwork.load(MODEL_PATH)
    # Warmup
    tmp = Player(model, "w", "base_win")
    tmp.buf.run_baseline(1 << 8, 1 << 47, 0, 10)
    tmp.buf.run_v1(1 << 8, 1 << 47, 0, 10, True, True)
    tmp.buf.run_v3(1 << 8, 1 << 47, 0, 10, True, True, True)
    tmp.buf.run_dfpn_wld(1 << 8, 1 << 47, 0, 10, True, True, 1)

    matches = []
    # Also test draw-preservation with UNCONDITIONAL check (play proven draw move even if score >= 0.5? No, only if score < 0.5)
    # Compare across 64 balanced games (32 canonical openings x 2 colors)
    configs = [
        ("base_w_p8_20k", "base_win", 8, 20_000, "nogate", "nogate", 8, 0),
        ("v3_w_p8_20k", "v3_win", 8, 20_000, "base_w_p8_20k", "base_win", 8, 20_000),
        ("v3_wd_p8_20k", "v3_wd", 8, 20_000, "base_w_p8_20k", "base_win", 8, 20_000),
        ("v3_wd_p6_200k", "v3_wd", 6, 200_000, "base_w_p8_20k", "base_win", 8, 20_000),
        ("v3_wd_p5_500k", "v3_wd", 5, 500_000, "base_w_p8_20k", "base_win", 8, 20_000),
        ("v3_wd_p5_500k", "v3_wd", 5, 500_000, "nogate", "nogate", 8, 0),
        ("dfpn_w_p6_200k", "dfpn_win", 6, 200_000, "base_w_p8_20k", "base_win", 8, 20_000),
        ("dfpn_wd_p6_200k", "dfpn_wd", 6, 200_000, "base_w_p8_20k", "base_win", 8, 20_000),
        ("dfpn_wd_p5_500k", "dfpn_wd", 5, 500_000, "nogate", "nogate", 8, 0),
    ]
    for aname, amode, amin, abud, bname, bmode, bmin, bbud in configs:
        pA = Player(model, aname, amode, min_ply=amin, budget=abud)
        pB = Player(model, bname, bmode, min_ply=bmin, budget=bbud)
        matches.append(play_match(pA, pB, n_openings=32))

    # Bonus: check draw-preserving move check when search's chosen move is proven LOSING
    # (exact check on child vs score < 0.5 heuristic!) - run 64 games
    (HERE / "matches_64.json").write_text(json.dumps(matches, indent=2))
    print("Saved matches_64.json")


if __name__ == "__main__":
    main()
