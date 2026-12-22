"""Steady-state timing for fixed-depth-6 and time-limited solved-aware play.

Fixed depth 6 (shipped evaluation settings) measures exact-solver gate
overhead vs baseline after warm compilation. Time-limited mode uses
ai.NumbaPlayBackend at 0.25 s/move and reports total game time with and without
the exact gate (win-only and both-sides modes).
"""
from __future__ import annotations
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SNAP))
import ai, pawnrace as pr, train, exact_lib as ex, eval_shipped_snap as es, probe_lib as pl

MODEL = str(SNAP / "ai_model.json")
_U64 = np.uint64; _U64_0 = _U64(0); _RANK_8 = _U64(pr.RANK_8)

def _reset_tt(tt):
    tt[0].fill(0); tt[1].fill(0); tt[2].fill(0.0); tt[3].fill(-1)

def _reset_backend(be):
    be.tt_keys.fill(0); be.tt_flags.fill(0); be.tt_values.fill(0.0); be.tt_moves.fill(-1)
    be.hint_keys.fill(0); be.hint_moves.fill(-1)

def play_fixed(model, is2l, wi, bi, aw, depth, budget, min_ply, use_losing,
               tt, ex_tt, moves_stack, tmp_feats, scratch_h1, stats):
    _reset_tt(tt); ex_tt[4].fill(0)
    us = _U64(pr.RANK_2) & ~(_U64(1) << _U64(8 + wi))
    them = _U64(pr.RANK_7) & ~(_U64(1) << _U64(48 + bi))
    ep = _U64_0; tw = True
    for ply in range(200):
        if not pr.has_legal_move(int(us), int(them), int(ep)):
            break
        state = (int(us), int(them), int(ep))
        pawns = state[0].bit_count() + state[1].bit_count()
        chosen = None
        if depth > 1 and pawns <= ai.EXACT_ENDGAME_MAX_PAWNS:
            ordered = ai._gen_ordered(*state)
            chosen = ai._choose_exact_endgame_move(*state, ordered, rng=None)
        else:
            if budget > 0 and ply >= min_ply and (use_losing or True):
                stats["attempts"] += 1
                t0 = time.perf_counter()
                res, used, mv = ex.exact_win_with_move(state, tt=ex_tt, node_budget=budget)
                stats["exact_s"] += time.perf_counter() - t0
                if res >= 0:
                    stats["solved"] += 1
                    if mv is not None and (res == 1 or use_losing):
                        chosen = mv
                        if res == 1: stats["win_moves"] += 1
                        else: stats["loss_moves"] += 1
            if chosen is None:
                fb, tb, fl, _ = es._choose_move_shipped_nb(
                    us, them, ep, depth, 0.98, is2l,
                    model["W_h"], model["b_h"], model["W_h2"], model["b_h2"],
                    model["W_o"], float(model["b_o"]),
                    tt[0][0], tt[1][0], tt[2][0], tt[3][0],
                    moves_stack, tmp_feats, scratch_h1,
                )
                chosen = (int(fb), int(tb), int(fl))
        stats["moves"] += 1
        fb, tb, fl = chosen
        fb = _U64(fb); tb = _U64(tb); fl = _U64(fl)
        if tb & _RANK_8: break
        nus, nth, nep = train._apply_move_nb(us, them, ep, fb, tb, fl)
        us = _U64(nus); them = _U64(nth); ep = _U64(nep)
        if not train._has_legal_move_nb(us, them, ep): break
        tw = not tw

def play_tl(model, backends, wi, bi, budget, min_ply, use_losing, ex_tt, time_limit, stats):
    for be in backends:
        _reset_backend(be)
    ex_tt[4].fill(0)
    us = pr.RANK_2 & ~(1 << (8 + wi))
    them = pr.RANK_7 & ~(1 << (48 + bi))
    ep = 0; tw = True; side = 0
    for ply in range(200):
        if not pr.has_legal_move(us, them, ep): break
        state = (us, them, ep)
        pawns = us.bit_count() + them.bit_count()
        chosen = None
        if pawns <= ai.EXACT_ENDGAME_MAX_PAWNS:
            chosen = ai._choose_exact_endgame_move(us, them, ep, pr.generate_moves(us, them, ep), rng=None)
        else:
            if budget > 0 and ply >= min_ply:
                stats["attempts"] += 1
                t0 = time.perf_counter()
                res, used, mv = ex.exact_win_with_move(state, tt=ex_tt, node_budget=budget)
                stats["exact_s"] += time.perf_counter() - t0
                if res >= 0:
                    stats["solved"] += 1
                    if mv is not None and (res == 1 or use_losing):
                        chosen = mv
                        if res == 1: stats["win_moves"] += 1
                        else: stats["loss_moves"] += 1
            if chosen is None:
                be = backends[side]
                t0 = time.perf_counter()
                chosen = be.choose_move(us, them, ep, max_depth=None, time_limit=time_limit, stop_event=None)
                stats["search_s"] += time.perf_counter() - t0
        stats["moves"] += 1
        fb, tb, fl = chosen
        if tb & pr.RANK_8: break
        us, them, ep = pr.make_child(us, them, ep, chosen)
        if not pr.has_legal_move(us, them, ep): break
        tw = not tw; side = 1 - side

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results" / "exp4_timing")
    args = ap.parse_args()
    is2l, model = es._load(Path(MODEL))
    lm = pl.LoadedModel(MODEL)
    # warm everything
    ex.exact_win(pr.initial_position("a", "a"), node_budget=100)
    ex.exact_win_with_move(pr.initial_position("a", "a"), node_budget=100)
    tt = train._alloc_tt_pool(1, es._TT_SIZE)
    moves_stack = np.empty((9, 64, 3), dtype=np.uint64)
    tmp_feats = np.empty(77, dtype=np.float64)
    scratch_h1 = np.empty(32, dtype=np.float64)
    ex_tt = ex.alloc_exact_tt(1 << 20)
    st = {"moves": 0, "attempts": 0, "solved": 0, "win_moves": 0, "loss_moves": 0,
          "exact_s": 0.0, "search_s": 0.0}
    # warm compile of fixed kernel
    st_w = dict(st)
    play_fixed(model, is2l, 0, 0, 1, 6, 0, 8, False, tt, ex_tt, moves_stack, tmp_feats, scratch_h1, st_w)
    wf, bf, aw = es._openings(16)
    results = {"fixed_d6": {}}
    for name, budget, min_ply, use_losing in [
        ("baseline", 0, 8, False),
        ("win_only_b20k", 20000, 8, False),
        ("both_b20k", 20000, 8, True),
    ]:
        s = {"moves": 0, "attempts": 0, "solved": 0, "win_moves": 0, "loss_moves": 0,
             "exact_s": 0.0, "search_s": 0.0}
        t0 = time.perf_counter()
        for g in range(16):
            play_fixed(model, is2l, int(wf[g]), int(bf[g]), int(aw[g]), 6,
                       budget, min_ply, use_losing, tt, ex_tt,
                       moves_stack, tmp_feats, scratch_h1, s)
        dt = time.perf_counter() - t0
        s["total_s"] = dt
        s["s_per_game"] = dt / 16
        results["fixed_d6"][name] = s
        print(name, s, flush=True)
    # time-limited at 0.25 s/move, 8 games (openings 0..7 -> 4 canonical pairs x colors)
    tl_model = ai.ValueNetwork.load(MODEL)
    be = [ai.NumbaPlayBackend(tl_model, discount=0.98), ai.NumbaPlayBackend(tl_model, discount=0.98)]
    wf8, bf8, aw8 = es._openings(8)
    results["timelimit_025"] = {}
    for name, budget, min_ply, use_losing in [
        ("baseline", 0, 8, False),
        ("win_only_b20k", 20000, 8, False),
        ("both_b20k", 20000, 8, True),
    ]:
        s = {"moves": 0, "attempts": 0, "solved": 0, "win_moves": 0, "loss_moves": 0,
             "exact_s": 0.0, "search_s": 0.0}
        t0 = time.perf_counter()
        for g in range(8):
            play_tl(tl_model, be, int(wf8[g]), int(bf8[g]), budget, min_ply, use_losing,
                    ex_tt, 0.25, s)
        dt = time.perf_counter() - t0
        s["total_s"] = dt
        s["s_per_game"] = dt / 8
        results["timelimit_025"][name] = s
        print("tl", name, s, flush=True)
    args.out.with_suffix(".json").write_text(json.dumps(results, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
