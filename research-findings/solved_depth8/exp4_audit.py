"""Audit: how often does fixed-depth-6 shipped play make a losing move from an
exactly-solved winning position? Also reports per-side stats.

Baseline move selection = eval_shipped fixed depth 6 (discount 0.98, exact
endgame <=4). Audit exact solver attempts W/L on positions at ply >= min_ply
with budget `ex_budget` using a persistent per-game TT; when the side to move
is exactly winning, the resulting baseline move is checked by exact-solving
the child with `child_budget`.
"""
from __future__ import annotations
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshot"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(SNAP))
import ai, pawnrace as pr, train, exact_lib as ex, eval_shipped_snap as es

_U64 = np.uint64; _U64_0 = _U64(0); _RANK_8 = _U64(pr.RANK_8)

def _reset_tt(tt):
    tt[0].fill(0); tt[1].fill(0); tt[2].fill(0.0); tt[3].fill(-1)

def _play_chunk(args):
    model_path, depth, n_games, game_indices, ex_budget, min_ply, child_budget = args
    is2l, m = es._load(Path(model_path))
    wf_all, bf_all, aw_all = es._openings(n_games)
    discount = 0.98
    tt = train._alloc_tt_pool(1, es._TT_SIZE)
    stack_depth = depth + 3
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    tmp_feats = np.empty(ai.FEATURE_DIM, dtype=np.float64)
    scratch_h1 = np.empty(int(m["W_h"].shape[0]), dtype=np.float64)
    ex_tt = ex.alloc_exact_tt(1 << 20)
    stats = {
        "games": 0, "moves": 0, "exact_attempts": 0, "exact_solved": 0,
        "winning_positions": 0, "losing_positions": 0,
        "win_move_checks_solved": 0, "win_move_kept": 0,
        "win_move_blundered": 0, "win_move_unresolved": 0,
    }
    t0 = time.monotonic()
    for g in game_indices:
        _reset_tt(tt); ex_tt[4].fill(0)
        us = _U64(pr.RANK_2) & ~(_U64(1) << _U64(8 + int(wf_all[g])))
        them = _U64(pr.RANK_7) & ~(_U64(1) << _U64(48 + int(bf_all[g])))
        ep = _U64_0; turn_white = True
        for ply in range(200):
            if not pr.has_legal_move(int(us), int(them), int(ep)):
                break
            is_a_turn = turn_white == (aw_all[g] == 1)
            state = (int(us), int(them), int(ep))
            pawns = state[0].bit_count() + state[1].bit_count()
            resolved_root = False
            res = -1
            if depth > 1 and pawns <= ai.EXACT_ENDGAME_MAX_PAWNS:
                ordered = ai._gen_ordered(*state)
                chosen = ai._choose_exact_endgame_move(*state, ordered, rng=None)
                resolved_root = True
            else:
                if ply >= min_ply:
                    stats["exact_attempts"] += 1
                    res, used, mv = ex.exact_win_with_move(state, tt=ex_tt, node_budget=ex_budget)
                    if res >= 0:
                        stats["exact_solved"] += 1
                        if res == 1: stats["winning_positions"] += 1
                        else: stats["losing_positions"] += 1
                fb, tb, fl, _ok = es._choose_move_shipped_nb(
                    us, them, ep, depth, discount, is2l,
                    m["W_h"], m["b_h"], m["W_h2"], m["b_h2"],
                    m["W_o"], float(m["b_o"]),
                    tt[0][0], tt[1][0], tt[2][0], tt[3][0],
                    moves_stack, tmp_feats, scratch_h1,
                )
                chosen = (int(fb), int(tb), int(fl))
            stats["moves"] += 1
            fb, tb, fl = chosen
            if res == 1:
                # Check whether chosen move keeps the win (child should be losing)
                child = pr.make_child(*state, chosen)
                r_child, u_child = ex.exact_win(child, tt=ex_tt, node_budget=child_budget)
                if r_child < 0:
                    stats["win_move_unresolved"] += 1
                elif r_child == 1:
                    stats["win_move_blundered"] += 1
                else:
                    stats["win_move_kept"] += 1
                if r_child >= 0:
                    stats["win_move_checks_solved"] += 1
            fb = _U64(fb); tb = _U64(tb); fl = _U64(fl)
            if tb & _RANK_8:
                break
            new_us, new_them, new_ep = train._apply_move_nb(us, them, ep, fb, tb, fl)
            us = _U64(new_us); them = _U64(new_them); ep = _U64(new_ep)
            if not train._has_legal_move_nb(us, them, ep):
                break
            turn_white = not turn_white
        stats["games"] += 1
    stats["seconds"] = time.monotonic() - t0
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--ex-budget", type=int, default=20000)
    ap.add_argument("--child-budget", type=int, default=50000)
    ap.add_argument("--min-ply", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", type=str, default=str(SNAP / "ai_model.json"))
    ap.add_argument("--out", type=Path, default=HERE / "results" / "exp4_audit_d6")
    args = ap.parse_args()
    idx = list(range(args.games))
    cs = 8
    chunks = [idx[i:i+cs] for i in range(0,len(idx),cs)]
    tasks = [(args.model, args.depth, args.games, c, args.ex_budget, args.min_ply, args.child_budget) for c in chunks]
    totals = {}
    t0=time.monotonic()
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks))) as pool:
        for st in pool.map(_play_chunk, tasks):
            for k,v in st.items():
                if k=="seconds": continue
                totals[k]=totals.get(k,0)+v
    wall=time.monotonic()-t0
    res={"args":vars(args)|{"out":str(args.out)},"wall_seconds":wall,"totals":totals}
    ck=totals["win_move_checks_solved"]
    res["win_move_blunder_frac"]= totals["win_move_blundered"]/ck if ck else None
    res["win_move_kept_frac"]= totals["win_move_kept"]/ck if ck else None
    args.out.with_suffix(".json").write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps(res,indent=2))

if __name__=="__main__": main()
