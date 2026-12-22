"""Time saving from stopping iterative deepening at the sound remaining-play
upper bound (remaining_bound = sum of rank distances to promotion)."""
from __future__ import annotations
import os
os.environ.setdefault("NUMBA_NUM_THREADS","1")
import json, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; SNAP=HERE/"snapshot"
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(SNAP))
import ai, pawnrace as pr, exact_lib as ex, probe_lib as pl

def reset_be(be):
    be.tt_keys.fill(0); be.tt_flags.fill(0); be.tt_values.fill(0.0); be.tt_moves.fill(-1)
    be.hint_keys.fill(0); be.hint_moves.fill(-1)

def play(model, wf, bf, aw, tl, cap_mode):
    be=[ai.NumbaPlayBackend(model,discount=0.98) for _ in range(2)]
    for b in be: reset_be(b)
    wf_i,bf_i=wf[0],bf[0]; turn_white=True; side=0; moves=0; cap_hits=0; t0=time.perf_counter()
    # use wf[0],bf[0] single game
    us=pr.RANK_2 & ~(1 << (8+wf_i)); them=pr.RANK_7 & ~(1 << (48+bf_i)); ep=0
    while moves<200:
        if not pr.has_legal_move(us,them,ep): break
        if us.bit_count()+them.bit_count() <= 4:
            mv=ai._choose_exact_endgame_move(us,them,ep,pr.generate_moves(us,them,ep),rng=None)
        else:
            md = ex.remaining_bound(us,them) if cap_mode else None
            before=be[side].last_completed_depth
            mv=be[side].choose_move(us,them,ep,max_depth=md,time_limit=tl,stop_event=None)
            if cap_mode and be[side].last_completed_depth >= md:
                cap_hits += 1
                # choose_move may have stopped due max_depth; will know by wall time too
        moves+=1
        if mv[1] & pr.RANK_8: break
        us,them,ep=pr.make_child(us,them,ep,mv)
        if not pr.has_legal_move(us,them,ep): break
        turn_white=not turn_white; side=1-side
    return moves, time.perf_counter()-t0

def main():
    model=ai.ValueNetwork.load(SNAP/"ai_model.json")
    # warm
    play(model,[0],[0],[1],0.05,True)
    # same 8 games as exp4_timing: _openings(8)
    import eval_shipped_snap as es, numpy as np
    wf,bf,aw=es._openings(8)
    res={}
    for name,cap in [("unbounded",False),("cap_bound",True)]:
        t0=time.perf_counter(); tot_moves=0; per=[]
        for g in range(8):
            m,dt=play(model,[int(wf[g])],[int(bf[g])],[int(aw[g])],0.25,cap)
            tot_moves+=m; per.append(dt/ m if m else 0)
        wall=time.perf_counter()-t0
        res[name]={"seconds":wall,"s_per_game":wall/8,"moves":tot_moves,"per_move_ms":1000*wall/tot_moves}
        print(name,res[name],flush=True)
    (HERE/"results"/"exp4_depth_cap.json").write_text(json.dumps(res,indent=2))
if __name__=="__main__": main()
