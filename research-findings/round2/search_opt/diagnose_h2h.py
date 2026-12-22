"""Diagnose why pure_opt had avg depth 27.22 vs baseline 27.56 while full_combo had 29.78."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path("/Users/manthan/Desktop/ai-pawn-race")
OUT = ROOT / "research-findings" / "round2" / "search_opt"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

import numpy as np
import pawnrace as pr
import ai
import final_eval as fe

assert ai._ensure_numba_play_helpers()


def main():
    model = ai.ValueNetwork.load(ROOT / "ai_model.json")
    positions = json.loads((OUT / "suite_48.json").read_text())
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_hT = np.ascontiguousarray(W_h.T)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)
    t = fe.make_final_tables()

    cfgs = [
        ("baseline",   None),
        ("pure_opt",   dict(tt_ge=True, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=False, fast_mlp=False)),
        ("opt_unstop", dict(tt_ge=True, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=True,  fast_mlp=False)),
        ("full_exact", dict(tt_ge=True, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=False, fast_mlp=True)),
        ("full_combo", dict(tt_ge=True, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=True,  fast_mlp=True)),
    ]

    # Warmup
    p0 = positions[0]
    for _, c in cfgs:
        fe.run_timed(c, p0["us"], p0["them"], p0["ep"], None, 0.98, W_h, b_h, W_hT, W_o, b_o, t, max_depth=3)

    # Check per-bucket depths at 0.10s/move across ALL 48 positions!
    print("=== PER-BUCKET COMPLETED DEPTH AT 0.10s/move (all 48 pos, disc=0.98) ===")
    buckets = ["opening", "early_mid", "midgame", "endgame"]
    print(f"{'Variant':12s} | {'opening':>10s} | {'early_mid':>10s} | {'midgame':>10s} | {'endgame':>10s} | {'overall':>8s}")
    for name, cfg in cfgs:
        bdata = {b: [] for b in buckets}
        for p in positions:
            _, _, comp, dt, st = fe.run_timed(cfg, p["us"], p["them"], p["ep"], 0.10, 0.98, W_h, b_h, W_hT, W_o, b_o, t)
            bdata[p["bucket"]].append(comp)
        row = f"{name:12s}"
        all_d = []
        for b in buckets:
            ds = bdata[b]
            all_d.extend(ds)
            row += f" | {sum(ds)/len(ds):5.2f} ({min(ds):2d})"
        row += f" | {sum(all_d)/len(all_d):6.2f}"
        print(row)

    # Check history array min/max/overflow on a deep opening search!
    t_hist = fe.make_final_tables()
    p = positions[0]
    fe.run_timed(cfgs[1][1], p["us"], p["them"], p["ep"], 0.25, 0.98, W_h, b_h, W_hT, W_o, b_o, t_hist)
    print(f"\nhistory stats after 0.25s opening: min={t_hist['history'].min()}, max={t_hist['history'].max()}, nonzero={(t_hist['history']!=0).sum()}")

    # Check soundness of pure_opt vs baseline on 10 endgames at d=6..10
    print("\n=== ENDGAME VALUE COMPARISON (pure_opt vs baseline, 12 endgame pos, d=8) ===")
    for i, p in enumerate([x for x in positions if x["bucket"] == "endgame"]):
        m1, v1, c1, _, st1 = fe.run_timed(None, p["us"], p["them"], p["ep"], None, 0.98, W_h, b_h, W_hT, W_o, b_o, t, max_depth=8)
        m2, v2, c2, _, st2 = fe.run_timed(cfgs[1][1], p["us"], p["them"], p["ep"], None, 0.98, W_h, b_h, W_hT, W_o, b_o, t, max_depth=8)
        m3, v3, c3, _, st3 = fe.run_timed(cfgs[2][1], p["us"], p["them"], p["ep"], None, 0.98, W_h, b_h, W_hT, W_o, b_o, t, max_depth=8)
        if abs(v1 - v2) > 1e-6 or abs(v1 - v3) > 1e-6 or i < 5:
            print(f"  eg{i:2d}: base={v1:.5f}({int(st1[0]):6d}) pure={v2:.5f}({int(st2[0]):6d}) unstop={v3:.5f}({int(st3[0]):6d}) m_eq={m1==m2}/{m1==m3}")

    # Check what happens with history RIGHT SHIFT on negative int32 vs unsigned!
    # And check actual game depth distribution: pure_opt vs full_combo vs baseline (16 games, 0.05s)
    print("\n=== DIAGNOSTIC 64-GAME MATCH: opt_unstop vs baseline (0.05s) + pure_opt vs baseline (no tt_ge) ===")
    for label, cfg in [
        ("pure_opt_exact_tt (tt_ge=False)", dict(tt_ge=False, use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=False, fast_mlp=False)),
        ("opt_unstop (tt_ge=True)",         dict(tt_ge=True,  use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=True,  fast_mlp=False)),
        ("full_combo_100ms_32g",            dict(tt_ge=True,  use_pvs=True, use_hm=True, asp_delta=0.06, use_unstop=True,  fast_mlp=True)),
    ]:
        t1 = fe.make_final_tables()
        t2 = fe.make_final_tables()
        pairs = ai.CANONICAL_GAP_PAIRS[:16] if "32g" in label else ai.CANONICAL_GAP_PAIRS
        budget = 0.10 if "100ms" in label else 0.05
        wins = draws = losses = 0
        c_depths, b_depths = [], []
        c_early, b_early = [], []
        c_late, b_late = [], []
        for wg, bg in pairs:
            for cand_white in (True, False):
                pw = (label, cfg, t1) if cand_white else ("base", None, t2)
                pb = ("base", None, t2) if cand_white else (label, cfg, t1)
                ws, plies, wd, bd, wn, bn = fe.play_game(wg, bg, pw, pb, budget, 0.98, W_h, b_h, W_hT, W_o, b_o)
                cd = wd if cand_white else bd
                bd_ = bd if cand_white else wd
                c_depths.extend(cd); b_depths.extend(bd_)
                c_early.extend(cd[:6]); b_early.extend(bd_[:6])
                c_late.extend(cd[10:]); b_late.extend(bd_[10:])
                cs = ws if cand_white else (1.0 - ws)
                if cs == 1.0: wins += 1
                elif cs == 0.5: draws += 1
                else: losses += 1
        n = wins + draws + losses
        pct = (wins + 0.5 * draws) / n
        lo, hi = fe.wilson_ci(wins + 0.5 * draws, n)
        elo = 0.0 if pct in (0.0, 1.0) else -400.0 * math.log10(1.0 / pct - 1.0)
        print(f"  {label:32s}: +{wins:2d} ={draws:2d} -{losses:2d} ({pct*100:5.1f}%, CI [{lo*100:.1f},{hi*100:.1f}]%, Elo={elo:+.0f})")
        print(f"    depth all={sum(c_depths)/len(c_depths):.2f} vs {sum(b_depths)/len(b_depths):.2f} | early={sum(c_early)/len(c_early):.2f} vs {sum(b_early)/len(b_early):.2f} | late={sum(c_late)/len(c_late):.2f} vs {sum(b_late)/len(b_late):.2f}")


if __name__ == "__main__":
    main()
