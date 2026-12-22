"""Time-limited depth/NPS benchmark and balanced head-to-head match (search opt vs baseline)."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/Users/manthan/Desktop/ai-pawn-race")
OUT = ROOT / "research-findings" / "round2" / "search_opt"
os.environ["NUMBA_CACHE_DIR"] = str(OUT / "numba_cache")
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, str(ROOT))

import numpy as np
import pawnrace as pr
import ai
import train

sys.path.insert(0, str(OUT))
import bench_search as bs

assert ai._ensure_numba_play_helpers()


def wilson_ci(wins: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_timed(name, cfg, us, them, ep, time_limit, discount, W_h, b_h, W_hT, W_o, b_o, t, clear=True):
    if clear:
        bs.clear_tables(t)
    else:
        t["control"].fill(0.0)
        t["stats"].fill(0)
    control = t["control"]
    done = threading.Event()
    deadline = time.monotonic() + time_limit

    def watch():
        while not done.is_set():
            if time.monotonic() >= deadline:
                control[0] = 1.0
                return
            done.wait(0.001)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    t0 = time.perf_counter()
    try:
        if cfg is None:
            fb, tb, fl, val, comp = bs.base_choose_play(
                bs._U64(us), bs._U64(them), bs._U64(ep), np.int64(1 << 16), np.float64(discount),
                W_h, b_h, W_o, b_o,
                t["tt_keys"], t["tt_flags"], t["tt_values"], t["tt_moves"],
                t["hint_keys"], t["hint_moves"],
                control, t["moves_stack"], t["tmp_feats"], t["stats"],
            )
        else:
            fb, tb, fl, val, comp = bs.opt_choose_play(
                bs._U64(us), bs._U64(them), bs._U64(ep), np.int64(1 << 16), np.float64(discount),
                W_h, b_h, W_hT, W_o, b_o,
                t["tt_keys"], t["tt_depths"], t["tt_flags"], t["tt_values"], t["tt_moves"],
                t["leaf_keys"], t["leaf_vals"], t["hint_keys"], t["hint_moves"],
                t["killers"], t["history"],
                control, t["moves_stack"], t["tmp_feats"], t["scratch_acc"], t["stats"],
                cfg["tt_mode"], cfg["use_pvs"], cfg["use_asp"], cfg["use_kh"],
                cfg["use_passer_order"], cfg["mirror_mode"], cfg["unstop_mode"], cfg["fast_mlp"],
            )
    finally:
        done.set()
        watcher.join(timeout=0.05)
    dt = time.perf_counter() - t0
    return (int(fb), int(tb), int(fl)), float(val), int(comp), dt, t["stats"].copy()


def play_game(wg, bg, p_white, p_black, time_limit, discount, W_h, b_h, W_hT, W_o, b_o):
    """Return (white_score in {0.0, 0.5, 1.0}, plies, w_depths, b_depths, w_nodes, b_nodes)."""
    bs.clear_tables(p_white[2])
    bs.clear_tables(p_black[2])
    us, them, ep = pr.initial_position(wg, bg)
    turn_white = True
    w_depths = []
    b_depths = []
    w_nodes = 0
    b_nodes = 0
    for ply in range(128):
        if us == 0 or not pr.has_legal_move(us, them, ep):
            return 0.5, ply, w_depths, b_depths, w_nodes, b_nodes
        name, cfg, tables = p_white if turn_white else p_black
        m, val, comp, dt, st = run_timed(
            name, cfg, us, them, ep, time_limit, discount, W_h, b_h, W_hT, W_o, b_o, tables, clear=False
        )
        if turn_white:
            w_depths.append(comp)
            w_nodes += int(st[0])
        else:
            b_depths.append(comp)
            b_nodes += int(st[0])
        if m[1] & pr.RANK_8:
            return (1.0 if turn_white else 0.0), ply + 1, w_depths, b_depths, w_nodes, b_nodes
        us, them, ep = pr.make_child(us, them, ep, m)
        turn_white = not turn_white
    return 0.5, 128, w_depths, b_depths, w_nodes, b_nodes


def main():
    model = ai.ValueNetwork.load(ROOT / "ai_model.json")
    positions = json.loads((OUT / "suite_48.json").read_text())
    W_h = np.asarray(model.hidden_weights, dtype=np.float64)
    b_h = np.asarray(model.hidden_bias, dtype=np.float64)
    W_hT = np.ascontiguousarray(W_h.T)
    W_o = np.asarray(model.output_weights, dtype=np.float64)
    b_o = float(model.output_bias)

    t_base = bs.make_tables()
    t_opt = bs.make_tables()

    # Exact-search-only candidate vs full combo (including sound unstoppable + fast MLP)
    # Plus pure search (same MLP as baseline!) to isolate pure search strength gain
    cfg_search_exact = dict(tt_mode=3, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=1, unstop_mode=0, fast_mlp=False)
    cfg_search_unstop = dict(tt_mode=3, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=1, unstop_mode=2, fast_mlp=False)
    cfg_full = dict(tt_mode=3, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=1, unstop_mode=2, fast_mlp=True)
    cfg_full_noshort = dict(tt_mode=3, use_pvs=True, use_asp=True, use_kh=True, use_passer_order=False, mirror_mode=1, unstop_mode=0, fast_mlp=True)

    # Read command-line flag for optional config selection if passed
    candidates = [
        ("baseline", None),
        ("search_only", cfg_search_exact),
        ("search_unstop", cfg_search_unstop),
        ("search_fmlp", cfg_full_noshort),
        ("full_combo", cfg_full),
    ]

    # Warmup
    p0 = positions[0]
    for name, cfg in candidates:
        run_timed(name, cfg, p0["us"], p0["them"], p0["ep"], 0.02, 0.98, W_h, b_h, W_hT, W_o, b_o, t_opt)
    print("Warmup done.")

    # 1. Time-limited benchmarks (0.10s and 0.25s on 24 positions for speed)
    timed_pos = positions[0::2][:24]  # 6 per bucket
    timed_results = {}
    for budget in (0.10, 0.25):
        print(f"\n=== TIME-LIMITED BENCHMARK: {budget:.2f}s/move ({len(timed_pos)} positions, discount=0.98) ===")
        print(f"{'Variant':16s} {'MeanD':>6s} {'MedD':>5s} {'Min':>4s} {'Max':>4s} {'MeanNodes':>11s} {'MNPS':>6s} {'EBF':>6s}")
        timed_results[str(budget)] = {}
        for name, cfg in candidates:
            depths = []
            tot_nodes = 0
            tot_dt = 0.0
            ebfs = []
            for p in timed_pos:
                _, _, comp, dt, st = run_timed(name, cfg, p["us"], p["them"], p["ep"], budget, 0.98, W_h, b_h, W_hT, W_o, b_o, t_opt)
                depths.append(comp)
                n = int(st[0])
                tot_nodes += n
                tot_dt += dt
                if comp > 0 and n > 0:
                    ebfs.append(n ** (1.0 / comp))
            ds = sorted(depths)
            mean_d = sum(depths) / len(depths)
            med_d = ds[len(ds) // 2]
            mnps = (tot_nodes / tot_dt) / 1e6
            mean_ebf = sum(ebfs) / len(ebfs) if ebfs else 0.0
            print(f"{name:16s} {mean_d:6.2f} {med_d:5d} {ds[0]:4d} {ds[-1]:4d} {tot_nodes/len(depths):11,.0f} {mnps:5.2f} {mean_ebf:6.2f}")
            timed_results[str(budget)][name] = {
                "mean_depth": mean_d, "med_depth": med_d, "min_depth": ds[0], "max_depth": ds[-1],
                "mean_nodes": tot_nodes / len(depths), "mnps": mnps, "mean_ebf": mean_ebf,
            }

    # 2. Balanced head-to-head matches (32 canonical openings x both colors = 64 games)
    h2h_results = {}
    matchups = [
        ("search_unstop_vs_base_0.05s", "search_unstop", cfg_search_unstop, 0.05),
        ("full_combo_vs_base_0.05s", "full_combo", cfg_full, 0.05),
    ]
    for label, cand_name, cand_cfg, budget in matchups:
        print(f"\n=== HEAD-TO-HEAD: {cand_name} vs baseline ({len(ai.CANONICAL_GAP_PAIRS)*2} games, {budget:.2f}s/move, disc=0.98) ===")
        wins = draws = losses = 0
        cand_depths = []
        base_depths = []
        cand_nodes = base_nodes = 0
        t0 = time.perf_counter()
        for wg, bg in ai.CANONICAL_GAP_PAIRS:
            # Game 1: cand as White
            ws, plies, wd, bd, wn, bn = play_game(
                wg, bg, (cand_name, cand_cfg, t_opt), ("baseline", None, t_base),
                budget, 0.98, W_h, b_h, W_hT, W_o, b_o,
            )
            if ws == 1.0:
                wins += 1
            elif ws == 0.5:
                draws += 1
            else:
                losses += 1
            cand_depths.extend(wd)
            base_depths.extend(bd)
            cand_nodes += wn
            base_nodes += bn
            # Game 2: cand as Black
            ws, plies, wd, bd, wn, bn = play_game(
                wg, bg, ("baseline", None, t_base), (cand_name, cand_cfg, t_opt),
                budget, 0.98, W_h, b_h, W_hT, W_o, b_o,
            )
            if ws == 0.0:
                wins += 1
            elif ws == 0.5:
                draws += 1
            else:
                losses += 1
            base_depths.extend(wd)
            cand_depths.extend(bd)
            base_nodes += wn
            cand_nodes += bn
        dt = time.perf_counter() - t0
        n = wins + draws + losses
        score = wins + 0.5 * draws
        pct = score / n
        lo, hi = wilson_ci(score, n)
        elo = 0.0 if pct in (0.0, 1.0) else -400.0 * math.log10(1.0 / pct - 1.0)
        c_md = sum(cand_depths) / max(1, len(cand_depths))
        b_md = sum(base_depths) / max(1, len(base_depths))
        print(f"  Result: +{wins} ={draws} -{losses}  score={score:.1f}/{n} ({pct*100:.1f}%)  95% CI=[{lo*100:.1f}%, {hi*100:.1f}%]  Elo={elo:+.0f}")
        print(f"  Avg depth: {cand_name}={c_md:.2f}  baseline={b_md:.2f}  (diff={c_md - b_md:+.2f} plies)  elapsed={dt:.1f}s")
        print(f"  Total nodes: {cand_name}={cand_nodes:,}  baseline={base_nodes:,}")
        h2h_results[label] = {
            "wins": wins, "draws": draws, "losses": losses, "games": n,
            "score_pct": pct * 100.0, "ci95_low": lo * 100.0, "ci95_high": hi * 100.0,
            "elo": elo, "cand_mean_depth": c_md, "base_mean_depth": b_md,
            "cand_nodes": cand_nodes, "base_nodes": base_nodes, "elapsed_s": dt,
        }

    out_data = {"timed": timed_results, "h2h": h2h_results}
    (OUT / "time_and_h2h.json").write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved {OUT / 'time_and_h2h.json'}")


if __name__ == "__main__":
    main()
