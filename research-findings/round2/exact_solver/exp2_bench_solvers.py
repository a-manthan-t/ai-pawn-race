"""Step 2, 3 & 5a: Benchmark exact solver variants on saved audit positions.

Compares:
- baseline: ai._NB_EXACT_WIN (recursive, uncached, collision-hint bug)
- v1_clean: iterative, cache=True, clean TT collision handling
- v1_mirror: v1_clean + horizontal mirror canonicalization
- v1_unstop: v1_mirror + stalemate-safe unstoppable passer cutoff
- v3_2bucket: v1_unstop + 2-bucket work-preferred TT
- v3_all: v3_2bucket + killer/history/passed-pawn/race move ordering
- dfpn_win: iterative 1+eps DF-PN (win-only proof, mirror + unstop + 2-bucket)
- dfpn_wld: iterative 1+eps DF-PN (full 3-valued W/L/D proof)

Also measures cold compile vs cached reload time in fresh subprocesses.
"""

from __future__ import annotations

import json
import os
import subprocess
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

import solvers


def measure_compile_and_reload():
    """Measure fresh-process load+warmup times for baseline vs iterative cached."""
    env = dict(os.environ)
    env["NUMBA_CACHE_DIR"] = str(CACHE_DIR)
    env["NUMBA_NUM_THREADS"] = "2"

    code_base = (
        "import time, numpy as np, ai; ai._ensure_numba_play_helpers(); "
        "t=time.monotonic(); "
        "z=np.zeros(1,dtype=np.uint64); zf=np.zeros(1,dtype=np.int8); "
        "nm=np.full(1,-1,dtype=np.int32); c=np.array([10],dtype=np.int64); "
        "ctrl=np.zeros(1,dtype=np.float64); "
        "ai._NB_EXACT_WIN(np.uint64(1<<8),np.uint64(1<<47),np.uint64(0),z,z,z,z,zf,nm,c,True,ctrl); "
        "print(f'{time.monotonic()-t:.4f}')"
    )
    code_iter = (
        "import time, sys; sys.path.insert(0, %r); import solvers; "
        "b=solvers.SolverBuffers(10); "
        "t=time.monotonic(); "
        "b.run_v1(1<<8, 1<<47, 0, 10, True, True); "
        "print(f'{time.monotonic()-t:.4f}')" % str(HERE)
    )
    code_v3 = (
        "import time, sys; sys.path.insert(0, %r); import solvers; "
        "b=solvers.SolverBuffers(10); "
        "t=time.monotonic(); "
        "b.run_v3(1<<8, 1<<47, 0, 10, True, True, True); "
        "print(f'{time.monotonic()-t:.4f}')" % str(HERE)
    )
    code_dfpn = (
        "import time, sys; sys.path.insert(0, %r); import solvers; "
        "b=solvers.SolverBuffers(10); "
        "t=time.monotonic(); "
        "b.run_dfpn_wld(1<<8, 1<<47, 0, 10, True, True, 1); "
        "print(f'{time.monotonic()-t:.4f}')" % str(HERE)
    )

    out = {}
    for name, cmd in [
        ("baseline_uncached", code_base),
        ("v1_iter_cached", code_iter),
        ("v3_iter_cached", code_v3),
        ("dfpn_iter_cached", code_dfpn),
    ]:
        p = subprocess.run(
            [sys.executable, "-c", cmd],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=True
        )
        out[name] = round(float(p.stdout.strip().splitlines()[-1]), 4)
        print(f"Fresh-process warmup {name}: {out[name]:.4f}s")
    return out


def bench_variant(name, fn, positions_by_ply, time_budgets_ms=(20, 50, 200),
                  max_node_budget=10_000_000, tt_bits=20):
    """Benchmark one solver variant across plies 5..10.

    Measures nodes/sec using actual wall-clock per call up to a generous cap,
    and computes solve rates at fixed time budgets (20ms, 50ms, 200ms) by
    calibrating nodes/sec AND measuring direct wall time per position!
    """
    buf = solvers.SolverBuffers(tt_bits=tt_bits)
    # Warmup
    buf.clear_tt()
    fn(buf, 1 << 8, 1 << 47, 0, 100)

    total_nodes = 0
    total_time = 0.0
    per_ply = {}

    for ply in sorted(positions_by_ply.keys()):
        rows = positions_by_ply[ply]
        times_ms = []
        nodes_list = []
        solved_flags = []
        # For each position run with max_node_budget capped so 200ms time limit is exceeded cleanly
        # Actually, estimate cap from current nps after first ply (or use 1.5M nodes for ~200ms-500ms)
        # First calibrate using 500k cap so each variant stays fast (~15-30s total per variant)
        cap = 500_000 if ply <= 6 else 1_000_000
        ply_nodes = 0
        ply_time = 0.0
        for us, them, ep in rows:
            buf.clear_tt()
            t0 = time.perf_counter()
            res, nodes, _ = fn(buf, us, them, ep, cap)
            dt = time.perf_counter() - t0
            ply_nodes += nodes
            ply_time += dt
            if res != -2:
                times_ms.append(dt * 1000.0)
                nodes_list.append(nodes)
                solved_flags.append(True)
            else:
                times_ms.append(1e9)
                nodes_list.append(nodes)
                solved_flags.append(False)
        total_nodes += ply_nodes
        total_time += ply_time
        n = len(rows)
        nps = ply_nodes / max(ply_time, 1e-9)
        solved_at_ms = {
            str(tb): round(100.0 * sum(1 for tm in times_ms if tm <= tb) / n, 1)
            for tb in time_budgets_ms
        }
        solved_at_nodes = {
            str(nb): round(100.0 * sum(1 for ok, nd in zip(solved_flags, nodes_list) if ok and nd <= nb) / n, 1)
            for nb in (20_000, 100_000, 500_000)
        }
        solved_nodes = sorted(nd for ok, nd in zip(solved_flags, nodes_list) if ok)
        med_nodes = int(solved_nodes[len(solved_nodes) // 2]) if solved_nodes else -1
        per_ply[str(ply)] = {
            "n": n,
            "solved_cap_pct": round(100.0 * sum(solved_flags) / n, 1),
            "solved_at_ms": solved_at_ms,
            "solved_at_nodes": solved_at_nodes,
            "median_solved_nodes": med_nodes,
            "ply_nps": round(nps, 0),
        }

    overall_nps = total_nodes / max(total_time, 1e-9)
    print(
        f"{name:14s} | {overall_nps/1e6:5.2f}M n/s | "
        + " ".join(
            f"p{p}:20ms={per_ply[str(p)]['solved_at_ms']['20']:4.1f}%/200ms={per_ply[str(p)]['solved_at_ms']['200']:4.1f}%"
            for p in (5, 6, 7, 8, 9, 10)
            if str(p) in per_ply
        )
    )
    return {
        "name": name,
        "overall_nps": round(overall_nps, 0),
        "total_nodes": int(total_nodes),
        "total_time_s": round(total_time, 3),
        "per_ply": per_ply,
    }


def main():
    data = np.load(HERE / "audit_games_d6_64.npz")
    pos_arr = data["positions"]
    # Use a balanced 32 positions per ply (every second game, or all 64 if fast)
    # 64 positions per ply at 500k-1M cap is very fast at 2-4M nodes/sec! Let's use 32/ply for snappy 1-2min run.
    positions_by_ply = {}
    for ply in range(5, 11):
        rows = [(int(r[2]), int(r[3]), int(r[4])) for r in pos_arr if int(r[1]) == ply]
        positions_by_ply[ply] = rows[:32]

    print("=== Fresh-process warmup (cache=True check) ===")
    warmup_times = measure_compile_and_reload()

    print("\n=== Solver benchmark (32 positions/ply, plies 5..10, cold TT) ===")
    variants = [
        ("baseline", lambda b, u, t, e, cap: b.run_baseline(u, t, e, cap)),
        ("v1_clean", lambda b, u, t, e, cap: b.run_v1(u, t, e, cap, False, False)),
        ("v1_mirror", lambda b, u, t, e, cap: b.run_v1(u, t, e, cap, True, False)),
        ("v1_unstop", lambda b, u, t, e, cap: b.run_v1(u, t, e, cap, True, True)),
        ("v3_2bucket", lambda b, u, t, e, cap: b.run_v3(u, t, e, cap, True, True, False)),
        ("v3_all", lambda b, u, t, e, cap: b.run_v3(u, t, e, cap, True, True, True)),
        ("dfpn_wld", lambda b, u, t, e, cap: b.run_dfpn_wld(u, t, e, cap, True, True, 1)),
        ("dfpn_win", lambda b, u, t, e, cap: b.run_dfpn_win(u, t, e, cap, True, True, 1)),
    ]
    results = []
    for name, fn in variants:
        r = bench_variant(name, fn, positions_by_ply, time_budgets_ms=(20, 50, 200))
        results.append(r)

    # Also test DF-PN epsilon sensitivity on plies 5..8
    print("\n=== DF-PN eps_num sensitivity (plies 5..8, 32 pos/ply) ===")
    p58 = {p: positions_by_ply[p] for p in (5, 6, 7, 8)}
    dfpn_eps = []
    for eps in (0, 1, 2, 4):
        r = bench_variant(
            f"dfpn_win_e{eps}",
            lambda b, u, t, e, cap, _ep=eps: b.run_dfpn_win(u, t, e, cap, True, True, _ep),
            p58, time_budgets_ms=(20, 50, 200),
        )
        dfpn_eps.append(r)

    out = {
        "warmup_times_s": warmup_times,
        "results": results,
        "dfpn_eps": dfpn_eps,
    }
    (HERE / "bench_solvers.json").write_text(json.dumps(out, indent=2))
    print("\nSaved bench_solvers.json")


if __name__ == "__main__":
    main()
