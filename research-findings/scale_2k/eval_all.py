"""Evaluate all 2,000-generation models, checkpoints, and inference speed.

Supports both 1-layer (version=2, layers=1) and 2-layer (version=3) models.
Uses Numba-accelerated search with per-player transposition tables for fast
balanced head-to-head matches (exact_endgame=False, win_delay_penalty=0.0).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for p in (str(_REPO_ROOT), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ai
import pawnrace as pr
import train
import train_1layer as t1

_U64 = np.uint64
_U64_0 = _U64(0)
_U64_1 = _U64(1)
_RANK_8 = _U64(pr.RANK_8)
_NEXTAFTER_1 = math.nextafter(1.0, 0.0)
_TT_SIZE = train._TT_SIZE  # 1 << 19

_gen_moves_nb = train._gen_moves_nb
_gen_ordered_nb = train._gen_ordered_nb
_apply_move_nb = train._apply_move_nb
_has_legal_move_nb = train._has_legal_move_nb
_fill_features_nb = train._fill_features_nb
_mlp2_predict_buf_nb = train._mlp_predict_buf_nb
_mlp1_predict_buf_nb = t1._mlp1_predict_buf_nb
_search_fast_2l_nb = train._search_fast_nb
_search_fast_1l_nb = t1._search_fast_1l_nb


@dataclass
class LoadedModel:
    name: str
    path: Path
    is_2layer: bool
    model_obj: object
    W_h: np.ndarray
    b_h: np.ndarray
    W_h2: np.ndarray
    b_h2: np.ndarray
    W_o: np.ndarray
    b_o: float


def load_any_model(path: Path, name: str | None = None) -> LoadedModel:
    """Load either a version-3 (2-layer) or version-2 (1-layer) model JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    version = data.get("version")
    label = name or path.stem
    if version == 3:
        m = ai.ValueNetwork.from_dict(data)
        return LoadedModel(
            name=label,
            path=path,
            is_2layer=True,
            model_obj=m,
            W_h=np.asarray(m.hidden_weights, dtype=np.float64),
            b_h=np.asarray(m.hidden_bias, dtype=np.float64),
            W_h2=np.asarray(m.hidden2_weights, dtype=np.float64),
            b_h2=np.asarray(m.hidden2_bias, dtype=np.float64),
            W_o=np.asarray(m.output_weights, dtype=np.float64),
            b_o=float(m.output_bias),
        )
    if version == 2:
        m = t1.OneLayerValueNetwork.from_dict(data)
        return LoadedModel(
            name=label,
            path=path,
            is_2layer=False,
            model_obj=m,
            W_h=np.asarray(m.hidden_weights, dtype=np.float64),
            b_h=np.asarray(m.hidden_bias, dtype=np.float64),
            W_h2=np.zeros((1, 1), dtype=np.float64),
            b_h2=np.zeros(1, dtype=np.float64),
            W_o=np.asarray(m.output_weights, dtype=np.float64),
            b_o=float(m.output_bias),
        )
    raise ValueError(f"{path}: unsupported model version {version!r}")


@njit
def _choose_move_det_nb(
    us,
    them,
    ep,
    search_depth,
    is_2layer,
    W_h,
    b_h,
    W_h2,
    b_h2,
    W_o,
    b_o,
    tt_keys,
    tt_flags,
    tt_values,
    tt_moves,
    moves_stack,
    tmp_feats,
    scratch_h1,
):
    """Deterministic first-best move choice (win_delay_penalty=0, exact_endgame=False)."""
    moves_buf = moves_stack[0]
    if search_depth == 1:
        num_moves = _gen_moves_nb(us, them, ep, moves_buf)
    else:
        num_moves = _gen_ordered_nb(us, them, ep, moves_buf)
    if num_moves == 0:
        return _U64_0, _U64_0, _U64_0, False
    best_score = -1.0
    best_k = 0
    for k in range(num_moves):
        from_bit = moves_buf[k, 0]
        to_bit = moves_buf[k, 1]
        flags = moves_buf[k, 2]
        if to_bit & _RANK_8:
            return from_bit, to_bit, flags, True
        c_us, c_them, c_ep = _apply_move_nb(us, them, ep, from_bit, to_bit, flags)
        if not _has_legal_move_nb(c_us, c_them, c_ep):
            return from_bit, to_bit, flags, True
        if search_depth == 1:
            _fill_features_nb(c_us, c_them, c_ep, tmp_feats)
            if is_2layer:
                opp = _mlp2_predict_buf_nb(
                    tmp_feats, scratch_h1, W_h, b_h, W_h2, b_h2, W_o, b_o
                )
            else:
                opp = _mlp1_predict_buf_nb(tmp_feats, W_h, b_h, W_o, b_o)
            score = 1.0 - opp
            if score > _NEXTAFTER_1:
                score = _NEXTAFTER_1
        else:
            alpha = best_score if best_score > 0.0 else 0.0
            low = 0.0
            high = 1.0 - alpha
            if high < 0.0:
                high = 0.0
            if is_2layer:
                opp = _search_fast_2l_nb(
                    c_us, c_them, c_ep, search_depth - 1, low, high, 1.0,
                    W_h, b_h, W_h2, b_h2, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves,
                    moves_stack, 1, tmp_feats, scratch_h1,
                )
            else:
                opp = _search_fast_1l_nb(
                    c_us, c_them, c_ep, search_depth - 1, low, high, 1.0,
                    W_h, b_h, W_o, b_o,
                    tt_keys, tt_flags, tt_values, tt_moves,
                    moves_stack, 1, tmp_feats,
                )
            score = 1.0 - opp
            if score > _NEXTAFTER_1:
                score = _NEXTAFTER_1
        if score > best_score:
            best_score = score
            best_k = k
    return moves_buf[best_k, 0], moves_buf[best_k, 1], moves_buf[best_k, 2], True


@njit
def _play_match_serial_nb(
    white_files,
    black_files,
    a_is_white,
    search_depth,
    a_is_2l, a_Wh, a_bh, a_Wh2, a_bh2, a_Wo, a_bo,
    b_is_2l, b_Wh, b_bh, b_Wh2, b_bh2, b_Wo, b_bo,
    tk_a, tf_a, tv_a, tm_a,
    tk_b, tf_b, tv_b, tm_b,
):
    n_games = white_files.shape[0]
    a_wins = 0
    b_wins = 0
    draws = 0
    stack_depth = search_depth + 3
    moves_stack = np.empty((stack_depth, 64, 3), dtype=np.uint64)
    tmp_feats = np.empty(77, dtype=np.float64)
    h_max = max(a_Wh.shape[0], b_Wh.shape[0])
    scratch_h1 = np.empty(h_max, dtype=np.float64)
    for g in range(n_games):
        us = _U64(pr.RANK_2) & ~(_U64_1 << _U64(8 + white_files[g]))
        them = _U64(pr.RANK_7) & ~(_U64_1 << _U64(48 + black_files[g]))
        ep = _U64_0
        turn_white = True
        winner_a = -1  # 1=A, 0=B, -1=draw
        for _ in range(128):
            is_a_turn = turn_white == (a_is_white[g] == np.int8(1))
            if is_a_turn:
                fb, tb, fl, ok = _choose_move_det_nb(
                    us, them, ep, search_depth,
                    a_is_2l, a_Wh, a_bh, a_Wh2, a_bh2, a_Wo, a_bo,
                    tk_a, tf_a, tv_a, tm_a,
                    moves_stack, tmp_feats, scratch_h1,
                )
            else:
                fb, tb, fl, ok = _choose_move_det_nb(
                    us, them, ep, search_depth,
                    b_is_2l, b_Wh, b_bh, b_Wh2, b_bh2, b_Wo, b_bo,
                    tk_b, tf_b, tv_b, tm_b,
                    moves_stack, tmp_feats, scratch_h1,
                )
            if not ok:
                winner_a = 0 if is_a_turn else 1
                break
            if tb & _RANK_8:
                winner_a = 1 if is_a_turn else 0
                break
            us, them, ep = _apply_move_nb(us, them, ep, fb, tb, fl)
            if not _has_legal_move_nb(us, them, ep):
                winner_a = 1 if is_a_turn else 0
                break
            turn_white = not turn_white
        if winner_a == 1:
            a_wins += 1
        elif winner_a == 0:
            b_wins += 1
        else:
            draws += 1
    return a_wins, b_wins, draws


def build_openings(n_games: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build balanced canonical gap pairs with alternating W/B colors.

    n_games must be even:
    - 32: 16 evenly spaced canonical pairs x 2 colors
    - 64: all 32 canonical pairs x 2 colors
    - 128: all 32 canonical pairs + 32 mirrored pairs x 2 colors
    """
    assert n_games % 2 == 0
    n_openings = n_games // 2
    canon = ai.CANONICAL_GAP_PAIRS
    files = pr.FILES
    openings: list[tuple[int, int]] = []
    if n_openings == 32:
        for wg, bg in canon:
            openings.append((files.index(wg), files.index(bg)))
    elif n_openings == 64:
        for wg, bg in canon:
            wi, bi = files.index(wg), files.index(bg)
            openings.append((wi, bi))
        for wg, bg in canon:
            wi, bi = files.index(wg), files.index(bg)
            openings.append((7 - wi, 7 - bi))
    elif n_openings == 16:
        for i in range(0, 32, 2):
            wg, bg = canon[i]
            openings.append((files.index(wg), files.index(bg)))
    else:
        for i in range(n_openings):
            wg, bg = canon[i % len(canon)]
            wi, bi = files.index(wg), files.index(bg)
            if (i // len(canon)) % 2 == 1:
                wi, bi = 7 - wi, 7 - bi
            openings.append((wi, bi))
    wf: list[int] = []
    bf: list[int] = []
    a_white: list[int] = []
    for wi, bi in openings:
        wf.append(wi)
        bf.append(bi)
        a_white.append(1)
        wf.append(wi)
        bf.append(bi)
        a_white.append(0)
    return (
        np.asarray(wf, dtype=np.int64),
        np.asarray(bf, dtype=np.int64),
        np.asarray(a_white, dtype=np.int8),
    )


def play_match(
    a: LoadedModel,
    b: LoadedModel,
    depth: int,
    n_games: int,
    tt_a: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tt_b: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[int, int, int, float]:
    wf, bf, aw = build_openings(n_games)
    tt_a[0].fill(0)
    tt_b[0].fill(0)
    t0 = time.monotonic()
    a_w, b_w, draws = _play_match_serial_nb(
        wf, bf, aw, depth,
        a.is_2layer, a.W_h, a.b_h, a.W_h2, a.b_h2, a.W_o, a.b_o,
        b.is_2layer, b.W_h, b.b_h, b.W_h2, b.b_h2, b.W_o, b.b_o,
        tt_a[0][0], tt_a[1][0], tt_a[2][0], tt_a[3][0],
        tt_b[0][0], tt_b[1][0], tt_b[2][0], tt_b[3][0],
    )
    dt = time.monotonic() - t0
    return int(a_w), int(b_w), int(draws), dt


def verify_search_parity(shipped: LoadedModel) -> float:
    """Verify Numba search value matches ai._search_value exactly."""
    rng = random.Random(999)
    positions: list[tuple[int, int, int]] = []
    for wg, bg in ai.CANONICAL_GAP_PAIRS[:10]:
        s = pr.initial_position(wg, bg)
        positions.append(s)
        for _ in range(rng.randint(2, 10)):
            moves = pr.generate_moves(*s)
            if not moves:
                break
            mv = rng.choice(moves)
            if mv[1] & pr.RANK_8:
                break
            s = pr.make_child(*s, mv)
            positions.append(s)
    tk, tf, tv, tm = train._alloc_tt_pool(1, 1 << 16)
    max_diff = 0.0
    m = shipped.model_obj
    for depth in (1, 3, 4):
        tk[0].fill(0)
        for us, them, ep in positions[:20]:
            ref = ai._search_value(m, us, them, ep, depth, 0.0, 1.0, discount=1.0)
            nb = float(
                train._search_value_nb(
                    np.uint64(us), np.uint64(them), np.uint64(ep),
                    depth, 0.0, 1.0, 1.0,
                    shipped.W_h, shipped.b_h, shipped.W_h2, shipped.b_h2,
                    shipped.W_o, shipped.b_o,
                    tk[0], tf[0], tv[0], tm[0],
                )
            )
            max_diff = max(max_diff, abs(nb - ref))
    print(f"[PARITY] Numba search vs ai._search_value (d1/d3/d4, 20 pos): max_diff={max_diff:.3e}", flush=True)
    assert max_diff < 1e-12
    return max_diff


def bench_pure_python_inference(m1: LoadedModel, m2: LoadedModel, n_iters: int = 100_000) -> dict[str, float]:
    """Benchmark pure-Python packed leaf inference (ms / 100k leaves)."""
    rng = random.Random(321)
    states: list[tuple[int, int, int]] = []
    for wg, bg in ai.CANONICAL_GAP_PAIRS:
        s = pr.initial_position(wg, bg)
        states.append(s)
        for _ in range(rng.randint(1, 20)):
            moves = pr.generate_moves(*s)
            if not moves:
                break
            mv = rng.choice(moves)
            if mv[1] & pr.RANK_8:
                break
            s = pr.make_child(*s, mv)
            states.append(s)
    feats_list = [ai.position_features(*s) for s in states]
    n_pos = len(states)
    m1_obj = m1.model_obj
    m2_obj = m2.model_obj
    p1 = m1_obj._pack_inference()
    p2 = m2_obj._pack_inference()
    pred1 = m1_obj._predict_packed
    pred2 = m2_obj._predict_packed
    pf = ai.position_features

    # Warmup
    for i in range(1000):
        f = feats_list[i % n_pos]
        pred1(f, p1)
        pred2(f, p2)

    # Pure network only (ms / 100k)
    t0 = time.perf_counter()
    acc = 0.0
    for i in range(n_iters):
        acc += pred1(feats_list[i % n_pos], p1)
    ms_1l_net = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    acc2 = 0.0
    for i in range(n_iters):
        acc2 += pred2(feats_list[i % n_pos], p2)
    ms_2l_net = (time.perf_counter() - t0) * 1000.0

    # Combined position_features + packed predict (ms / 100k)
    t0 = time.perf_counter()
    acc3 = 0.0
    for i in range(n_iters):
        s = states[i % n_pos]
        acc3 += pred1(pf(*s), p1)
    ms_1l_full = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    acc4 = 0.0
    for i in range(n_iters):
        s = states[i % n_pos]
        acc4 += pred2(pf(*s), p2)
    ms_2l_full = (time.perf_counter() - t0) * 1000.0

    return {
        "n_iters": n_iters,
        "1layer_net_ms_per_100k": ms_1l_net,
        "2layer_net_ms_per_100k": ms_2l_net,
        "net_speedup_1l_over_2l": ms_2l_net / ms_1l_net,
        "1layer_full_ms_per_100k": ms_1l_full,
        "2layer_full_ms_per_100k": ms_2l_full,
        "full_speedup_1l_over_2l": ms_2l_full / ms_1l_full,
        "_checksum": acc + acc2 + acc3 + acc4,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=_HERE)
    parser.add_argument("--d6-games", type=int, default=64)
    parser.add_argument("--rr-d4-games", type=int, default=64)
    args = parser.parse_args()

    base = args.base_dir
    run_names = ["d1_2layer", "d3_2layer", "d1_1layer", "d3_1layer"]
    ckpt_gens = [500, 1000, 1500, 2000]

    print("=== 1. Validating models and checkpoints ===", flush=True)
    shipped = load_any_model(_REPO_ROOT / "ai_model.json", name="shipped_v3")
    print(f"  [OK] shipped_v3: {shipped.path} (2-layer, finite)", flush=True)
    finals: dict[str, LoadedModel] = {}
    ckpts: dict[str, dict[int, LoadedModel]] = {}
    for rn in run_names:
        mpath = base / rn / "model.json"
        finals[rn] = load_any_model(mpath, name=rn)
        size = mpath.stat().st_size
        arch = "2-layer" if finals[rn].is_2layer else "1-layer"
        print(f"  [OK] {rn}: {mpath} ({arch}, {size} bytes, finite)", flush=True)
        ckpts[rn] = {}
        for g in ckpt_gens:
            cpath = base / rn / "checkpoints" / f"model_gen{g:06d}.json"
            ckpts[rn][g] = load_any_model(cpath, name=f"{rn}@g{g}")
            print(f"    [OK] g{g}: {cpath.stat().st_size} bytes", flush=True)

    print("\n=== 2. Search parity check ===", flush=True)
    parity_max_diff = verify_search_parity(shipped)

    # Allocate TT pools (serial matches use index 0).
    tt_a = train._alloc_tt_pool(1, _TT_SIZE)
    tt_b = train._alloc_tt_pool(1, _TT_SIZE)

    print("\n=== 3. Finals vs shipped ai_model.json ===", flush=True)
    vs_shipped: list[dict[str, object]] = []
    # Time one d6 match first to choose 64 vs 32 games gracefully if needed.
    match_plan = [(1, 128), (3, 128), (4, 64), (6, args.d6_games)]
    for depth, n_games in match_plan:
        for rn in run_names:
            aw, bw, d, dt = play_match(finals[rn], shipped, depth, n_games, tt_a, tt_b)
            pct = 100.0 * aw / (aw + bw) if (aw + bw) else 0.0
            rec = {
                "model": rn, "opponent": "shipped_v3", "depth": depth,
                "games": n_games, "wins": aw, "losses": bw, "draws": d,
                "win_pct": pct, "seconds": dt,
            }
            vs_shipped.append(rec)
            print(
                f"  d{depth} {rn:10s} vs shipped_v3 ({n_games:3d}g): "
                f"{aw:3d}-{bw:3d} (draws={d})  {pct:5.1f}%  [{dt:.2f}s]",
                flush=True,
            )

    print("\n=== 4. Round-robin between new final models ===", flush=True)
    rr_results: list[dict[str, object]] = []
    pairs = []
    for i in range(len(run_names)):
        for j in range(i + 1, len(run_names)):
            pairs.append((run_names[i], run_names[j]))
    for depth, n_games in [(3, 64), (4, args.rr_d4_games)]:
        for a_name, b_name in pairs:
            aw, bw, d, dt = play_match(finals[a_name], finals[b_name], depth, n_games, tt_a, tt_b)
            pct = 100.0 * aw / (aw + bw) if (aw + bw) else 0.0
            rec = {
                "a": a_name, "b": b_name, "depth": depth,
                "games": n_games, "a_wins": aw, "b_wins": bw, "draws": d,
                "a_win_pct": pct, "seconds": dt,
            }
            rr_results.append(rec)
            print(
                f"  d{depth} {a_name:10s} vs {b_name:10s} ({n_games:2d}g): "
                f"{aw:2d}-{bw:2d} (draws={d})  {pct:5.1f}%  [{dt:.2f}s]",
                flush=True,
            )

    print("\n=== 5. Checkpoint progression (gen2000 vs gen500/1000/1500 @ d3, 64g) ===", flush=True)
    ckpt_prog: list[dict[str, object]] = []
    for rn in run_names:
        for g in (500, 1000, 1500):
            aw, bw, d, dt = play_match(finals[rn], ckpts[rn][g], 3, 64, tt_a, tt_b)
            pct = 100.0 * aw / (aw + bw) if (aw + bw) else 0.0
            # Also check checkpoint vs shipped at d3 (64g)
            sw, sl, sd, sdt = play_match(ckpts[rn][g], shipped, 3, 64, tt_a, tt_b)
            spct = 100.0 * sw / (sw + sl) if (sw + sl) else 0.0
            rec = {
                "run": rn, "ckpt_gen": g,
                "final_vs_ckpt_w": aw, "final_vs_ckpt_l": bw, "final_vs_ckpt_d": d,
                "final_vs_ckpt_pct": pct,
                "ckpt_vs_shipped_w": sw, "ckpt_vs_shipped_l": sl, "ckpt_vs_shipped_d": sd,
                "ckpt_vs_shipped_pct": spct,
                "seconds": dt + sdt,
            }
            ckpt_prog.append(rec)
            print(
                f"  {rn:10s} g2000 vs g{g:4d}: {aw:2d}-{bw:2d} ({pct:5.1f}%) | "
                f"g{g:4d} vs shipped: {sw:2d}-{sl:2d} ({spct:5.1f}%) [{dt+sdt:.2f}s]",
                flush=True,
            )

    print("\n=== 6. Pure-Python leaf inference speed (100k leaves) ===", flush=True)
    speed = bench_pure_python_inference(finals["d3_1layer"], finals["d3_2layer"], 100_000)
    print(
        f"  Net only:  1-layer={speed['1layer_net_ms_per_100k']:.1f} ms/100k, "
        f"2-layer={speed['2layer_net_ms_per_100k']:.1f} ms/100k "
        f"({speed['net_speedup_1l_over_2l']:.2f}x faster)",
        flush=True,
    )
    print(
        f"  Full leaf: 1-layer={speed['1layer_full_ms_per_100k']:.1f} ms/100k, "
        f"2-layer={speed['2layer_full_ms_per_100k']:.1f} ms/100k "
        f"({speed['full_speedup_1l_over_2l']:.2f}x faster)",
        flush=True,
    )

    out = {
        "parity_max_diff": parity_max_diff,
        "vs_shipped": vs_shipped,
        "round_robin": rr_results,
        "checkpoint_progression": ckpt_prog,
        "pure_python_speed": speed,
    }
    out_path = base / "eval_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
