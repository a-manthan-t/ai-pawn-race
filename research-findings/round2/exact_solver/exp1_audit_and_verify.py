"""Step 1 & 4: Current-rule audit (64 balanced d6 games) + soundness verification.

Saves game positions to ``audit_games_d6_64.npz`` and summary JSON to
``audit_summary.json``.
"""

from __future__ import annotations

import json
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


def py_exact_wld(us: int, them: int, ep: int, memo: dict) -> int:
    """Reference pure-Python exact W/L/D minimax under CURRENT draw rule."""
    if not us:
        return 0
    ep = ai._canonical_ep(us, them, ep)
    key = (us, them, ep)
    if key in memo:
        return memo[key]
    moves = pr.generate_moves(us, them, ep)
    if not moves:
        memo[key] = 0
        return 0
    has_draw = False
    for m in moves:
        if m[1] & pr.RANK_8:
            memo[key] = 1
            return 1
        c = pr.make_child(us, them, ep, m)
        val = py_exact_wld(c[0], c[1], c[2], memo)
        if val == -1:
            memo[key] = 1
            return 1
        if val == 0:
            has_draw = True
    res = 0 if has_draw else -1
    memo[key] = res
    return res


def make_edge_cases() -> list[tuple[int, int, int, str]]:
    """Construct stalemate, draw, EP, and unstoppable-passer edge cases."""
    cases = []
    # 0 pawns for us -> draw
    cases.append((0, 1 << 40, 0, "no_own_pawns"))
    # 0 pawns for them, we have pawn on rank 2
    cases.append((1 << 8, 0, 0, "no_opp_pawns_win"))
    # Blocked single pawn (stalemate draw)
    cases.append((1 << 16, 1 << 24, 0, "single_blocked_stalemate"))
    # Unstoppable passer in 2 moves BUT opponent is stalemated after first push!
    # Our pawn on a6 (sq 40), opponent pawns on h3 (sq 23) blocked by our pawn on h2 (sq 15)!
    cases.append(((1 << 40) | (1 << 15), 1 << 23, 0, "unstop2_stalemate_draw"))
    # Unstoppable passer in 2 moves, opponent has free pawn on h3 (sq 23) -> WIN
    cases.append((1 << 40, 1 << 23, 0, "unstop2_free_opp_win"))
    # Unstoppable passer in 2 moves, opponent has free pawn on h2 (sq 15) -> OPP promotes first? Wait,
    # opp on h2 promotes in 1 move! So OPP wins -> we lose? No, we push a6-a7, opp promotes -> -1
    cases.append((1 << 40, 1 << 15, 0, "race_opp_faster_loss"))
    # Unstoppable passer in 3 moves (a5, sq 32), opp blocked h3 vs our h2 -> DRAW (stalemate!)
    cases.append(((1 << 32) | (1 << 15), 1 << 23, 0, "unstop3_stalemate_draw"))
    # Unstoppable passer in 3 moves (a5, sq 32), opp free pawn h5 (sq 39, dist 4 >= 3) -> WIN
    cases.append((1 << 32, 1 << 39, 0, "unstop3_free_passer_win"))
    # Unstoppable passer in 3 moves (a5, sq 32), opp pawn h4 (sq 31, dist 3 >= 3) -> WIN
    cases.append((1 << 32, 1 << 31, 0, "unstop3_eq_dist_win"))
    # Unstoppable passer in 3 moves (a5, sq 32), opp pawn h3 (sq 23, dist 2 < 3) -> LOSS
    cases.append((1 << 32, 1 << 23, 0, "unstop3_opp_faster_loss"))
    # Unstoppable passer in 3 moves, opp pawn h5 PLUS another opp pawn g3 attacking our h2!
    # Could opp capture h2 on g3xh2 and block nothing? h5 is still free.
    cases.append(((1 << 32) | (1 << 15), (1 << 39) | (1 << 22), 0, "unstop3_extra_capture"))
    # Unstoppable passer in 3 moves (a5), opp has g5 + our pawn on f4 + opp on f5?
    # Wait: opp on h5, our pawn on g3, opp pawn on g4 (blocked? no, g4 can take? no).
    # Test self-block trap: opp pawn on h5, opp pawn on g4, our pawn on h3!
    # (Not a free passer because our pawn h3 is below h5.)
    cases.append(((1 << 32) | (1 << 23), (1 << 39) | (1 << 30), 0, "unstop3_opp_self_block_possible"))
    # Unstoppable passer on rank 2 (double push, a2 sq 8, dist 5), opp pawn h7 (sq 55, dist 5 >= 5) -> WIN
    cases.append((1 << 8, 1 << 55, 0, "unstop_double_rank2_win"))
    # Unstoppable passer on rank 2 (a2, sq 8) with opp pawn b4 (sq 25) -> EP capture possible?!
    # No EP yet, if we double push a2-a4, b4xa3 EP captures us!
    cases.append((1 << 8, 1 << 25, 0, "double_push_into_ep_trap"))
    # Immediate EP capture that saves stalemate (our pawn a5, opp pawn b5, ep b6)!
    # Both pawns on file a/b blocked otherwise
    cases.append(((1 << 32) | (1 << 15), (1 << 33) | (1 << 23), 1 << 41, "ep_escape_stalemate"))
    # Immediate EP capture leading to promotion race
    cases.append(((1 << 32), (1 << 33), 1 << 41, "ep_only_capture_win"))
    # Immediate promo on rank 7
    cases.append((1 << 48, 1 << 55, 0, "imm_promo_quiet"))
    cases.append((1 << 48, 1 << 57, 0, "imm_promo_cap"))
    # Double-blocked pawns with one extra free pawn for opponent -> draw? no, we are stalemated!
    cases.append((1 << 16, (1 << 24) | (1 << 47), 0, "we_stalemated_draw"))
    # Unstoppable passer on b6 (rank 5 -> 2 moves), opp pawn on a7 (rank 6 -> double push to rank 4 = 5 moves)
    # Wait: opp pawn a7 is in b6's intercept cone! (need_er = 5+1 = 6 <= 6) -> NOT unstoppable.
    cases.append((1 << 41, 1 << 48, 0, "opp_in_cone_rank7"))
    # Unstoppable passer on a6 (rank 5 -> 2 moves), our pawn h2, opp pawn h3, opp pawn g3 (blocked by our g2)
    cases.append(((1 << 40) | (1 << 15) | (1 << 14), (1 << 23) | (1 << 22), 0, "unstop2_double_block_draw"))
    # Unstoppable passer in 4 moves (a4, sq 24), opp has c6 (sq 42, blocked by nothing, rank 5 >= 4)
    cases.append((1 << 24, 1 << 42, 0, "unstop4_win"))
    # Unstoppable passer in 4 moves (a4, sq 24), opp has c6 (sq 42) AND our pawn on b4 (sq 25) ->
    # c6 pawn has b4 in its _PASSED_BEHIND_NP! Wait, still win by search?
    cases.append(((1 << 24) | (1 << 25), 1 << 42, 0, "unstop4_with_adj_pawn"))
    # Random 2v2 and 3v3 endgames
    rng = np.random.default_rng(42)
    for idx in range(60):
        np_us = int(rng.integers(1, 4))
        np_th = int(rng.integers(1, 4))
        us = 0
        them = 0
        used = set()
        for _ in range(np_us):
            sq = int(rng.integers(8, 56))
            if sq not in used:
                used.add(sq)
                us |= 1 << sq
        for _ in range(np_th):
            sq = int(rng.integers(8, 56))
            if sq not in used:
                used.add(sq)
                them |= 1 << sq
        if us and them:
            cases.append((us, them, 0, f"rand_small_{idx}"))
    # Add random EP cases
    for idx in range(25):
        f = int(rng.integers(0, 8))
        opp_sq = 4 * 8 + f  # rank 5 (0-idx 4)
        ep_sq = 5 * 8 + f   # rank 6 (0-idx 5)
        us = 0
        them = 1 << opp_sq
        if f > 0 and rng.random() < 0.7:
            us |= 1 << (4 * 8 + f - 1)
        if f < 7 and rng.random() < 0.7:
            us |= 1 << (4 * 8 + f + 1)
        for _ in range(int(rng.integers(0, 3))):
            sq = int(rng.integers(8, 48))
            if not ((us | them | (1 << ep_sq)) & (1 << sq)):
                us |= 1 << sq
        for _ in range(int(rng.integers(0, 3))):
            sq = int(rng.integers(16, 56))
            if not ((us | them | (1 << ep_sq)) & (1 << sq)):
                them |= 1 << sq
        cases.append((us, them, 1 << ep_sq, f"rand_ep_{idx}"))
    return cases


def play_audit_games(model, depth: int = 6):
    """Play 64 balanced games (32 canonical openings x 2 colors) at fixed d6."""
    openings = ai._CANONICAL_GAP_PAIRS
    assert len(openings) == 32
    backend = ai._make_numba_backend(model, 1.0 - ai.DEFAULT_WIN_DELAY_PENALTY)
    assert backend is not None

    positions = []  # (game_id, ply, us, them, ep, side_to_move_is_white, chosen_move_code, root_score)
    game_outcomes = []  # (game_id, opening_idx, winner) where winner: 1=white, -1=black, 0=draw
    t0 = time.monotonic()

    # Reuse one backend with cleared TT per game for fairness and speed.
    def reset_backend():
        backend.tt_keys.fill(0)
        backend.tt_flags.fill(0)
        backend.tt_values.fill(0.0)
        backend.tt_moves.fill(-1)
        backend.hint_keys.fill(0)
        backend.hint_moves.fill(-1)

    for oi, (wg, bg) in enumerate(openings):
        for swap in (0, 1):
            g_id = oi * 2 + swap
            us, them, ep = pr.initial_position(wg if swap == 0 else bg, bg if swap == 0 else wg)
            reset_backend()
            ply = 0
            white_to_move = True
            winner = 0
            while True:
                if not us or not pr.has_legal_move(us, them, ep):
                    winner = 0
                    break
                ctrl = np.zeros(1, dtype=np.float64)
                move, _completed = backend._run_kernel(us, them, ep, depth, ctrl)
                if move is None:
                    winner = 0
                    break
                # Encode move
                f_sq = move[0].bit_length() - 1
                t_sq = move[1].bit_length() - 1
                mcode = f_sq | (t_sq << 6) | (move[2] << 12)
                positions.append((g_id, ply, us, them, ep, 1 if white_to_move else 0, mcode))
                if move[1] & pr.RANK_8:
                    winner = 1 if white_to_move else -1
                    break
                us, them, ep = pr.make_child(us, them, ep, move)
                white_to_move = not white_to_move
                ply += 1
            game_outcomes.append((g_id, oi, swap, winner, ply + 1))

    elapsed = time.monotonic() - t0
    print(f"Played {len(game_outcomes)} d{depth} games ({len(positions)} positions) in {elapsed:.2f}s")
    return positions, game_outcomes


def verify_all_solvers(positions_sample, edge_cases):
    """Cross-check every solver variant for soundness."""
    buf_ref = solvers.SolverBuffers(tt_bits=20)
    buf_test = solvers.SolverBuffers(tt_bits=20)

    # 1. Edge cases vs pure-Python exact W/L/D minimax
    py_checked = 0
    for us, them, ep, label in edge_cases:
        py_memo = {}
        # Limit pure-Python check to small states (<= 6 pawns) or simple cases
        if (us.bit_count() + them.bit_count()) <= 5 or not label.startswith("rand_"):
            if (us.bit_count() + them.bit_count()) <= 6:
                expected = py_exact_wld(us, them, ep, py_memo)
                py_checked += 1
            else:
                # For >6 pawns compare against baseline C/Numba exact solver
                buf_ref.clear_tt()
                expected, _, _ = buf_ref.run_baseline(us, them, ep, 500_000)
                if expected == -2:
                    continue
        else:
            continue

        variants = [
            ("baseline", lambda b, u, t, e: b.run_baseline(u, t, e, 500_000)),
            ("v1_clean", lambda b, u, t, e: b.run_v1(u, t, e, 500_000, False, False)),
            ("v1_mirror", lambda b, u, t, e: b.run_v1(u, t, e, 500_000, True, False)),
            ("v1_unstop", lambda b, u, t, e: b.run_v1(u, t, e, 500_000, True, True)),
            ("v3_all", lambda b, u, t, e: b.run_v3(u, t, e, 500_000, True, True, True)),
            ("dfpn_wld", lambda b, u, t, e: b.run_dfpn_wld(u, t, e, 500_000, True, True, 1)),
            ("dfpn_win", lambda b, u, t, e: b.run_dfpn_win(u, t, e, 500_000, True, True, 1)),
        ]
        for vname, fn in variants:
            buf_test.clear_tt()
            res, nodes, mc = fn(buf_test, us, them, ep)
            if vname == "dfpn_win":
                exp_win = 1 if expected == 1 else -3
                assert res == exp_win, f"FAIL {vname} on {label}: got {res}, expected {exp_win} (exact {expected})"
            else:
                assert res == expected, f"FAIL {vname} on {label}: got {res}, expected {expected}"
            # Verify returned move is legal and preserves win/draw!
            if res == 1 and mc >= 0:
                mv = solvers.decode_move(mc)
                moves = pr.generate_moves(us, them, ep)
                assert mv in moves, f"ILLEGAL WIN MOVE {vname} on {label}: {mv}"
                if not (mv[1] & pr.RANK_8):
                    cu, ct, ce = pr.make_child(us, them, ep, mv)
                    buf_ref.clear_tt()
                    cres, _, _ = buf_ref.run_v1(cu, ct, ce, 500_000, True, False)
                    assert cres == -1, f"UNSOUND WIN MOVE {vname} on {label}: child={cres}"
            if res == 0 and mc >= 0 and vname != "baseline":
                mv = solvers.decode_move(mc)
                moves = pr.generate_moves(us, them, ep)
                assert mv in moves, f"ILLEGAL DRAW MOVE {vname} on {label}: {mv}"
                cu, ct, ce = pr.make_child(us, them, ep, mv)
                buf_ref.clear_tt()
                cres, _, _ = buf_ref.run_v1(cu, ct, ce, 500_000, True, False)
                assert cres == 0, f"UNSOUND DRAW MOVE {vname} on {label}: child={cres}"

    # 2. Cross-check on real midgame/endgame positions from audit games
    game_checked = 0
    move_checked_w = 0
    move_checked_d = 0
    for us, them, ep in positions_sample:
        buf_ref.clear_tt()
        expected, _, _ = buf_ref.run_v1(us, them, ep, 300_000, False, False)
        if expected == -2:
            continue
        game_checked += 1
        for vname, fn in [
            ("baseline", lambda b, u, t, e: b.run_baseline(u, t, e, 300_000)),
            ("v1_mirror", lambda b, u, t, e: b.run_v1(u, t, e, 300_000, True, False)),
            ("v1_unstop", lambda b, u, t, e: b.run_v1(u, t, e, 300_000, True, True)),
            ("v3_all", lambda b, u, t, e: b.run_v3(u, t, e, 300_000, True, True, True)),
            ("dfpn_wld", lambda b, u, t, e: b.run_dfpn_wld(u, t, e, 300_000, True, True, 1)),
            ("dfpn_win", lambda b, u, t, e: b.run_dfpn_win(u, t, e, 300_000, True, True, 1)),
        ]:
            buf_test.clear_tt()
            res, _, mc = fn(buf_test, us, them, ep)
            if res == -2:
                continue
            if vname == "dfpn_win":
                exp_w = 1 if expected == 1 else -3
                assert res == exp_w, f"FAIL {vname} on game pos {(us,them,ep)}: got {res}, exp {exp_w}"
            else:
                assert res == expected, f"FAIL {vname} on game pos {(us,them,ep)}: got {res}, exp {expected}"
            if res == 1 and mc >= 0:
                mv = solvers.decode_move(mc)
                moves = pr.generate_moves(us, them, ep)
                assert mv in moves, f"ILLEGAL WIN MOVE {vname} on game pos"
                if not (mv[1] & pr.RANK_8):
                    cu, ct, ce = pr.make_child(us, them, ep, mv)
                    buf_ref.clear_tt()
                    cres, _, _ = buf_ref.run_v1(cu, ct, ce, 300_000, True, False)
                    if cres != -2:
                        assert cres == -1, f"UNSOUND WIN MOVE {vname}: child={cres}"
                        move_checked_w += 1
            if res == 0 and mc >= 0 and vname != "baseline":
                mv = solvers.decode_move(mc)
                moves = pr.generate_moves(us, them, ep)
                assert mv in moves, f"ILLEGAL DRAW MOVE {vname} on game pos"
                cu, ct, ce = pr.make_child(us, them, ep, mv)
                buf_ref.clear_tt()
                cres, _, _ = buf_ref.run_v1(cu, ct, ce, 300_000, True, False)
                if cres != -2:
                    assert cres == 0, f"UNSOUND DRAW MOVE {vname}: child={cres}"
                    move_checked_d += 1

    print(
        f"SOUNDNESS PASS: edge_cases={len(edge_cases)} (py_exact={py_checked}), "
        f"game_positions={game_checked}, win_moves_verified={move_checked_w}, "
        f"draw_moves_verified={move_checked_d}"
    )
    return {
        "edge_cases": len(edge_cases),
        "py_exact_checked": py_checked,
        "game_positions_verified": game_checked,
        "win_moves_verified": move_checked_w,
        "draw_moves_verified": move_checked_d,
    }


def main():
    model = ai.ValueNetwork.load(MODEL_PATH)
    # Warm up solvers once
    buf = solvers.SolverBuffers(tt_bits=20)
    t_w = time.monotonic()
    buf.run_v1(1 << 8, 1 << 47, 0, 10, True, True)
    buf.run_v3(1 << 8, 1 << 47, 0, 10, True, True, True)
    buf.run_dfpn_wld(1 << 8, 1 << 47, 0, 10, True, True, 1)
    print(f"Warmup/load iterative solvers: {time.monotonic() - t_w:.3f}s")

    positions, outcomes = play_audit_games(model, depth=6)
    pos_arr = np.array(positions, dtype=np.uint64)
    out_arr = np.array(outcomes, dtype=np.int64)

    n_games = len(outcomes)
    n_draws = int(np.sum(out_arr[:, 3] == 0))
    n_white = int(np.sum(out_arr[:, 3] == 1))
    n_black = int(np.sum(out_arr[:, 3] == -1))
    mean_len = float(np.mean(out_arr[:, 4]))
    print(f"Outcomes (d6, 64 games): W={n_white}, B={n_black}, D={n_draws} ({100*n_draws/n_games:.1f}%), mean_plies={mean_len:.2f}")

    # Verify soundness on edge cases + sample of 250 game positions (ply >= 8)
    late_pos = [(int(r[2]), int(r[3]), int(r[4])) for r in pos_arr if int(r[1]) >= 8]
    rng = np.random.default_rng(123)
    idx_sample = rng.choice(len(late_pos), size=min(250, len(late_pos)), replace=False)
    sample_pos = [late_pos[i] for i in idx_sample]
    # Also include some early draw/endgame positions (ply >= 14)
    vlate_pos = [(int(r[2]), int(r[3]), int(r[4])) for r in pos_arr if int(r[1]) >= 14]
    if vlate_pos:
        idx2 = rng.choice(len(vlate_pos), size=min(100, len(vlate_pos)), replace=False)
        sample_pos.extend([vlate_pos[i] for i in idx2])

    sound_res = verify_all_solvers(sample_pos, make_edge_cases())

    # Audit solvability & blunder rate at plies 5..12 across all 64 games
    budgets = [20_000, 100_000, 500_000, 2_000_000]
    audit_by_ply = {}
    blunder_stats = {
        "win_total": 0, "win_to_draw": 0, "win_to_loss": 0, "win_unknown": 0,
        "draw_total": 0, "draw_to_loss": 0, "draw_unknown": 0,
        "by_ply_win_blunder": {},
        "by_ply_draw_blunder": {},
    }
    wld_labels = np.full(len(pos_arr), -99, dtype=np.int8)
    solved_nodes_2m = np.full(len(pos_arr), -1, dtype=np.int64)

    buf_sol = solvers.SolverBuffers(tt_bits=21)  # 2M entries for audit ground truth
    for ply in range(5, 13):
        rows = [i for i, r in enumerate(pos_arr) if int(r[1]) == ply]
        solved_counts = {b: 0 for b in budgets}
        res_counts = {1: 0, 0: 0, -1: 0}
        win_tot = win_bl_d = win_bl_l = draw_tot = draw_bl_l = 0
        for i in rows:
            g_id, p, us, them, ep, wt, mcode = (
                int(pos_arr[i, 0]), int(pos_arr[i, 1]),
                int(pos_arr[i, 2]), int(pos_arr[i, 3]), int(pos_arr[i, 4]),
                int(pos_arr[i, 5]), int(pos_arr[i, 6]),
            )
            buf_sol.clear_tt()
            res, nodes, _ = buf_sol.run_v1(us, them, ep, 2_000_000, True, False)
            if res != -2:
                wld_labels[i] = res
                solved_nodes_2m[i] = nodes
                res_counts[res] += 1
                for b in budgets:
                    if nodes <= b:
                        solved_counts[b] += 1
                # Check if d6's chosen move blundered!
                mv = solvers.decode_move(mcode)
                if not (mv[1] & pr.RANK_8):
                    cu, ct, ce = pr.make_child(us, them, ep, mv)
                    buf_sol.clear_tt()
                    cres, _, _ = buf_sol.run_v1(cu, ct, ce, 2_000_000, True, False)
                    if res == 1:
                        win_tot += 1
                        blunder_stats["win_total"] += 1
                        if cres == -2:
                            blunder_stats["win_unknown"] += 1
                        elif cres == 0:
                            win_bl_d += 1
                            blunder_stats["win_to_draw"] += 1
                        elif cres == 1:
                            win_bl_l += 1
                            blunder_stats["win_to_loss"] += 1
                    elif res == 0:
                        draw_tot += 1
                        blunder_stats["draw_total"] += 1
                        if cres == -2:
                            blunder_stats["draw_unknown"] += 1
                        elif cres == 1:
                            draw_bl_l += 1
                            blunder_stats["draw_to_loss"] += 1
                else:
                    if res == 1:
                        win_tot += 1
                        blunder_stats["win_total"] += 1
            else:
                wld_labels[i] = -2

        n = len(rows)
        audit_by_ply[str(ply)] = {
            "n": n,
            "solved_pct": {str(b): round(100.0 * solved_counts[b] / max(1, n), 1) for b in budgets},
            "wld": {"win": res_counts[1], "draw": res_counts[0], "loss": res_counts[-1]},
            "win_tot": win_tot, "win_to_draw": win_bl_d, "win_to_loss": win_bl_l,
            "draw_tot": draw_tot, "draw_to_loss": draw_bl_l,
        }
        blunder_stats["by_ply_win_blunder"][str(ply)] = f"{win_bl_d + win_bl_l}/{win_tot}"
        blunder_stats["by_ply_draw_blunder"][str(ply)] = f"{draw_bl_l}/{draw_tot}"
        print(
            f"ply {ply:2d} (n={n:2d}): "
            + " ".join(f"@{b//1000}k={100*solved_counts[b]/max(1,n):5.1f}%" for b in budgets)
            + f" | W/D/L={res_counts[1]}/{res_counts[0]}/{res_counts[-1]}"
            + f" | win_bl={win_bl_d}d+{win_bl_l}l/{win_tot} draw_bl={draw_bl_l}/{draw_tot}"
        )

    np.savez(
        HERE / "audit_games_d6_64.npz",
        positions=pos_arr,
        outcomes=out_arr,
        wld_labels=wld_labels,
        solved_nodes_2m=solved_nodes_2m,
    )
    summary = {
        "n_games": n_games,
        "white_wins": n_white,
        "black_wins": n_black,
        "draws": n_draws,
        "draw_pct": round(100.0 * n_draws / n_games, 2),
        "mean_plies": round(mean_len, 2),
        "soundness": sound_res,
        "audit_by_ply": audit_by_ply,
        "blunders": blunder_stats,
    }
    (HERE / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved audit_games_d6_64.npz and audit_summary.json")


if __name__ == "__main__":
    main()
